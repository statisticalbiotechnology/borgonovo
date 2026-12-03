#!/usr/bin/env python
"""Held-out head-to-head on the 30-protein single-protease panel.

The panel is the TEST set: no hyperparameter of either assembler was
chosen using these 30 sequences. Both methods run at configurations
selected on Herceptin development data and then frozen, plus their
out-of-the-box documented defaults.

Each protein is scored against its OWN UniProt reference entry, so
host-cell background counts against precision identically for both
assemblers.

Usage:
    python panel_headtohead.py --workdir W --wells wells.json \
        --refs refs_uniprot.fasta --jar ALPS.jar --out panel.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TIMEOUT = 1800


def write_single_ref(refs_path: str, name: str, out_path: str) -> bool:
    from score_contigs import read_fasta
    seqs = read_fasta(refs_path)
    if name not in seqs:
        return False
    with open(out_path, "w") as fh:
        fh.write(f">{name}\n{seqs[name]}\n")
    return True


def run_one(spec):
    (method, cfg, prot, wells, ref_single, cell_dir, jar) = spec
    from score_contigs import read_fasta, score

    os.makedirs(cell_dir, exist_ok=True)
    fasta = None
    status = "ok"

    if method == "borgonovo":
        root = "asm"
        fasta = os.path.join(cell_dir, f"{root}.bestpath.fasta")
        if not os.path.exists(fasta):
            src = wells
            if cfg.get("prefilter", 0):
                sub = os.path.join(cell_dir, "sub")
                os.makedirs(sub, exist_ok=True)
                new = []
                for w in wells:
                    dst = os.path.join(sub, os.path.basename(w))
                    if not os.path.exists(dst):
                        subprocess.run(
                            [sys.executable,
                             os.path.join(HERE, "filter_profiles.py"),
                             w, dst, "--min-conf", str(cfg["prefilter"])],
                            check=True, stdout=subprocess.DEVNULL)
                    new.append(dst)
                src = new
            # One protease (krakatoa): there is no second digest to
            # cross-check scaffold reads against, so they are ranked by
            # confidence. Said explicitly because these runs are named by
            # well, which the default would misread as one protease each.
            cmd = ["borgonovo", "assemble", *src,
                   "--closure-ppm", "50", "--scaffold-rank", "confidence",
                   "--prune-frac", str(cfg.get("prune_frac", 0.4)),
                   "-d", cell_dir, "-o", root, "-f"]
            if cfg.get("aligner") == "mass-aware":
                cmd.append("--mass-aware")
            try:
                with open(os.path.join(cell_dir, "run.log"), "w") as lg:
                    subprocess.run(cmd, stdout=lg, stderr=lg,
                                   timeout=TIMEOUT, check=False)
            except subprocess.TimeoutExpired:
                status = "timeout"
    else:
        k, c = cfg["k"], cfg["c"]
        fasta = os.path.join(cell_dir, f"reads.csv.k{k}.fasta")
        if not os.path.exists(fasta):
            csv_in = os.path.join(cell_dir, "reads.csv")
            if not os.path.exists(csv_in):
                cmd = [sys.executable, os.path.join(HERE, "export_alps.py"),
                       csv_in, *wells, "--conf-scale", "alc-floor5",
                       "--min-alc", str(cfg.get("prefilter", 0))]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            try:
                with open(os.path.join(cell_dir, "run.log"), "w") as lg:
                    subprocess.run(
                        ["java", "-Xmx8g", "-jar", jar, "reads.csv",
                         str(k), str(c)],
                        cwd=cell_dir, stdout=lg, stderr=lg,
                        timeout=TIMEOUT, check=False)
            except subprocess.TimeoutExpired:
                status = "timeout"
            if os.path.exists(csv_in):
                os.remove(csv_in)

    if status == "ok" and fasta and os.path.exists(fasta):
        try:
            res = score(read_fasta(fasta), read_fasta(ref_single))
        except Exception as exc:  # noqa: BLE001
            res = dict(status=f"score_error:{exc}")
            return res
    else:
        if status != "timeout":
            status = "no_output"
        res = {}
    res["status"] = status
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--wells", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--jar", required=True)
    ap.add_argument("--configs", required=True,
                    help="JSON list of {name, method, ...} frozen configs")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wells = json.load(open(args.wells))
    configs = json.load(open(args.configs))
    W = args.workdir
    refdir = os.path.join(W, "panel_refs")
    os.makedirs(refdir, exist_ok=True)

    jobs = []
    for prot, ws in sorted(wells.items()):
        ref_single = os.path.join(refdir, f"{prot}.fasta")
        if not os.path.exists(ref_single):
            if not write_single_ref(args.refs, prot, ref_single):
                print(f"  skip {prot}: no reference entry", flush=True)
                continue
        for cfg in configs:
            cell = os.path.join(W, "panel30", cfg["name"], prot)
            jobs.append(((cfg["method"], cfg, prot, ws, ref_single, cell,
                          args.jar),
                         dict(protein=prot, config=cfg["name"],
                              method=cfg["method"])))
    print(f"running {len(jobs)} panel jobs, {args.jobs} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_one, j[0]): j[1] for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            meta = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = dict(status=f"error:{exc}")
            rows.append({**meta,
                         **{k: v for k, v in res.items() if k != "regions"}})
            if n % 20 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}", flush=True)

    fields = sorted({k for r in rows for k in r})
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
