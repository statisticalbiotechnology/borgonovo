#!/usr/bin/env python
"""Run the pre-registered 375-cell ALPS grid (protocol section 5).

Exports the 15 CSV variants (5 ALC encodings x 3 mean-ALC prefilters) for
a read set, then runs ALPS over k x c for each, scores every cell with the
neutral scorer, and writes one row per cell to a CSV.

ALPS writes its output next to its input, so each cell gets its own
directory. Timed-out cells are recorded as timed out, never dropped.

Usage:
    python alps_sweep.py --workdir W --jar ALPS.jar --reference REF.fasta \
        --tag P1 --profiles a.npz b.npz ... [--jobs 8]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ENCODINGS = ["alc-floor5", "alc-floor1", "alc-raw", "alc-quantile", "unit"]
PREFILTERS = [0, 50, 70]
KS = [5, 6, 7, 8, 9]
CS = [10, 20, 50, 100, 200]
TIMEOUT = 600


def run_cell(args_tuple):
    jar, csv_path, k, c, cell_dir, reference = args_tuple
    from score_contigs import read_fasta, score

    os.makedirs(cell_dir, exist_ok=True)
    local = os.path.join(cell_dir, "reads.csv")
    if not os.path.exists(local):
        shutil.copy(csv_path, local)
    fasta = os.path.join(cell_dir, f"reads.csv.k{k}.fasta")
    status = "ok"
    if not os.path.exists(fasta):
        try:
            with open(os.path.join(cell_dir, "alps.log"), "w") as lg:
                subprocess.run(
                    ["java", "-Xmx16g", "-jar", jar, "reads.csv",
                     str(k), str(c)],
                    cwd=cell_dir, stdout=lg, stderr=lg,
                    timeout=TIMEOUT, check=False,
                )
        except subprocess.TimeoutExpired:
            status = "timeout"
    if status == "ok" and os.path.exists(fasta):
        try:
            res = score(read_fasta(fasta), read_fasta(reference),
                        want_regions=True)
        except Exception as exc:  # noqa: BLE001
            return dict(status=f"score_error:{exc}")
    else:
        if status != "timeout":
            status = "no_output"
        res = {}
    res["status"] = status
    # Free the copied input; the grid is 375 cells x ~20 MB otherwise.
    if os.path.exists(local):
        os.remove(local)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--jar", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--alc-reference", required=True)
    ap.add_argument("--max-charge", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=None)
    ap.add_argument("--cs", type=int, nargs="+", default=None)
    ap.add_argument("--encodings", nargs="+", default=None)
    ap.add_argument("--prefilters", type=int, nargs="+", default=None)
    args = ap.parse_args()

    global KS, CS, ENCODINGS, PREFILTERS
    KS = args.ks or KS
    CS = args.cs or CS
    ENCODINGS = args.encodings or ENCODINGS
    PREFILTERS = args.prefilters or PREFILTERS

    W = args.workdir
    os.makedirs(os.path.join(W, "in"), exist_ok=True)
    export = os.path.join(HERE, "export_alps.py")

    # --- 15 CSV variants -------------------------------------------------
    variants = {}
    for enc, pre in itertools.product(ENCODINGS, PREFILTERS):
        name = f"{args.tag}_{enc}_pre{pre}"
        out_csv = os.path.join(W, "in", f"{name}.csv")
        if not os.path.exists(out_csv):
            cmd = [sys.executable, export, out_csv, *args.profiles,
                   "--conf-scale", enc, "--max-charge", str(args.max_charge),
                   "--min-alc", str(pre), "--manifest",
                   os.path.join(W, "in", f"{name}.manifest.json")]
            if enc == "alc-quantile":
                cmd += ["--alc-reference", args.alc_reference]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        variants[(enc, pre)] = out_csv
        print(f"exported {name}", flush=True)

    # --- 375 cells -------------------------------------------------------
    jobs = []
    for (enc, pre), csv_path in variants.items():
        for k, c in itertools.product(KS, CS):
            cell = f"{args.tag}_{enc}_pre{pre}_k{k}_c{c}"
            cell_dir = os.path.join(W, "sweep", cell)
            jobs.append(((args.jar, csv_path, k, c, cell_dir, args.reference),
                         dict(tag=args.tag, encoding=enc, prefilter=pre,
                              k=k, c=c, cell=cell)))
    print(f"running {len(jobs)} cells with {args.jobs} workers", flush=True)

    out_path = args.out or os.path.join(W, f"alps_grid_{args.tag}.csv")
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_cell, j[0]): j[1] for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            meta = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = dict(status=f"error:{exc}")
            row = {**meta, **{k: v for k, v in res.items() if k != "regions"}}
            if "regions" in res:
                row["regions_json"] = json.dumps(res["regions"])
            rows.append(row)
            if n % 25 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} cells", flush=True)

    fields = sorted({k for r in rows for k in r})
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_path} ({len(rows)} rows)", flush=True)

    ok = [r for r in rows if r.get("status") == "ok" and r.get("f1")]
    if ok:
        best = max(ok, key=lambda r: (r["f1"], -r["k"], -r["c"]))
        print("BEST CELL:", json.dumps(
            {k: best[k] for k in
             ("cell", "k", "c", "encoding", "prefilter", "precision",
              "recall", "f1", "contigs", "constant_recall", "variable_recall")
             if k in best}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
