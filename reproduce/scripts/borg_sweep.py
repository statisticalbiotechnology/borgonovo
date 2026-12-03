#!/usr/bin/env python
"""Matched borgonovo sweep (protocol section 10b).

Gives borgonovo the same degrees of freedom the ALPS grid had: the
read-confidence prefilter its winning cell relies on, crossed with
borgonovo's nearest analogue of ALPS's contig-count parameter
(``--prune-frac``) and its recruit aligner. 5 prefilters x 5 prune-fracs
x 2 aligners = 50 cells.

Selection rule, fixed in the protocol before this ran: maximise neutral
F1, ties broken toward the DEFAULT configuration (prune-frac 0.4,
ungapped) so ties cannot manufacture a borgonovo win.

Usage:
    python borg_sweep.py --workdir W --reference REF.fasta --tag P1 \
        --profile-dir DIR --jobs 4
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PREFILTERS = [0, 50, 70, 80, 90]
PRUNE_FRACS = [0.0, 0.2, 0.4, 0.6, 0.8]
ALIGNERS = ["ungapped", "mass-aware"]
PROTEASES = ["aLP", "aspN", "chymo", "elastase", "gluC", "lysC", "lysN",
             "thermolysin", "tryp"]
TIMEOUT = 3600


def run_cell(spec):
    (npzs, prune, aligner, cell_dir, reference, tag, extra) = spec
    from score_contigs import read_fasta, score

    os.makedirs(cell_dir, exist_ok=True)
    root = "borg"
    fasta = os.path.join(cell_dir, f"{root}.bestpath.fasta")
    status = "ok"
    if not os.path.exists(fasta):
        cmd = ["borgonovo", "assemble", *npzs,
               "--closure-ppm", "50", "--prune-frac", str(prune),
               "--max-charge", "4", "-d", cell_dir, "-o", root, "-f"]
        if aligner == "mass-aware":
            cmd.append("--mass-aware")
        cmd += extra
        try:
            with open(os.path.join(cell_dir, "assemble.log"), "w") as lg:
                subprocess.run(cmd, stdout=lg, stderr=lg,
                               timeout=TIMEOUT, check=False)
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
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--profile-dir", default=None)
    ap.add_argument("--profiles", nargs="+", default=None,
                    help="explicit profile .npz list (overrides "
                         "--profile-dir/protease naming)")
    ap.add_argument("--scaffold-rank", default=None,
                    choices=["cross-protease", "confidence"],
                    help="passed to `borgonovo assemble`; give "
                         "'confidence' for a single-protease tag whose "
                         "runs are not named by protease")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    extra = (["--scaffold-rank", args.scaffold_rank]
             if args.scaffold_rank else [])

    W = args.workdir
    sub_root = os.path.join(W, "subsets")
    os.makedirs(sub_root, exist_ok=True)
    filt = os.path.join(HERE, "filter_profiles.py")

    # --- read subsets, computed once and shared with the ALPS side -------
    if args.profiles:
        sources = list(args.profiles)
    elif args.profile_dir:
        sources = [os.path.join(args.profile_dir,
                                f"Peng2021_Herceptin_{p}.npz")
                   for p in PROTEASES]
    else:
        ap.error("need --profiles or --profile-dir")

    subsets = {}
    for pre in PREFILTERS:
        if pre == 0:
            subsets[pre] = list(sources)
            continue
        d = os.path.join(sub_root, f"{args.tag}_pre{pre}")
        os.makedirs(d, exist_ok=True)
        outs = []
        for src in sources:
            dst = os.path.join(d, os.path.basename(src))
            if not os.path.exists(dst):
                subprocess.run(
                    [sys.executable, filt, src, dst,
                     "--min-conf", str(pre)],
                    check=True, stdout=subprocess.DEVNULL)
            outs.append(dst)
        subsets[pre] = outs
        print(f"subset pre{pre} ready", flush=True)

    jobs = []
    for pre, prune, aligner in itertools.product(
            PREFILTERS, PRUNE_FRACS, ALIGNERS):
        cell = f"{args.tag}_pre{pre}_prune{prune}_{aligner}"
        cell_dir = os.path.join(W, "borg_sweep", cell)
        jobs.append(((subsets[pre], prune, aligner, cell_dir,
                      args.reference, args.tag, extra),
                     dict(tag=args.tag, prefilter=pre, prune_frac=prune,
                          aligner=aligner, cell=cell)))
    print(f"running {len(jobs)} borgonovo cells, {args.jobs} workers",
          flush=True)

    out_path = args.out or os.path.join(W, f"borg_grid_{args.tag}.csv")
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
            print(f"  {n}/{len(jobs)} {meta['cell']} "
                  f"f1={row.get('f1')}", flush=True)

    fields = sorted({k for r in rows for k in r})
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_path} ({len(rows)} rows)", flush=True)

    ok = [r for r in rows if r.get("status") == "ok" and r.get("f1")]
    if ok:
        # Ties break toward the default config (prune 0.4, ungapped).
        best = max(ok, key=lambda r: (
            r["f1"],
            r["prune_frac"] == 0.4 and r["aligner"] == "ungapped",
        ))
        print("BEST borgonovo CELL:", json.dumps(
            {k: best[k] for k in
             ("cell", "prefilter", "prune_frac", "aligner", "precision",
              "recall", "f1", "contigs", "assembled_residues",
              "constant_recall", "variable_recall") if k in best},
            indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
