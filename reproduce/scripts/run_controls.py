#!/usr/bin/env python
"""The pre-registered controls that were deferred (protocol 7c-7e, 8).

  7(c) depth titration    : 10/25/50/75/100% of reads, 3 seeds, both
                            assemblers. A monotone rising ALPS curve proves
                            the pipeline is wired; the SHAPE tests the
                            depth-dependent-optimal-k account of ALPS's
                            brittleness.
  7(d) confidence shuffle : permute per-residue confidences within each
                            read. ALPS F1 must drop materially or its ALC
                            column is not being consumed.
  7(e) rescale invariance : ALPS weights k-mers by a normalised weighted
                            geometric mean, so a uniform rescale of the
                            confidence column must be EXACTLY invariant.
                            A byte-identical FASTA is the proof.
  8    information parity : borgonovo re-run on ALPS-equivalent degraded
                            profiles, splitting the margin into
                            interface-share and algorithm-share.

Usage:
    python run_controls.py --workdir W --jar ALPS.jar --reference REF \
        --profile-dir DIR --which 7c 7d 7e 8
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PROTEASES = ["aLP", "aspN", "chymo", "elastase", "gluC", "lysC", "lysN",
             "thermolysin", "tryp"]
# Frozen operating points, as used everywhere else in this comparison.
ALPS_BEST = dict(k=9, c=5, prefilter=90)
BORG_DEFAULT = dict(prune_frac=0.4, prefilter=0, aligner="ungapped")


def npzs(d):
    return [os.path.join(d, f"Peng2021_Herceptin_{p}.npz") for p in PROTEASES]


def score_fasta(fasta, reference):
    from score_contigs import read_fasta, score
    if not os.path.exists(fasta):
        return {}
    return score(read_fasta(fasta), read_fasta(reference), want_regions=True)


def run_alps(jar, csv_path, k, c, cell):
    os.makedirs(cell, exist_ok=True)
    local = os.path.join(cell, "reads.csv")
    if not os.path.exists(local):
        shutil.copy(csv_path, local)
    fa = os.path.join(cell, f"reads.csv.k{k}.fasta")
    if not os.path.exists(fa):
        with open(os.path.join(cell, "alps.log"), "w") as lg:
            subprocess.run(["java", "-Xmx16g", "-jar", jar, "reads.csv",
                            str(k), str(c)], cwd=cell, stdout=lg, stderr=lg,
                           timeout=1800, check=False)
    return fa


def run_borg(profiles, prune, aligner, cell):
    os.makedirs(cell, exist_ok=True)
    fa = os.path.join(cell, "asm.bestpath.fasta")
    if not os.path.exists(fa):
        cmd = ["borgonovo", "assemble", *profiles, "--closure-ppm", "50",
               "--prune-frac", str(prune), "--max-charge", "4",
               "-d", cell, "-o", "asm", "-f"]
        if aligner == "mass-aware":
            cmd.append("--mass-aware")
        with open(os.path.join(cell, "run.log"), "w") as lg:
            subprocess.run(cmd, stdout=lg, stderr=lg, timeout=7200,
                           check=False)
    return fa


def export(out_csv, profiles, scale="alc-floor5", min_alc=0, shuffle=False,
           seed=0, alc_ref=None, multiply=1.0):
    if os.path.exists(out_csv):
        return out_csv
    cmd = [sys.executable, os.path.join(HERE, "export_alps.py"), out_csv,
           *profiles, "--conf-scale", scale, "--max-charge", "4",
           "--min-alc", str(min_alc), "--seed", str(seed),
           "--conf-multiply", str(multiply)]
    if shuffle:
        cmd.append("--shuffle-conf")
    if scale == "alc-quantile":
        cmd += ["--alc-reference", alc_ref]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return out_csv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--jar", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--profile-dir", required=True)
    ap.add_argument("--alc-reference", default=None)
    ap.add_argument("--which", nargs="+",
                    default=["7c", "7d", "7e", "8"])
    args = ap.parse_args()

    W = args.workdir
    C = os.path.join(W, "controls")
    os.makedirs(C, exist_ok=True)
    base = npzs(args.profile_dir)
    rows = []

    def emit(control, arm, detail, fasta):
        r = score_fasta(fasta, args.reference)
        r = {k: v for k, v in r.items() if k != "regions"}
        rows.append(dict(control=control, arm=arm, **detail, **r))
        print(f"  [{control}] {arm} {detail} -> F1 {r.get('f1')}",
              flush=True)

    # ---- 7(e) rescale invariance -------------------------------------
    if "7e" in args.which:
        print("== 7(e) rescale invariance ==", flush=True)
        # A TRUE uniform rescale: the same encoding multiplied by an exact
        # integer factor. (Comparing alc-floor5 against the 'unit' encoding
        # is NOT a rescale, it is a different quantisation with a different
        # floor, and it correctly fails this test.)
        a = export(os.path.join(C, "inv_x1.csv"), base, "alc-floor5")
        b = export(os.path.join(C, "inv_x2.csv"), base, "alc-floor5",
                   multiply=2.0)
        fa = run_alps(args.jar, a, 7, 20, os.path.join(C, "inv_x1"))
        fb = run_alps(args.jar, b, 7, 20, os.path.join(C, "inv_x2"))
        same = (os.path.exists(fa) and os.path.exists(fb)
                and open(fa, "rb").read() == open(fb, "rb").read())
        print(f"  x2 uniform rescale byte-identical: {same}", flush=True)
        rows.append(dict(control="7e", arm="rescale_invariance_x2",
                         identical=bool(same)))

    # ---- 7(d) confidence shuffle -------------------------------------
    if "7d" in args.which:
        print("== 7(d) confidence shuffle ==", flush=True)
        real = export(os.path.join(C, "shuf_real.csv"), base, "alc-floor5",
                      min_alc=ALPS_BEST["prefilter"])
        emit("7d", "real_confidences", dict(k=ALPS_BEST["k"]),
             run_alps(args.jar, real, ALPS_BEST["k"], ALPS_BEST["c"],
                      os.path.join(C, "shuf_real")))
        for seed in (0, 1, 2):
            sh = export(os.path.join(C, f"shuf_perm{seed}.csv"), base,
                        "alc-floor5", min_alc=ALPS_BEST["prefilter"],
                        shuffle=True, seed=seed)
            emit("7d", "shuffled", dict(k=ALPS_BEST["k"], seed=seed),
                 run_alps(args.jar, sh, ALPS_BEST["k"], ALPS_BEST["c"],
                          os.path.join(C, f"shuf_perm{seed}")))

    # ---- 7(c) depth titration ----------------------------------------
    if "7c" in args.which:
        print("== 7(c) depth titration ==", flush=True)
        filt = os.path.join(HERE, "filter_profiles.py")
        for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
            for seed in (0, 1, 2):
                if frac == 1.00 and seed > 0:
                    continue
                tag = f"d{int(frac*100)}_s{seed}"
                sub = os.path.join(C, "subsets", tag)
                os.makedirs(sub, exist_ok=True)
                subs = []
                for src in base:
                    dst = os.path.join(sub, os.path.basename(src))
                    if not os.path.exists(dst):
                        subprocess.run([sys.executable, filt, src, dst,
                                        "--fraction", str(frac),
                                        "--seed", str(seed)],
                                       check=True,
                                       stdout=subprocess.DEVNULL)
                    subs.append(dst)
                # ALPS at its frozen best cell, and at k=7 for the shape
                cs = export(os.path.join(C, f"depth_{tag}.csv"), subs,
                            "alc-floor5", min_alc=ALPS_BEST["prefilter"])
                for k in (7, 9):
                    emit("7c", "alps", dict(frac=frac, seed=seed, k=k),
                         run_alps(args.jar, cs, k, ALPS_BEST["c"],
                                  os.path.join(C, f"depth_alps_{tag}_k{k}")))
                emit("7c", "borgonovo", dict(frac=frac, seed=seed),
                     run_borg(subs, BORG_DEFAULT["prune_frac"],
                              BORG_DEFAULT["aligner"],
                              os.path.join(C, f"depth_borg_{tag}")))

    # ---- 8 information parity ----------------------------------------
    if "8" in args.which:
        print("== 8 information parity ==", flush=True)
        deg = os.path.join(HERE, "degrade_profiles.py")
        for name, extra in (("degraded", []),
                            ("degraded_nomass", ["--drop-mass"])):
            dd = os.path.join(C, name)
            os.makedirs(dd, exist_ok=True)
            dprofs = []
            for src in base:
                dst = os.path.join(dd, os.path.basename(src))
                if not os.path.exists(dst):
                    subprocess.run([sys.executable, deg, src, dst, *extra],
                                   check=True, stdout=subprocess.DEVNULL)
                dprofs.append(dst)
            emit("8", name, dict(),
                 run_borg(dprofs, BORG_DEFAULT["prune_frac"],
                          BORG_DEFAULT["aligner"],
                          os.path.join(C, f"borg_{name}")))

    out = os.path.join(W, "controls_results.csv")
    fields = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
