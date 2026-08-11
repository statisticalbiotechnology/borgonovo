#!/usr/bin/env python
"""Subset profile ``.npz`` files by mean per-residue argmax confidence.

Protocol section 10b: the matched sweep gives borgonovo the read-quality
prefilter that ALPS's winning cell relies on. The subset is computed ONCE
per threshold and the identical subset is handed to both assemblers, so
the comparison is not confounded by different read populations.

Confidence is the mean over the read of ``profile.max(axis=1)``, matching
the mean-ALC prefilter applied on the ALPS side by ``export_alps.py
--min-alc`` (which uses the same quantity, scaled to 0-100).

Usage:
    python filter_profiles.py IN.npz OUT.npz --min-conf 90
"""
from __future__ import annotations

import argparse

import numpy as np

# Arrays indexed per read, which must be subset alongside the profiles.
PER_READ = (
    "lengths", "peak_file", "scan_id", "precursor_mz",
    "precursor_charge", "precursor_mass",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("in_npz")
    ap.add_argument("out_npz")
    ap.add_argument("--min-conf", type=float, default=0.0,
                    help="threshold on mean argmax confidence, 0-100 scale")
    ap.add_argument("--fraction", type=float, default=None,
                    help="control 7(c): keep a random fraction of reads")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = np.load(args.in_npz, allow_pickle=False)
    P = d["profiles_concat"]
    lengths = d["lengths"].astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])

    keep = np.zeros(len(lengths), dtype=bool)
    for i in range(len(lengths)):
        a, b = offsets[i], offsets[i + 1]
        if b <= a:
            continue
        keep[i] = (100.0 * P[a:b].max(axis=1).mean()) >= args.min_conf

    if args.fraction is not None:
        rng = np.random.default_rng(args.seed)
        idx = np.flatnonzero(keep)
        n_take = int(round(args.fraction * len(idx)))
        chosen = rng.choice(idx, size=n_take, replace=False)
        keep = np.zeros(len(lengths), dtype=bool)
        keep[chosen] = True

    out = {}
    for k in d.files:
        if k in PER_READ:
            out[k] = d[k][keep]
        elif k == "profiles_concat":
            continue
        else:
            out[k] = d[k]
    blocks = [P[offsets[i]:offsets[i + 1]] for i in range(len(lengths))
              if keep[i]]
    out["profiles_concat"] = (
        np.concatenate(blocks, axis=0) if blocks
        else np.zeros((0, P.shape[1]), dtype=P.dtype)
    )

    np.savez_compressed(args.out_npz, **out)
    print(f"{args.in_npz}: kept {int(keep.sum())}/{len(lengths)} reads "
          f"at mean-conf >= {args.min_conf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
