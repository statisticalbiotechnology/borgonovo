#!/usr/bin/env python
"""Paired bootstrap and sign tests on the 30-protein held-out panel.

Protocol section 9: bootstrap 95% CIs with an identical seed for both
assemblers, reporting the PAIRED difference dF1 with its interval rather
than two point estimates, plus a sign test over proteins.

Pre-committed interpretation: if the CI on the paired difference includes
zero, the identity claim is downgraded and no win is claimed.

Resampling is over PROTEINS (the independent replicate on this panel),
paired so that both methods see the same resampled protein set.

Usage:
    python bootstrap_panel.py --panel panel30_headtohead.csv \
        [--metric f1] [--resamples 10000] [--seed 0]
"""
from __future__ import annotations

import argparse
import csv
import itertools
from math import comb
from typing import Dict, List

import numpy as np

PRIMARY = [
    ("borgonovo_default", "alps_transferred"),
    ("borgonovo_transferred", "alps_transferred"),
    ("borgonovo_default", "alps_readme_k6"),
    ("borgonovo_default", "alps_readme_k7"),
    ("borgonovo_transferred", "borgonovo_default"),
]


def sign_test(diffs: np.ndarray) -> float:
    """Two-sided exact binomial sign test, ties excluded."""
    pos = int((diffs > 0).sum())
    neg = int((diffs < 0).sum())
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def wilcoxon(diffs: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank via normal approximation."""
    d = diffs[diffs != 0]
    n = len(d)
    if n < 6:
        return float("nan")
    order = np.argsort(np.abs(d))
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1)
    # average ranks for ties in |d|
    a = np.abs(d)
    for v in np.unique(a):
        m = a == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    w = ranks[d > 0].sum()
    mu = n * (n + 1) / 4.0
    sd = (n * (n + 1) * (2 * n + 1) / 24.0) ** 0.5
    if sd == 0:
        return float("nan")
    z = (w - mu) / sd
    # two-sided normal tail
    from math import erfc
    return float(erfc(abs(z) / (2 ** 0.5)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--metric", default="f1",
                    choices=["f1", "precision", "recall"])
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    by: Dict[str, Dict[str, float]] = {}
    for r in csv.DictReader(open(args.panel)):
        if r["status"] != "ok" or not r.get(args.metric):
            continue
        by.setdefault(r["config"], {})[r["protein"]] = float(r[args.metric])

    print(f"metric = {args.metric}, resamples = {args.resamples}, "
          f"seed = {args.seed}")
    print(f"configs: {', '.join(sorted(by))}\n")

    for a, b in PRIMARY:
        if a not in by or b not in by:
            continue
        prots = sorted(set(by[a]) & set(by[b]))
        xa = np.array([by[a][p] for p in prots])
        xb = np.array([by[b][p] for p in prots])
        d = xa - xb
        n = len(prots)

        # Identical seed for both arms: the SAME resampled protein indices
        # are applied to each, so the pairing is preserved.
        rng = np.random.default_rng(args.seed)
        idx = rng.integers(0, n, size=(args.resamples, n))
        boot = d[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])

        crosses = lo <= 0.0 <= hi
        print(f"=== {a}  vs  {b} ===")
        print(f"  n proteins            : {n}")
        print(f"  mean {args.metric:9}        : {xa.mean():.4f}  vs  "
              f"{xb.mean():.4f}")
        print(f"  paired mean d{args.metric:8}: {d.mean():+.4f}")
        print(f"  95% CI (bootstrap)    : [{lo:+.4f}, {hi:+.4f}]"
              f"   {'INCLUDES ZERO' if crosses else 'excludes zero'}")
        print(f"  wins / losses / ties  : {(d > 0).sum()} / {(d < 0).sum()}"
              f" / {(d == 0).sum()}")
        print(f"  sign test p           : {sign_test(d):.4g}")
        print(f"  wilcoxon p            : {wilcoxon(d):.4g}")
        print(f"  VERDICT               : "
              f"{'no difference demonstrated (claim downgraded)' if crosses else 'difference supported'}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
