#!/usr/bin/env python3
"""Aggregate the consensus-prior effect over all nine proteases.

``redecode_table.py`` scores the tryptic slice, which is what the
manuscript reports. This pools every protease of the Peng et al.
trastuzumab set, so the re-decoding claim does not rest on one protease of
one antibody: each digest is re-decoded against the same nine-protease
consensus at alpha=0 and alpha=0.5, and the two runs are compared
spectrum by spectrum.

Reads ``<enzyme>_alpha{0.0,0.5}`` files written by ``borgonovo redecode``
with the pairwise backend (a TSV whose extension follows the CLI's results
path, hence ``--ext``). The per-spectrum accuracy is
``redecode_table.window_identity``: the same fixed-window identity against
the trastuzumab reference the published table uses, imported rather than
reimplemented so the two cannot drift.

Note on framing: every protease here contributed reads to the consensus,
so this is an *in-sample* measurement, exactly as the published tryptic
number is. The held-out-protease control in ``redecode_table.py --arm
heldout`` is what addresses leakage; this answers the different question
of whether the effect is general across digests.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from redecode_table import (  # noqa: E402
    clean_peptide,
    load_psms,
    reference_chains,
    window_identity,
)

# Data locations. The defaults are the paths the reported numbers were
# produced from; override them with the environment variables (same names as
# run_all.sh) to run against your own copy of the deposited data.
_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_DIR = os.environ.get("DEF_DIR", os.path.join(_REPRO, "pa_primary/redecode_all"))
DEF_REFS = os.environ.get("DEF_REFS", os.path.join(_SHARE, "references"))


def score_enzyme(directory, enzyme, ext, chains, cache):
    """(rows, per-spectrum arrays) for one protease."""
    paths = {
        a: os.path.join(directory, f"{enzyme}_alpha{a}{ext}")
        for a in ("0.0", "0.5")
    }
    for p in paths.values():
        if not os.path.exists(p):
            return None
    order, a0 = load_psms(paths["0.0"])
    _, a5 = load_psms(paths["0.5"])
    keys = [k for k in order if k in a5]

    def acc(seq):
        pep = clean_peptide(seq)
        if pep not in cache:
            cache[pep] = window_identity(pep, chains)
        return cache[pep]

    x0 = np.array([acc(a0[k][0]) for k in keys])
    x5 = np.array([acc(a5[k][0]) for k in keys])
    placed = np.array([bool(a5[k][1]) for k in keys])
    changed = np.array([a0[k][0] != a5[k][0] for k in keys])
    return keys, x0, x5, placed, changed


def summarise(name, x0, x5, placed, changed):
    rows = []
    for label, m in (("all", np.ones(len(x0), bool)),
                     ("placed", placed),
                     ("prior-changed", changed)):
        n = int(m.sum())
        if not n:
            rows.append((label, 0, float("nan"), float("nan"), float("nan"),
                         0, 0))
            continue
        up = int((x5[m] > x0[m]).sum())
        down = int((x5[m] < x0[m]).sum())
        rows.append((label, n, float(x0[m].mean()), float(x5[m].mean()),
                     float(x5[m].mean() - x0[m].mean()), up, down))
    return name, rows


def print_block(name, rows):
    print(f"\n{name}")
    print(f"  {'spectra':>14} {'n':>7} {'alpha=0':>8} {'alpha=.5':>9} "
          f"{'delta':>8} {'up':>7} {'down':>6}")
    for label, n, a, b, d, up, dn in rows:
        if not n:
            print(f"  {label:>14} {n:7d}        --        --       --")
            continue
        print(f"  {label:>14} {n:7d} {a:8.3f} {b:9.3f} {d:+8.3f} "
              f"{up:7d} {dn:6d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--redecode-dir", default=DEF_DIR)
    ap.add_argument("--refs", default=DEF_REFS)
    ap.add_argument("--protein", default="Herceptin")
    ap.add_argument("--ext", default=".mztab",
                    help="extension of the per-spectrum files "
                         "(default: .mztab, the CLI's results path)")
    a = ap.parse_args()

    chains = reference_chains(a.refs, a.protein)
    found = sorted(
        os.path.basename(p).split("_alpha")[0]
        for p in glob.glob(
            os.path.join(a.redecode_dir, f"*_alpha0.0{a.ext}")
        )
    )
    if not found:
        sys.exit(f"no *_alpha0.0{a.ext} under {a.redecode_dir}")

    cache = {}
    pooled = {k: [] for k in ("x0", "x5", "placed", "changed")}
    per_enzyme = []
    for enz in found:
        got = score_enzyme(a.redecode_dir, enz, a.ext, chains, cache)
        if got is None:
            print(f"  !! {enz}: missing one alpha, skipped", file=sys.stderr)
            continue
        _keys, x0, x5, placed, changed = got
        per_enzyme.append(summarise(enz, x0, x5, placed, changed))
        pooled["x0"].append(x0)
        pooled["x5"].append(x5)
        pooled["placed"].append(placed)
        pooled["changed"].append(changed)

    for name, rows in per_enzyme:
        print_block(name, rows)

    x0 = np.concatenate(pooled["x0"])
    x5 = np.concatenate(pooled["x5"])
    placed = np.concatenate(pooled["placed"])
    changed = np.concatenate(pooled["changed"])
    name, rows = summarise(
        f"POOLED over {len(per_enzyme)} proteases", x0, x5, placed, changed
    )
    print_block(name, rows)

    print("\n% --- aggregate redecode body ---")
    for label, n, a0, a5, d, _up, _dn in rows:
        print(f"{label} (n$=${n})".ljust(28)
              + f"& {a0:.3f} & {a5:.3f} & ${d:+.3f}$ \\\\")


if __name__ == "__main__":
    main()
