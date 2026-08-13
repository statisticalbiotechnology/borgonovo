#!/usr/bin/env python3
"""Score a trastuzumab assembly the way the manuscript's tab:assembly does.

Regenerates ``tab:assembly`` -- "Reference-free assembly accuracy of
trastuzumab" -- from a nine-protease consensus ``.npz``: a per-prune
read-out on stdout plus the LaTeX ``tabular`` body, ready to paste into
``paper/borgonovo.tex``.

This is deliberately **not** the :mod:`borgonovo.panel_score` convention
used for the panel table:

  * identity is length-weighted over **every** template, with no 0.5
    assignment floor (the panel table drops contigs below that floor so
    host-cell background does not penalise a protein; here the assembly is
    of a single purified mAb, so every template counts);
  * coverage is reported **per chain**, heavy and light separately;
  * three pruning levels are scored, and the table quotes the raw
    fixed-window row and the ``--prune-frac 0.4`` row;
  * *fair* (indel-absorbing) and *mass-aware* (additionally
    isobaric-crediting) identities come from
    :func:`borgonovo.assembly.mass_block_accuracy`.

Reference chains are deduplicated first
(:func:`borgonovo.panel_score.dedupe_chains`), so the two heavy-chain
variants shipped in ``Herceptin.fasta`` (with and without the C-terminal
lysine) do not both enter a denominator and halve the reported coverage.

Usage::

    python assembly_table.py [<consensus.npz> ...] [--refs FASTA]

With no arguments it scores the nine-protease trastuzumab assembly at the
manuscript's operating point.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from borgonovo.assembly import (
    assembly_sequences,
    load_assembly,
    mass_block_accuracy,
)
from borgonovo.panel_score import (
    _as_int,
    best_window,
    dedupe_chains,
    fold,
    read_fasta,
)

# Data locations. The defaults are the paths the reported numbers were
# produced from; override them with the environment variables (same names as
# run_all.sh) to run against your own copy of the deposited data.
_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_CONSENSUS = (
    "/mnt/sde/users/lukask/data/borg_repro/pa_primary/tras/asm/"
    "Herceptin9.consensus.npz"
)
DEF_REFS = (
    "/mnt/sde/users/lukask/data/borgonovo_denovo7_share/references/"
    "Herceptin.fasta"
)

PRUNES = (0.0, 0.2, 0.4)
MIN_CONTIG = 8
RAW_PRUNE = 0.0
TAB_PRUNE = 0.4


def load_refs(path):
    """Deduplicated reference chains plus the heavy/light chain keys."""
    refs = dedupe_chains(read_fasta(path))
    hc = max(refs, key=lambda k: len(refs[k]))
    others = [k for k in refs if k != hc]
    lc = min(others, key=lambda k: len(refs[k])) if others else hc
    return refs, hc, lc


def score(asm, refs, hc, lc, min_depth_frac):
    """Length-weighted identities and per-chain coverage at one prune."""
    contigs = [
        c
        for c, _ in assembly_sequences(asm, min_depth_frac=min_depth_frac)
        if len(c) >= MIN_CONTIG
    ]
    ref_int = {k: _as_int(v) for k, v in refs.items()}
    cov = {k: np.zeros(len(v), bool) for k, v in refs.items()}
    tot = fixed = fair = mass = 0.0
    for c in contigs:
        q = _as_int(fold(c))
        (start, idn), key = max(
            ((best_window(q, r), k) for k, r in ref_int.items()),
            key=lambda t: t[0][1],
        )
        faa, fma = mass_block_accuracy(c, refs[key])
        n = len(c)
        tot += n
        fixed += idn * n
        fair += faa * n
        mass += fma * n
        # start may be negative now that best_window lets a contig overhang
        # a chain terminus; a bare slice would silently wrap around and mark
        # the C-terminus instead of the N-terminal residues covered.
        cov[key][max(0, start) : max(0, start + n)] = True
    if not tot:
        return None
    return {
        "contigs": len(contigs),
        "fixed": fixed / tot,
        "fair": fair / tot,
        "mass": mass / tot,
        "hc": 100.0 * cov[hc].sum() / len(refs[hc]),
        "lc": 100.0 * cov[lc].sum() / len(refs[lc]),
    }


def latex_body(raw, pruned):
    """The four-row LaTeX body of ``tab:assembly``."""
    rows = [
        ("fixed-window", raw["fixed"], "%.1f\\%%" % raw["hc"],
         "%.1f\\%%" % raw["lc"]),
        ("fixed-window, pruned", pruned["fixed"], "%.1f\\%%" % pruned["hc"],
         "%.1f\\%%" % pruned["lc"]),
        ("fair (indel-absorbing)", pruned["fair"], "---", "---"),
        ("mass-aware", pruned["mass"], "---", "---"),
    ]
    return "\n".join(
        "%-22s & %.2f & %s & %s \\\\" % (lab, val, h, ln)
        for lab, val, h, ln in rows
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("consensus", nargs="*", default=[DEF_CONSENSUS],
                    help="consensus .npz file(s) to score "
                         "(default: the nine-protease assembly)")
    ap.add_argument("--refs", default=DEF_REFS,
                    help="reference FASTA (all chains of the mAb)")
    a = ap.parse_args()

    paths = list(a.consensus) or [DEF_CONSENSUS]
    refs, hc, lc = load_refs(a.refs)
    print("reference chains kept: %s"
          % {k[:40]: len(v) for k, v in refs.items()})
    print("  heavy = %s\n  light = %s" % (hc[:60], lc[:60]))

    for path in paths:
        asm = load_assembly(path)
        print("\n=== %s ===" % path)
        print("%6s %4s %7s %7s %7s %7s %7s"
              % ("prune", "ctg", "fixed", "fair", "mass", "HC cov", "LC cov"))
        results = {}
        for p in PRUNES:
            r = score(asm, refs, hc, lc, p)
            results[p] = r
            if r is None:
                print("%6.1f  no contigs" % p)
                continue
            print("%6.1f %4d %7.4f %7.4f %7.4f %6.1f%% %6.1f%%"
                  % (p, r["contigs"], r["fixed"], r["fair"], r["mass"],
                     r["hc"], r["lc"]))
        raw, pruned = results.get(RAW_PRUNE), results.get(TAB_PRUNE)
        if raw and pruned:
            print("\n% --- tab:assembly body (regenerated) ---")
            print(latex_body(raw, pruned))


if __name__ == "__main__":
    main()
