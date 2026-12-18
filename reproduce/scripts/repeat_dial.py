#!/usr/bin/env python3
"""Repetition as a precision dial (the manuscript's ``tab:repeats``).

A peptide's repeat count is the number of reads of one protease that decode
it identically (:func:`borgonovo.scaffold.peptide_repeats`). This script
reports, for the nine-protease trastuzumab data and the six-protein panel,

  (a) how often a distinct peptide matches its reference exactly, by the
      number of times it was decoded, and
  (b) the assembly at the default settings against a scaffold built only
      from peptides decoded at least twice or three times
      (``--scaffold-min-repeats N --closure-ppm 0``).

The references are used only to score. Trastuzumab is scored as in
``assembly_table.py`` (length-weighted over templates), the panel as in
:mod:`borgonovo.panel_score` (per contig, 0.5 assignment floor), and the
panel figures are means over the six proteins.

Usage::

    python repeat_dial.py [--tras-profiles DIR] [--panel-profiles DIR]
        [--manifest CSV] [--refs DIR]
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_TRAS = os.path.join(_REPRO, "out_herc_v3ft35/profiles")
DEF_PANEL = os.path.join(_REPRO, "out_v3ft35/profiles")

PANEL = ["APOA4", "PON1", "F11", "INHBC", "SERPING1", "Herceptin"]
BINS = [("1", 1, 1), ("2--3", 2, 3), ("4--9", 4, 9), ("$\\geq$10", 10, 10**9)]
MIN_LEN = 7
SETTINGS = [("default", {}),
            ("$\\geq$2", dict(scaffold_min_repeats=2, closure_ppm=None)),
            ("$\\geq$3", dict(scaffold_min_repeats=3, closure_ppm=None))]


def panel_profiles(prot, manifest, profile_dir):
    out = []
    with open(manifest) as fh:
        for row in csv.DictReader(fh):
            if row["protein"] == prot:
                stem = os.path.basename(row["file"]).rsplit(".", 1)[0]
                p = os.path.join(profile_dir, stem + ".npz")
                if os.path.exists(p):
                    out.append(p)
    return sorted(out)


def exact_by_repeats(reads, meta, pmap, ref_path, tally):
    """Add this dataset's distinct peptides to ``tally[bin] = [hit, n]``."""
    from borgonovo.assembly import (
        _base_residue, _peak_stem, infer_protease, peptide_repeats)
    from borgonovo.panel_score import dedupe_chains, fold, read_fasta

    vocab = [str(v) for v in meta["vocab"]]
    base = [_base_residue(v) for v in vocab]
    refs = [fold(s) for s in dedupe_chains(read_fasta(ref_path)).values()]
    toks = [r.profile.argmax(axis=1) for r in reads]
    groups = [pmap[_peak_stem(r.src)] if pmap else infer_protease(r.src)
              for r in reads]
    reps = peptide_repeats([t.tobytes() for t in toks], groups)
    seen = set()
    for t, g, n in zip(toks, groups, reps):
        key = (g, t.tobytes())
        if key in seen:
            continue
        seen.add(key)
        seq = fold("".join(base[i] for i in t))
        if len(seq) < MIN_LEN:
            continue
        for label, lo, hi in BINS:
            if lo <= n <= hi:
                tally[label][0] += any(seq in r for r in refs)
                tally[label][1] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tras-profiles", default=DEF_TRAS)
    ap.add_argument("--panel-profiles", default=DEF_PANEL)
    ap.add_argument("--manifest", default=os.path.join(_SHARE, "manifest.csv"))
    ap.add_argument("--refs", default=os.path.join(_SHARE, "references"))
    a = ap.parse_args()

    from assembly_table import load_refs, score as tras_score
    from borgonovo.assembly import (
        assembly_sequences, build_assembly, load_profiles, load_protease_map)
    from borgonovo.panel_score import fold, read_fasta, score_protein

    pmap = load_protease_map(a.manifest)
    tras_ref = os.path.join(a.refs, "Herceptin.fasta")
    tally = {"tras": collections.defaultdict(lambda: [0, 0]),
             "panel": collections.defaultdict(lambda: [0, 0])}
    rows = {"tras": {}, "panel": collections.defaultdict(list)}

    reads, meta = load_profiles(
        sorted(glob.glob(os.path.join(
            a.tras_profiles, "Peng2021_Herceptin_*.npz"))), max_charge=4)
    exact_by_repeats(reads, meta, None, tras_ref, tally["tras"])
    refs, hc, lc = load_refs(tras_ref)
    for label, kw in SETTINGS:
        rows["tras"][label] = tras_score(
            build_assembly(reads, meta, **kw), refs, hc, lc, 0.4)

    for prot in PANEL:
        ref = os.path.join(a.refs, prot + ".fasta")
        reads, meta = load_profiles(
            panel_profiles(prot, a.manifest, a.panel_profiles), max_charge=4)
        exact_by_repeats(reads, meta, pmap, ref, tally["panel"])
        for label, kw in SETTINGS:
            asm = build_assembly(reads, meta, protease_map=pmap, **kw)
            # folded as panel_score reads them back from the FASTA
            contigs = [fold(c) for c, _ in assembly_sequences(
                asm, min_depth_frac=0.4) if len(c) >= 8]
            rows["panel"][label].append(
                score_protein(contigs, read_fasta(ref), 0.5, False))

    print("(a) distinct peptides matching the reference exactly, by times "
          "decoded")
    print("%-10s %22s %22s" % ("decoded", "trastuzumab (9)", "panel (6x3)"))
    for label, _lo, _hi in BINS:
        cells = []
        for k in ("tras", "panel"):
            hit, n = tally[k][label]
            cells.append("%5.1f%% of %6d" % (100 * hit / max(n, 1), n))
        print("%-10s %22s %22s" % (label.replace("$\\geq$", ">="), *cells))

    print("\n(b) scaffold from peptides decoded at least N times")
    panel_mean = {}
    for label, _ in SETTINGS:
        rs = rows["panel"][label]
        panel_mean[label] = {
            k: float(np.mean([r[k] for r in rs]))
            for k in ("coverage", "fixed", "fair")}
        t, p = rows["tras"][label], panel_mean[label]
        print("%-8s tras: HC %5.1f%% LC %5.1f%% fixed %.3f fair %.3f | "
              "panel: cov %4.1f%% fixed %.3f fair %.3f"
              % (label.replace("$\\geq$", ">="), t["hc"], t["lc"],
                 t["fixed"], t["fair"], p["coverage"], p["fixed"],
                 p["fair"]))

    print("\n% --- tab:repeats (a) body ---")
    for label, _lo, _hi in BINS:
        (th, tn), (ph, pn) = tally["tras"][label], tally["panel"][label]
        print("%s & %d & %.0f\\%% & %d & %.0f\\%% \\\\"
              % (label, tn, 100 * th / max(tn, 1), pn,
                 100 * ph / max(pn, 1)))
    print("% --- tab:repeats (b) body ---")
    for label, _ in SETTINGS:
        t, p = rows["tras"][label], panel_mean[label]
        print("%s & %.1f/%.1f\\%% & %.2f & %.2f & %.0f\\%% & %.2f & %.2f \\\\"
              % (label, t["hc"], t["lc"], t["fixed"], t["fair"],
                 p["coverage"], p["fixed"], p["fair"]))


if __name__ == "__main__":
    main()
