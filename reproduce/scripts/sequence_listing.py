#!/usr/bin/env python3
"""Full reference-vs-reconstruction sequence listings for the Supporting
Information.

The Results section reports coverage and identity as aggregates; this
prints the actual sequence borgonovo called, residue by residue, against
the known reference, so a reader can see *where* the reconstruction is
right, wrong or absent rather than taking a percentage on trust.

Scoring convention is the one behind the coverage figures
(:func:`borgonovo.plotting.coverage_tracks`): every template is assigned to
the reference it best windows onto, and at each reference position the
deepest covering template casts the call. I and L are folded throughout -
they are isobaric, so a de novo reader cannot distinguish them and calling
one is not an error.

Emits a plain-text listing on stdout and, with ``--tex``, a LaTeX fragment
that ``paper/borgonovo.tex`` inputs.

Default subjects:

  APOA4       three HTA proteases (krakatoa/vesuvius/HTA3), the workflow the
              method is aimed at, and the best-covered protein of the panel
  Herceptin   the pooled nine-protease trastuzumab assembly, the same
              reconstruction Figure 2 plots

Layout, four rows per 60-residue block::

     1  MFLKAVVLTLALVAVAGARAEVSADQ...   60      reference
        ____________________.......             . match  X miscall  _ uncovered
        ....................EVSADQ...           what borgonovo called
        SSSSSSSSSSSSSSSSSSSS                    annotation (see the legend)
"""
from __future__ import annotations

import argparse
import os
import sys

WIDTH = 60

# annotation tracks, shared with the coverage figures
try:
    from regen_figures_and_table import GLYCO, SIGNAL_PEPTIDES
except ImportError:  # running from another directory
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from regen_figures_and_table import GLYCO, SIGNAL_PEPTIDES

# trastuzumab CDRs (IMGT for the heavy chain, Kabat numbering for CDR-H3),
# 1-based inclusive, on the chains as supplied in Herceptin.fasta
CDRS = {
    "heavy": [(26, 33, "CDR-H1"), (50, 58, "CDR-H2"), (98, 108, "CDR-H3")],
    "light": [(24, 34, "CDR-L1"), (50, 56, "CDR-L2"), (89, 97, "CDR-L3")],
}

# Data locations. The defaults are the paths the reported numbers were
# produced from; override them with the environment variables (same names as
# run_all.sh) to run against your own copy of the deposited data.
_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_REFS = (
    "/mnt/sde/users/lukask/data/borgonovo_denovo7_share/references"
)
DEF_PANEL = (
    "/mnt/sde/users/lukask/data/borg_repro/pa_primary/panel6/asm"
)
DEF_TRAS = (
    "/mnt/sde/users/lukask/data/borg_repro/pa_primary/tras/asm/"
    "Herceptin9.consensus.npz"
)
# One level up from scripts/, i.e. reproduce/. The manuscript keeps its
# own copy of the figures in the separate manuscript repository; use
# --figdir to write there instead.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEF_TEX = os.path.join(_ROOT, "si_sequences.tex")


def annotation_row(protein: str, name: str, n: int) -> str:
    """Per-position annotation characters, or "" if the chain has none."""
    row = [" "] * n
    lo_hi = SIGNAL_PEPTIDES.get(protein)
    if lo_hi:
        for i in range(lo_hi[0] - 1, min(lo_hi[1], n)):
            row[i] = "S"
    for pos in GLYCO.get(protein, []):
        if 0 < pos <= n:
            row[pos - 1] = "^"
    if protein == "Herceptin":
        key = "heavy" if "heavy" in name else "light"
        for a, b, _label in CDRS[key]:
            for i in range(a - 1, min(b, n)):
                row[i] = "="
    return "" if not any(c != " " for c in row) else "".join(row)


def listing(track, protein: str):
    """(header, block lines, mismatch lines) for one reference chain."""
    import numpy as np
    from borgonovo.plotting import CORRECT, INCORRECT

    ref = track.ref_seq
    n = len(ref)
    call = "".join(c if c else "." for c in track.consensus)
    mark = "".join(
        "." if s == CORRECT else ("X" if s == INCORRECT else "_")
        for s in track.status
    )
    ann = annotation_row(protein, track.name, n)
    ok = int(np.sum(track.status == CORRECT))
    bad = int(np.sum(track.status == INCORRECT))
    cov = ok + bad

    header = (
        f"{track.name}  --  {n} aa, {100 * cov / n:.1f}% covered, "
        f"{100 * ok / cov:.1f}% of covered residues correct"
        if cov
        else f"{track.name}  --  {n} aa, no coverage"
    )

    body = []
    for i in range(0, n, WIDTH):
        j = min(n, i + WIDTH)
        body.append(f"{i + 1:6d}  {ref[i:j]}  {j}")
        body.append(f"        {mark[i:j]}")
        body.append(f"        {call[i:j]}")
        if ann:
            chunk = ann[i:j]
            if chunk.strip():
                body.append(f"        {chunk.rstrip()}")
        body.append("")

    mism = [
        f"{k + 1:6d}   {ref[k]} -> {track.consensus[k]}"
        for k in range(n)
        if mark[k] == "X"
    ]
    return header, body, mism


def pretty_name(protein: str, track_name: str) -> str:
    """Short human label for a heading; the raw FASTA id is kept in the
    listing itself, so nothing is lost by shortening it here."""
    if protein == "Herceptin":
        if "heavy" in track_name:
            return "Trastuzumab heavy chain"
        if "light" in track_name:
            return "Trastuzumab light chain"
    parts = track_name.split("|")
    if len(parts) >= 3:
        return f"{protein} ({parts[1]})"
    return protein


def chains_for(consensus_path: str, refs_dir: str, protein: str):
    from borgonovo.assembly import load_assembly
    from borgonovo.plotting import coverage_tracks, read_fasta

    refs = read_fasta(os.path.join(refs_dir, f"{protein}.fasta"))
    tracks = coverage_tracks(load_assembly(consensus_path), refs)
    return sorted(tracks.values(), key=lambda t: -len(t.ref_seq))


LEGEND = (
    "row 1 reference, row 2 '.' match / 'X' miscall / '_' not covered, "
    "row 3 the residue borgonovo called;\n"
    "row 4 annotates 'S' cleaved signal peptide, '^' N-glycosylation "
    "sequon, '=' CDR. I and L are folded (isobaric)."
)


def emit_text(subjects, out=sys.stdout):
    for protein, path in subjects:
        for track in chains_for(path, ARGS.refs, protein):
            header, body, mism = listing(track, protein)
            print(f"\n{'=' * 72}\n{protein}: {header}\n{'=' * 72}\n",
                  file=out)
            print("\n".join(body), file=out)
            print(f"  miscalled residues ({len(mism)}):", file=out)
            for line in mism:
                print("  " + line, file=out)


def emit_tex(subjects, path):
    parts = [
        "% Generated by reproduce/scripts/sequence_listing.py"
        " -- do not edit by hand.",
        "",
    ]
    for protein, cons in subjects:
        for track in chains_for(cons, ARGS.refs, protein):
            header, body, mism = listing(track, protein)
            name, stats = header.split("  --  ")
            parts += [
                r"\paragraph{%s.}" % pretty_name(protein, name),
                (stats[0].upper() + stats[1:]).replace("%", r"\%") + ".",
                r"\begin{footnotesize}",
                r"\begin{verbatim}",
                f"reference {name}",
                "",
                "\n".join(body).rstrip(),
                "",
                f"miscalled residues ({len(mism)}):",
                "\n".join(mism) if mism else "  none",
                r"\end{verbatim}",
                r"\end{footnotesize}",
                "",
            ]
    with open(path, "w") as fh:
        fh.write("\n".join(parts) + "\n")
    print(f"wrote {path}")


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs", default=DEF_REFS,
                    help="directory of <protein>.fasta references")
    ap.add_argument("--panel-asm", default=DEF_PANEL,
                    help="six-protein panel assemblies directory")
    ap.add_argument("--tras-consensus", default=DEF_TRAS,
                    help="nine-protease trastuzumab consensus .npz")
    ap.add_argument("--protein", action="append", default=None,
                    help="restrict to this protein (repeatable); "
                         "default: APOA4 and Herceptin")
    ap.add_argument("--tex", nargs="?", const=DEF_TEX, default=None,
                    help="also write a LaTeX fragment (default: %s)"
                         % os.path.basename(DEF_TEX))
    ARGS = ap.parse_args()

    wanted = ARGS.protein or ["APOA4", "Herceptin"]
    subjects = []
    for prot in wanted:
        if prot == "Herceptin":
            subjects.append((prot, ARGS.tras_consensus))
        else:
            subjects.append(
                (prot, os.path.join(ARGS.panel_asm,
                                    f"{prot}.consensus.npz"))
            )
    for prot, path in subjects:
        if not os.path.exists(path):
            sys.exit(f"missing consensus for {prot}: {path}")

    print(LEGEND)
    emit_text(subjects)
    if ARGS.tex:
        emit_tex(subjects, ARGS.tex)


if __name__ == "__main__":
    main()
