#!/usr/bin/env python3
"""Regenerate Figure 2: the nine-protease trastuzumab coverage tracks.

Writes ``figures/coverage_hc.pdf`` and ``figures/coverage_lc.pdf`` -- the
heavy- and light-chain reference-coverage tracks of the nine-protease
trastuzumab assembly (PA 1.1 backend, ``z<=4 --closure-ppm 50
--prune-frac 0.4``, the manuscript's operating point) -- and prints the
per-chain statistics quoted in the Figure 2 caption: chain length, covered
residues, correct-of-covered residues and the number of placed reads.

The reference bar is coloured per residue as correct / incorrect / not
covered against the known trastuzumab sequence; the sequence is used
*only* to colour and score the figure, never by the assembler. The
supplied ``Herceptin.fasta`` carries the heavy chain both with and without
its C-terminal lysine; :func:`borgonovo.plotting.coverage_tracks`
collapses that duplicate itself (otherwise the templates -- and hence the
coverage -- split across the two variants).

Usage::

    python tras_tracks.py [--consensus NPZ] [--refs DIR] [--figdir DIR]
                          [--out-prefix coverage]

Every path defaults to this machine's copy of the data, so the script runs
bare. The render keyword arguments are load-bearing: they reproduce the
committed figures' page geometry.
"""
from __future__ import annotations

import argparse
import os

# Data locations. The defaults are the paths the reported numbers were
# produced from; override them with the environment variables (same names as
# run_all.sh) to run against your own copy of the deposited data.
_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_ASM = (
    "/mnt/sde/users/lukask/data/borg_repro/pa_primary/tras/asm/"
    "Herceptin9.consensus.npz"
)
DEF_REFS = os.environ.get("DEF_REFS", os.path.join(_SHARE, "references"))
# One level up from scripts/, i.e. reproduce/. The manuscript keeps its
# own copy of the figures in the separate manuscript repository; use
# --figdir to write there instead.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEF_FIGS = os.path.join(_ROOT, "figures")


# file-name suffix -> (legend name, pile-up colour), bottom row first
DIGESTS = {
    "tryp": ("trypsin", "#1B2A6B"),
    "lysC": ("LysC", "#1F8A70"),
    "lysN": ("LysN", "#B8A12E"),
    "gluC": ("GluC", "#8E2A6E"),
    "aspN": ("AspN", "#2A5C3A"),
    "chymo": ("chymotrypsin", "#3D9A3D"),
    "elastase": ("elastase", "#7A4E1D"),
    "thermolysin": ("thermolysin", "#B03FA8"),
    "aLP": ("aLP", "#555555"),
}


def report(tag, name, track):
    """Print the Figure 2 caption statistics for one chain."""
    from borgonovo.plotting import CORRECT, INCORRECT

    ok = int((track.status == CORRECT).sum())
    n = ok + int((track.status == INCORRECT).sum())
    ln = track.length
    print(
        "  %s %-52s %3d aa  covered %3d/%3d = %5.1f%%  "
        "correct %3d/%3d = %5.1f%%  %d placed reads"
        % (
            tag,
            name[:52],
            ln,
            n,
            ln,
            100.0 * n / ln if ln else 0.0,
            ok,
            ln,
            100.0 * ok / ln if ln else 0.0,
            len(track.psms),
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--consensus", default=DEF_ASM)
    ap.add_argument("--refs", default=DEF_REFS)
    ap.add_argument("--figdir", default=DEF_FIGS)
    ap.add_argument("--out-prefix", default="coverage")
    a = ap.parse_args()

    from borgonovo.assembly import infer_protease, load_assembly
    from borgonovo.plotting import coverage_tracks, read_fasta, render_tracks

    os.makedirs(a.figdir, exist_ok=True)
    asm = load_assembly(a.consensus)
    refs = read_fasta(os.path.join(a.refs, "Herceptin.fasta"))
    # coverage_tracks collapses the duplicate heavy chain itself. Reads are
    # piled up per digest; the runs are named ..._<protease>.
    tracks = coverage_tracks(
        asm, refs, group_of=lambda src: DIGESTS[infer_protease(src)][0])
    if not tracks:
        raise SystemExit("no coverage tracks for %s" % a.consensus)

    # heavy chain = the longest surviving track, light chain = the shortest
    by_len = sorted(tracks, key=lambda n: -tracks[n].length)
    print("trastuzumab coverage tracks from %s" % a.consensus)
    for tag, name in (("HC", by_len[0]), ("LC", by_len[-1])):
        out = os.path.join(a.figdir, "%s_%s.pdf" % (a.out_prefix, tag.lower()))
        render_tracks(
            {name: tracks[name]},
            out,
            # Without this the bar label falls back to the raw FASTA id
            # ("trastuzumab_Herceptin_heavy_chain_WHO_RL65_449aa"), which is
            # far too long for the bar. Matches the naming Figure 3 uses.
            protein_label="trastuzumab %s" % tag,
            title="",
            legend=(tag == "HC"),
            fig_width=7.5,
            max_rows=3,
            row_inch=0.055,
            group_order=[name_ for name_, _ in DIGESTS.values()],
            group_colors=dict(DIGESTS.values()),
        )
        report(tag, name, tracks[name])
        print("     wrote %s" % out)


if __name__ == "__main__":
    main()
