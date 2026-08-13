#!/usr/bin/env python3
"""Consensus identity as a function of read depth.

The coverage figures show *where* the reconstruction is right; this shows
*why*. Every consensus column is one observation: how many reads voted
into it, and whether the residue it calls matches the reference. Pooled
over all templates and binned by depth, it turns the qualitative claim
that "errors sit where the pileup is shallow" into a curve.

Two series, deliberately disjoint:

  trastuzumab   the pooled nine-protease assembly (deep)
  panel         the five non-antibody proteins of the three-protease HTA
                panel (APOA4, PON1, F11, INHBC, SERPING1)

The panel's own trastuzumab digest is excluded from the second series so
the same protein does not appear in both.

Column scoring follows the Table 1 convention: each template is placed on
the reference chain it best windows onto (overhang allowed), templates
below a 0.5 identity floor are dropped as background, and every remaining
column that lands on the reference contributes one (depth, correct?) pair.
Unlike the coverage tracks this keeps *all* templates covering a position,
not just the deepest, because the question here is what a column of a
given depth is worth.

Writes reproduce/figures/depth_accuracy.pdf and prints the binned table.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# One level up from scripts/, i.e. reproduce/. The manuscript keeps its
# own copy of the figures in the separate manuscript repository; use
# --figdir to write there instead.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data locations. The defaults are the paths the reported numbers were
# produced from; override them with the environment variables (same names as
# run_all.sh) to run against your own copy of the deposited data.
_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_REFS = os.environ.get("DEF_REFS", os.path.join(_SHARE, "references"))
DEF_PANEL = os.environ.get("DEF_PANEL", os.path.join(_REPRO, "pa_primary/panel6/asm"))
DEF_TRAS = (
    "/mnt/sde/users/lukask/data/borg_repro/pa_primary/tras/asm/"
    "Herceptin9.consensus.npz"
)
DEF_FIGS = os.path.join(_ROOT, "figures")

PANEL_PROTEINS = ["APOA4", "PON1", "F11", "INHBC", "SERPING1"]
MIN_IDENTITY = 0.5

# Bin edges, geometric: consensus depth spans three orders of magnitude and
# the interesting structure is all at the shallow end.
EDGES = [1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 62, 92, 137, 204, 304, np.inf]

# Okabe-Ito blue and vermillion. Chosen over the coverage figures' palette
# because that blue fails the chroma floor (0.099, reads grey); this pair
# passes lightness, chroma, CVD separation (worst adjacent dE 21.9 protan),
# normal-vision separation and 3:1 contrast against a light surface.
SERIES = [
    ("trastuzumab (9 proteases)", "#0072B2", "o"),
    ("panel (3 proteases)", "#D55E00", "s"),
]


def column_observations(consensus_path, refs_path):
    """(depth, correct) for every consensus column landing on a reference."""
    from borgonovo.assembly import load_assembly
    from borgonovo.panel_score import (
        _as_int,
        best_window,
        dedupe_chains,
        read_fasta,
    )
    from borgonovo.plotting import _template_consensus

    refs = dedupe_chains(read_fasta(refs_path))
    ref_int = {k: _as_int(v) for k, v in refs.items()}
    asm = load_assembly(consensus_path)

    depths, correct = [], []
    for tid in range(asm.n_templates):
        cols, chars = _template_consensus(asm, tid, True)
        if not chars:
            continue
        q = _as_int("".join(chars))
        (start, idn), key = max(
            ((best_window(q, r), k) for k, r in ref_int.items()),
            key=lambda t: t[0][1],
        )
        if idn < MIN_IDENTITY:
            continue
        ref = refs[key]
        dep = asm.depth[tid]
        for k, c in enumerate(cols):
            p = start + k
            if 0 <= p < len(ref):
                depths.append(int(dep[c]))
                correct.append(chars[k] == ref[p])
    return np.array(depths), np.array(correct, dtype=bool)


def wilson(k, n, z=1.96):
    """Wilson score interval; sane at the sparse ends, unlike normal-approx."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)


def binned(depths, correct):
    """Per-bin (label, x, identity, lo, hi, n)."""
    rows = []
    for i in range(len(EDGES) - 1):
        lo, hi = EDGES[i], EDGES[i + 1]
        m = (depths >= lo) & (depths < hi)
        n = int(m.sum())
        if not n:
            continue
        k = int(correct[m].sum())
        p, cl, ch = wilson(k, n)
        top = depths[m].max()
        label = f"{lo}" if lo == top else f"{lo}-{top}"
        x = float(np.exp(np.log(depths[m]).mean()))  # geometric centre
        rows.append((label, x, p, cl, ch, n))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs", default=DEF_REFS)
    ap.add_argument("--panel-asm", default=DEF_PANEL)
    ap.add_argument("--tras-consensus", default=DEF_TRAS)
    ap.add_argument("--figdir", default=DEF_FIGS)
    ap.add_argument("--out", default="depth_accuracy.pdf")
    ap.add_argument("--min-bin", type=int, default=10,
                    help="omit bins with fewer columns than "
                         "this from the plot (default: 10); "
                         "they are still tabulated")
    a = ap.parse_args()

    series = []
    d, c = column_observations(
        a.tras_consensus, os.path.join(a.refs, "Herceptin.fasta")
    )
    series.append((SERIES[0], d, c))

    ds, cs = [], []
    for prot in PANEL_PROTEINS:
        path = os.path.join(a.panel_asm, f"{prot}.consensus.npz")
        if not os.path.exists(path):
            print(f"  !! no consensus for {prot}", file=sys.stderr)
            continue
        d, c = column_observations(
            path, os.path.join(a.refs, f"{prot}.fasta")
        )
        ds.append(d)
        cs.append(c)
    series.append((SERIES[1], np.concatenate(ds), np.concatenate(cs)))

    for (name, _col, _mk), d, c in series:
        rows = binned(d, c)
        print(f"\n{name}: {len(d)} columns, "
              f"{100 * c.mean():.1f}% called correctly overall")
        print(f"  {'depth':>9}  {'columns':>8}  {'identity':>8}   95% CI")
        thin = 0
        for label, _x, p, cl, ch, n in rows:
            mark = "" if n >= a.min_bin else "   (not plotted)"
            thin += 0 if n >= a.min_bin else n
            print(f"  {label:>9}  {n:8d}  {p:8.3f}   "
                  f"{cl:.3f}-{ch:.3f}{mark}")
        if thin:
            print(f"  {thin} column(s) in bins below --min-bin "
                  f"{a.min_bin} are tabulated but not plotted: at that "
                  f"count the interval spans most of the axis.")

    _plot(series, os.path.join(a.figdir, a.out), a.min_bin)


def _plot(series, out_path, min_bin):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax, axn) = plt.subplots(
        2, 1, figsize=(3.5, 3.0), sharex=True,
        gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.12},
    )

    for (name, colour, marker), d, c in series:
        rows = [r for r in binned(d, c) if r[5] >= min_bin]
        xs = [r[1] for r in rows]
        ps = [r[2] for r in rows]
        lo = [r[2] - r[3] for r in rows]
        hi = [r[4] - r[2] for r in rows]
        ax.errorbar(xs, ps, yerr=[lo, hi], color=colour, marker=marker,
                    markersize=3.4, linewidth=1.4, elinewidth=0.7,
                    capsize=1.5, label=name, zorder=3)
        axn.plot([r[1] for r in rows], [r[5] for r in rows], color=colour,
                 marker=marker, markersize=2.6, linewidth=1.0, zorder=3)

    ax.set_xscale("log")
    ax.set_ylim(0.12, 1.03)
    ax.set_ylabel("consensus identity", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, which="major", axis="y", color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right",
              handlelength=1.4, borderaxespad=0.2)

    axn.set_yscale("log")
    axn.set_ylabel("columns", fontsize=8)
    axn.set_xlabel("reads voting into the column (consensus depth)",
                   fontsize=8)
    axn.tick_params(labelsize=7)
    axn.grid(True, which="major", axis="y", color="0.9", linewidth=0.6)
    axn.set_axisbelow(True)
    for sp in ("top", "right"):
        axn.spines[sp].set_visible(False)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
