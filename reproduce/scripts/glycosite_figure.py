#!/usr/bin/env python3
"""Regenerate Figure 3, ``figures/glycosite_recovery.pdf``.

Per annotated N-glycosylation sequon of the four glycoproteins in the
panel, this shows

  * the read depth spanning the sequon from the three **glycosylated**
    proteases (krakatoa + vesuvius + HTA3) versus the krakatoa+PNGaseF
    **deglycosylated** series,
  * the consensus residue called there (``N`` unmodified vs ``D``
    deamidated, i.e. a formerly occupied site), and
  * whether the site is assembled with the glycosylated proteases alone
    or only after adding the PNGaseF runs.

It makes the localized coverage gain legible; the gain is invisible in
the whole-protein panel of Figure 2.

Two assemblies are built per protein from the Pairwise Attention 1.1
profiles at the manuscript's operating point (charge gate z<=4): one
from the nine panel runs, one from those plus the protein's three
PNGaseF runs.  The glycosylated arm is pooled per protein via the data
package manifest; the deglycosylated arm lives one file per run, hence
the plate-row mapping.  Rebuilding the assemblies takes a few minutes.

Note: :func:`borgonovo.plotting.coverage_tracks` takes no depth-prune
argument -- it reads the assembly consensus unpruned, so this figure is
a prune-0 read-out, exactly as the originally published version was.
Its ``min_identity`` is the contig-assignment floor and is left at its
default.

Usage::

    python glycosite_figure.py [--ext pdf] [--panel-profiles DIR]
        [--pngasef-profiles DIR] [--manifest CSV] [--refs DIR]
        [--figdir DIR]
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import Counter

# Data locations. The defaults are the paths the reported numbers were
# produced from; override them with the environment variables (same names as
# run_all.sh) to run against your own copy of the deposited data.
_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_PANEL = os.environ.get("DEF_PANEL", os.path.join(_REPRO, "out_v3ft35/profiles"))
DEF_PNGF = (
    "/mnt/sde/users/lukask/data/borg_repro/out_pngasef_v3ft35/profiles"
)
DEF_PKG = os.environ.get("DEF_PKG", _SHARE)
DEF_MANIFEST = os.path.join(DEF_PKG, "manifest.csv")
DEF_REFS = os.path.join(DEF_PKG, "references")
# One level up from scripts/, i.e. reproduce/. The manuscript keeps its
# own copy of the figures in the separate manuscript repository; use
# --figdir to write there instead.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEF_FIGS = os.path.join(_ROOT, "figures")

# Annotated (UniProt) N-glycosylation sequons, 1-based.
GLYCO = {"PON1": [253, 270, 324], "INHBC": [110, 143, 161],
         "F11": [90, 126, 163, 450, 491],
         "SERPING1": [25, 69, 81, 238, 253, 272, 352]}
# Plate row each protein occupies in the PNGaseF series (columns 1-3).
ROW = {"PON1": "A", "INHBC": "B", "APOA4": "C", "F11": "D",
       "SERPING1": "E"}
LOAD = dict(max_charge=4)
BLUE, MAG = "#4C7A9E", "#D81B60"


def grp(src):
    """PSM group: the PNGaseF series is the 20260625 acquisition."""
    return "PNGaseF" if "20260625" in src else "gly"


def panel_profiles(prot, manifest, panel_dir):
    """The nine glycosylated-protease profiles of one panel protein."""
    out = []
    with open(manifest) as fh:
        for r in csv.DictReader(fh):
            if r["protein"] == prot:
                stem = r["file"].split("/")[-1][:-5]
                q = os.path.join(panel_dir, f"{stem}.npz")
                if os.path.exists(q):
                    out.append(q)
    return sorted(out)


def collect_rows(manifest, panel_dir, pngf_dir, refs_dir):
    """(protein, site, gly_depth, pngf_depth, residue, status) per sequon."""
    from borgonovo.assembly import (
        build_assembly,
        load_profiles,
        load_protease_map,
    )
    from borgonovo.plotting import coverage_tracks, read_fasta

    # Scaffold reads are ranked by cross-protease support, so every run
    # needs its protease: the panel runs from the manifest, and the
    # deglycosylated series is krakatoa (it must not count as a further
    # protease backing the krakatoa reads it largely repeats).
    proteases = load_protease_map(manifest)
    rows = []
    for p, sites in GLYCO.items():
        g3 = panel_profiles(p, manifest, panel_dir)
        png = sorted(glob.glob(
            os.path.join(pngf_dir, f"HF_*_B{ROW[p]}[1-3].npz")))
        ref = read_fasta(os.path.join(refs_dir, f"{p}.fasta"))
        name = next(iter(ref))
        print(f"{p}: {len(g3)} glycosylated runs + {len(png)} PNGaseF "
              "runs", flush=True)
        # coverage with glycosylated proteases only, and with PNGaseF added
        pmap = dict(proteases)
        pmap.update(
            {os.path.basename(q)[: -len(".npz")]: "krakatoa" for q in png})
        ag = build_assembly(*load_profiles(g3, **LOAD), protease_map=pmap)
        ai = build_assembly(*load_profiles(g3 + png, **LOAD),
                            protease_map=pmap)
        tg = coverage_tracks(ag, ref).get(name)
        ti = coverage_tracks(ai, ref, group_of=grp).get(name)
        for s in sites:
            dep = Counter()
            for (st, en, src, gr) in ti.psms:
                if st <= s - 1 <= en:
                    dep[gr] += 1
            res = ti.consensus[s - 1] if ti.status[s - 1] != 0 else ""
            cov_g = tg is not None and tg.status[s - 1] != 0
            cov_i = ti.status[s - 1] != 0
            status = ("new" if cov_i and not cov_g else
                      "both" if cov_i else "none")
            rows.append((p, s, dep["gly"], dep["PNGaseF"], res, status))
    return rows


def render(rows, out_path):
    """Draw the stacked-depth figure and write it to ``out_path``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    n = len(rows)
    xmax = max(1, max(r[2] + r[3] for r in rows)) * 1.14
    # gutter x positions, in axes fraction
    gut_lab, gut_mk, gut_prot = -0.075, -0.135, -0.195
    fig, ax = plt.subplots(figsize=(7.4, 0.30 * n + 1.2))
    trans = ax.get_yaxis_transform()      # x = axes fraction, y = data
    y = 0
    prot_spans = {}
    for i, (p, s, dg, dp, res, status) in enumerate(rows):
        ax.barh(y, dg, color=BLUE, height=0.62, zorder=3)
        ax.barh(y, dp, left=dg, color=MAG, height=0.62, zorder=3)
        tot = dg + dp
        if res:
            rc = MAG if res == "D" else "#333333"
            ax.text(tot + 0.008 * xmax, y, res, va="center", ha="left",
                    fontsize=8, fontweight="bold", color=rc)
        else:
            ax.text(0.006 * xmax, y, "(uncovered)", va="center",
                    ha="left", fontsize=6.5, color="#AAAAAA",
                    style="italic")
        ax.text(gut_lab, y, f"N{s}", transform=trans, va="center",
                ha="right", fontsize=7.5)
        mk = {"new": ("*", MAG), "both": ("o", "#4C7A9E"),
              "none": ("x", "#C0C0C0")}[status]
        ax.plot(gut_mk, y, marker=mk[0], transform=trans,
                markersize=10 if status == "new" else 5.5,
                markerfacecolor=(mk[1] if status != "both" else "none"),
                markeredgecolor=mk[1], color=mk[1], clip_on=False,
                zorder=5)
        prot_spans.setdefault(p, []).append(y)
        y += 1
        if i + 1 < n and rows[i + 1][0] != p:
            y += 0.7
    for p, ys in prot_spans.items():
        ax.text(gut_prot, sum(ys) / len(ys), p, transform=trans,
                va="center", ha="center", rotation=90, fontsize=8.5,
                fontweight="bold")
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_xlabel("reads spanning the sequon", fontsize=9)
    ax.set_xlim(0, xmax)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.margins(y=0.02)
    handles = [
        Patch(facecolor=BLUE,
              label="glycosylated (krakatoa+vesuvius+HTA3)"),
        Patch(facecolor=MAG, label="deglycosylated (krakatoa+PNGaseF)"),
        Line2D([0], [0], marker="*", color=MAG, markersize=11,
               linestyle="none",
               label="covered only after PNGaseF (reads D)"),
        Line2D([0], [0], marker="o", color="#4C7A9E",
               markerfacecolor="none", linestyle="none",
               label="covered without PNGaseF (reads N)"),
        Line2D([0], [0], marker="x", color="#C0C0C0", linestyle="none",
               label="uncovered by all"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7.0,
              frameon=False, handlelength=1.3, borderaxespad=0.3)
    fig.subplots_adjust(left=0.20, right=0.98)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ext", default="pdf",
                    help="output image format (default: pdf)")
    ap.add_argument("--panel-profiles", default=DEF_PANEL,
                    help="profiles of the nine glycosylated runs")
    ap.add_argument("--pngasef-profiles", default=DEF_PNGF,
                    help="profiles of the krakatoa+PNGaseF runs")
    ap.add_argument("--manifest", default=DEF_MANIFEST,
                    help="data-package manifest.csv (run -> protein)")
    ap.add_argument("--refs", default=DEF_REFS,
                    help="directory of <protein>.fasta references")
    ap.add_argument("--figdir", default=DEF_FIGS)
    a = ap.parse_args()

    rows = collect_rows(a.manifest, a.panel_profiles, a.pngasef_profiles,
                        a.refs)
    os.makedirs(a.figdir, exist_ok=True)
    out = os.path.join(a.figdir, f"glycosite_recovery.{a.ext}")
    render(rows, out)

    ncov_g = sum(r[5] in ("both",) for r in rows)
    ncov_i = sum(r[5] in ("both", "new") for r in rows)
    print(f"wrote glycosite_recovery.{a.ext}   covered: "
          f"glyco3={ncov_g}/{len(rows)}  +PNGaseF={ncov_i}/{len(rows)}"
          f"  (new={ncov_i-ncov_g})")
    for r in rows:
        print(f"  {r[0]:9s} N{r[1]:<4d} gly={r[2]:4d} pngf={r[3]:4d} "
              f"res={r[4] or '-'} {r[5]}")


if __name__ == "__main__":
    main()
