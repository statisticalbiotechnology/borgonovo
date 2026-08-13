#!/usr/bin/env python3
"""Regenerate the manuscript's panel figures and Table 1 for a given backend.

The paper's panel results depend on which de novo checkpoint produced the
profiles. Rather than hand-editing numbers each time a new checkpoint lands,
this script regenerates every model-dependent artefact from one assemblies
directory:

  * ``figures/cov_<protein>.pdf``    -- per-protease coverage tracks
  * ``figures/cov_Herceptin_HC.pdf`` / ``_LC.pdf``
  * a LaTeX ``tabular`` body for Table 1 (printed to stdout)

Usage::

    python regen_figures_and_table.py <assemblies_dir> \\
        [--crux DIR] [--refs DIR] [--figdir DIR] [--table-only]

``<assemblies_dir>`` holds ``<protein>.consensus.npz`` (or the older
``<protein>.pooled.consensus.npz``) plus the matching ``.bestpath.fasta``.

The database-search "achievable" track under each bar is **model
independent** -- it comes from the crux/percolator search, not the de novo
backend -- so ``--crux`` normally stays pointed at the corrected
variable-cysteine search and does not need regenerating per checkpoint.

Note on the cysteine search: the HTA protocol reduces with TCEP and does not
alkylate, so cysteine is a free thiol. The original search used a *static*
carbamidomethyl-C, which makes every cysteine-containing peptide 57 Da too
heavy and therefore unfindable; the corrected search treats the
modification as variable. Empirically 95.8% of identified cysteines carry
no modification, confirming the protocol.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

# Data locations. The defaults are the paths the reported numbers were
# produced from; override them with the environment variables (same names as
# run_all.sh) to run against your own copy of the deposited data.
_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_CRUX = os.environ.get("DEF_CRUX", os.path.join(_REPRO, "crux_varcys"))
DEF_REFS = os.environ.get("DEF_REFS", os.path.join(_SHARE, "references"))
# One level up from scripts/, i.e. reproduce/. The manuscript keeps its
# own copy of the figures in the separate manuscript repository; use
# --figdir to write there instead.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEF_FIGS = os.path.join(_ROOT, "figures")

ENZ_BY_COL = {1: "krakatoa", 2: "krakatoa", 3: "krakatoa",
              4: "vesuvius", 5: "vesuvius", 6: "vesuvius",
              7: "HTA3", 8: "HTA3", 9: "HTA3"}
WELL_RE = re.compile(r"_B([A-H])(\d)")
ORDER = ["krakatoa", "vesuvius", "HTA3"]

SIGNAL_PEPTIDES = {"APOA4": (1, 20), "F11": (1, 18),
                   "SERPING1": (1, 22), "INHBC": (1, 18)}
GLYCO = {"PON1": [253, 270, 324], "INHBC": [110, 143, 161],
         "F11": [90, 126, 163, 450, 491],
         "SERPING1": [25, 69, 81, 238, 253, 272, 352]}

# display name -> reference basename, legend flag
PANEL = [("APOA4", True), ("PON1", False), ("SERPING1", False),
         ("F11", False), ("INHBC", False), ("Herceptin", False)]


def fold(s):
    return s.upper().replace("I", "L")


def clean_pep(p):
    if p.count(".") == 2:
        p = p.split(".")[1]
    p = re.sub(r"\[[^\]]*\]", "", p)
    p = re.sub(r"\([^)]*\)", "", p)
    return fold(re.sub(r"[^A-Za-z]", "", p))


def db_mask(crux, prot, ref):
    """Per-position bool: a q<0.01 percolator peptide covers this residue."""
    pepf = f"{crux}/{prot}/perc/percolator.target.peptides.txt"
    if not os.path.exists(pepf):
        return None
    mask = [False] * len(ref)
    with open(pepf) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        try:
            qc, pc = hdr.index("q-value"), hdr.index("peptide")
        except ValueError:
            return None
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            try:
                if float(f[qc]) >= 0.01:
                    continue
            except (ValueError, IndexError):
                continue
            pep = clean_pep(f[pc])
            if len(pep) < 5:
                continue
            i = ref.find(pep)
            while i >= 0:
                for j in range(i, i + len(pep)):
                    mask[j] = True
                i = ref.find(pep, i + 1)
    return mask


def enzyme_of(src):
    m = WELL_RE.search(src)
    return ENZ_BY_COL.get(int(m.group(2)), "other") if m else "other"


def find_consensus(asmdir, prot):
    for pat in ("%s.consensus.npz", "%s.pooled.consensus.npz"):
        p = os.path.join(asmdir, pat % prot)
        if os.path.isfile(p):
            return p
    return None


def make_figures(asmdir, crux, refs_dir, figdir):
    from borgonovo.assembly import load_assembly
    from borgonovo.plotting import (coverage_tracks, read_fasta,
                                    render_tracks)
    os.makedirs(figdir, exist_ok=True)
    for prot, legend in PANEL:
        cpath = find_consensus(asmdir, prot)
        if cpath is None:
            print(f"  !! no consensus for {prot}, skipping", file=sys.stderr)
            continue
        asm = load_assembly(cpath)
        refs = read_fasta(os.path.join(refs_dir, f"{prot}.fasta"))
        tracks = coverage_tracks(asm, refs, group_of=enzyme_of)
        if not tracks:
            print(f"  !! no tracks for {prot}", file=sys.stderr)
            continue
        if prot == "Herceptin":
            # heavy and light chain get their own panels
            by_len = sorted(tracks, key=lambda n: -len(refs[n]))
            for tag, name in (("HC", by_len[0]), ("LC", by_len[-1])):
                dbm = db_mask(crux, prot, fold(refs[name]))
                out = os.path.join(figdir, f"cov_Herceptin_{tag}.pdf")
                render_tracks({name: tracks[name]}, out,
                              db_tracks={name: dbm} if dbm else None,
                              protein_label=f"trastuzumab {tag}",
                              group_order=ORDER, title="", legend=False,
                              fig_width=3.5, max_rows=4, row_inch=0.030)
                print(f"  wrote {os.path.basename(out)}")
            continue
        name = next(iter(tracks))
        dbm = db_mask(crux, prot, fold(refs[name]))
        out = os.path.join(figdir, f"cov_{prot}.pdf")
        render_tracks(
            tracks, out,
            signal_peptides=({name: SIGNAL_PEPTIDES[prot]}
                             if prot in SIGNAL_PEPTIDES else None),
            glyco_sites={name: GLYCO[prot]} if prot in GLYCO else None,
            db_tracks={name: dbm} if dbm else None,
            # The default label is the last pipe-delimited segment of the
            # FASTA id, which is noisy (APOA4_HUMAN) and for two proteins
            # is a name the manuscript never uses: FA11_HUMAN for F11,
            # IC1_HUMAN for SERPING1. Label each panel as Table 1 does.
            protein_label=prot,
            group_order=ORDER, title="", legend=legend,
            fig_width=(6.3 if prot == "APOA4" else 3.5),
            max_rows=4, row_inch=0.030)
        reach = ("%.0f%%" % (100 * sum(dbm) / len(dbm))) if dbm else "n/a"
        print(f"  wrote {os.path.basename(out)}  DB-reach={reach}")


LONG = {"APOA4": r"apolipoprotein A-IV (APOA4)",
        "PON1": r"paraoxonase-1 (PON1)",
        "F11": r"factor XI (F11)",
        "INHBC": r"inhibin $\beta$C (INHBC)",
        "SERPING1": r"C1 inhibitor (SERPING1)",
        "Herceptin": r"trastuzumab (HC$+$LC)"}
ROW_ORDER = ["APOA4", "PON1", "F11", "INHBC", "SERPING1", "Herceptin"]


def make_table(asmdir, refs_dir):
    from borgonovo.panel_score import score_panel
    rows = dict(score_panel(asmdir, refs_dir))
    print("\n% --- Table 1 body (regenerated) ---")
    acc = []
    for prot in ROW_ORDER:
        r = rows.get(prot)
        if r is None:
            continue
        acc.append(r)
        print("%-27s & %d & %.0f\\%% & %.2f & %.2f & %.2f \\\\"
              % (LONG[prot], r["reflen"], r["coverage"], r["fixed"],
                 r["fair"], r["mass"]))
    if acc:
        n = len(acc)
        print(r"\midrule")
        print("%-27s &     & %.0f\\%% & %.2f & %.2f & %.2f \\\\"
              % ("mean", sum(r["coverage"] for r in acc) / n,
                 sum(r["fixed"] for r in acc) / n,
                 sum(r["fair"] for r in acc) / n,
                 sum(r["mass"] for r in acc) / n))


def uncovered_tail(asmdir, crux, refs_dir, prot="Herceptin"):
    """The Discussion's claim: what borgonovo leaves uncovered on the
    trastuzumab heavy chain is still reached by a confident DB search.

    covered   = HC positions under a contig assigned to the HC at >=0.5
                local identity (the Table 1 rule);
    reachable = uncovered positions under >=1 q<0.01 peptide.
    """
    import numpy as np
    from borgonovo.panel_score import _as_int, best_window, read_fasta
    chains = list(read_fasta(os.path.join(refs_dir, f"{prot}.fasta")).values())
    uniq = sorted(set(chains), key=len, reverse=True)
    keep = []
    for s in uniq:
        if not any(s in k for k in keep):
            keep.append(s)
    hc = max(keep, key=len)
    hc_idx = keep.index(hc)
    fa = None
    for pat in ("%s.bestpath.fasta", "%s.pooled.bestpath.fasta"):
        p = os.path.join(asmdir, pat % prot)
        if os.path.isfile(p):
            fa = p
            break
    if fa is None:
        return
    ci = [_as_int(c) for c in keep]
    cov = np.zeros(len(hc), bool)
    for c in [x for x in read_fasta(fa).values() if len(x) >= 8]:
        q = _as_int(c)
        (st, idn), k = max(((best_window(q, r), i) for i, r in enumerate(ci)),
                           key=lambda t: t[0][1])
        if idn >= 0.5 and k == hc_idx:
            # st may be negative (contig overhangs the N-terminus); a bare
            # slice would wrap around and mark the C-terminus instead.
            cov[max(0, st):max(0, st + len(c))] = True
    unc = ~cov
    dbm = db_mask(crux, prot, hc)
    print("\n%% --- uncovered-tail statistic (%s heavy chain) ---" % prot)
    if dbm is None:
        print("%% no DB search found under %s" % crux)
        return
    dbm = np.array(dbm, bool)
    n_unc = int(unc.sum())
    reach = int((unc & dbm).sum())
    # longest contiguous uncovered stretch
    best = cur = 0
    for v in unc:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    print("%% HC %d aa; uncovered %d (%.1f%%); longest gap %d aa; "
          "DB-reachable %d of uncovered (%.1f%%)"
          % (len(hc), n_unc, 100 * n_unc / len(hc), best, reach,
             100 * reach / n_unc if n_unc else 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("assemblies_dir")
    ap.add_argument("--crux", default=DEF_CRUX)
    ap.add_argument("--refs", default=DEF_REFS)
    ap.add_argument("--figdir", default=DEF_FIGS)
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    if not a.table_only:
        print("regenerating figures from %s" % a.assemblies_dir)
        make_figures(a.assemblies_dir, a.crux, a.refs, a.figdir)
    make_table(a.assemblies_dir, a.refs)
    uncovered_tail(a.assemblies_dir, a.crux, a.refs)


if __name__ == "__main__":
    main()
