#!/usr/bin/env python3
"""Regenerate the manuscript's redecode table (``tab:redecode``).

This backs the Results subsection "The consensus prior improves
per-spectrum decoding": the effect of blending the consensus column prior
into the greedy decoder (``--alpha 0.5``) versus the identical code path
with no prior (``--alpha 0``), on tryptic trastuzumab spectra.

It regenerates

  * the body of Table~\\ref{tab:redecode} (printed as LaTeX), and
  * the held-out-protease control numbers quoted in the prose just above
    it (consensus built from the eight *non-tryptic* proteases, tryptic
    reads placed against that frozen consensus without voting).

Inputs are the four per-spectrum TSVs written by the redecode runs,
``{tryp,heldout}_alpha{0.0,0.5}.tsv``, each with three ``#`` comment
lines, a header, and the columns
``peak_file scan_id sequence score placed``.  A spectrum
is *placed* when the file says so (it matched a template placement) and
*prior-changed* when its ``alpha=0.5`` sequence differs from its
``alpha=0`` sequence.

The metric
----------
There is no per-spectrum ground truth, so "amino acid accuracy" is the
predicted peptide scored against the trastuzumab reference.  The
definition that reproduces the published table is a **fixed-window
identity**: strip modifications, upper-case and fold I onto L, slide the
peptide over each reference chain at every offset at which it lies
*wholly inside* the chain, and take ``matches / len(peptide)`` at the best
offset, maximised over the chains.  The duplicate heavy chain (supplied
with and without its C-terminal lysine) is collapsed with
:func:`borgonovo.panel_score.dedupe_chains` first; with a max over chains
that is cosmetic here, but it keeps this script consistent with the panel
scorer.

Two neighbouring definitions do *not* reproduce it, so do not substitute
them:

* :func:`borgonovo.panel_score.best_window` lets the query **overhang** a
  chain terminus, which is right for assembled contigs but not for
  peptides; it reads 0.528/0.559 on the "all" row against the published
  0.525/0.554, and overshoots the prior-changed row by up to 0.015
  (0.722/0.856 against 0.715/0.841);
* :func:`borgonovo.assembly.mass_block_accuracy` (fair and mass-aware
  identity) is far more forgiving -- 0.638/0.658 and 0.675/0.691 on the
  same row.  ``--fair`` prints it as a supplementary cross-check.

Not folding I/L costs ~0.01 everywhere, and no minimum peptide length is
applied.  The original scorer was lost (it lived in ``/tmp``); the
definition above is a reconstruction, and it reproduces every published
cell to within 0.0004, including the 1638:162 improved:worsened split and
the 22.9% -> 29.8% AA>=0.9 share.  ``PUBLISHED`` below holds the printed
values so each run reports its own deviation.

Usage::

    python redecode_table.py [--redecode-dir DIR] [--refs DIR]
                             [--arm {tryp,heldout,both}] [--fair]
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from borgonovo.panel_score import _as_int, dedupe_chains, read_fasta

# Data locations. The defaults are the paths the reported numbers were
# produced from; override them with the environment variables (same names as
# run_all.sh) to run against your own copy of the deposited data.
_DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/sde/users/lukask/data")
_SHARE = os.environ.get(
    "SHARE", os.path.join(_DATA_ROOT, "borgonovo_denovo7_share"))
_REPRO = os.environ.get("REPRO", os.path.join(_DATA_ROOT, "borg_repro"))
DEF_REDECODE = os.environ.get("DEF_REDECODE", os.path.join(_REPRO, "pa_primary/redecode"))
DEF_REFS = os.environ.get("DEF_REFS", os.path.join(_SHARE, "references"))
DEF_PROTEIN = "Herceptin"

ALPHAS = ("0.0", "0.5")
ARMS = ("tryp", "heldout")
ARM_DESC = {
    "tryp": "in-sample (the tryptic run is one of the nine proteases "
            "in the consensus)",
    "heldout": "held-out control (consensus from the eight non-tryptic "
               "proteases; tryptic reads placed without voting)",
}
ROWS = (("all", "all"), ("placed", "placed"),
        ("changed", "prior-changed"))

#: Values as printed in paper/borgonovo.tex (tab:redecode for ``tryp``,
#: the prose above it for ``heldout``), used only to report the deviation
#: of this reconstruction.  ``(n, alpha0, alpha0.5, delta)`` per row;
#: ``digits`` is how many decimals the manuscript quotes, so a
#: two-decimal arm is expected to deviate by up to 0.005 from rounding
#: alone.
PUBLISHED: Dict[str, Dict[str, object]] = {
    "tryp": {
        "all": (10221, 0.525, 0.554, 0.029),
        "placed": (4095, 0.802, 0.874, 0.073),
        "changed": (2351, 0.715, 0.841, 0.126),
        "hi_all": (22.9, 29.8),
        "updn": (1638, 162),
        "digits": 3,
    },
    "heldout": {
        "placed": (4702, 0.74, 0.83, 0.084),
        "changed": (3112, 0.65, 0.78, 0.126),
        "updn": (2101, 522),
        "digits": 2,
    },
}


# ---------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------


def clean_peptide(seq: str) -> str:
    """Strip modifications, upper-case and fold I onto L.

    Modifications are written inline as signed decimal masses
    (``C+57.021``, ``-17.027Q``); anything non-alphabetic is dropped.
    """
    return "".join(c for c in seq if c.isalpha()).upper().replace("I", "L")


def load_psms(path: str) -> Tuple[List[Tuple[str, str]],
                                  Dict[Tuple[str, str], Tuple[str, int]]]:
    """Read a redecode TSV into ``(key order, key -> (sequence, placed))``."""
    order: List[Tuple[str, str]] = []
    out: Dict[Tuple[str, str], Tuple[str, int]] = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 5 or f[0] == "peak_file":
                continue
            key = (f[0], f[1])
            order.append(key)
            out[key] = (f[2], int(f[4]))
    return order, out


def reference_chains(refs_dir: str,
                     protein: str) -> List[Tuple[str, np.ndarray]]:
    """Deduplicated, I/L-folded chains as ``(sequence, integer array)``."""
    refs = dedupe_chains(read_fasta(os.path.join(refs_dir,
                                                 f"{protein}.fasta")))
    return [(s, _as_int(s)) for s in refs.values()]


# ---------------------------------------------------------------------
# the metric
# ---------------------------------------------------------------------


def window_identity(pep: str, chains: Sequence[Tuple[str, np.ndarray]]
                    ) -> float:
    """Fixed-window identity of a peptide against the best chain.

    The peptide is placed at the contained offset maximising the number
    of identical residues; the identity is that count over the peptide
    length.  A peptide longer than a chain simply cannot be placed on it.
    """
    q = _as_int(pep)
    n = int(q.size)
    best = 0.0
    for _, ref in chains:
        m = int(ref.size)
        if n == 0 or n > m:
            continue
        hits = (sliding_window_view(ref, n) == q[None, :]).sum(1)
        best = max(best, float(hits.max()) / n)
    return best


def fair_identity(pep: str, chains: Sequence[Tuple[str, np.ndarray]]
                  ) -> Tuple[float, float]:
    """Supplementary (``--fair``) indel-absorbing and mass-aware identity."""
    from borgonovo.assembly import mass_block_accuracy

    if not pep:
        return 0.0, 0.0
    return mass_block_accuracy(pep, [s for s, _ in chains])


# ---------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------


def score_arm(redecode_dir: str, arm: str,
              chains: Sequence[Tuple[str, np.ndarray]],
              fair: bool = False) -> Dict[str, object]:
    """Score one arm's alpha=0 / alpha=0.5 pair, subset by subset."""
    paths = [os.path.join(redecode_dir, f"{arm}_alpha{a}.tsv")
             for a in ALPHAS]
    for p in paths:
        if not os.path.isfile(p):
            raise SystemExit(f"missing redecode TSV: {p}")
    order, low = load_psms(paths[0])
    _, high = load_psms(paths[1])
    missing = [k for k in order if k not in high]
    if missing:
        raise SystemExit("%d spectra of %s are absent from the alpha=0.5 "
                         "file (e.g. %s)" % (len(missing), arm, missing[0]))

    cache: Dict[str, Tuple[float, float, float]] = {}

    def score(seq: str) -> Tuple[float, float, float]:
        if seq not in cache:
            pep = clean_peptide(seq)
            win = window_identity(pep, chains)
            fa, ma = fair_identity(pep, chains) if fair else (0.0, 0.0)
            cache[seq] = (win, fa, ma)
        return cache[seq]

    recs = []
    for key in order:
        s0, placed = low[key]
        s5 = high[key][0]
        recs.append((bool(placed), s0 != s5, score(s0), score(s5)))

    subsets = {
        "all": recs,
        "placed": [r for r in recs if r[0]],
        "changed": [r for r in recs if r[1]],
    }
    stats: Dict[str, object] = {"arm": arm}
    for name, sub in subsets.items():
        row = {"n": len(sub)}
        for mi, tag in enumerate(("win", "fair", "mass")):
            row[tag] = (
                float(np.mean([r[2][mi] for r in sub])) if sub else 0.0,
                float(np.mean([r[3][mi] for r in sub])) if sub else 0.0,
            )
        row["up"] = sum(1 for r in sub if r[3][0] > r[2][0])
        row["down"] = sum(1 for r in sub if r[3][0] < r[2][0])
        row["hi"] = (100.0 * np.mean([r[2][0] >= 0.9 for r in sub])
                     if sub else 0.0,
                     100.0 * np.mean([r[3][0] >= 0.9 for r in sub])
                     if sub else 0.0)
        stats[name] = row
    unplaced_changed = sum(1 for r in recs if r[1] and not r[0])
    stats["unplaced_changed"] = unplaced_changed
    return stats


# ---------------------------------------------------------------------
# output
# ---------------------------------------------------------------------


def _published(got: Tuple[float, float], want: Optional[Sequence[float]],
               digits: int) -> str:
    """``published`` and ``dev`` cells for one row, or placeholders."""
    if want is None:
        return "%15s %7s" % ("--", "--")
    dev = max(abs(got[0] - want[1]), abs(got[1] - want[2]))
    return "%15s %7.4f" % ("%.*f/%.*f" % (digits, want[1], digits, want[2]),
                           dev)


def print_arm(stats: Dict[str, object], fair: bool = False) -> None:
    arm = str(stats["arm"])
    pub = PUBLISHED.get(arm, {})
    digits = int(pub.get("digits", 3))
    print("\n=== %s: %s ===" % (arm, ARM_DESC.get(arm, "")))
    print("%-14s %6s %8s %8s %8s %15s %7s"
          % ("spectra", "n", "alpha=0", "alpha=.5", "delta",
             "published", "dev"))
    for key, label in ROWS:
        row = stats[key]
        lo, hi = row["win"]
        want = pub.get(key)
        print("%-14s %6d %8.3f %8.3f %+8.3f %s"
              % (label, row["n"], lo, hi, hi - lo,
                 _published((lo, hi), want, digits)))
        if want is not None and row["n"] != int(want[0]):
            print("  !! n differs from the published %d -- check the "
                  "inputs before trusting the means" % int(want[0]))
        if want and len(want) > 3 and abs((hi - lo) - want[3]) > 0.0005:
            print("  note: the manuscript prints a delta of %+.3f here; "
                  "the regenerated means give %+.5f (the two levels "
                  "themselves match to %.4f)"
                  % (want[3], hi - lo,
                     max(abs(lo - want[1]), abs(hi - want[2]))))
    if digits < 3:
        print("(this arm is quoted to %d decimals in the prose, so a "
              "deviation up to %.3f is rounding)" % (digits, 0.5 * 10 **
                                                     -digits))
    chg = stats["changed"]
    updn = pub.get("updn")
    print("improved / worsened (prior-changed): %d / %d%s"
          % (chg["up"], chg["down"],
             "   published %d / %d" % updn if updn else ""))
    hi_all = stats["all"]["hi"]
    want_hi = pub.get("hi_all")
    print("%% AA >= 0.9 (all spectra): %.1f -> %.1f%s"
          % (hi_all[0], hi_all[1],
             "   published %.1f -> %.1f" % want_hi if want_hi else ""))
    if stats["unplaced_changed"]:
        print("note: %d prior-changed spectra are not placed"
              % stats["unplaced_changed"])
    if fair:
        print("supplementary (not the published metric):")
        for key, label in ROWS:
            row = stats[key]
            print("  %-14s fair %.3f -> %.3f   mass %.3f -> %.3f"
                  % (label, row["fair"][0], row["fair"][1],
                     row["mass"][0], row["mass"][1]))


def print_latex(stats: Dict[str, object]) -> None:
    arm = str(stats["arm"])
    tag = ("tab:redecode body (regenerated)" if arm == "tryp"
           else "held-out control, same layout (not tab:redecode)")
    print("\n%% --- %s ---" % tag)
    for key, label in ROWS:
        row = stats[key]
        lo, hi = row["win"]
        name = "%s (n$=$%d)" % (label, row["n"])
        print("%-25s & %.3f & %.3f & $%+.3f$ \\\\" % (name, lo, hi, hi - lo))
    lo, hi = stats["all"]["hi"]
    print("%-25s & %.1f  & %.1f  & --- \\\\"
          % (r"\% AA$\,\geq\,$0.9 (all)", lo, hi))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--redecode-dir", default=DEF_REDECODE,
                    help="directory of <arm>_alpha<a>.tsv files")
    ap.add_argument("--refs", default=DEF_REFS,
                    help="directory holding <protein>.fasta")
    ap.add_argument("--protein", default=DEF_PROTEIN,
                    help="reference basename (default: Herceptin)")
    ap.add_argument("--arm", default="both",
                    choices=list(ARMS) + ["both"],
                    help="which redecode arm to score (default: both)")
    ap.add_argument("--fair", action="store_true",
                    help="also report the indel-absorbing and mass-aware "
                         "identities as a cross-check (slower)")
    a = ap.parse_args()

    chains = reference_chains(a.refs, a.protein)
    print("reference %s: %d chain(s), %s residues"
          % (a.protein, len(chains), "+".join(str(len(s))
                                              for s, _ in chains)))
    arms = list(ARMS) if a.arm == "both" else [a.arm]
    done = {}
    for arm in arms:
        done[arm] = score_arm(a.redecode_dir, arm, chains, fair=a.fair)
        print_arm(done[arm], fair=a.fair)
    for arm in arms:
        print_latex(done[arm])


if __name__ == "__main__":
    main()
