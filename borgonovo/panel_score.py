"""Per-contig scoring of the known-protein panel (manuscript Table 1).

This is the scorer behind the paper's panel table: for each protein it
reports coverage plus fixed-window, fair (indel-absorbing) and mass-aware
(additionally isobaric-crediting) residue identity, length-weighted over
that protein's contigs.

The distinguishing feature versus a plain contig-vs-reference score is
**per-contig assignment**. Each panel sample also carries host-cell
background, expression-tag remnants and low-level carry-over from
neighbouring wells, so a contig need not belong to the intended protein.
Every contig is therefore assigned to its best-matching reference, and a
protein's coverage and identity are computed only over the contigs
assigned to it at :math:`\\geq` ``--min-identity`` (default 0.5). That
floor is a permissive cut on *assignment*, not on per-residue quality: the
identity reported is the full residue accuracy of whatever clears it.
Contigs below it are dropped from both numerator and denominator, so the
numbers are neither inflated by silently discarding bad contigs nor
penalised for correctly reconstructing a carried-over neighbour.

Two conventions matter for reproducing the published numbers:

* residues are I/L-folded and upper-cased on both sides before comparison;
* redundant reference chains are collapsed before scoring, and only chains
  that actually receive coverage enter the coverage denominator. For a
  single-chain reference both are no-ops; they matter for multi-chain
  references such as trastuzumab, whose heavy chain is supplied both with
  and without its C-terminal lysine. Those two variants are not
  alternatives that one assignment resolves: a contig ending short of the
  C-terminus matches them equally, while one reaching it prefers the
  longer, so in a deep assembly *both* attract contigs, both enter the
  denominator, and the reported coverage is halved (96.4% -> 60.5% on
  9-protease trastuzumab). Near-duplicate chains are therefore merged onto
  their longest representative, which makes the denominator independent of
  which variant happened to attract a contig. Pass ``--all-chains`` to
  count every (deduplicated) chain rather than only the covered ones.

It is deliberately standalone: numpy plus the numpy-only
:func:`borgonovo.assembly.mass_block_accuracy`, no casanovo, so it runs on
a laptop for manuscript tables.

CLI::

    borgonovo-score-panel <assemblies_dir> --refs <references_dir>
    borgonovo-score-panel out/assemblies -r refs --min-identity 0.6

``<assemblies_dir>`` holds one ``<protein>.bestpath.fasta`` (or
``<protein>.pooled.bestpath.fasta``) per protein; proteins are those with a
``<protein>.fasta`` in the references directory.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from borgonovo.assembly import mass_block_accuracy

logger = logging.getLogger("borgonovo")

A2I = {c: i for i, c in enumerate("ACDEFGHKLMNPQRSTVWY")}

#: Contig files are looked up under these patterns, in order.
_CONTIG_PATTERNS = ("{prot}.bestpath.fasta", "{prot}.pooled.bestpath.fasta")

#: A chain contained in another of at least this length ratio is a
#: redundant variant of it (see :func:`dedupe_chains`), not a chain of its
#: own. 0.9 merges terminal-residue variants while leaving a genuinely
#: shorter chain that happens to be a subsequence on its own.
_CHAIN_DUP_RATIO = 0.9

#: Shortest overlap an overhanging placement may be scored on: at least
#: this many residues and at least :data:`_MIN_OVERLAP_FRAC` of the contig
#: (both capped by the shorter of contig and chain). Without a floor a
#: contig could be placed on a handful of residues at a chain end, where a
#: chance match reads as identity 1.0.
_MIN_OVERLAP_ABS = 10
_MIN_OVERLAP_FRAC = 0.5

#: Reference padding used to enumerate overhanging offsets; never equal to
#: a residue code (unknown residues are -1).
_PAD = np.int16(-32768)


def fold(seq: str) -> str:
    """Upper-case and fold isoleucine onto leucine."""
    return seq.upper().replace("I", "L")


def _as_int(seq: str) -> np.ndarray:
    return np.array([A2I.get(c, -1) for c in seq], dtype=np.int16)


def read_fasta(path: str) -> Dict[str, str]:
    """Read a FASTA into ``{name: folded_sequence}`` preserving file order."""
    out: Dict[str, str] = {}
    name: Optional[str] = None
    buf: List[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    out[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            elif line:
                buf.append(line)
    if name:
        out[name] = "".join(buf)
    return {k: fold(v) for k, v in out.items()}


def _overlap_floor(q_len: int, ref_len: int) -> int:
    """Shortest overlap :func:`best_window` will score a placement on."""
    want = max(_MIN_OVERLAP_ABS, int(np.ceil(_MIN_OVERLAP_FRAC * q_len)))
    return max(1, min(q_len, ref_len, want))


def best_window(q_int: np.ndarray, ref_int: np.ndarray) -> Tuple[int, float]:
    """Best fixed-offset placement of a contig in one reference chain.

    The contig may **overhang** either terminus: ``start`` can be negative
    or run past the chain end. Requiring the contig to fit wholly inside the
    chain forces one that runs off an end onto a contained window it does
    not belong to, where it scores near zero and is dropped below
    ``min_identity`` — so the residues it does recover are reported as
    uncovered. On nine-protease trastuzumab that cost the entire
    heavy-chain N-terminus (19 aa, 4.2 points of coverage), because the
    template carrying it also carried six residues of junk in front.

    Placements are ranked by **absolute match count**, not identity, so a
    short overhanging sliver cannot outrank a genuine full-length
    placement, and overlaps below :func:`_overlap_floor` are refused
    outright; ties go to the longer overlap, then the leftmost start.

    The identity stays over the **whole contig**, so the overhang counts
    against it: scoring only the overlap would reward hanging a bad tail
    off the chain end, which reads as identity 1.0 on what is left. For a
    contig whose best placement is wholly contained, all of this is
    exactly the previous behaviour.

    Returns ``(start, identity)``; ``(0, 0.0)`` if nothing can be scored.
    """
    n, m = int(q_int.size), int(ref_int.size)
    if n == 0 or m == 0:
        return 0, 0.0
    pad = n - 1
    padded = np.full(m + 2 * pad, _PAD, dtype=np.int16)
    padded[pad : pad + m] = ref_int
    hits = (sliding_window_view(padded, n) == q_int[None, :]).sum(1)
    offs = np.arange(-pad, m)
    over = np.minimum(m, offs + n) - np.maximum(0, offs)
    ok = over >= _overlap_floor(n, m)
    if not ok.any():
        return 0, 0.0
    hits = np.where(ok, hits, -1)
    best = int(np.lexsort((-offs, over, hits))[-1])
    return int(offs[best]), float(hits[best]) / n


def dedupe_chains(refs: Dict[str, str]) -> Dict[str, str]:
    """Drop reference chains that are redundant with a longer chain.

    A chain is redundant when its folded sequence is a substring of another
    chain of nearly the same length (:data:`_CHAIN_DUP_RATIO`) - the
    trastuzumab heavy chain supplied with and without its C-terminal
    lysine, say. Both variants otherwise attract contigs and both enter the
    coverage denominator, halving the reported coverage. Genuinely distinct
    chains (a heavy and a light chain) are never merged, so this is a no-op
    for ordinary references. The longest chain of each group is kept, ties
    resolving to the first in the file.
    """
    keys = sorted(refs, key=lambda k: (-len(refs[k]), list(refs).index(k)))
    kept: Dict[str, str] = {}
    for k in keys:
        seq = fold(refs[k])
        if any(
            len(seq) >= _CHAIN_DUP_RATIO * len(other) and seq in fold(other)
            for other in kept.values()
        ):
            continue
        kept[k] = refs[k]
    return {k: refs[k] for k in refs if k in kept}


def score_protein(
    contigs: Sequence[str],
    refs: Dict[str, str],
    min_identity: float = 0.5,
    all_chains: bool = False,
) -> Optional[Dict[str, float]]:
    """Score one protein's contigs against its reference chain(s).

    Returns ``None`` when no contig clears ``min_identity``.
    """
    refs = dedupe_chains(refs)
    ref_int = {k: _as_int(v) for k, v in refs.items()}
    cov = {k: np.zeros(len(v), bool) for k, v in refs.items()}
    tot = fixed = fair = mass = 0.0
    assigned = 0
    for contig in contigs:
        q_int = _as_int(contig)
        (start, idn), key = max(
            ((best_window(q_int, r), k) for k, r in ref_int.items()),
            key=lambda t: t[0][1],
        )
        if idn < min_identity:
            continue
        faa, fma = mass_block_accuracy(contig, refs[key])
        n = len(contig)
        tot += n
        fixed += idn * n
        fair += faa * n
        mass += fma * n
        # start may be negative or run past the end (overhang); only the
        # part of the contig that lands on the chain counts as coverage.
        cov[key][max(0, start) : max(0, start + n)] = True
        assigned += 1
    if not tot:
        return None
    keys = list(cov) if all_chains else [k for k in cov if cov[k].any()]
    reflen = sum(len(refs[k]) for k in keys)
    covered = sum(int(cov[k].sum()) for k in keys)
    return {
        "contigs": len(contigs),
        "assigned": assigned,
        "reflen": reflen,
        "coverage": 100.0 * covered / reflen if reflen else 0.0,
        "fixed": fixed / tot,
        "fair": fair / tot,
        "mass": mass / tot,
    }


def _find_contigs(assemblies_dir: str, prot: str) -> Optional[str]:
    for pattern in _CONTIG_PATTERNS:
        path = os.path.join(assemblies_dir, pattern.format(prot=prot))
        if os.path.isfile(path):
            return path
    return None


def score_panel(
    assemblies_dir: str,
    refs_dir: str,
    min_identity: float = 0.5,
    all_chains: bool = False,
    min_length: int = 8,
) -> List[Tuple[str, Dict[str, float]]]:
    """Score every protein that has both a reference and an assembly."""
    rows: List[Tuple[str, Dict[str, float]]] = []
    for fasta in sorted(glob.glob(os.path.join(refs_dir, "*.fasta"))):
        prot = os.path.basename(fasta)[: -len(".fasta")]
        contig_path = _find_contigs(assemblies_dir, prot)
        if contig_path is None:
            logger.warning("no assembly for %s, skipping", prot)
            continue
        contigs = [
            c for c in read_fasta(contig_path).values() if len(c) >= min_length
        ]
        row = score_protein(
            contigs, read_fasta(fasta), min_identity, all_chains
        )
        if row is None:
            logger.warning("no contig of %s clears the assignment floor", prot)
            continue
        rows.append((prot, row))
    return rows


def format_table(rows: Sequence[Tuple[str, Dict[str, float]]]) -> str:
    """Render the panel table, with an unweighted mean over proteins."""
    head = "%-12s %5s %5s  %4s  %5s  %5s  %5s" % (
        "protein",
        "res",
        "ctg",
        "cov",
        "fixed",
        "fair",
        "mass",
    )
    out = [head, "-" * len(head)]
    for prot, r in rows:
        out.append(
            "%-12s %5d %5d  %3.0f%%  %.3f  %.3f  %.3f"
            % (
                prot,
                r["reflen"],
                r["assigned"],
                r["coverage"],
                r["fixed"],
                r["fair"],
                r["mass"],
            )
        )
    if rows:
        n = len(rows)
        out.append("-" * len(head))
        out.append(
            "%-12s %5s %5s  %3.0f%%  %.3f  %.3f  %.3f"
            % (
                "mean",
                "",
                "",
                sum(r["coverage"] for _, r in rows) / n,
                sum(r["fixed"] for _, r in rows) / n,
                sum(r["fair"] for _, r in rows) / n,
                sum(r["mass"] for _, r in rows) / n,
            )
        )
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Per-contig scoring of the known-protein panel "
        "(manuscript Table 1).",
    )
    parser.add_argument(
        "assemblies_dir",
        help="directory of <protein>[.pooled].bestpath.fasta files",
    )
    parser.add_argument(
        "-r",
        "--refs",
        required=True,
        help="directory of <protein>.fasta reference sequences",
    )
    parser.add_argument(
        "--min-identity",
        type=float,
        default=0.5,
        help="assignment floor: contigs below this best-window identity are "
        "dropped from both numerator and denominator (default: 0.5)",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=8,
        help="ignore contigs shorter than this (default: 8)",
    )
    parser.add_argument(
        "--all-chains",
        action="store_true",
        help="count every reference chain in the coverage denominator, not "
        "only those receiving coverage",
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        default="info",
        choices=["debug", "info", "warning", "error"],
        help="logging verbosity (default: info)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.verbosity.upper()),
        format="%(levelname)s: %(message)s",
    )
    rows = score_panel(
        args.assemblies_dir,
        args.refs,
        min_identity=args.min_identity,
        all_chains=args.all_chains,
        min_length=args.min_length,
    )
    if not rows:
        logger.error("no protein could be scored")
        return
    for line in format_table(rows).splitlines():
        logger.info("%s", line)


if __name__ == "__main__":
    main()
