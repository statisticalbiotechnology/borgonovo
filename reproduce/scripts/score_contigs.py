#!/usr/bin/env python
"""Neutral, assembler-agnostic contig scorer (protocol section 6).

Deliberately imports nothing from borgonovo: the primary metric must not
be one of borgonovo's own, because ``panel_score``'s 0.5 assignment floor
removes 14 of 20 ALPS contigs but 1 of 44 borgonovo contigs from both
numerator and denominator, which is not a fair comparison.

    precision = summed aligned identities over ALL contigs
                / summed FULL length of ALL contigs
    recall    = union of reference positions matched by identity
                / total reference length
    F1        = harmonic mean

Junk, chimeric and unaligned residues therefore count against precision,
and no assignment threshold is used anywhere. Alignment is Biopython
PairwiseAligner, local, BLOSUM62, gap open -11 extend -1 (BLASTP
defaults). I is folded to L on both sides; modifications are stripped.

Usage:
    python score_contigs.py CONTIGS.fasta --reference REF.fasta \
        [--regions] [--bootstrap 10000] [--label name] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Dict, List, Tuple

import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices

# Pre-committed domain boundaries (1-based inclusive), protocol section 3.
REGIONS = {
    "HC": [("VH", 1, 120), ("CH1", 121, 218), ("hinge", 219, 233),
           ("CH2", 234, 343), ("CH3", 344, 449)],
    "LC": [("VL", 1, 107), ("CL", 108, 214)],
}
VARIABLE = {"VH", "VL"}


def read_fasta(path: str) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    name = None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:]
            seqs[name] = ""
        elif name:
            seqs[name] += line
    return seqs


def clean(seq: str) -> str:
    """Strip modification annotations, upper-case, fold I to L."""
    seq = re.sub(r"[\(\[][^\)\]]*[\)\]]", "", seq)
    seq = re.sub(r"[+-][0-9.]+", "", seq)
    seq = "".join(ch for ch in seq.upper() if ch.isalpha())
    return seq.replace("I", "L")


def dedupe_reference(ref: Dict[str, str]) -> Dict[str, str]:
    """Collapse the C-terminal-K heavy variant onto the shorter chain."""
    out: Dict[str, str] = {}
    for name, seq in sorted(ref.items(), key=lambda kv: len(kv[1])):
        if any(seq.startswith(k) or k.startswith(seq) for k in out.values()):
            continue
        out[name] = seq
    return out


def make_aligner() -> Align.PairwiseAligner:
    a = Align.PairwiseAligner()
    a.mode = "local"
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score = -11
    a.extend_gap_score = -1
    return a


def score(
    contigs: Dict[str, str], ref: Dict[str, str], want_regions: bool = False
) -> dict:
    aligner = make_aligner()
    refs = {k: clean(v) for k, v in dedupe_reference(ref).items()}
    ref_names = list(refs)
    covered = {k: np.zeros(len(v), dtype=bool) for k, v in refs.items()}

    total_contig_len = 0
    total_identities = 0
    per_contig: List[Tuple[str, int, int, float]] = []

    for cname, craw in contigs.items():
        c = clean(craw)
        if not c:
            continue
        total_contig_len += len(c)
        best = None
        for rname in ref_names:
            r = refs[rname]
            try:
                aln = aligner.align(r, c)[0]
            except (ValueError, IndexError):
                continue
            ident = 0
            hits: List[int] = []
            for (rs, re_), (cs, ce) in zip(aln.aligned[0], aln.aligned[1]):
                for off in range(re_ - rs):
                    if r[rs + off] == c[cs + off]:
                        ident += 1
                        hits.append(rs + off)
            if best is None or ident > best[1]:
                best = (rname, ident, hits)
        if best is None:
            per_contig.append((cname, len(c), 0, 0.0))
            continue
        rname, ident, hits = best
        total_identities += ident
        covered[rname][hits] = True
        per_contig.append((cname, len(c), ident, ident / len(c)))

    ref_total = sum(len(v) for v in refs.values())
    ref_hit = int(sum(int(v.sum()) for v in covered.values()))
    precision = total_identities / total_contig_len if total_contig_len else 0.0
    recall = ref_hit / ref_total if ref_total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    lens = sorted((L for _, L, _, _ in per_contig), reverse=True)
    half, run, n50 = sum(lens) / 2 if lens else 0, 0, 0
    for L in lens:
        run += L
        if run >= half:
            n50 = L
            break
    low = sum(L for _, L, _, idn in per_contig if idn < 0.5)

    out = dict(
        contigs=len(per_contig),
        assembled_residues=total_contig_len,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        n50=n50,
        longest=lens[0] if lens else 0,
        frac_residues_below_0_5_identity=(
            round(low / total_contig_len, 4) if total_contig_len else 0.0
        ),
    )

    if want_regions:
        regions: Dict[str, dict] = {}
        for rname, cov in covered.items():
            chain = "HC" if "heavy" in rname.lower() else "LC"
            for seg, lo, hi in REGIONS[chain]:
                hi = min(hi, len(cov))
                if lo > hi:
                    continue
                sub = cov[lo - 1:hi]
                regions[f"{chain}_{seg}"] = dict(
                    length=int(len(sub)),
                    recall=round(float(sub.mean()), 4),
                )
        const = [v for k, v in regions.items()
                 if k.split("_", 1)[1] not in VARIABLE]
        var = [v for k, v in regions.items()
               if k.split("_", 1)[1] in VARIABLE]

        def pooled(rows):
            tot = sum(r["length"] for r in rows)
            hit = sum(r["length"] * r["recall"] for r in rows)
            return round(hit / tot, 4) if tot else 0.0

        out["regions"] = regions
        out["constant_recall"] = pooled(const)
        out["variable_recall"] = pooled(var)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("contigs")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--regions", action="store_true")
    ap.add_argument("--label", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    res = score(read_fasta(args.contigs), read_fasta(args.reference),
                want_regions=args.regions)
    res["label"] = args.label or args.contigs
    res["contigs_file"] = args.contigs
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
    json.dump(res, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
