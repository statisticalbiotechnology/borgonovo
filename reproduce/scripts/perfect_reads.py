#!/usr/bin/env python
"""Positive control 7(a): in-silico perfect reads to an ALPS CSV.

Digests a reference FASTA with the nine protease specificities used in the
trastuzumab experiment and emits the peptides in ALPS's positional CSV
format at full confidence. If ALPS cannot reconstruct the chains from
these, the CSV bridge is broken and no downstream comparison number is
interpretable.

Usage:
    python perfect_reads.py REFERENCE.fasta OUT.csv [--alc 100]
"""
from __future__ import annotations

import argparse
import csv
from typing import Dict, List

# Cleavage specificities. 'after' cuts C-terminal to the listed residues,
# 'before' cuts N-terminal to them.
PROTEASES: Dict[str, tuple] = {
    "tryp": ("after", set("KR")),
    "lysC": ("after", set("K")),
    "lysN": ("before", set("K")),
    "aspN": ("before", set("D")),
    "gluC": ("after", set("E")),
    "chymo": ("after", set("FWYL")),
    "elastase": ("after", set("AVSGLI")),
    "thermolysin": ("before", set("LIFMVA")),
    "aLP": ("after", set("TASV")),
}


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


def digest(seq: str, rule: str, sites: set) -> List[str]:
    cuts = [0]
    for i, ch in enumerate(seq):
        if rule == "after" and ch in sites:
            cuts.append(i + 1)
        elif rule == "before" and ch in sites and i > 0:
            cuts.append(i)
    cuts.append(len(seq))
    cuts = sorted(set(cuts))
    peps: List[str] = []
    # Full-cleavage plus one missed cleavage, as a real digest yields both.
    for i in range(len(cuts) - 1):
        peps.append(seq[cuts[i]:cuts[i + 1]])
        if i + 2 < len(cuts):
            peps.append(seq[cuts[i]:cuts[i + 2]])
    return peps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("out_csv")
    ap.add_argument("--alc", type=int, default=100)
    ap.add_argument("--min-len", type=int, default=6)
    ap.add_argument("--max-len", type=int, default=40)
    args = ap.parse_args()

    seqs = read_fasta(args.reference)
    # Deduplicate the C-terminal-K heavy variant against the 449-aa chain.
    chains = {}
    for name, s in seqs.items():
        key = s[:60]
        if key not in chains or len(s) < len(chains[key][1]):
            chains[key] = (name, s)

    n = 0
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Scan", "Peptide", "local confidence (%)", "Area"])
        for name, s in chains.values():
            for prot, (rule, sites) in PROTEASES.items():
                for pep in digest(s, rule, sites):
                    if not (args.min_len <= len(pep) <= args.max_len):
                        continue
                    conf = " ".join([str(args.alc)] * len(pep))
                    w.writerow([f"{prot}::{name[:20]}::{n}", pep, conf, "1"])
                    n += 1
    print(f"wrote {n} perfect peptides from {len(chains)} chains")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
