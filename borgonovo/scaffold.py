"""Choosing the reads that found the scaffold.

Mass closure (:func:`filter_by_closure`) selects the clean reads;
:func:`cross_protease_support` ranks them by how much of their sequence a
different protease also decoded. Numpy only.
"""

from __future__ import annotations

import csv
import logging
import os
from typing import Dict, Hashable, List, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .profiles import Read

logger = logging.getLogger("borgonovo")

__all__ = [
    "CLOSURE_OFFSET_WINDOW",
    "SUPPORT_KMER",
    "_peak_stem",
    "cross_protease_support",
    "filter_by_closure",
    "infer_protease",
    "load_protease_map",
    "peptide_repeats",
]
# Da window for the precursor-minus-ladder terminal-group offset search
# (water ~18 plus adduct/charge-carrier headroom). A read with a terminal
# modification outside this range is excluded from the densest-bin estimate.
CLOSURE_OFFSET_WINDOW = (-5.0, 60.0)
# k-mer length (base residues) for the cross-protease support that ranks
# the scaffold candidates. Longer than KMER: a 6-mer shared by chance
# between unrelated reads is rare, a 5-mer less so.
SUPPORT_KMER = 6


def _peak_stem(src: str) -> str:
    """``peak_file::scan_id`` (or a bare file name/path) -> file stem."""
    name = os.path.basename(src.split("::", 1)[0])
    return name.rsplit(".", 1)[0] if "." in name else name


def infer_protease(src: str) -> str:
    """Protease label of a read when no map is given: whatever follows the
    last underscore of its peak-file stem
    (``Peng2021_Herceptin_aLP.mzML::17`` -> ``aLP``). Runs whose names do
    not end in the protease need :func:`load_protease_map` instead —
    replicate runs named ``..._rep1``/``..._rep2`` would otherwise count as
    two proteases."""
    return _peak_stem(src).rsplit("_", 1)[-1]


def load_protease_map(path: str) -> Dict[str, str]:
    """Read a run -> protease table (CSV or TSV) into ``{file stem:
    protease}``. With a header naming ``file`` and ``protease`` columns
    (the data-package ``manifest.csv`` qualifies) those are used; otherwise
    the first two columns are taken as file and protease."""
    with open(path, newline="") as fh:
        first = fh.readline()
        delim = "\t" if "\t" in first else ","
        fh.seek(0)
        rows = [r for r in csv.reader(fh, delimiter=delim) if r]
    if not rows:
        raise ValueError(f"empty protease map: {path}")
    head = [c.strip().lower() for c in rows[0]]
    if "file" in head and "protease" in head:
        fi, pi = head.index("file"), head.index("protease")
        rows = rows[1:]
    else:
        fi, pi = 0, 1
    out: Dict[str, str] = {}
    for r in rows:
        if len(r) > max(fi, pi) and r[fi].strip() and r[pi].strip():
            out[_peak_stem(r[fi].strip())] = r[pi].strip()
    if not out:
        raise ValueError(f"no file/protease rows in protease map: {path}")
    return out


def cross_protease_support(
    seqs: Sequence[np.ndarray], groups: Sequence[str], k: int = SUPPORT_KMER
) -> np.ndarray:
    """Per read, the fraction of its ``k``-mers (base residues) that also
    occur in a read from a *different* protease.

    A true stretch of sequence is reached again by other proteases through
    different peptides with different fragmentation, whereas a decoding
    error is unlikely to recur there, so this ranks reads by evidence the
    model's own confidence cannot supply. Support from the *same* protease
    is deliberately not counted: much of it is the same peptide decoded
    again, which also confirms systematic miscalls. Reads shorter than
    ``k`` score 0.
    """
    out = np.zeros(len(seqs), dtype=np.float64)
    gid = {g: i for i, g in enumerate(sorted(set(groups)))}
    if len(gid) < 2:
        return out
    w = (np.int64(32) ** np.arange(k, dtype=np.int64))[::-1]
    codes, owner, group = [], [], []
    for i, (bint, g) in enumerate(zip(seqs, groups)):
        if len(bint) < k:
            continue
        c = sliding_window_view(np.asarray(bint, dtype=np.int64), k) @ w
        codes.append(c)
        owner.append(np.full(len(c), i, dtype=np.int64))
        group.append(np.full(len(c), gid[g], dtype=np.int64))
    if not codes:
        return out
    code, owner = np.concatenate(codes), np.concatenate(owner)
    # A k-mer is shared when it occurs under at least two proteases.
    pairs = np.unique(code * len(gid) + np.concatenate(group))
    kmers, n_groups = np.unique(pairs // len(gid), return_counts=True)
    shared = np.isin(code, kmers[n_groups >= 2])
    n = np.bincount(owner, minlength=len(seqs))
    hit = np.bincount(owner, weights=shared, minlength=len(seqs))
    np.divide(hit, n, out=out, where=n > 0)
    return out


def peptide_repeats(
    peptides: Sequence[Hashable], groups: Sequence[str]
) -> np.ndarray:
    """Per read, the number of reads from the same protease that decoded
    the identical peptide (itself included).

    A wrong decode seldom comes out the same way twice, so being decoded
    repeatedly is strong evidence that a peptide is right: on the data
    borgonovo was developed on a peptide seen once matches its reference
    exactly 2--4% of the time, one seen twice or three times 26--55%, and
    one seen ten times or more about 90%. The count depends on abundance
    as well as correctness, so it sorts reads by reliability but says
    nothing against a peptide seen once."""
    keys = list(zip(groups, peptides))
    count: Dict[Hashable, int] = {}
    for k in keys:
        count[k] = count.get(k, 0) + 1
    return np.array([count[k] for k in keys], dtype=np.int64)


def filter_by_closure(
    reads: List[Read], ppm: float
) -> Tuple[List[Read], List[str], float]:
    """Keep only reads whose decoded mass ladder explains the measured
    precursor mass — the *mass-closure* test.

    A correct complete decode's summed residue masses plus a constant
    terminal offset (water, for an unmodified peptide) equals the
    precursor neutral mass. The offset is auto-detected as the densest
    0.02-Da bin of ``precursor - ladder``. Closure survivors are the
    cleanest reads (~74% accurate on Herceptin) and seed the scaffold;
    the dropped majority is still recruited afterwards.

    Returns ``(kept_reads, dropped_srcs, offset)``.
    """
    if not reads:
        return [], [], 0.0
    ladder = np.array([r.cum_mass[-1] for r in reads])
    prec = np.array([r.precursor_mass for r in reads])
    diff = prec - ladder

    lo, hi = CLOSURE_OFFSET_WINDOW
    sel = diff[(diff >= lo) & (diff <= hi)]
    if sel.size == 0:
        offset = float(np.median(diff))
    else:
        binned = np.round(sel / 0.02) * 0.02
        vals, counts = np.unique(binned, return_counts=True)
        offset = float(vals[int(counts.argmax())])

    tol = np.maximum(np.abs(prec), 1.0) * ppm * 1e-6
    keep = np.abs(diff - offset) <= tol
    kept = [r for r, k in zip(reads, keep) if k]
    dropped = [r.src for r, k in zip(reads, keep) if not k]
    logger.info(
        "Mass-closure filter (offset %.4f Da, %.0f ppm): kept %d/%d reads "
        "(%.1f%%), dropped %d",
        offset,
        ppm,
        len(kept),
        len(reads),
        100.0 * len(kept) / max(1, len(reads)),
        len(dropped),
    )
    return kept, dropped, offset
