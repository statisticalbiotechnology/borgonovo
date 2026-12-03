"""Alignment kernels and the mass-aware accuracy metric.

Read-to-template aligners (ungapped :func:`best_align`, banded
:func:`mass_align` with its isobaric-block move, and the
:func:`gapped_align` alias) and :func:`mass_block_accuracy`, which scores a
contig against a reference with the same local-reanchoring moves. Numpy
only; the banded DP is numba-jitted when numba is installed.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "RECRUIT_KMAX",
    "RECRUIT_TOL",
    "_AA_MONO",
    "_ANCHOR_MIN_OVERLAP",
    "_HAVE_NUMBA",
    "_anchor_offset",
    "_banded_credit",
    "_mass_align_fill",
    "_njit",
    "best_align",
    "gapped_align",
    "mass_align",
    "mass_block_accuracy",
]


# Optional numba JIT for the banded recruit DPs (the only Python hot loops).
# When numba is importable the inner DP is compiled (~10-50x); otherwise the
# same code runs as plain (slower) Python, so the package stays importable
# and the numpy-only tests pass without numba installed.
try:
    from numba import njit as _njit  # noqa: F401

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - exercised only without numba
    _HAVE_NUMBA = False

    def _njit(*args, **kwargs):
        """No-op @njit fallback (decorator with or without arguments)."""
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def _wrap(func):
            return func

        return _wrap


# Isobaric tolerance for the optional mass-aware recruit aligner
# (:func:`mass_align`). ``RECRUIT_KMAX`` is the longest equal-mass block
# (residues a side) treated as a match; 2 captures the common single-token
# isobars (Q=GA, N=GG, …) while keeping spurious mass coincidences rare.
RECRUIT_KMAX = 2
RECRUIT_TOL = 0.02
# Shortest overlap :func:`_anchor_offset` will anchor an overhanging contig
# on (it also demands half the contig). Without a floor a contig could be
# anchored on a few residues at a chain end, where a chance match wins.
_ANCHOR_MIN_OVERLAP = 10


# ---------------------------------------------------------------------------
# Substitution-tolerant ungapped alignment (the oracle mechanism).
# ---------------------------------------------------------------------------


def best_align(
    cons_int: np.ndarray, read_int: np.ndarray, min_overlap: int
) -> Optional[Tuple[int, float, int]]:
    """Best ungapped placement of a read on a template consensus.

    Both are base-residue integer arrays (``-1`` marks an undetermined
    template column). Returns ``(offset, identity, overlap)`` for the
    placement maximising identity over the overlap (end overhangs allowed,
    ``overlap >= min_overlap``), or ``None`` if nothing qualifies.
    ``offset`` is the template column of ``read_int[0]`` (may be negative).
    """
    lc, ls = cons_int.size, read_int.size
    if ls == 0 or lc == 0:
        return None
    pad = max(ls - min_overlap, 0)
    padded = np.full(lc + 2 * pad, -1, dtype=np.int16)
    padded[pad : pad + lc] = cons_int
    if padded.size < ls:
        padded = np.concatenate(
            [padded, np.full(ls - padded.size, -1, dtype=np.int16)]
        )
    win = sliding_window_view(padded, ls)  # (n_off, ls)
    valid = win >= 0
    ovl = valid.sum(axis=1)
    match = ((win == read_int[None, :]) & valid).sum(axis=1)
    frac = np.where(ovl >= min_overlap, match / np.maximum(ovl, 1), -1.0)
    b = int(frac.argmax())
    if frac[b] < 0:
        return None
    return b - pad, float(frac[b]), int(ovl[b])


def gapped_align(cons_int, read_int, anchor, band, min_overlap):
    """Banded gapped alignment of a read onto a template consensus, around
    the ungapped ``anchor`` offset (template column of read[0]), absorbing
    internal indels within ``band`` residues instead of frame-shifting the
    rest of the read.

    This is now a thin alias for :func:`mass_align` with the equal-mass
    block move disabled (``kmax=1``): with no isobaric block, ``mass_align``
    reduces to exactly the diagonal/insertion/deletion fitting alignment
    that the standalone gapped DP performed, so the two were a duplicated
    banded DP. The dedicated ``_gapped_align_fill`` core was removed in
    favour of the single ``_mass_align_fill``; ``--gapped`` keeps working
    via this alias (it is the isobaric-agnostic special case of
    ``--mass-aware``, which abstains at — rather than mis-votes — equal-mass
    sites). Returns ``(pairs, overlap, identity)`` or ``None``.
    """
    return mass_align(cons_int, read_int, anchor, band, min_overlap, kmax=1)


@_njit(cache=True)
def _mass_align_fill(read_int, tslice, tvalid, rpc, tpc, d0, band, kmax, tol):
    """Banded fitting-alignment DP fill for :func:`mass_align` (the hot
    loop, numba-jitted when available). Returns the score matrix ``dp`` and
    the backtrack matrices ``mv`` (1 diag, 2 ins, 3 del, 4 block) / ``ba`` /
    ``bb``; the caller backtracks. Pure-numeric so it compiles under njit."""
    m = read_int.shape[0]
    L = tslice.shape[0]
    neg = -1e9
    gap = -1.0
    dp = np.full((m + 1, L + 1), neg)
    mv = np.zeros((m + 1, L + 1), np.int16)
    ba = np.zeros((m + 1, L + 1), np.int16)
    bb = np.zeros((m + 1, L + 1), np.int16)
    j0 = d0 - band if d0 - band > 0 else 0
    j1 = d0 + band if d0 + band < L else L
    for j in range(j0, j1 + 1):
        dp[0, j] = 0.0
    for i in range(1, m + 1):
        if dp[i - 1, 0] > neg:
            dp[i, 0] = dp[i - 1, 0] + gap
            mv[i, 0] = 2
    for i in range(1, m + 1):
        ri = read_int[i - 1]
        jc = i + d0
        jlo = jc - band if jc - band > 1 else 1
        jhi = jc + band if jc + band < L else L
        for j in range(jlo, jhi + 1):
            best = neg
            bm = 0
            blk_a = 0
            blk_b = 0
            if dp[i - 1, j - 1] > neg:
                hit = tvalid[j - 1] and tslice[j - 1] == ri
                v = dp[i - 1, j - 1] + (1.0 if hit else 0.0)
                if v > best:
                    best = v
                    bm = 1
            if kmax > 1:
                amax = i if i < kmax else kmax
                for a in range(1, amax + 1):
                    mc = rpc[i] - rpc[i - a]
                    bmax = j if j < kmax else kmax
                    for b in range(1, bmax + 1):
                        if a == 1 and b == 1:
                            continue
                        if dp[i - a, j - b] <= neg:
                            continue
                        ok = True
                        for jj in range(j - b, j):
                            if not tvalid[jj]:
                                ok = False
                                break
                        if not ok:
                            continue
                        if abs(mc - (tpc[j] - tpc[j - b])) <= tol:
                            v = dp[i - a, j - b] + a
                            if v > best:
                                best = v
                                bm = 4
                                blk_a = a
                                blk_b = b
            if dp[i - 1, j] > neg:
                v = dp[i - 1, j] + gap
                if v > best:
                    best = v
                    bm = 2
            if dp[i, j - 1] > neg:
                v = dp[i, j - 1] + gap
                if v > best:
                    best = v
                    bm = 3
            dp[i, j] = best
            mv[i, j] = bm
            if bm == 4:
                ba[i, j] = blk_a
                bb[i, j] = blk_b
    return dp, mv, ba, bb


def mass_align(
    cons_int,
    read_int,
    anchor,
    band,
    min_overlap,
    aa_mass=None,
    kmax=RECRUIT_KMAX,
    tol=RECRUIT_TOL,
):
    """Banded fitting alignment that, beyond the single diagonal/indel
    moves of :func:`gapped_align`, credits an **equal-mass (isobaric)
    block** of up to ``kmax`` read residues against up to ``kmax`` template
    columns (Q=GA, N=GG, …).

    This is the placement counterpart of the scoring move in
    :func:`mass_block_accuracy`. A read that tokenised a residue
    differently from the template — e.g. decoded ``GA`` where the template
    has the isobaric ``Q`` — keeps its frame and still places, instead of
    the ungapped :func:`best_align` frame-shifting the whole tail (identity
    collapse → rejected below ``T_RECRUIT``) or :func:`gapped_align`
    absorbing it as an indel and thereby voting a *wrong* single residue
    into the ambiguous column while dropping its partner.

    Block residues are credited as matches (so the read places) but are
    deliberately **not** returned as voting pairs: the read abstains at the
    physically ambiguous site rather than corrupt the column. Single
    diagonal positions (match or substitution) are returned as
    ``(read_idx, template_col)`` voting pairs, exactly like
    :func:`gapped_align`, so a genuine minority miscall is still voted and
    out-voted by the column.

    ``aa_mass`` maps a base-residue integer to its monoisotopic mass; an
    undetermined template column (``-1``) has no mass and never forms a
    block. The inner loop is banded to ``±band`` around the diagonal, so
    the cost is ``O(m·band·kmax²)`` — comparable to, not worse than, the
    gapped aligner. Returns ``(pairs, overlap, identity)`` or ``None`` when
    the aligned overlap is below ``min_overlap``.
    """
    m = int(read_int.size)
    n = int(cons_int.size)
    if m == 0 or n == 0:
        return None
    lo = max(0, anchor - band)
    hi = min(n, anchor + m + band)
    if hi - lo < 1:
        return None
    tslice = cons_int[lo:hi]
    L = int(tslice.size)
    d0 = anchor - lo  # slice column where read[0] sits on the diagonal

    tvalid = tslice >= 0
    if kmax > 1:
        # Cumulative base masses feed only the equal-mass block move; with
        # the block disabled (kmax=1, the gapped alias) they are unused, so
        # skip the precompute and require no ``aa_mass``.
        tmass = np.where(tvalid, aa_mass[np.clip(tslice, 0, None)], 0.0)
        rpc = np.concatenate([[0.0], np.cumsum(aa_mass[read_int])])
        tpc = np.concatenate([[0.0], np.cumsum(tmass)])
    else:
        rpc = np.zeros(m + 1)
        tpc = np.zeros(L + 1)

    dp, mv, ba, bb = _mass_align_fill(
        np.ascontiguousarray(read_int),
        np.ascontiguousarray(tslice),
        tvalid,
        rpc,
        tpc,
        int(d0),
        int(band),
        int(kmax),
        float(tol),
    )

    # Free end: the read is fully consumed; the alignment may finish at any
    # template column.
    jstar, bestend = 0, -1e9
    for j in range(L + 1):
        if dp[m, j] > bestend:
            bestend, jstar = dp[m, j], j
    i, j = m, jstar
    pairs: List[Tuple[int, int]] = []
    aligned = 0
    credit = 0.0
    while i > 0 and j > 0:
        code = mv[i, j]
        if code == 1:  # diagonal
            col = lo + (j - 1)
            pairs.append((i - 1, col))
            aligned += 1
            if tvalid[j - 1] and int(tslice[j - 1]) == int(read_int[i - 1]):
                credit += 1.0
            i -= 1
            j -= 1
        elif code == 4:  # isobaric block: credited, abstains from voting
            a, b = int(ba[i, j]), int(bb[i, j])
            aligned += a
            credit += a
            i -= a
            j -= b
        elif code == 2:  # insertion (read residue dropped)
            i -= 1
        elif code == 3:  # deletion (template column skipped)
            j -= 1
        else:
            break
    if aligned < min_overlap:
        return None
    # pairs accumulate C->N during backtracking; return N->C to match
    # gapped_align (add_mapping consumes them order-independently either way).
    pairs.reverse()
    return pairs, aligned, credit / aligned


# ---------------------------------------------------------------------------
# Scoring / evaluation: local-reanchoring mass-aware identity.
# ---------------------------------------------------------------------------

# Monoisotopic residue masses (I folded onto L; both indistinguishable).
_AA_MONO = {
    "G": 57.02146,
    "A": 71.03711,
    "S": 87.03203,
    "P": 97.05276,
    "V": 99.06841,
    "T": 101.04768,
    "C": 103.00919,
    "L": 113.08406,
    "I": 113.08406,
    "N": 114.04293,
    "D": 115.02694,
    "Q": 128.05858,
    "K": 128.09496,
    "E": 129.04259,
    "M": 131.04049,
    "H": 137.05891,
    "F": 147.06841,
    "R": 156.10111,
    "Y": 163.06333,
    "W": 186.07931,
}


def _anchor_offset(q: str, r: str) -> int:
    """Best fixed-window start of ``q`` in ``r`` (the diagonal the banded
    DP is centred on).

    ``q`` may **overhang** either terminus, so the offset can be negative
    or run past the end. Restricting it to wholly-contained diagonals
    anchors a contig that starts before the reference does (or runs off
    its C-terminus) on a diagonal it does not belong to, and the band is
    far too narrow to recover: the whole contig then scores near zero.
    Offsets are ranked by absolute match count, so a short terminal
    sliver cannot outrank a full-length diagonal, over overlaps of at
    least half the contig (:data:`_ANCHOR_MIN_OVERLAP` residues at
    minimum); ties go to the longer overlap.
    """
    m, n = len(q), len(r)
    if m == 0 or n == 0:
        return 0
    floor = max(1, min(m, n, max(_ANCHOR_MIN_OVERLAP, (m + 1) // 2)))
    best_s, best_m, best_ov = 0, -1, 0
    for s in range(-(m - 1), n):
        lo, hi = max(0, s), min(n, s + m)
        ov = hi - lo
        if ov < floor:
            continue
        mt = sum(1 for j in range(lo, hi) if q[j - s] == r[j])
        if mt > best_m or (mt == best_m and ov > best_ov):
            best_m, best_s, best_ov = mt, s, ov
    return best_s


def _banded_credit(
    q: str, r: str, start: int, kmax: int, band: int, tol: float
) -> float:
    """Credited residues of ``q`` against ``r`` via a banded fitting
    alignment around diagonal ``start`` (see :func:`mass_block_accuracy`).
    ``kmax=1`` → exact-residue matches; ``kmax>1`` → also credit
    equal-mass (isobaric) blocks of up to ``kmax`` residues a side."""
    m, n = len(q), len(r)
    if m == 0 or n == 0:
        return 0.0
    pc = [0.0] * (m + 1)
    for i in range(m):
        pc[i + 1] = pc[i] + _AA_MONO.get(q[i], 0.0)
    pr = [0.0] * (n + 1)
    for j in range(n):
        pr[j + 1] = pr[j] + _AA_MONO.get(r[j], 0.0)
    neg = -1e9
    dp = [[neg] * (n + 1) for _ in range(m + 1)]
    # ``start`` may sit off either end of the reference (an overhanging
    # contig, see :func:`_anchor_offset`); clamp every band so it stays a
    # non-empty range inside [0, n] instead of leaving the row unset,
    # which would strand the DP at -inf and return a nonsense credit. The
    # overhanging residues then consume free insertion steps and simply
    # earn no credit, which is what they deserve.
    seed_lo = min(max(0, start - band), n)
    seed_hi = max(seed_lo, min(n, start + band))
    for j in range(seed_lo, seed_hi + 1):
        dp[0][j] = 0.0
    for i in range(1, m + 1):
        jhi = max(0, min(n, start + i + band))
        jlo = min(max(0, start + i - band), jhi)
        row, prev = dp[i], dp[i - 1]
        for j in range(jlo, jhi + 1):
            best = prev[j]  # consensus insertion
            if j > 0 and row[j - 1] > best:
                best = row[j - 1]  # skip a reference residue
            if j > 0 and prev[j - 1] > neg:  # match / substitution
                v = prev[j - 1] + (1.0 if q[i - 1] == r[j - 1] else 0.0)
                if v > best:
                    best = v
            if kmax > 1:  # isobaric block re-anchor
                for a in range(1, min(i, kmax) + 1):
                    mc = pc[i] - pc[i - a]
                    for b in range(1, min(j, kmax) + 1):
                        if a == 1 and b == 1:
                            continue
                        if dp[i - a][j - b] > neg and (
                            abs(mc - (pr[j] - pr[j - b])) <= tol
                        ):
                            v = dp[i - a][j - b] + a
                            if v > best:
                                best = v
            row[j] = best
    return max(dp[m])


def mass_block_accuracy(
    query: str,
    references,
    kmax: int = 3,
    band: int = 5,
    tol: float = 0.02,
) -> Tuple[float, float]:
    """Local-reanchoring mass-aware identity of a contig vs a reference.

    A banded fitting alignment (band radius ``band`` around the
    fixed-window anchor) credits a query residue when it (a) exactly
    matches the aligned reference residue, or (b) for ``kmax>1``, lies in
    an equal-mass block of ≤``kmax`` residues a side — so isobaric
    tokenisations (Q≡GA, GG≡N, …) count as correct. A diagonal
    match/substitution step re-anchors the frame after a real error
    without a gap, and the band bounds drift so the score cannot
    cherry-pick a subsequence (the failure mode of a naïve cumulative
    metric).

    Unlike a fixed-window identity it absorbs *local* indels, so it does
    not over-penalise an insertion/deletion by misframing the whole tail.

    Parameters
    ----------
    query
        Candidate contig (base residues; I/L folded internally).
    references
        A reference sequence, a list of them, or a name→sequence dict.
    kmax, band, tol
        Max isobaric block length, band radius, mass tolerance (Da).

    Returns
    -------
    (aa_identity, mass_accuracy)
        Both in ``[0, 1]`` over the query length, for the reference giving
        the best AA identity. ``mass_accuracy − aa_identity`` is the
        isobaric-ambiguity share.
    """
    q = query.upper().replace("I", "L")
    if not q:
        return 0.0, 0.0
    if isinstance(references, dict):
        refs = list(references.values())
    elif isinstance(references, str):
        refs = [references]
    else:
        refs = list(references)
    best = None
    for r0 in refs:
        r = str(r0).upper().replace("I", "L")
        if not r:
            continue
        s = _anchor_offset(q, r)
        aa = _banded_credit(q, r, s, 1, band, tol) / len(q)
        ma = _banded_credit(q, r, s, kmax, band, tol) / len(q)
        if best is None or aa > best[0]:
            best = (aa, ma)
    return best if best is not None else (0.0, 0.0)
