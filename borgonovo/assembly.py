"""Reference-free template-bootstrap assembly of first-pass profiles.

Reads first-pass greedy profiles (one ``.npz`` per spectrum file, as
emitted by `borgonovo profile`) and reconstructs the antibody
sequence(s) by **template-guided iterative consensus**, with no target
reference.

Why not a mass-coordinate OLC DAG (the previous design)? Empirically,
on real HTA-protease antibody data every flat placement primitive
collapses: cumulative-mass alignment is brittle (one wrong residue
shifts the whole downstream ladder off-bin and fragments the read),
and all-pairs overlap + union-find tangles distant regions on a single
spurious transitive edge — sequence *and* mass keys both fail this way.
What works is the observation that aligning ~40%-accurate reads to a
*clean* template by substitution-tolerant per-position sequence
alignment and voting per column recovers ~95% accuracy. The only thing
missing reference-free is the clean template, so we bootstrap it:

* **Scaffold** — take the cleanest reads (mass-closure survivors, top-K
  by mean confidence) and grow consensus *templates* progressively: each
  read is aligned (ungapped, substitution-tolerant, sliding) to the
  existing templates via a k-mer candidate prefilter; a good match votes
  in, otherwise it seeds a new template. After a few reads vote, a
  template's consensus is cleaner than any single read, so subsequent
  recruitment is 1x-noise rather than read-to-read 2x-noise.
* **Recruit** — align *all* reads to the fixed clean scaffold and
  confidence-vote into existing columns only (no end-extension, so junk
  cannot balloon a template). Reads spanning framework→CDR anchor on the
  clean framework and deepen the hypervariable columns.
* **Iterate** — re-derive each template's consensus from the votes and
  re-recruit against the improved consensus. The clean scaffold votes
  stay as the base (additive), so recruitment only deepens.

Two consumer paths mirror the previous module's contract:

* :func:`assembly_sequences` — the per-template consensus sequences (one
  candidate antibody contig each), inferred without re-running the model.
* the per-spectrum, per-step prior used by
  :func:`borgonovo.decode.decode_with_priors`: each read's
  placement (template + column span) is recorded during assembly, so a
  second pass can blend the model softmax with the consensus column
  distribution at the matching position.

Alignment runs on **base residues** (modifications stripped, I/L folded
to L — they are mass-isobaric and indistinguishable to the model), while
the per-column vote accumulates the **full vocabulary** softmax so the
consensus doubles as a directly-blendable prior distribution.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger("borgonovo")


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


# ---------------------------------------------------------------------------
# Tunables. The main ones (closure_ppm, prune_frac, gapped, mass_aware)
# are exposed as `borgonovo assemble` CLI flags; the rest are module
# constants tuned here (see CLAUDE.md for the MASS_BAND/band sweeps).
# ---------------------------------------------------------------------------

# Mass-closure ppm for selecting the clean scaffold reads.
DEFAULT_CLOSURE_PPM = 50.0
# Cleanest reads (by mean top-token probability) used to build the
# scaffold. A few thousand is plenty to lay down every framework region
# at depth; the rest are recruited afterwards.
SCAFFOLD_TOPK = 4000
# Minimum aligned identity to add a read to a template.
T_SCAFFOLD = 0.5  # while growing the scaffold (read-vs-young-template)
T_RECRUIT = 0.5  # while recruiting against the clean fixed scaffold
# Minimum overlap (aligned residues) for any placement.
MIN_OVERLAP = 8
# k-mer length for the template candidate prefilter (base residues).
KMER = 5
# Drop templates supported by fewer than this many scaffold reads.
MIN_TEMPLATE_READS = 5
# Recruitment passes (re-align to the improving consensus, re-vote).
RECRUIT_ITERS = 2
# Reads shorter than this (in placeable base residues) are skipped.
MIN_READ_LEN = 8
# A column needs at least this many votes to serve as a decoding prior.
MIN_PRIOR_DEPTH = 2
# Cap each read at this many decoding steps (drift guard).
MAX_PROFILE_LEN = 100
# Band radius (residues) for the optional gapped recruit aligner. Indels
# between a read and the clean scaffold are local and rare, so a narrow
# band around the ungapped anchor offset suffices.
GAP_BAND = 4
# Isobaric tolerance for the optional mass-aware recruit aligner
# (:func:`mass_align`). ``RECRUIT_KMAX`` is the longest equal-mass block
# (residues a side) treated as a match; 2 captures the common single-token
# isobars (Q=GA, N=GG, …) while keeping spurious mass coincidences rare.
RECRUIT_KMAX = 2
RECRUIT_TOL = 0.02
# Band radius for the mass-aware aligner's inner DP. Wider than GAP_BAND:
# on real Herceptin, band 8 recovers pruned LC coverage (86.9→97.2%) and
# lifts pruned identity (0.876→0.881) over band 4 at ~1.7x the cost, by
# letting more drifted reads re-anchor in-frame (see CLAUDE.md benchmark).
MASS_BAND = 8
# Low-complexity read filter: drop a read if one residue exceeds this
# fraction or it contains a homopolymer run this long (casanovo emits
# poly-S/G/A runs when uncertain; they slide-overlap anything).
LOWCPLX_FRAC = 0.55
LOWCPLX_RUN = 5


# ---------------------------------------------------------------------------
# Small helpers.
# ---------------------------------------------------------------------------


def _base_residue(label: str) -> str:
    """Reduce a tokenizer label to its single-letter base residue.

    Modifications are stripped (oxidation, deamidation, carbamidomethyl).
    N-term modifications and stop/pad tokens map to the empty string."""
    if not label:
        return ""
    head = label[0]
    if head.isalpha() and head.isupper():
        return head
    return ""


def _is_low_complexity(seq: str) -> bool:
    """True if ``seq`` is poly-X garbage (one residue dominates or a long
    homopolymer run), which slide-overlaps unrelated reads at any offset."""
    if not seq:
        return True
    counts: Dict[str, int] = {}
    for ch in seq:
        counts[ch] = counts.get(ch, 0) + 1
    if max(counts.values()) / len(seq) > LOWCPLX_FRAC:
        return True
    run = best = 1
    for i in range(1, len(seq)):
        run = run + 1 if seq[i] == seq[i - 1] else 1
        if run > best:
            best = run
    return best >= LOWCPLX_RUN


# ---------------------------------------------------------------------------
# Data containers.
# ---------------------------------------------------------------------------


@dataclass
class Read:
    """One spectrum's first-pass profile, oriented N→C.

    Two cumulative-mass ladders are carried:

    * ``cum_mass`` — **observed** residue masses (PTMs baked in). Used
      only by the mass-closure test, which compares against the
      genuinely-modified precursor.
    * ``cum_mass_canon`` — **canonical** base-residue masses (PTMs
      stripped; see :func:`canonical_token_masses`). Kept for parity and
      diagnostics. Defaults to ``None``, in which case :attr:`ladder`
      falls back to ``cum_mass``.
    """

    profile: np.ndarray  # (L, vocab) softmax probabilities, N→C
    cum_mass: np.ndarray  # (L+1,) observed cumulative residue mass, N→C
    precursor_mass: float  # measured neutral mass for this read
    src: str  # peak_file::scan_id
    cum_mass_canon: Optional[np.ndarray] = None  # (L+1,) canonical, N→C

    @property
    def length(self) -> int:
        return self.profile.shape[0]

    @property
    def ladder(self) -> np.ndarray:
        if self.cum_mass_canon is None:
            return self.cum_mass
        return self.cum_mass_canon


@dataclass
class Assembly:
    """The result of :func:`build_assembly`: a set of consensus templates
    plus the per-spectrum placement needed for prior-biased re-decoding.

    Templates are stored column-wise. ``dist[t]`` is an ``(L_t, V)`` array
    of **summed** vocabulary softmax rows (the vote); its per-column argmax
    is the consensus token and its per-column normalisation is the prior
    distribution. ``depth[t]`` is the per-column read count.

    ``placements`` maps each placed read's ``src`` to
    ``(template_id, c0, c1)``, the N→C template columns of the read's
    N-terminal and C-terminal residues (``c0``/``c1`` may fall outside
    ``[0, L_t)`` when the read overhangs an end — such steps simply get no
    prior).
    """

    dist: List[np.ndarray]  # per template, (L_t, V) summed softmax
    depth: List[np.ndarray]  # per template, (L_t,) int read counts
    vocab: np.ndarray  # (V,) string labels
    token_masses: np.ndarray  # (V,) observed monoisotopic masses
    decoding_order: str  # "C_to_N" or "N_to_C"
    placements: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)

    @property
    def n_templates(self) -> int:
        return len(self.dist)

    def consensus(
        self, tid: int, min_depth_frac: float = 0.0
    ) -> Tuple[str, np.ndarray]:
        """Base-residue consensus string + per-residue confidence (the
        normalised winning-token probability) for template ``tid``.

        ``min_depth_frac`` (0 = off) drops columns whose read depth is
        below this fraction of the template's median nonzero depth — these
        are the low-coverage misframed tails/insertions that drag accuracy
        (empirically +0.05 AA identity / +9pt LC coverage on Herceptin at
        0.4)."""
        d = self.dist[tid]
        if d.shape[0] == 0:
            return "", np.zeros(0, dtype=np.float32)
        tot = d.sum(axis=1)
        toks = d.argmax(axis=1)
        dep = self.depth[tid]
        thr = 1.0
        if min_depth_frac > 0:
            nz = dep[dep > 0]
            if nz.size:
                thr = max(1.0, min_depth_frac * float(np.median(nz)))
        chars: List[str] = []
        conf: List[float] = []
        for col in range(d.shape[0]):
            if dep[col] < thr or tot[col] <= 0:
                continue
            base = _base_residue(str(self.vocab[toks[col]]))
            if not base:
                continue
            chars.append(base)
            conf.append(float(d[col, toks[col]] / tot[col]))
        return "".join(chars), np.array(conf, dtype=np.float32)

    def column_prior(
        self, tid: int, col: int, min_depth: int = MIN_PRIOR_DEPTH
    ) -> Optional[np.ndarray]:
        """Normalised vocabulary distribution at template column ``col``,
        or ``None`` when out of range or too shallow to trust."""
        if tid < 0 or tid >= len(self.dist):
            return None
        d = self.dist[tid]
        if col < 0 or col >= d.shape[0] or self.depth[tid][col] < min_depth:
            return None
        s = d[col].sum()
        if s <= 0:
            return None
        return (d[col] / s).astype(np.float32)


# ---------------------------------------------------------------------------
# Canonical (unmodified) residue masses (closure ladder).
# ---------------------------------------------------------------------------


def canonical_token_masses(
    vocab: Sequence, token_masses: np.ndarray
) -> np.ndarray:
    """Map each token to its **unmodified base-residue** monoisotopic
    mass.

    A residue-level modification (``M[Oxidation]``, ``N[Deamidated]``,
    ``C[Carbamidomethyl]`` when a bare ``C`` exists) is stripped to its
    base-residue mass so PTM-variant reads of the same backbone are not
    forced apart. Tokens with no uppercase base letter (N-term mods, stop,
    pad) keep their observed mass.
    """
    token_masses = np.asarray(token_masses, dtype=np.float64)
    base_mass: Dict[str, float] = {}
    for tok, m in zip(vocab, token_masses):
        s = str(tok)
        if len(s) == 1 and s.isalpha() and s.isupper():
            base_mass[s] = float(m)

    canon = token_masses.copy()
    for k, tok in enumerate(vocab):
        s = str(tok)
        if s and s[0].isalpha() and s[0].isupper():
            canon[k] = base_mass.get(s[0], float(token_masses[k]))
    return canon


# ---------------------------------------------------------------------------
# Loading.
# ---------------------------------------------------------------------------


def build_batch_priors(
    assembly: "Assembly", srcs: Sequence[str], reverse: bool
) -> Tuple[List[Optional[Callable[[int], Optional[np.ndarray]]]], int]:
    """Per-spectrum decoding priors from recorded placements.

    For each ``src`` (``peak_file::scan_id``) return a closure mapping a
    decode step to the consensus-column distribution at the spectrum's
    recorded placement, or ``None`` if the spectrum was not placed. A
    reverse decoder's step ``s`` maps to template column ``c1 - s``
    (anchored at the read's C-terminus, fixed regardless of re-decoded
    length); a forward decoder's to ``c0 + s``. Returns
    ``(priors, n_placed)``.

    Shared by :meth:`BorgonovoRunner.redecode` and
    :meth:`BorgonovoRunner.redecode_profiles` so the two cannot drift.
    """
    priors: List[Optional[Callable[[int], Optional[np.ndarray]]]] = []
    n_placed = 0
    for src in srcs:
        pl = assembly.placements.get(src)
        if pl is None:
            priors.append(None)
            continue
        tid, c0, c1 = pl
        n_placed += 1
        if reverse:
            priors.append(
                lambda step, tid=tid, c1=c1: assembly.column_prior(
                    tid, c1 - step
                )
            )
        else:
            priors.append(
                lambda step, tid=tid, c0=c0: assembly.column_prior(
                    tid, c0 + step
                )
            )
    return priors, n_placed


def load_profiles(npz_paths: Sequence[str]) -> Tuple[List[Read], dict]:
    """Load one or more profile ``.npz`` files into a flat list of
    N→C-oriented :class:`Read` objects.

    All inputs must share the same vocabulary and decoding direction.
    """
    reads: List[Read] = []
    meta: dict = {}
    for path in npz_paths:
        d = np.load(path, allow_pickle=False)
        P = d["profiles_concat"]
        lengths = d["lengths"].astype(np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        vocab = d["vocab_tokens"]
        token_masses = d["token_masses"].astype(np.float64)
        stop_int = int(d["stop_int"])
        order = str(d["decoding_order"])
        peak_files = d["peak_file"]
        scan_ids = d["scan_id"]
        precursor_mass = d["precursor_mass"].astype(np.float64)

        canon_masses = canonical_token_masses(vocab, token_masses)

        if not meta:
            meta = dict(
                vocab=vocab,
                token_masses=token_masses,
                canon_masses=canon_masses,
                stop_int=stop_int,
                decoding_order=order,
            )
        else:
            if not np.array_equal(meta["vocab"], vocab):
                raise ValueError(
                    f"vocab mismatch between profile files (first vs {path})"
                )
            if not np.allclose(meta["token_masses"], token_masses):
                raise ValueError(
                    "token_masses mismatch between profile files "
                    f"(first vs {path})"
                )
            if str(meta["decoding_order"]) != str(order):
                raise ValueError(
                    "decoding_order mismatch between profile files "
                    f"(first vs {path}): {meta['decoding_order']} vs {order}"
                )

        flip = order == "C_to_N"

        for i in range(len(lengths)):
            a, b = offsets[i], offsets[i + 1]
            prof = P[a:b]
            if prof.shape[0] == 0:
                continue
            if flip:
                prof = prof[::-1].copy()
            argmax_tokens = prof.argmax(axis=1)
            step_masses = token_masses[argmax_tokens]
            cum = np.concatenate([[0.0], np.cumsum(step_masses)])
            canon_step = canon_masses[argmax_tokens]
            cum_canon = np.concatenate([[0.0], np.cumsum(canon_step)])
            reads.append(
                Read(
                    profile=prof.astype(np.float32),
                    cum_mass=cum,
                    cum_mass_canon=cum_canon,
                    precursor_mass=float(precursor_mass[i]),
                    src=f"{peak_files[i]}::{scan_ids[i]}",
                )
            )
    return reads, meta


def _read_confidence(read: Read) -> float:
    """Per-read aggregate: sum of top-token probabilities."""
    if read.profile.shape[0] == 0:
        return 0.0
    return float(read.profile.max(axis=1).sum())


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

    lo, hi = -5.0, 60.0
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


@_njit(cache=True)
def _gapped_align_fill(read_int, tslice, gap):
    """Fitting-alignment DP fill for :func:`gapped_align` (numba-jitted when
    available). Returns ``dp`` and the backtrack ``bt`` (0 diag, 1 ins,
    2 del); the caller backtracks."""
    m = read_int.shape[0]
    L = tslice.shape[0]
    dp = np.zeros((m + 1, L + 1))
    bt = np.zeros((m + 1, L + 1), np.int8)
    for i in range(1, m + 1):
        dp[i, 0] = dp[i - 1, 0] + gap
        bt[i, 0] = 1
        ri = read_int[i - 1]
        for j in range(1, L + 1):
            tc = tslice[j - 1]
            sc = 1.0 if (tc >= 0 and tc == ri) else 0.0
            diag = dp[i - 1, j - 1] + sc
            up = dp[i - 1, j] + gap
            left = dp[i, j - 1] + gap
            best = diag
            b = 0
            if up > best:
                best = up
                b = 1
            if left > best:
                best = left
                b = 2
            dp[i, j] = best
            bt[i, j] = b
    return dp, bt


def gapped_align(cons_int, read_int, anchor, band, min_overlap):
    """Banded fitting alignment of a read onto a template consensus,
    around the ungapped ``anchor`` offset (template column of read[0]),
    allowing internal indels within ``band`` residues.

    Unlike :func:`best_align` this absorbs an insertion/deletion (e.g. a
    near-isobaric GG↔N or a homopolymer length slip) instead of
    frame-shifting the rest of the read. Returns
    ``(pairs, overlap, identity)`` where ``pairs`` is a list of
    ``(read_idx, template_col)`` for the aligned (match/mismatch)
    positions — insertions/deletions are not voted — or ``None`` if the
    overlap is below ``min_overlap``.
    """
    m = read_int.size
    n = cons_int.size
    if m == 0 or n == 0:
        return None
    lo = max(0, anchor - band)
    hi = min(n, anchor + m + band)
    if hi - lo < 1:
        return None
    tslice = cons_int[lo:hi]
    gap = -1.0
    # NB: the inner DP spans the full anchor-band slice (not re-banded per
    # row like mass_align's), so it absorbs larger drift but is looser and
    # costlier — the source of gapped's higher recall yet lower precision.
    dp, bt = _gapped_align_fill(
        np.ascontiguousarray(read_int), np.ascontiguousarray(tslice), gap
    )
    j = int(np.argmax(dp[m, :]))  # read fully consumed, free end on template
    i = m
    pairs = []
    matches = 0
    while i > 0 and j > 0:
        b = bt[i, j]
        if b == 0:
            col = lo + (j - 1)
            pairs.append((i - 1, col))
            if tslice[j - 1] >= 0 and tslice[j - 1] == read_int[i - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif b == 1:
            i -= 1  # insertion in read (no template column)
        else:
            j -= 1  # deletion (template column skipped)
    overlap = len(pairs)
    if overlap < min_overlap:
        return None
    # pairs accumulate C->N during backtracking; return N->C to match
    # mass_align (add_mapping consumes them order-independently either way).
    pairs.reverse()
    return pairs, overlap, matches / overlap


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
    aa_mass,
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
    tmass = np.where(tvalid, aa_mass[np.clip(tslice, 0, None)], 0.0)
    rpc = np.concatenate([[0.0], np.cumsum(aa_mass[read_int])])
    tpc = np.concatenate([[0.0], np.cumsum(tmass)])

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
    DP is centred on). 0 if ``q`` is longer than ``r``."""
    m, n = len(q), len(r)
    if m > n:
        return 0
    best_s, best_m = 0, -1
    for s in range(n - m + 1):
        mt = sum(1 for k in range(m) if q[k] == r[s + k])
        if mt > best_m:
            best_m, best_s = mt, s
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
    for j in range(max(0, start - band), min(n, start + band) + 1):
        dp[0][j] = 0.0
    for i in range(1, m + 1):
        jlo = max(0, start + i - band)
        jhi = min(n, start + i + band)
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


# ---------------------------------------------------------------------------
# Template store (mutable during build).
# ---------------------------------------------------------------------------


class _TemplateStore:
    """Growable consensus templates voting full-vocabulary softmax rows,
    indexed by base-residue k-mers for candidate lookup."""

    def __init__(self, vocab: np.ndarray):
        self.vocab = vocab
        self.V = len(vocab)
        # base residue per token, I→L folded, '' for non-residues.
        base = [_base_residue(str(v)) for v in vocab]
        base = ["L" if b == "I" else b for b in base]
        self._alpha = sorted({b for b in base if b})
        self._a2i = {c: i for i, c in enumerate(self._alpha)}
        # token -> base-residue int (or -1).
        self.tok2base = np.array(
            [self._a2i.get(b, -1) for b in base], dtype=np.int16
        )
        self.cols: List[List[np.ndarray]] = []  # per template, per col (V,)
        self.depth: List[List[int]] = []
        self.cons: List[np.ndarray] = []  # per template base-int consensus
        self.nread: List[int] = []
        self.kindex: Dict[str, set] = defaultdict(set)
        self.gapped: bool = False  # use gapped recruit alignment
        self.mass_aware: bool = False  # use isobaric-aware recruit alignment
        # Monoisotopic mass per base-residue int (I→L already folded), for
        # the mass-aware recruit aligner's equal-mass block move.
        self.aa_mass = np.array(
            [_AA_MONO.get(c, 0.0) for c in self._alpha], dtype=np.float64
        )

    # -- read encoding ------------------------------------------------------

    def encode_read(
        self, read: Read
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return ``(base_int, profile_rows)`` for the read's placeable
        residues, or ``None`` if too short / low-complexity."""
        toks = read.profile.argmax(axis=1)
        bint = self.tok2base[toks]
        mask = bint >= 0
        if mask.sum() < MIN_READ_LEN:
            return None
        bint = bint[mask].astype(np.int16)
        seq = "".join(self._alpha[i] for i in bint)
        if _is_low_complexity(seq):
            return None
        return bint, read.profile[mask].astype(np.float64)

    # -- consensus / index --------------------------------------------------

    def _consensus(self, tid: int) -> np.ndarray:
        out = np.full(len(self.cols[tid]), -1, dtype=np.int16)
        for c, vec in enumerate(self.cols[tid]):
            if self.depth[tid][c] > 0:
                out[c] = self.tok2base[int(vec.argmax())]
        return out

    def _cons_str(self, ci: np.ndarray) -> str:
        return "".join(self._alpha[c] if c >= 0 else "." for c in ci)

    def reindex(self, tid: int) -> None:
        s = self._cons_str(self.cons[tid])
        for p in range(len(s) - KMER + 1):
            km = s[p : p + KMER]
            if "." not in km:
                self.kindex[km].add(tid)

    def deindex(self, tid: int) -> None:
        s = self._cons_str(self.cons[tid])
        for p in range(len(s) - KMER + 1):
            self.kindex[s[p : p + KMER]].discard(tid)

    def candidates(self, bint: np.ndarray) -> set:
        s = "".join(self._alpha[i] for i in bint)
        out: set = set()
        for p in range(len(s) - KMER + 1):
            out.update(self.kindex.get(s[p : p + KMER], ()))
        return out

    def refresh_consensus_and_index(self) -> None:
        self.kindex = defaultdict(set)
        for tid in range(len(self.cols)):
            self.cons[tid] = self._consensus(tid)
            self.reindex(tid)

    def refresh_index(self) -> None:
        """Rebuild the k-mer index from the current ``self.cons`` (the
        alignment target) without overwriting it from the votes."""
        self.kindex = defaultdict(set)
        for tid in range(len(self.cols)):
            self.reindex(tid)

    # -- mutation -----------------------------------------------------------

    def new_template(self, bint: np.ndarray, prows: np.ndarray) -> int:
        tid = len(self.cols)
        self.cols.append([prows[i].copy() for i in range(len(bint))])
        self.depth.append([1] * len(bint))
        self.nread.append(1)
        self.cons.append(bint.copy())
        self.reindex(tid)
        return tid

    def add(
        self,
        tid: int,
        off: int,
        bint: np.ndarray,
        prows: np.ndarray,
        allow_extend: bool = True,
        touch: bool = True,
    ) -> Tuple[int, int]:
        """Vote a read into template ``tid`` at column ``off``. Returns the
        (c0, c1) N→C column span of the read (before clipping)."""
        if touch and allow_extend:
            self.deindex(tid)
        cols = self.cols[tid]
        depth = self.depth[tid]
        if allow_extend:
            if off < 0:
                pre = -off
                cols[:0] = [np.zeros(self.V) for _ in range(pre)]
                depth[:0] = [0] * pre
                off = 0
            need = off + len(bint) - len(cols)
            if need > 0:
                cols.extend(np.zeros(self.V) for _ in range(need))
                depth.extend([0] * need)
        c0, c1 = off, off + len(bint) - 1
        for i in range(len(bint)):
            col = off + i
            if col < 0 or col >= len(cols):
                continue
            cols[col] += prows[i]
            depth[col] += 1
        self.nread[tid] += 1
        if touch:
            self.cons[tid] = self._consensus(tid)
            if allow_extend:
                self.reindex(tid)
        return c0, c1

    def add_mapping(
        self,
        tid: int,
        pairs: List[Tuple[int, int]],
        prows: np.ndarray,
        touch: bool = True,
    ) -> Tuple[int, int]:
        """Vote a read into template ``tid`` using an explicit gapped
        alignment (list of ``(read_idx, template_col)`` pairs). Columns are
        never created (no-extension); insertions/deletions are not voted."""
        cols = self.cols[tid]
        depth = self.depth[tid]
        used = []
        for ri, col in pairs:
            if 0 <= col < len(cols):
                cols[col] += prows[ri]
                depth[col] += 1
                used.append(col)
        self.nread[tid] += 1
        if touch:
            self.cons[tid] = self._consensus(tid)
        return (min(used), max(used)) if used else (0, 0)

    def place(
        self,
        bint: np.ndarray,
        prows: np.ndarray,
        thresh: float,
        allow_new: bool,
        allow_extend: bool = True,
        touch: bool = True,
    ) -> Optional[Tuple[int, int, int]]:
        """Align to the best candidate template and vote in (or seed a new
        template). Returns ``(tid, c0, c1)`` or ``None``.

        When ``self.gapped`` or ``self.mass_aware`` is set (recruit phase),
        the best ungapped anchor is refined by a banded alignment so a read
        with an indel — or, for ``mass_aware``, an isobaric tokenisation
        difference — votes its mass-correct residues in-frame instead of
        frame-shifting; voting is column-mapped and never extends."""
        if self.mass_aware or self.gapped:
            best = None  # (tid, pairs, identity)
            for tid in self.candidates(bint):
                ung = best_align(self.cons[tid], bint, MIN_OVERLAP)
                if ung is None:
                    continue
                if self.mass_aware:
                    g = mass_align(
                        self.cons[tid],
                        bint,
                        ung[0],
                        MASS_BAND,
                        MIN_OVERLAP,
                        self.aa_mass,
                    )
                else:
                    g = gapped_align(
                        self.cons[tid], bint, ung[0], GAP_BAND, MIN_OVERLAP
                    )
                if g is None:
                    continue
                pairs, _ovl, idn = g
                if best is None or idn > best[2]:
                    best = (tid, pairs, idn)
            if best is not None and best[2] >= thresh:
                c0, c1 = self.add_mapping(best[0], best[1], prows, touch=touch)
                return best[0], c0, c1
            if allow_new:
                tid = self.new_template(bint, prows)
                return tid, 0, len(bint) - 1
            return None

        best = (-1, 0, -1.0)
        for tid in self.candidates(bint):
            r = best_align(self.cons[tid], bint, MIN_OVERLAP)
            if r and r[1] > best[2]:
                best = (tid, r[0], r[1])
        if best[0] >= 0 and best[2] >= thresh:
            c0, c1 = self.add(
                best[0],
                best[1],
                bint,
                prows,
                allow_extend=allow_extend,
                touch=touch,
            )
            return best[0], c0, c1
        if allow_new:
            tid = self.new_template(bint, prows)
            return tid, 0, len(bint) - 1
        return None


# ---------------------------------------------------------------------------
# Assembly driver.
# ---------------------------------------------------------------------------


def build_assembly(
    reads: List[Read],
    meta: dict,
    *,
    closure_ppm: Optional[float] = DEFAULT_CLOSURE_PPM,
    scaffold_topk: int = SCAFFOLD_TOPK,
    t_scaffold: float = T_SCAFFOLD,
    t_recruit: float = T_RECRUIT,
    min_template_reads: int = MIN_TEMPLATE_READS,
    iters: int = RECRUIT_ITERS,
    gapped: bool = False,
    mass_aware: bool = False,
) -> Assembly:
    """Build consensus templates by template-guided iterative bootstrap.

    See the module docstring for the algorithm. ``closure_ppm`` selects
    the clean scaffold reads (``None`` disables and seeds the scaffold
    from all reads, sorted by confidence); all reads are recruited
    regardless. ``gapped`` switches the recruit phase to banded gapped
    alignment (the scaffold stays ungapped), so reads with an indel vote
    their mass-correct residues in-frame instead of frame-shifting.
    ``mass_aware`` instead switches the recruit phase to the isobaric-aware
    banded aligner (:func:`mass_align`): reads that tokenised a residue
    differently from the template (Q vs GA, …) stay in-frame and abstain at
    the ambiguous column rather than frame-shift or mis-vote it. It takes
    precedence over ``gapped``. Returns an :class:`Assembly`.
    """
    vocab = meta["vocab"]
    token_masses = np.asarray(meta["token_masses"], dtype=np.float64)
    order = str(meta.get("decoding_order", "C_to_N"))
    empty = Assembly(
        dist=[],
        depth=[],
        vocab=vocab,
        token_masses=token_masses,
        decoding_order=order,
    )
    reads = [r for r in reads if r.length <= MAX_PROFILE_LEN]
    if not reads:
        return empty

    store = _TemplateStore(vocab)

    # Encode every read once; remember which are scaffold-eligible (clean).
    clean_src: set = set()
    if closure_ppm is not None and closure_ppm > 0:
        kept, _dropped, _off = filter_by_closure(reads, closure_ppm)
        clean_src = {r.src for r in kept}

    encoded: List[Tuple[str, np.ndarray, np.ndarray, bool, float]] = []
    for r in reads:
        enc = store.encode_read(r)
        if enc is None:
            continue
        bint, prows = enc
        conf = float(prows.max(axis=1).mean())
        encoded.append((r.src, bint, prows, r.src in clean_src, conf))
    if not encoded:
        return empty
    logger.info(
        "Assembling %d usable reads (%d closure-clean) into templates",
        len(encoded),
        sum(1 for e in encoded if e[3]),
    )

    # -- scaffold: progressive consensus from the cleanest reads ----------
    scaffold_pool = [e for e in encoded if e[3]] or encoded
    scaffold_pool = sorted(scaffold_pool, key=lambda e: -e[4])[:scaffold_topk]
    for _src, bint, prows, _clean, _conf in scaffold_pool:
        store.place(bint, prows, t_scaffold, allow_new=True)

    keep = [
        t
        for t in range(len(store.cols))
        if store.nread[t] >= min_template_reads
    ]
    if not keep:
        logger.warning("Scaffold produced no template above support floor")
        return empty
    keep.sort(key=lambda t: -store.nread[t])
    scaffold = _TemplateStore(vocab)
    for t in keep:
        scaffold.cols.append([c.copy() for c in store.cols[t]])
        scaffold.depth.append(list(store.depth[t]))
        scaffold.nread.append(store.nread[t])
        scaffold.cons.append(store.cons[t].copy())
    scaffold.refresh_consensus_and_index()
    logger.info(
        "Scaffold: %d templates (>=%d reads) from %d candidates",
        len(scaffold.cols),
        min_template_reads,
        len(store.cols),
    )

    # -- recruit: additive votes onto the fixed clean scaffold ------------
    base_cols = [[c.copy() for c in t] for t in scaffold.cols]
    base_depth = [list(d) for d in scaffold.depth]
    base_nread = list(scaffold.nread)
    align_cons = [c.copy() for c in scaffold.cons]
    placements: Dict[str, Tuple[int, int, int]] = {}
    iters = max(1, iters)
    scaffold.gapped = gapped  # gapped recruit (scaffold stayed ungapped)
    scaffold.mass_aware = mass_aware  # isobaric-aware recruit (precedence)
    for it in range(iters):
        scaffold.cols = [[c.copy() for c in t] for t in base_cols]
        scaffold.depth = [list(d) for d in base_depth]
        scaffold.nread = list(base_nread)
        scaffold.cons = [c.copy() for c in align_cons]
        scaffold.refresh_index()
        record = it == iters - 1
        n_placed = 0
        for src, bint, prows, _clean, _conf in encoded:
            res = scaffold.place(
                bint,
                prows,
                t_recruit,
                allow_new=False,
                allow_extend=False,
                touch=False,
            )
            if res is not None:
                n_placed += 1
                if record:
                    placements[src] = res
        scaffold.refresh_consensus_and_index()
        align_cons = [c.copy() for c in scaffold.cons]
        logger.info(
            "Recruit iter %d: %d/%d reads voted", it, n_placed, len(encoded)
        )

    dist = [
        (
            np.stack(t).astype(np.float32)
            if t
            else np.zeros((0, store.V), dtype=np.float32)
        )
        for t in scaffold.cols
    ]
    depth = [np.asarray(d, dtype=np.int32) for d in scaffold.depth]
    return Assembly(
        dist=dist,
        depth=depth,
        vocab=vocab,
        token_masses=token_masses,
        decoding_order=order,
        placements=placements,
    )


# ---------------------------------------------------------------------------
# Read-out.
# ---------------------------------------------------------------------------


def assembly_sequences(
    assembly: Assembly,
    min_length: int = MIN_OVERLAP,
    min_depth_frac: float = 0.0,
) -> List[Tuple[str, np.ndarray]]:
    """Per-template consensus sequences, longest first.

    Returns a list of ``(sequence, per_residue_confidence)`` — each a
    candidate antibody contig inferred without re-running the model.
    ``min_depth_frac`` (0 = off) prunes low-depth misframed columns; see
    :meth:`Assembly.consensus`.
    """
    out: List[Tuple[str, np.ndarray]] = []
    for tid in range(assembly.n_templates):
        seq, conf = assembly.consensus(tid, min_depth_frac=min_depth_frac)
        if len(seq) >= min_length:
            out.append((seq, conf))
    out.sort(key=lambda sc: -len(sc[0]))
    return out


# ---------------------------------------------------------------------------
# Serialization.
# ---------------------------------------------------------------------------


def save_assembly(assembly: Assembly, path: str) -> None:
    """Write an :class:`Assembly` to a ``.npz`` file.

    Templates are stored as concatenated column arrays with per-template
    lengths (variable length); placements as parallel src/template/column
    arrays.
    """
    lengths = np.array([d.shape[0] for d in assembly.dist], dtype=np.int64)
    if assembly.dist:
        dist_concat = np.concatenate(
            [
                (
                    d
                    if d.shape[0]
                    else np.zeros((0, assembly.token_masses.size), np.float32)
                )
                for d in assembly.dist
            ],
            axis=0,
        ).astype(np.float32)
        depth_concat = np.concatenate([d for d in assembly.depth]).astype(
            np.int32
        )
    else:
        dist_concat = np.zeros(
            (0, assembly.token_masses.size), dtype=np.float32
        )
        depth_concat = np.zeros(0, dtype=np.int32)

    srcs = list(assembly.placements.keys())
    place_tid = np.array(
        [assembly.placements[s][0] for s in srcs], dtype=np.int64
    )
    place_c0 = np.array(
        [assembly.placements[s][1] for s in srcs], dtype=np.int64
    )
    place_c1 = np.array(
        [assembly.placements[s][2] for s in srcs], dtype=np.int64
    )
    np.savez_compressed(
        path,
        tmpl_lengths=lengths,
        dist_concat=dist_concat,
        depth_concat=depth_concat,
        vocab_tokens=assembly.vocab,
        token_masses=assembly.token_masses,
        decoding_order=str(assembly.decoding_order),
        place_src=np.array(srcs),
        place_tid=place_tid,
        place_c0=place_c0,
        place_c1=place_c1,
    )


def load_assembly(path: str) -> Assembly:
    """Inverse of :func:`save_assembly`."""
    d = np.load(path, allow_pickle=True)
    lengths = d["tmpl_lengths"].astype(np.int64)
    dist_concat = d["dist_concat"]
    depth_concat = d["depth_concat"]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    dist: List[np.ndarray] = []
    depth: List[np.ndarray] = []
    for t in range(len(lengths)):
        a, b = int(offsets[t]), int(offsets[t + 1])
        dist.append(dist_concat[a:b].astype(np.float32))
        depth.append(depth_concat[a:b].astype(np.int32))
    placements: Dict[str, Tuple[int, int, int]] = {}
    for s, ti, c0, c1 in zip(
        d["place_src"], d["place_tid"], d["place_c0"], d["place_c1"]
    ):
        placements[str(s)] = (int(ti), int(c0), int(c1))
    return Assembly(
        dist=dist,
        depth=depth,
        vocab=d["vocab_tokens"],
        token_masses=d["token_masses"].astype(np.float64),
        decoding_order=str(d["decoding_order"]),
        placements=placements,
    )
