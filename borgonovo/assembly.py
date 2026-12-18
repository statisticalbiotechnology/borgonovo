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

* **Scaffold** — take the cleanest reads (mass-closure survivors, top-K by
  cross-protease k-mer support, then mean confidence) and grow consensus
  *templates* progressively: each read is aligned (ungapped, substitution-
  tolerant, sliding) to the existing templates via a k-mer candidate prefilter;
  a good match votes in, otherwise it seeds a new template. After a few reads
  vote, a template's consensus is cleaner than any single read, so subsequent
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
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# The pieces this module is built from. They used to live here, and are
# re-exported so that ``from borgonovo.assembly import load_profiles`` (and
# every other former name) keeps working.
from .alignment import *  # noqa: F401,F403
from .alignment import RECRUIT_KMAX, _AA_MONO, best_align, mass_align
from .profiles import *  # noqa: F401,F403
from .profiles import (
    MIN_OVERLAP,
    Assembly,
    Read,
    _base_residue,
    _is_low_complexity,
    assembly_sequences,
    load_profiles,
    save_assembly,
    write_contigs_fasta,
)
from .scaffold import *  # noqa: F401,F403
from .scaffold import (
    SUPPORT_KMER,
    _peak_stem,
    cross_protease_support,
    filter_by_closure,
    infer_protease,
    load_protease_map,
    peptide_repeats,
)

logger = logging.getLogger("borgonovo")

# ---------------------------------------------------------------------------
# Tunables. The main ones (closure_ppm, prune_frac, gapped, mass_aware)
# are exposed as `borgonovo assemble` CLI flags; the rest are module
# constants tuned here (see CLAUDE.md for the MASS_BAND/band sweeps).
# ---------------------------------------------------------------------------

# Mass-closure ppm for selecting the clean scaffold reads.
DEFAULT_CLOSURE_PPM = 50.0
# Cleanest reads (closure survivors, ranked per ``scaffold_rank``) used to
# build the scaffold. A few thousand is plenty to lay down every framework
# region at depth; the rest are recruited afterwards.
SCAFFOLD_TOPK = 4000
SCAFFOLD_RANKS = ("cross-protease", "confidence")
# Minimum aligned identity to add a read to a template.
T_SCAFFOLD = 0.5  # while growing the scaffold (read-vs-young-template)
T_RECRUIT = 0.5  # while recruiting against the clean fixed scaffold
# k-mer length for the template candidate prefilter (base residues).
KMER = 5
# Drop templates supported by fewer than this many scaffold reads.
MIN_TEMPLATE_READS = 5
# Recruitment passes (re-align to the improving consensus, re-vote).
RECRUIT_ITERS = 2
# Reads shorter than this (in placeable base residues) are skipped.
MIN_READ_LEN = 8
# Cap each read at this many decoding steps (drift guard).
MAX_PROFILE_LEN = 100
# Band radius (residues) for the optional gapped recruit aligner. Indels
# between a read and the clean scaffold are local and rare, so a narrow
# band around the ungapped anchor offset suffices.
GAP_BAND = 4
# Band radius for the mass-aware aligner's inner DP. Wider than GAP_BAND:
# on real Herceptin, band 8 recovers pruned LC coverage (86.9→97.2%) and
# lifts pruned identity (0.876→0.881) over band 4 at ~1.7x the cost, by
# letting more drifted reads re-anchor in-frame (see CLAUDE.md benchmark).
MASS_BAND = 8

# -- Read trust tiers (charge/length-weighted consensus voting) -------------
# Not every read deserves an equal vote. Highly charged and/or long
# precursors are decoded far less accurately (on the 7-protein panel the
# z>=5 spectra are ~11% of the reads but ~25% of all column votes, because
# they are ~2.7x longer), yet the plain summed-softmax vote counts each of
# their residues exactly like a residue from a clean 2+ tryptic-length read.
# A read is assigned to the *untrusted* tier when its charge exceeds
# ``trust_max_charge`` and/or its length exceeds ``trust_max_length``, and
# its votes are then scaled by a weight <= 1 (see
# :meth:`_TemplateStore.hi_weight_for`). ``None``/``0`` disables a criterion;
# ``trust_weight = 1`` disables the whole mechanism (the historical
# behaviour, still the default).
TRUST_WEIGHT = 1.0
# Trusted depth scale of the *adaptive* mode: at a column with ``d`` trusted
# votes the untrusted tier is scaled by w + (1-w)*exp(-d/tau), i.e. full
# trust where no conventional read reaches (coverage is never sacrificed)
# decaying to the floor ``w`` once the column is carried by conventional
# reads. tau ~ 8 puts the half-way point at ~5 trusted votes.
TRUST_TAU = 8.0


# ---------------------------------------------------------------------------
# Template store (mutable during build).
# ---------------------------------------------------------------------------


class _TemplateStore:
    """Growable consensus templates voting full-vocabulary softmax rows,
    indexed by base-residue k-mers for candidate lookup.

    Votes are accumulated in **two tiers**: ``cols`` holds the trusted
    (conventional-spectrum) votes and ``cols_hi`` the untrusted ones (long
    and/or highly charged precursors — see :data:`TRUST_WEIGHT`). Every
    consensus read-out combines them as ``cols + w * cols_hi`` with a
    per-column ``w`` from :meth:`hi_weight_for`, so an untrusted read can
    still *carry* a column no conventional read reaches (coverage) without
    out-voting conventional reads where they exist (accuracy). With
    ``trust_weight = 1`` the two tiers are simply summed, which is exactly
    the historical single-tier behaviour.
    """

    def __init__(
        self,
        vocab: np.ndarray,
        trust_weight: float = TRUST_WEIGHT,
        trust_mode: str = "adaptive",
        trust_tau: float = TRUST_TAU,
    ):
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
        self.cols_hi: List[List[np.ndarray]] = []  # untrusted-tier votes
        self.depth_hi: List[List[int]] = []
        self.cons: List[np.ndarray] = []  # per template base-int consensus
        self.nread: List[int] = []
        self.kindex: Dict[str, set] = defaultdict(set)
        self.gapped: bool = False  # use gapped recruit alignment
        self.mass_aware: bool = False  # use isobaric-aware recruit alignment
        self.trust_weight = float(trust_weight)
        self.trust_mode = str(trust_mode)
        self.trust_tau = float(trust_tau)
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

    # -- tier combination ---------------------------------------------------

    def hi_weight_for(self, depth_lo):
        """Vote weight of the untrusted tier at a column already carrying
        ``depth_lo`` trusted votes (scalar or array in, same shape out).

        ``fixed`` mode ignores the trusted depth (a flat discount);
        ``adaptive`` starts at 1.0 where no conventional read reaches the
        column and decays towards the ``trust_weight`` floor as trusted
        votes accumulate — "down-vote the unconventional spectra *when
        conventional ones are available*"."""
        w = self.trust_weight
        if w >= 1.0:
            return 1.0
        if self.trust_mode == "fixed":
            return w
        d = np.asarray(depth_lo, dtype=np.float64)
        out = w + (1.0 - w) * np.exp(-d / self.trust_tau)
        return float(out) if out.ndim == 0 else out

    def combined_col(self, tid: int, c: int) -> np.ndarray:
        """Tier-combined vote vector of one column."""
        lo = self.cols[tid][c]
        dh = self.depth_hi[tid][c]
        if dh <= 0:
            return lo
        return (
            lo + self.hi_weight_for(self.depth[tid][c]) * self.cols_hi[tid][c]
        )

    def eff_depth(self, tid: int, c: int) -> float:
        """Tier-combined (effective) read depth of one column."""
        dh = self.depth_hi[tid][c]
        if dh <= 0:
            return float(self.depth[tid][c])
        return float(
            self.depth[tid][c] + self.hi_weight_for(self.depth[tid][c]) * dh
        )

    # -- consensus / index --------------------------------------------------

    def _consensus(self, tid: int) -> np.ndarray:
        out = np.full(len(self.cols[tid]), -1, dtype=np.int16)
        for c in range(len(self.cols[tid])):
            if self.depth[tid][c] > 0 or self.depth_hi[tid][c] > 0:
                out[c] = self.tok2base[int(self.combined_col(tid, c).argmax())]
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

    def new_template(
        self, bint: np.ndarray, prows: np.ndarray, untrusted: bool = False
    ) -> int:
        tid = len(self.cols)
        n = len(bint)
        rows = [prows[i].copy() for i in range(n)]
        zeros = [np.zeros(self.V) for _ in range(n)]
        self.cols.append(zeros if untrusted else rows)
        self.cols_hi.append(rows if untrusted else zeros)
        self.depth.append([0 if untrusted else 1] * n)
        self.depth_hi.append([1 if untrusted else 0] * n)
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
        untrusted: bool = False,
    ) -> Tuple[int, int]:
        """Vote a read into template ``tid`` at column ``off``. Returns the
        (c0, c1) N→C column span of the read (before clipping)."""
        if touch and allow_extend:
            self.deindex(tid)
        cols = self.cols_hi[tid] if untrusted else self.cols[tid]
        depth = self.depth_hi[tid] if untrusted else self.depth[tid]
        if allow_extend:
            if off < 0:
                pre = -off
                for lst in (self.cols[tid], self.cols_hi[tid]):
                    lst[:0] = [np.zeros(self.V) for _ in range(pre)]
                for lst in (self.depth[tid], self.depth_hi[tid]):
                    lst[:0] = [0] * pre
                off = 0
            need = off + len(bint) - len(cols)
            if need > 0:
                for lst in (self.cols[tid], self.cols_hi[tid]):
                    lst.extend(np.zeros(self.V) for _ in range(need))
                for lst in (self.depth[tid], self.depth_hi[tid]):
                    lst.extend([0] * need)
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
        untrusted: bool = False,
    ) -> Tuple[int, int]:
        """Vote a read into template ``tid`` using an explicit gapped
        alignment (list of ``(read_idx, template_col)`` pairs). Columns are
        never created (no-extension); insertions/deletions are not voted."""
        cols = self.cols_hi[tid] if untrusted else self.cols[tid]
        depth = self.depth_hi[tid] if untrusted else self.depth[tid]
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
        untrusted: bool = False,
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
            # gapped == mass-aware with the isobaric block disabled (kmax=1);
            # one banded aligner now serves both, at their respective bands.
            if self.mass_aware:
                band, kmax = MASS_BAND, RECRUIT_KMAX
            else:
                band, kmax = GAP_BAND, 1
            for tid in sorted(self.candidates(bint)):  # stable tie-breaking
                ung = best_align(self.cons[tid], bint, MIN_OVERLAP)
                if ung is None:
                    continue
                g = mass_align(
                    self.cons[tid],
                    bint,
                    ung[0],
                    band,
                    MIN_OVERLAP,
                    self.aa_mass,
                    kmax=kmax,
                )
                if g is None:
                    continue
                pairs, _ovl, idn = g
                if best is None or idn > best[2]:
                    best = (tid, pairs, idn)
            if best is not None and best[2] >= thresh:
                c0, c1 = self.add_mapping(
                    best[0], best[1], prows, touch=touch, untrusted=untrusted
                )
                return best[0], c0, c1
            if allow_new:
                tid = self.new_template(bint, prows, untrusted=untrusted)
                return tid, 0, len(bint) - 1
            return None

        best = (-1, 0, -1.0)
        for tid in sorted(self.candidates(bint)):  # stable tie-breaking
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
                untrusted=untrusted,
            )
            return best[0], c0, c1
        if allow_new:
            tid = self.new_template(bint, prows, untrusted=untrusted)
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
    trust_max_charge: Optional[int] = None,
    trust_max_length: Optional[int] = None,
    trust_length_pct: Optional[float] = None,
    trust_weight: float = TRUST_WEIGHT,
    trust_mode: str = "adaptive",
    trust_tau: float = TRUST_TAU,
    trust_scaffold: str = "all",
    t_recruit_untrusted: Optional[float] = None,
    scaffold_rank: str = "cross-protease",
    protease_map: Optional[Mapping[str, str]] = None,
    scaffold_min_repeats: int = 1,
) -> Assembly:
    """Build consensus templates by template-guided iterative bootstrap.

    See the module docstring for the algorithm. ``closure_ppm`` selects the
    clean scaffold reads (``None`` disables and seeds the scaffold from all
    reads); all reads are recruited regardless. The ``scaffold_topk`` reads
    that found the scaffold are the best of those by ``scaffold_rank`` (it
    picks them; they are still placed most-confident first):
    ``"cross-protease"`` (default) ranks by :func:`cross_protease_support`,
    ties broken by confidence, and ``"confidence"`` by mean top-token
    probability alone (the behaviour before the ranking was introduced). A
    read's protease is looked up in ``protease_map`` (peak-file stem ->
    protease, see :func:`load_protease_map`) or, without one, taken from its
    file name by :func:`infer_protease`. With a single protease there is
    nothing to cross-check against and the ranking falls back to confidence.
    ``gapped`` switches the recruit phase to banded gapped alignment (the
    scaffold stays ungapped), so reads with an indel vote their mass-correct
    residues in-frame instead of frame-shifting. ``mass_aware`` instead
    switches the recruit phase to the isobaric-aware banded aligner
    (:func:`mass_align`): reads that tokenised a residue differently from the
    template (Q vs GA, …) stay in-frame and abstain at the ambiguous column
    rather than frame-shift or mis-vote it. It takes precedence over
    ``gapped``. Returns an :class:`Assembly`.

    **Repeated peptides.** A peptide that several reads of one protease
    decode identically is far more often right than one decoded once
    (:func:`peptide_repeats`). ``scaffold_min_repeats=N`` admits to the
    scaffold only reads of peptides seen at least ``N`` times: a precision
    dial, since each step up buys identity and costs the coverage of
    regions that only yield rare peptides (combine with ``closure_ppm=None``
    to select on repetition alone). Off (1) by default.

    **Read trust tiers.** A read is *untrusted* when its precursor charge
    exceeds ``trust_max_charge`` and/or its decoded length exceeds
    ``trust_max_length`` (either criterion alone suffices; ``None`` disables
    that criterion). Untrusted reads vote with weight ``trust_weight`` — in
    ``"adaptive"`` mode softened to ``w + (1-w)*exp(-d/trust_tau)`` at a
    column with ``d`` trusted votes, so they carry full weight exactly where
    no conventional read reaches (coverage) and are discounted where
    conventional reads are available (accuracy). ``trust_weight = 1``
    (default) is the historical unweighted behaviour.
    ``trust_scaffold`` controls who may *seed/extend* templates:
    ``"all"`` (default), ``"low-first"`` (trusted reads lay the scaffold
    down first, untrusted ones may then extend it), ``"low-seed"``
    (untrusted reads may extend a trusted template but never start one) or
    ``"low-only"`` (untrusted reads only recruit into the finished
    scaffold). This is the knob that matters: on the 7-protein panel the
    accuracy cost of long reads comes almost entirely from the templates
    they *found*, not from the votes they cast.
    ``t_recruit_untrusted`` optionally raises the placement identity floor
    for untrusted reads.
    """
    if scaffold_rank not in SCAFFOLD_RANKS:
        raise ValueError(
            f"scaffold_rank must be one of {SCAFFOLD_RANKS}: {scaffold_rank!r}"
        )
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

    store = _TemplateStore(vocab, trust_weight, trust_mode, trust_tau)

    # Encode every read once; remember which are scaffold-eligible (clean).
    clean_src: set = set()
    if closure_ppm is not None and closure_ppm > 0:
        kept, _dropped, _off = filter_by_closure(reads, closure_ppm)
        clean_src = {r.src for r in kept}

    if trust_length_pct is not None and 0 < trust_length_pct < 100:
        # Data-driven length cut: the absolute residue count that separates
        # "conventional" from "long" depends on the digest, so allow the
        # threshold to be set as a percentile of this run's read lengths.
        lens = np.array([r.length for r in reads], dtype=np.float64)
        trust_max_length = int(np.percentile(lens, trust_length_pct))
        logger.info(
            "Trust length cut from percentile %.0f of read lengths: >%d "
            "residues is untrusted",
            trust_length_pct,
            trust_max_length,
        )

    encoded: List[Tuple[str, np.ndarray, np.ndarray, bool, float, bool]] = []
    peptide: Dict[str, bytes] = {}  # src -> decoded token sequence
    for r in reads:
        enc = store.encode_read(r)
        if enc is None:
            continue
        bint, prows = enc
        conf = float(prows.max(axis=1).mean())
        untrusted = (
            trust_max_charge is not None
            and trust_max_charge > 0
            and r.charge > trust_max_charge
        ) or (
            trust_max_length is not None
            and trust_max_length > 0
            and len(bint) > trust_max_length
        )
        encoded.append(
            (r.src, bint, prows, r.src in clean_src, conf, untrusted)
        )
        peptide[r.src] = r.profile.argmax(axis=1).tobytes()
    if not encoded:
        return empty
    n_untrusted = sum(1 for e in encoded if e[5])
    logger.info(
        "Assembling %d usable reads (%d closure-clean, %d untrusted tier "
        "[charge>%s, len>%s], vote weight %.2f %s) into templates",
        len(encoded),
        sum(1 for e in encoded if e[3]),
        n_untrusted,
        trust_max_charge,
        trust_max_length,
        trust_weight,
        trust_mode,
    )

    # -- scaffold ranking: cross-protease support, then confidence ---------
    rank: Dict[str, Tuple[float, float]] = {e[0]: (0.0, e[4]) for e in encoded}
    use_repeats = scaffold_min_repeats > 1
    groups: List[str] = []
    if scaffold_rank == "cross-protease" or use_repeats:
        if protease_map is not None:
            missing = sorted(
                {_peak_stem(e[0]) for e in encoded} - set(protease_map)
            )
            if missing:
                raise ValueError(
                    "protease map has no entry for: " + ", ".join(missing[:5])
                )
            groups = [protease_map[_peak_stem(e[0])] for e in encoded]
        else:
            groups = [infer_protease(e[0]) for e in encoded]
    if scaffold_rank == "cross-protease":
        n_groups = len(set(groups))
        if n_groups < 2:
            logger.info(
                "Scaffold ranking: one protease (%s), nothing to cross-check"
                " against; ranking by confidence",
                groups[0],
            )
        else:
            support = cross_protease_support([e[1] for e in encoded], groups)
            rank = {e[0]: (float(s), e[4]) for e, s in zip(encoded, support)}
            logger.info(
                "Scaffold ranking: cross-protease %d-mer support over %d "
                "proteases (%s%s)",
                SUPPORT_KMER,
                n_groups,
                ", ".join(sorted(set(groups))[:12]),
                ", ..." if n_groups > 12 else "",
            )

    def _best_first(e):
        s, c = rank[e[0]]
        return (-s, -c)

    def _top(pool):
        # The ranking decides WHICH reads found the scaffold; they are
        # still laid down most-confident first, as before.
        return sorted(
            sorted(pool, key=_best_first)[:scaffold_topk], key=lambda e: -e[4]
        )

    # -- scaffold: progressive consensus from the cleanest reads ----------
    scaffold_pool = [e for e in encoded if e[3]] or encoded
    repeats: Dict[str, int] = {}
    if use_repeats:
        counts = peptide_repeats([peptide[e[0]] for e in encoded], groups)
        repeats = {e[0]: int(n) for e, n in zip(encoded, counts)}
    if scaffold_min_repeats > 1:
        repeated = [
            e for e in scaffold_pool if repeats[e[0]] >= scaffold_min_repeats
        ]
        logger.info(
            "Scaffold restricted to peptides seen >= %d times: %d of %d "
            "candidate reads",
            scaffold_min_repeats,
            len(repeated),
            len(scaffold_pool),
        )
        if repeated:
            scaffold_pool = repeated
        else:
            logger.warning(
                "No peptide is seen %d times; scaffold not restricted",
                scaffold_min_repeats,
            )
    if trust_scaffold in ("low-only", "low-seed"):
        trusted_pool = [e for e in scaffold_pool if not e[5]]
        if not trusted_pool:  # nothing trusted: fall back to everything
            trusted_pool, trust_scaffold = scaffold_pool, "all"
        untrusted_pool = [e for e in scaffold_pool if e[5]]
        # Rank each tier separately so the untrusted reads cannot crowd the
        # trusted ones out of the top-K.
        scaffold_pool = _top(trusted_pool)
        if trust_scaffold == "low-seed":
            scaffold_pool += _top(untrusted_pool)
    else:
        scaffold_pool = _top(scaffold_pool)
        if trust_scaffold == "low-first":
            # Conventional reads lay the templates down first, so the young
            # template a subsequent read is matched against is built from
            # the cleaner tier; untrusted reads may then still extend it.
            scaffold_pool.sort(key=lambda e: (e[5], -e[4]))
    for _src, bint, prows, _clean, _conf, untrusted in scaffold_pool:
        # "low-seed": an untrusted read may lengthen a template a trusted
        # read already established (that extension is what carries coverage
        # into long-peptide-only regions) but may not start one of its own,
        # which is what spawns the long background contigs.
        allow_new = not (untrusted and trust_scaffold == "low-seed")
        store.place(
            bint, prows, t_scaffold, allow_new=allow_new, untrusted=untrusted
        )

    keep = [
        t
        for t in range(len(store.cols))
        if store.nread[t] >= min_template_reads
    ]
    if not keep:
        logger.warning("Scaffold produced no template above support floor")
        return empty
    keep.sort(key=lambda t: -store.nread[t])
    scaffold = _TemplateStore(vocab, trust_weight, trust_mode, trust_tau)
    for t in keep:
        scaffold.cols.append([c.copy() for c in store.cols[t]])
        scaffold.depth.append(list(store.depth[t]))
        scaffold.cols_hi.append([c.copy() for c in store.cols_hi[t]])
        scaffold.depth_hi.append(list(store.depth_hi[t]))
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
    base_cols_hi = [[c.copy() for c in t] for t in scaffold.cols_hi]
    base_depth_hi = [list(d) for d in scaffold.depth_hi]
    base_nread = list(scaffold.nread)
    align_cons = [c.copy() for c in scaffold.cons]
    placements: Dict[str, Tuple[int, int, int]] = {}
    iters = max(1, iters)
    scaffold.gapped = gapped  # gapped recruit (scaffold stayed ungapped)
    scaffold.mass_aware = mass_aware  # isobaric-aware recruit (precedence)
    t_hi = t_recruit if t_recruit_untrusted is None else t_recruit_untrusted
    for it in range(iters):
        scaffold.cols = [[c.copy() for c in t] for t in base_cols]
        scaffold.depth = [list(d) for d in base_depth]
        scaffold.cols_hi = [[c.copy() for c in t] for t in base_cols_hi]
        scaffold.depth_hi = [list(d) for d in base_depth_hi]
        scaffold.nread = list(base_nread)
        scaffold.cons = [c.copy() for c in align_cons]
        scaffold.refresh_index()
        record = it == iters - 1
        n_placed = n_placed_hi = 0
        for src, bint, prows, _clean, _conf, untrusted in encoded:
            res = scaffold.place(
                bint,
                prows,
                t_hi if untrusted else t_recruit,
                allow_new=False,
                allow_extend=False,
                touch=False,
                untrusted=untrusted,
            )
            if res is not None:
                n_placed += 1
                n_placed_hi += untrusted
                if record:
                    placements[src] = res
        scaffold.refresh_consensus_and_index()
        align_cons = [c.copy() for c in scaffold.cons]
        logger.info(
            "Recruit iter %d: %d/%d reads voted (%d untrusted tier)",
            it,
            n_placed,
            len(encoded),
            n_placed_hi,
        )

    dist: List[np.ndarray] = []
    for t in range(len(scaffold.cols)):
        cols = [
            scaffold.combined_col(t, c) for c in range(len(scaffold.cols[t]))
        ]
        dist.append(
            np.stack(cols).astype(np.float32)
            if cols
            else np.zeros((0, store.V), dtype=np.float32)
        )
    depth = [
        np.asarray(lo, dtype=np.int32) + np.asarray(hi, dtype=np.int32)
        for lo, hi in zip(scaffold.depth, scaffold.depth_hi)
    ]
    depth_lo = [np.asarray(d, dtype=np.int32) for d in scaffold.depth]
    depth_hi = [np.asarray(d, dtype=np.int32) for d in scaffold.depth_hi]
    wdepth = [
        np.asarray(
            [scaffold.eff_depth(t, c) for c in range(len(scaffold.cols[t]))],
            dtype=np.float32,
        )
        for t in range(len(scaffold.cols))
    ]
    return Assembly(
        dist=dist,
        depth=depth,
        vocab=vocab,
        token_masses=token_masses,
        decoding_order=order,
        placements=placements,
        depth_lo=depth_lo,
        depth_hi=depth_hi,
        wdepth=wdepth,
    )


def assemble_profiles(
    profile_paths: Sequence[str],
    consensus_path: str,
    fasta_path: Optional[str] = None,
    *,
    max_charge: Optional[int] = None,
    min_charge: Optional[int] = None,
    neutralize_precursor_mass: bool = False,
    closure_ppm: Optional[float] = DEFAULT_CLOSURE_PPM,
    prune_frac: float = 0.0,
    min_depth_abs: float = 0.0,
    prune_weighted_depth: bool = False,
    protease_map: Optional[str] = None,
    **build_kw,
) -> Assembly:
    """Profiles in, assembly files out: load the profile ``.npz`` files,
    :func:`build_assembly`, save the consensus and, if ``fasta_path`` is
    given, write the pruned per-template contigs. This is the whole of
    ``borgonovo assemble``; it needs no model. ``protease_map`` is a
    CSV/TSV path (:func:`load_protease_map`) and ``build_kw`` goes to
    :func:`build_assembly`."""
    paths = [str(p) for p in profile_paths]
    reads, meta = load_profiles(
        paths,
        max_charge=max_charge,
        neutralize_precursor_mass=neutralize_precursor_mass,
        min_charge=min_charge,
    )
    if max_charge is not None:
        logger.info("Applied effective profile charge cap <= %d", max_charge)
    if min_charge is not None:
        logger.info("Applied effective profile charge floor >= %d", min_charge)
    if neutralize_precursor_mass:
        logger.info("Recomputed neutral precursor masses from m/z and charge")
    logger.info(
        "Assembling %d reads from %d profile file(s)", len(reads), len(paths)
    )
    assembly = build_assembly(
        reads,
        meta,
        closure_ppm=closure_ppm if (closure_ppm or 0) > 0 else None,
        protease_map=load_protease_map(protease_map) if protease_map else None,
        **build_kw,
    )
    save_assembly(assembly, str(consensus_path))
    logger.info(
        "Wrote consensus assembly (%d templates) to %s",
        assembly.n_templates,
        consensus_path,
    )
    if fasta_path is not None:
        seqs = assembly_sequences(
            assembly,
            min_depth_frac=prune_frac,
            min_depth_abs=min_depth_abs,
            weighted_depth=prune_weighted_depth,
        )
        write_contigs_fasta(seqs, str(fasta_path))
        logger.info(
            "Wrote %d consensus contig(s) to %s", len(seqs), fasta_path
        )
    return assembly
