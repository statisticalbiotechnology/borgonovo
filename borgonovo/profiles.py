"""Reads, assemblies and their files.

:class:`Read` (one spectrum's N->C profile), :class:`Assembly` (the
per-column vote distributions and read placements), loading profile
``.npz`` files, saving/loading assemblies, the consensus read-out
(:func:`assembly_sequences`) and the per-spectrum decoding priors
(:func:`build_batch_priors`). Numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Assembly",
    "LOWCPLX_FRAC",
    "LOWCPLX_RUN",
    "MIN_OVERLAP",
    "MIN_PRIOR_DEPTH",
    "Read",
    "_base_residue",
    "_is_low_complexity",
    "assembly_sequences",
    "build_batch_priors",
    "load_assembly",
    "load_profiles",
    "save_assembly",
    "write_contigs_fasta",
]
# Minimum overlap (aligned residues) for any placement.
MIN_OVERLAP = 8
# A column needs at least this many votes to serve as a decoding prior.
MIN_PRIOR_DEPTH = 2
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

    ``cum_mass`` is the **observed** cumulative residue mass (PTMs baked
    in); the mass-closure test compares it against the genuinely-modified
    precursor, so observed-vs-observed is the right comparison.
    """

    profile: np.ndarray  # (L, vocab) softmax probabilities, N→C
    cum_mass: np.ndarray  # (L+1,) observed cumulative residue mass, N→C
    precursor_mass: float  # measured neutral mass for this read
    src: str  # peak_file::scan_id
    charge: int = 0  # measured precursor charge (0 = unknown)

    @property
    def length(self) -> int:
        return self.profile.shape[0]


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
    # Trust-tier bookkeeping (see TRUST_WEIGHT): per-column trusted /
    # untrusted read counts and the tier-weighted ("effective") depth that
    # actually backs the vote. Empty on assemblies built without tiering,
    # in which case ``depth_lo`` falls back to ``depth`` and ``wdepth`` to
    # ``depth`` as float.
    depth_lo: List[np.ndarray] = field(default_factory=list)
    depth_hi: List[np.ndarray] = field(default_factory=list)
    wdepth: List[np.ndarray] = field(default_factory=list)
    # Lazy per-template column-normalised prior cache: dist[tid] row-summed
    # to 1.0, computed once and reused across the many (spectrum, step)
    # ``column_prior`` calls a re-decode makes (the dist is fixed once an
    # Assembly is loaded). Excluded from repr/equality/serialisation.
    _prior_cache: Dict[int, np.ndarray] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def n_templates(self) -> int:
        return len(self.dist)

    def column_depth(self, tid: int, weighted: bool = False) -> np.ndarray:
        """Per-column depth of template ``tid``: raw read counts, or the
        tier-weighted effective depth when ``weighted`` (untrusted reads
        counted by their vote weight; falls back to the raw counts on
        assemblies built without trust tiering)."""
        if weighted and tid < len(self.wdepth):
            return self.wdepth[tid]
        return self.depth[tid]

    def consensus(
        self,
        tid: int,
        min_depth_frac: float = 0.0,
        weighted_depth: bool = False,
        min_depth_abs: float = 0.0,
    ) -> Tuple[str, np.ndarray]:
        """Base-residue consensus string + per-residue confidence (the
        normalised winning-token probability) for template ``tid``.

        ``min_depth_frac`` (0 = off) drops columns whose read depth is
        below this fraction of the template's median nonzero depth — these
        are the low-coverage misframed tails/insertions that drag accuracy
        (empirically +0.05 AA identity / +9pt LC coverage on Herceptin at
        0.4). ``weighted_depth`` prunes on the trust-weighted depth
        instead, so a column carried only by down-weighted untrusted reads
        is judged by the evidence that actually backs it.
        ``min_depth_abs`` adds an *absolute* depth floor (columns below it
        are dropped whatever the template's median), which is what the
        per-column diagnostic actually selects on: correctness rises
        monotonically with depth, and a depth-relative floor alone lets a
        thin template keep thin columns."""
        d = self.dist[tid]
        if d.shape[0] == 0:
            return "", np.zeros(0, dtype=np.float32)
        tot = d.sum(axis=1)
        toks = d.argmax(axis=1)
        dep = self.column_depth(tid, weighted_depth)
        thr = 1.0
        if min_depth_frac > 0:
            nz = dep[dep > 0]
            if nz.size:
                thr = max(1.0, min_depth_frac * float(np.median(nz)))
        thr = max(thr, float(min_depth_abs))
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
        norm = self._prior_cache.get(tid)
        if norm is None:
            s = d.sum(axis=1, keepdims=True)
            norm = np.divide(
                d, s, out=np.zeros_like(d, dtype=np.float32), where=s > 0
            )
            self._prior_cache[tid] = norm
        row = norm[col]
        # ``where=s > 0`` leaves an all-zero row for empty columns; those are
        # already excluded by the depth gate above, but guard anyway.
        if not row.any():
            return None
        # NB: this is a read-only view into the cached normalised matrix --
        # callers must not mutate it (all current consumers only read it to
        # form a fresh blend). The cache is valid because ``dist`` is fixed
        # once an Assembly is loaded.
        return row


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


def load_profiles(
    npz_paths: Sequence[str],
    max_charge: int | None = None,
    neutralize_precursor_mass: bool = False,
    min_charge: int | None = None,
) -> Tuple[List[Read], dict]:
    """Load one or more profile ``.npz`` files into a flat list of
    N→C-oriented :class:`Read` objects.

    All inputs must share the same vocabulary and decoding direction.

    ``min_charge``/``max_charge`` restrict the loaded reads to a precursor
    charge *range*. The pair makes it possible to pool profiles decoded by
    **different models per charge state** — load one model's ``.npz`` with
    ``max_charge=4`` and a high-charge specialist's with ``min_charge=5``
    and concatenate the two read lists (the vocab/token-mass/decoding-order
    checks still guarantee the profiles are mutually comparable).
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
        if neutralize_precursor_mass:
            proton = 1.007276466621
            precursor_mass = (
                d["precursor_mz"].astype(np.float64) - proton
            ) * d["precursor_charge"].astype(np.float64)
        if "precursor_charge" in d:
            precursor_charge = d["precursor_charge"].astype(np.int64)
        elif max_charge is not None or min_charge is not None:
            raise ValueError(f"profile file lacks precursor_charge: {path}")
        else:
            # Pre-charge profiles: unknown charge, never tiered as untrusted.
            precursor_charge = np.zeros(len(lengths), dtype=np.int64)

        if not meta:
            meta = dict(
                vocab=vocab,
                token_masses=token_masses,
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
            if max_charge is not None and precursor_charge[i] > max_charge:
                continue
            if min_charge is not None and precursor_charge[i] < min_charge:
                continue
            a, b = offsets[i], offsets[i + 1]
            prof = P[a:b]
            if prof.shape[0] == 0:
                continue
            if flip:
                prof = prof[::-1].copy()
            argmax_tokens = prof.argmax(axis=1)
            step_masses = token_masses[argmax_tokens]
            cum = np.concatenate([[0.0], np.cumsum(step_masses)])
            reads.append(
                Read(
                    profile=prof.astype(np.float32),
                    cum_mass=cum,
                    precursor_mass=float(precursor_mass[i]),
                    src=f"{peak_files[i]}::{scan_ids[i]}",
                    charge=int(precursor_charge[i]),
                )
            )
    return reads, meta


# ---------------------------------------------------------------------------
# Read-out.
# ---------------------------------------------------------------------------


def assembly_sequences(
    assembly: Assembly,
    min_length: int = MIN_OVERLAP,
    min_depth_frac: float = 0.0,
    weighted_depth: bool = False,
    min_depth_abs: float = 0.0,
) -> List[Tuple[str, np.ndarray]]:
    """Per-template consensus sequences, longest first.

    Returns a list of ``(sequence, per_residue_confidence)`` — each a
    candidate antibody contig inferred without re-running the model.
    ``min_depth_frac`` (0 = off) prunes low-depth misframed columns; see
    :meth:`Assembly.consensus`.
    """
    out: List[Tuple[str, np.ndarray]] = []
    for tid in range(assembly.n_templates):
        seq, conf = assembly.consensus(
            tid,
            min_depth_frac=min_depth_frac,
            weighted_depth=weighted_depth,
            min_depth_abs=min_depth_abs,
        )
        if len(seq) >= min_length:
            out.append((seq, conf))
    out.sort(key=lambda sc: -len(sc[0]))
    return out


# ---------------------------------------------------------------------------
# Serialization.
# ---------------------------------------------------------------------------


def write_contigs_fasta(
    seqs: Sequence[Tuple[str, np.ndarray]], path: str
) -> None:
    """Write :func:`assembly_sequences` output as ``>consensus_<k>``
    records (60 residues a line), the ``.bestpath.fasta`` format."""
    with open(path, "w") as fh:
        for k, (seq, conf) in enumerate(seqs):
            mean_conf = float(np.mean(conf)) if conf.size else 0.0
            fh.write(
                f">consensus_{k} len={len(seq)} mean_conf={mean_conf:.4f}\n"
            )
            for j in range(0, len(seq), 60):
                fh.write(seq[j : j + 60] + "\n")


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

    def _cat(arrays, dtype, fallback):
        """Concatenate an optional per-template column array (empty when the
        assembly predates / disables trust tiering -> fall back)."""
        if not arrays or len(arrays) != len(assembly.dist):
            return fallback.astype(dtype)
        return np.concatenate(arrays).astype(dtype)

    np.savez_compressed(
        path,
        tmpl_lengths=lengths,
        dist_concat=dist_concat,
        depth_concat=depth_concat,
        depth_lo_concat=_cat(assembly.depth_lo, np.int32, depth_concat),
        depth_hi_concat=_cat(
            assembly.depth_hi, np.int32, np.zeros_like(depth_concat)
        ),
        wdepth_concat=_cat(assembly.wdepth, np.float32, depth_concat),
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
    lo_concat = (
        d["depth_lo_concat"] if "depth_lo_concat" in d else depth_concat
    )
    hi_concat = (
        d["depth_hi_concat"]
        if "depth_hi_concat" in d
        else np.zeros_like(depth_concat)
    )
    w_concat = d["wdepth_concat"] if "wdepth_concat" in d else depth_concat
    dist: List[np.ndarray] = []
    depth: List[np.ndarray] = []
    depth_lo: List[np.ndarray] = []
    depth_hi: List[np.ndarray] = []
    wdepth: List[np.ndarray] = []
    for t in range(len(lengths)):
        a, b = int(offsets[t]), int(offsets[t + 1])
        dist.append(dist_concat[a:b].astype(np.float32))
        depth.append(depth_concat[a:b].astype(np.int32))
        depth_lo.append(lo_concat[a:b].astype(np.int32))
        depth_hi.append(hi_concat[a:b].astype(np.int32))
        wdepth.append(w_concat[a:b].astype(np.float32))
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
        depth_lo=depth_lo,
        depth_hi=depth_hi,
        wdepth=wdepth,
    )
