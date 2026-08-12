"""Reference-coverage track plots for benchmark proteins (known sequence).

For a benchmarking case where the true sequence is known, this renders, per
protein:

* a horizontal **reference bar** coloured per residue position as
  *correct* (a covering consensus residue matches the reference),
  *incorrect* (a covering residue disagrees), or *not covered*; and
* the **matching PSMs** (the individual placed reads) stacked as thin lines
  above the bar, a coverage pileup.

It is deliberately standalone: it imports only numpy, matplotlib (lazily,
inside the renderers), the numpy-only :mod:`borgonovo.assembly` loader
and :func:`borgonovo.panel_score.dedupe_chains`,
so it runs anywhere — in particular on a laptop without casanovo/torch. The
data half (:func:`coverage_tracks`) needs no matplotlib and is unit-tested
on its own.

Inputs are a consensus ``.npz`` (the :func:`borgonovo.assembly.build_assembly`
output, which carries both the per-column consensus and the per-read
placements) and a reference FASTA. Each consensus template is assigned to
its best-matching reference by an ungapped best-window alignment on base
residues (mods stripped, I/L folded) — the same convention used for the
reported accuracy numbers — and only templates clearing ``--min-identity``
are drawn, so contaminant/background contigs do not pollute a protein's
track.

CLI::

    borgonovo-plot consensus.npz --reference refs.fasta --out cov.pdf
    borgonovo-plot consensus.npz -r refs.fasta --protein P12345 --wrap 120 \\
        --out p12345.png
"""

import argparse
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .assembly import _base_residue, load_assembly
from .panel_score import best_window, dedupe_chains

logger = logging.getLogger("borgonovo")

# Base residues with isoleucine folded onto leucine (mass-indistinguishable),
# matching how identity is scored elsewhere in the package.
_BASE_ALPHABET = "ACDEFGHKLMNPQRSTVWY"
_A2I = {c: i for i, c in enumerate(_BASE_ALPHABET)}

# Status codes for a reference position.
UNCOVERED, CORRECT, INCORRECT = 0, 1, 2

# Reference-bar palettes, keyed (correct, incorrect, not-covered). The Wes
# Anderson-inspired ones are muted/pastel; "classic" is the original
# traffic-light scheme. Override individual colours via the API `colors=`.
PALETTES: Dict[str, Dict[int, str]] = {
    # sage / terracotta / greige — Grand Budapest / Isle of Dogs feel
    "grandbudapest": {
        CORRECT: "#74A089",
        INCORRECT: "#E07A5F",
        UNCOVERED: "#D9CDB8",
    },
    # autumnal Cavalcanti: moss green / deep rust / oat
    "cavalcanti": {
        CORRECT: "#81A88D",
        INCORRECT: "#972D15",
        UNCOVERED: "#E4DBC0",
    },
    # The Life Aquatic: teal / burnt orange / sand
    "zissou": {
        CORRECT: "#78B7C5",
        INCORRECT: "#EB5E28",
        UNCOVERED: "#D7CEC0",
    },
    # Moonrise Kingdom: muted green / brick / cream
    "moonrise": {
        CORRECT: "#9CAF88",
        INCORRECT: "#C44536",
        UNCOVERED: "#E3D9C6",
    },
    "classic": {
        CORRECT: "#4C9F70",
        INCORRECT: "#D1495B",
        UNCOVERED: "#DCDCDC",
    },
}
DEFAULT_PALETTE = "zissou"
DEFAULT_COLORS = PALETTES[DEFAULT_PALETTE]
DEFAULT_PSM_COLOR = "#5B7FA6"  # muted blue
DEFAULT_GLYCO_COLOR = "#5E3C99"  # violet lollipop, N-glycosylation sites
# DB-search "achievable" track (q<0.01 peptide coverage): reachable vs gap.
DB_TRACK_COLORS = {True: "#6E8295", False: "#E6E2DA"}

# Per-group PSM hues (e.g. one protease/enzyme each), used when reads are
# grouped; unknown groups fall back to the cycle below.
DEFAULT_GROUP_COLORS = {
    "krakatoa": "#2E86AB",  # blue
    "vesuvius": "#E07A5F",  # terracotta
    "HTA3": "#6A994E",  # green
}
_GROUP_CYCLE = [
    "#2E86AB",
    "#E07A5F",
    "#6A994E",
    "#9B5DE5",
    "#F4A261",
    "#577590",
]


def _fold(residue: str) -> str:
    """Upper-case single residue with I folded to L; "" if not a residue."""
    if not residue:
        return ""
    r = residue.upper()
    return "L" if r == "I" else r


def read_fasta(path: str) -> Dict[str, str]:
    """Minimal FASTA reader → ``{record_id: sequence}`` (id = first token of
    the header). Sequences are returned verbatim (folding happens later)."""
    seqs: Dict[str, str] = {}
    name: Optional[str] = None
    buf: List[str] = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.rstrip()
            if ln.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf)
                name = ln[1:].split()[0] if len(ln) > 1 else ""
                buf = []
            elif ln:
                buf.append(ln)
    if name is not None:
        seqs[name] = "".join(buf)
    return seqs


@dataclass
class ReferenceTrack:
    """Per-reference coverage data, in reference coordinates (0-based)."""

    name: str
    ref_seq: str  # folded reference (upper-case, I→L)
    status: np.ndarray  # (L,) int in {UNCOVERED, CORRECT, INCORRECT}
    consensus: List[str]  # (L,) covering consensus residue, "" if uncovered
    # (start, end, src, group) — group tags the source (e.g. enzyme).
    psms: List[Tuple[int, int, str, str]] = field(default_factory=list)
    n_templates: int = 0

    @property
    def length(self) -> int:
        return len(self.ref_seq)

    @property
    def covered(self) -> int:
        return int(np.count_nonzero(self.status != UNCOVERED))

    @property
    def correct(self) -> int:
        return int(np.count_nonzero(self.status == CORRECT))

    @property
    def covered_frac(self) -> float:
        return self.covered / self.length if self.length else 0.0

    @property
    def correct_of_covered(self) -> float:
        return self.correct / self.covered if self.covered else 0.0

    def summary(self) -> str:
        return (
            f"{self.name}: {self.length} aa, "
            f"{100 * self.covered_frac:.0f}% covered, "
            f"{100 * self.correct_of_covered:.0f}% of covered correct, "
            f"{len(self.psms)} reads"
        )


def _best_window(query: np.ndarray, ref: np.ndarray) -> Tuple[int, float]:
    """Best ungapped start of ``query`` against ``ref`` (both int-encoded),
    plus the match fraction over the overlap. The query may overhang either
    terminus, so ``start`` can be negative or run past the end — see
    :func:`borgonovo.panel_score.best_window`, whose ranking and overlap
    floor this shares. ``(-1, -1.0)`` if nothing can be scored."""
    if query.size == 0 or ref.size == 0:
        return -1, -1.0
    return best_window(query, ref)


def _template_consensus(
    assembly, tid: int, fold_il: bool
) -> Tuple[List[int], List[str]]:
    """Columns and their base-residue consensus characters for template
    ``tid`` (undetermined / empty columns dropped)."""
    d = assembly.dist[tid]
    dep = assembly.depth[tid]
    cols: List[int] = []
    chars: List[str] = []
    if d.shape[0] == 0:
        return cols, chars
    tot = d.sum(axis=1)
    am = d.argmax(axis=1)
    for c in range(d.shape[0]):
        if dep[c] > 0 and tot[c] > 0:
            b = _base_residue(str(assembly.vocab[int(am[c])]))
            if not b:
                continue
            cols.append(c)
            chars.append(_fold(b) if fold_il else b)
    return cols, chars


def coverage_tracks(
    assembly,
    references: Dict[str, str],
    *,
    min_identity: float = 0.5,
    min_overlap: int = 10,
    fold_il: bool = True,
    group_of=None,
    collapse_duplicate_chains: bool = True,
) -> Dict[str, ReferenceTrack]:
    """Compute per-reference coverage/correctness and PSM spans.

    Each template is assigned to the reference it best-windows onto; columns
    of assigned templates vote per reference position (the deepest covering
    template wins a position), giving the three-state status array. Placed
    reads (``assembly.placements``) inherit their template's assignment and
    map to a reference span. Returns one :class:`ReferenceTrack` per
    reference that received any coverage or read.

    ``group_of`` (``src -> str``, e.g. the source protease/enzyme) tags each
    PSM with a group so the plot can pile up and collapse each group
    separately; ``None`` puts every read in one group.

    ``collapse_duplicate_chains`` (default on) drops reference chains that
    are redundant with a longer one via
    :func:`borgonovo.panel_score.dedupe_chains`. Assignment is winner-takes-
    all per template, so two near-identical chains split the templates
    between them and each ends up looking half covered: on nine-protease
    trastuzumab, whose reference ships the heavy chain with and without its
    C-terminal lysine, the heavy chain reads 18% covered undeduplicated
    against 96% collapsed. Pass ``False`` to plot every chain as given.

    Numpy-only — no matplotlib. ``references`` maps id → raw sequence.
    """
    if collapse_duplicate_chains:
        kept = dedupe_chains(references)
        if len(kept) != len(references):
            dropped = [n for n in references if n not in kept]
            logger.info(
                "collapsed %d redundant reference chain(s): %s",
                len(dropped),
                ", ".join(dropped),
            )
        references = kept
    reffold = {n: "".join(_fold(c) for c in s) for n, s in references.items()}
    refint = {
        n: np.array([_A2I.get(c, -1) for c in s], dtype=np.int16)
        for n, s in reffold.items()
    }
    tracks: Dict[str, ReferenceTrack] = {}
    cover_depth: Dict[str, np.ndarray] = {}
    for n, s in reffold.items():
        tracks[n] = ReferenceTrack(
            name=n,
            ref_seq=s,
            status=np.full(len(s), UNCOVERED, dtype=np.int8),
            consensus=[""] * len(s),
        )
        cover_depth[n] = np.full(len(s), -1, dtype=np.int64)

    # tid -> (ref_name, {template_col: ref_pos})
    assigned: Dict[int, Tuple[str, Dict[int, int]]] = {}

    for tid in range(assembly.n_templates):
        cols, chars = _template_consensus(assembly, tid, fold_il)
        if len(chars) < min_overlap:
            continue
        cint = np.array([_A2I.get(ch, -1) for ch in chars], dtype=np.int16)
        best_name, best_start, best_id = None, -1, -1.0
        for name, ri in refint.items():
            start, ident = _best_window(cint, ri)
            if ident > best_id:
                best_name, best_start, best_id = name, start, ident
        if best_name is None or best_id < min_identity:
            continue
        ref_s = reffold[best_name]
        colmap: Dict[int, int] = {}
        tr = tracks[best_name]
        cd = cover_depth[best_name]
        dep = assembly.depth[tid]
        for k, c in enumerate(cols):
            p = best_start + k
            if not (0 <= p < len(ref_s)):
                continue
            colmap[c] = p
            d = int(dep[c])
            if d > cd[p]:
                cd[p] = d
                tr.status[p] = CORRECT if chars[k] == ref_s[p] else INCORRECT
                tr.consensus[p] = chars[k]
        assigned[tid] = (best_name, colmap)
        tr.n_templates += 1

    for src, (tid, c0, c1) in assembly.placements.items():
        if tid not in assigned:
            continue
        name, colmap = assigned[tid]
        lo, hi = (c0, c1) if c0 <= c1 else (c1, c0)
        ps = [colmap[c] for c in range(lo, hi + 1) if c in colmap]
        if ps:
            grp = group_of(src) if group_of else ""
            tracks[name].psms.append((min(ps), max(ps), src, grp))

    return {n: t for n, t in tracks.items() if t.covered or t.psms}


def _pack_intervals(
    spans: Sequence[Tuple[int, int]],
) -> Tuple[List[Tuple[int, int, int]], int]:
    """Greedy interval packing into the fewest non-overlapping rows. Returns
    ``[(start, end, row), ...]`` (input order) and the row count."""
    order = sorted(range(len(spans)), key=lambda i: spans[i][0])
    row_end: List[int] = []
    row_of = [0] * len(spans)
    for i in order:
        s, e = spans[i]
        placed = False
        for r in range(len(row_end)):
            if s > row_end[r]:
                row_end[r] = e
                row_of[i] = r
                placed = True
                break
        if not placed:
            row_of[i] = len(row_end)
            row_end.append(e)
    out = [(spans[i][0], spans[i][1], row_of[i]) for i in range(len(spans))]
    return out, len(row_end)


def _collapse_and_pack(raw, collapse, max_rows, rng):
    """Reduce a panel's read spans to displayed items (maximal+depth when
    collapsing, else one per read) and pack them into rows. Returns
    ``(items, rows, nrows, subsampled)``."""
    items = (
        _maximal_with_depth(raw)
        if collapse
        else [(s, e, None) for s, e in raw]
    )
    subsampled = False
    if max_rows is not None and items:
        if _pack_intervals([(a, b) for a, b, _ in items])[1] > max_rows:
            keep: List[int] = []
            for j in rng.permutation(len(items)):
                keep.append(j)
                cur = [(items[k][0], items[k][1]) for k in keep]
                if _pack_intervals(cur)[1] > max_rows:
                    keep.pop()
            items = [items[k] for k in sorted(keep)]
            subsampled = True
    spans = [(a, b) for a, b, _ in items]
    packed, nrows = _pack_intervals(spans) if spans else ([], 0)
    return items, [r for _, _, r in packed], nrows, subsampled


def _pileup_segments(items, rows, y_base, hue, max_depth):
    """Line segments + colours for a packed pileup at vertical offset
    ``y_base``, in hue ``hue`` (depth-shaded where collapse depth is known)."""
    lines, cols = [], []
    for (a, b, depth), r in zip(items, rows):
        y = y_base + r
        if depth is None:
            lines.append([(a, y), (b + 1, y)])
            cols.append((*hue, 0.85))
            continue
        k, n = 0, depth.size
        while k < n:
            j = k
            while j < n and depth[j] == depth[k]:
                j += 1
            lines.append([(a + k, y), (a + j, y)])
            cols.append(_depth_color(int(depth[k]), hue, max_depth))
            k = j
    return lines, cols


def _status_runs(status: np.ndarray, lo: int, hi: int):
    """Yield ``(start, width, value)`` for maximal equal-status runs in
    ``status[lo:hi]``."""
    i = lo
    while i < hi:
        j = i
        while j < hi and status[j] == status[i]:
            j += 1
        yield i, j - i, int(status[i])
        i = j


def _bool_runs(mask, lo, hi):
    """Yield ``(start, width, value)`` for maximal equal-value runs of the
    boolean ``mask[lo:hi]``."""
    i = lo
    while i < hi:
        j = i
        while j < hi and bool(mask[j]) == bool(mask[i]):
            j += 1
        yield i, j - i, bool(mask[i])
        i = j


def _panel_spans(track, lo, hi, group=None):
    """Read spans (inclusive, with multiplicity) clipped to a panel window
    ``[lo, hi)``; restricted to ``group`` when given."""
    return [
        (max(s, lo), min(e, hi - 1))
        for s, e, _src, grp in track.psms
        if e >= lo and s < hi and (group is None or grp == group)
    ]


def _psm_groups(track):
    """Distinct PSM groups in first-seen order."""
    seen = []
    for _s, _e, _src, grp in track.psms:
        if grp not in seen:
            seen.append(grp)
    return seen


def _maximal_with_depth(
    spans: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int, np.ndarray]]:
    """Collapse read spans to their **maximal** spans — those not contained
    in any longer span (identical spans merged) — each carrying a per-position
    depth profile.

    Returns ``(start, end, depth)`` sorted by start, where ``depth[k]`` is the
    number of input spans contained in ``[start, end]`` that cover position
    ``start + k`` — i.e. how many reads were collapsed into the displayed span
    at that position (it is ``>= 1`` everywhere, the span counting itself).
    """
    if len(spans) == 0:
        return []
    arr = np.asarray(spans, dtype=np.int64)
    s, e = arr[:, 0], arr[:, 1]
    # start ascending, then end descending: a span is contained in an earlier
    # one iff its end does not exceed the running maximum end so far.
    order = np.lexsort((-e, s))
    maximal: List[Tuple[int, int]] = []
    run_max_end = -1
    for i in order:
        if e[i] <= run_max_end:
            continue
        maximal.append((int(s[i]), int(e[i])))
        run_max_end = int(e[i])
    out: List[Tuple[int, int, np.ndarray]] = []
    for a, b in maximal:
        mask = (s >= a) & (e <= b)
        diff = np.zeros(b - a + 2, dtype=np.int64)
        np.add.at(diff, s[mask] - a, 1)
        np.add.at(diff, e[mask] - a + 1, -1)
        out.append((a, b, np.cumsum(diff)[:-1]))
    return out


def _depth_color(depth: int, base_rgb, max_depth: int):
    """Blend ``base_rgb`` from a light tint (depth 1) to a dark shade (max
    depth), on a log scale, so deeper pileup reads darker."""
    import math

    if max_depth <= 1 or depth <= 1:
        t = 0.0
    else:
        t = math.log(depth) / math.log(max_depth)
    light = tuple(c + (1.0 - c) * 0.80 for c in base_rgb)  # near white
    dark = tuple(c * 0.45 for c in base_rgb)  # toward black
    return tuple(light[i] + t * (dark[i] - light[i]) for i in range(3)) + (
        1.0,
    )


def plot_reference_coverage(
    track: ReferenceTrack,
    *,
    wrap: Optional[int] = None,
    collapse: bool = True,
    palette: str = DEFAULT_PALETTE,
    colors: Optional[Dict[int, str]] = None,
    psm_color: str = DEFAULT_PSM_COLOR,
    signal_peptide: Optional[Tuple[int, int]] = None,
    glyco_sites: Optional[Sequence[int]] = None,
    db_track: Optional[Sequence[bool]] = None,
    max_rows: Optional[int] = None,
    title: Optional[str] = None,
    legend: bool = True,
    fig_width: float = 11.0,
    row_inch: float = 0.07,
    line_width: float = 3.0,
    tick_step: Optional[int] = None,
    group_order: Optional[Sequence[str]] = None,
    group_colors: Optional[Dict[str, str]] = None,
    rng_seed: int = 0,
    protein_label: Optional[str] = None,
):
    """Render one :class:`ReferenceTrack` to a matplotlib ``Figure``.

    The protein spans the full page width on a single row by default
    (``wrap=None``). With ``collapse`` (default), reads are reduced to their
    *maximal* spans — a read fully contained in a longer read is folded into
    it — and each displayed span is shaded darker where more reads were
    collapsed under it (a built-in depth read-out). The pileup is packed with
    minimal vertical spacing (``row_inch`` inches per row, ``line_width`` pt
    lines), so a deep protein stays on one compact panel instead of several
    pages. ``collapse=False`` draws every read as a uniform line. ``wrap``
    residues per panel re-introduces row wrapping; ``tick_step`` forces the
    x-axis tick spacing (default: coarse, auto). ``max_rows`` caps the rows
    shown (excess spans randomly subsampled with ``rng_seed``). Returns the
    Figure; the caller saves or shows it. ``palette`` names a reference-bar
    colour scheme (see :data:`PALETTES`); ``colors`` overrides individual
    status colours on top of it. ``title`` defaults to a per-protein summary;
    pass ``""`` to drop it (e.g. when the caption carries the stats).
    ``legend=False`` omits the legend (useful for stacked panels that share
    one). When the track's PSMs carry groups (from ``coverage_tracks``'
    ``group_of``), each group is piled up and collapsed *independently* and
    drawn in its own colour (``group_colors`` / ``group_order``,
    :data:`DEFAULT_GROUP_COLORS`), so each source's (e.g. each protease's)
    contribution is visible separately.

    ``signal_peptide`` ``(start, end)`` (1-based, inclusive, in reference
    coordinates) marks a cleaved signal peptide: the region is hatched over
    the reference bar and a dashed line drawn at the cleavage site, so one
    can see that coverage begins exactly at the mature N-terminus — a check
    on the reference mapping. Pass ``None`` (default) for chains with no
    cleaved signal peptide (e.g. antibody chains, or a retained signal).

    ``db_track`` is a per-position boolean (reference coordinates) marking
    where a confident (q<0.01) database-search peptide was found; it is drawn
    as a thin track — the sequenceable "ceiling", showing what could be
    obtained with the reference in hand against what the reference-free
    consensus actually recovered. ``glyco_sites`` (1-based Asn positions,
    e.g. UniProt N-linked sites) are violet lollipops and ``signal_peptide``
    a hatch: both annotate the DB track (whose gaps they explain — the glycan
    shifts the peptide mass and the signal peptide is cleaved off, so neither
    yields a bare-sequence match), and fall back onto the consensus bar when
    no ``db_track`` is given.
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    colors = {**PALETTES.get(palette, DEFAULT_COLORS), **(colors or {})}
    base_rgb = to_rgb(psm_color)
    # Derive a short label for the bar: caller-supplied, or the last
    # pipe-delimited segment of the FASTA id (e.g. "APOA4_HUMAN").
    _bar_label: str
    if protein_label is None:
        _bar_label = (
            track.name.rsplit("|", 1)[-1] if "|" in track.name else track.name
        )
    else:
        _bar_label = protein_label
    L = track.length
    width = wrap if wrap and wrap > 0 else max(L, 1)
    panels = [(lo, min(lo + width, L)) for lo in range(0, max(L, 1), width)]

    # Reads can be split into groups (e.g. one protease each), piled up and
    # collapsed independently so each group's contribution is visible.
    groups = list(group_order) if group_order else _psm_groups(track)
    if not groups:
        groups = [""]
    grouped = not (len(groups) == 1 and groups[0] == "")
    gcol = dict(DEFAULT_GROUP_COLORS, **(group_colors or {}))
    hue = {}
    for i, g in enumerate(groups):
        hue[g] = to_rgb(
            gcol.get(g, _GROUP_CYCLE[i % len(_GROUP_CYCLE)])
            if grouped
            else psm_color
        )

    # Vertical stack (row units, bottom-up): glyco lollipops hang under the
    # DB-search track, the DB track carries the signal-peptide hatch (both
    # *explain* where confident matches are possible), then a slim consensus
    # correct/incorrect bar, a gap, and the read pileup. With no DB track the
    # annotations fall back onto the consensus bar.
    has_db = db_track is not None
    bar_units = 2.6  # consensus (correct/incorrect) bar height, slim
    db_units = 2.6 if has_db else 0.0  # DB-search track height
    glyco_h = 2.0 if glyco_sites else 0.0  # zone for glyco lollipops
    gap_units = 2.0  # gap between consensus bar and first read row
    grp_gap = 1.5  # gap between stacked group sub-pileups
    if has_db:
        db_y0 = glyco_h  # DB track sits above the hanging-lollipop zone
        anno_y0, anno_units = db_y0, db_units  # SP hatch on the DB track
        glyco_stem_y0 = db_y0  # lollipops hang *below* the DB track
        glyco_ball_y = glyco_h * 0.25
        bar_y0 = db_y0 + db_units + 0.6
        reads_y0 = bar_y0 + bar_units + gap_units
    else:
        db_y0 = bar_y0 = 0.0
        anno_y0, anno_units = bar_y0, bar_units  # annotate the consensus bar
        glyco_stem_y0 = bar_units  # lollipops rise above the bar
        glyco_ball_y = bar_units + glyco_h * 0.7
        reads_y0 = bar_units + glyco_h + gap_units
    rng = np.random.default_rng(rng_seed)

    # Per panel, per group: collapse + pack.
    panel_data = []
    max_rows_seen = 0
    max_depth = 1
    for lo, hi in panels:
        gd = {}
        total = 0.0
        sub = False
        for g in groups:
            raw = _panel_spans(track, lo, hi, None if g == "" else g)
            items, rows, nrows, ss = _collapse_and_pack(
                raw, collapse, max_rows, rng
            )
            sub = sub or ss
            for _, _, depth in items:
                if depth is not None and depth.size:
                    max_depth = max(max_depth, int(depth.max()))
            gd[g] = (items, rows, nrows)
            total += max(nrows, 1 if grouped else 0) + (
                grp_gap if grouped else 0
            )
        panel_data.append((lo, hi, gd, total, sub))
        max_rows_seen = max(max_rows_seen, total)

    units = reads_y0 + max(max_rows_seen, 1)
    fig_h = max(2.2, len(panels) * units * row_inch + 1.0)
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(fig_width, fig_h), squeeze=False
    )
    axes = axes[:, 0]

    for ax, (lo, hi, gd, total, subsampled) in zip(axes, panel_data):
        # DB-search "achievable" track (q<0.01 peptides vs gaps) — the
        # sequenceable ceiling, and the canvas the SP/glyco marks annotate.
        if has_db:
            for s, w, hit in _bool_runs(db_track, lo, hi):
                ax.broken_barh(
                    [(s, w)],
                    (db_y0, db_units),
                    facecolors=DB_TRACK_COLORS[hit],
                    linewidth=0,
                )
        # Slim consensus correct/incorrect/uncovered bar.
        for val in (UNCOVERED, CORRECT, INCORRECT):
            segs = [
                (s, w)
                for s, w, v in _status_runs(track.status, lo, hi)
                if v == val
            ]
            if segs:
                ax.broken_barh(
                    segs,
                    (bar_y0, bar_units),
                    facecolors=colors[val],
                    linewidth=0,
                )
        # Protein name label centred on the DB-search track when present
        # (less colourful), falling back to the consensus bar otherwise.
        if _bar_label:
            _label_y0 = db_y0 if has_db else bar_y0
            _label_h = db_units if has_db else bar_units
            ax.text(
                (lo + hi) / 2,
                _label_y0 + _label_h / 2,
                _bar_label,
                ha="center",
                va="center",
                fontsize=5.5,
                color="white",
                fontweight="bold",
                clip_on=True,
                # Just enough halo to lift the label off the coloured bar.
                # The stroke is centred on the glyph outline, so half of it
                # bleeds inward: at 1.5 pt it swallowed 5.5 pt stems.
                path_effects=[
                    pe.withStroke(linewidth=0.6, foreground="black")
                ],
            )
        # Signal peptide and glyco sites annotate the DB track (they explain
        # which regions a confident match is even possible for), falling back
        # onto the consensus bar when no DB track is drawn.
        if signal_peptide is not None:
            # Positions sp_a..sp_b (1-based incl.) are residues 0..sp_b-1,
            # occupying x in [sp_a-1, sp_b); cleavage is the boundary x = sp_b.
            sp_a, sp_b = signal_peptide
            a, b = max(sp_a - 1, lo), min(sp_b, hi)
            if b > a:
                ax.broken_barh(
                    [(a, b - a)],
                    (anno_y0, anno_units),
                    facecolors="none",
                    edgecolors="#3A3A3A",
                    hatch="////",
                    linewidth=0.0,
                )
            if lo <= sp_b <= hi:
                ax.plot(
                    [sp_b, sp_b],
                    [anno_y0, anno_y0 + anno_units],
                    color="#3A3A3A",
                    linestyle="--",
                    linewidth=1.0,
                )
        if glyco_sites:
            xs = [s - 0.5 for s in glyco_sites if lo <= s - 1 < hi]
            for x in xs:
                ax.plot(
                    [x, x],
                    [glyco_stem_y0, glyco_ball_y],
                    color=DEFAULT_GLYCO_COLOR,
                    linewidth=0.7,
                    solid_capstyle="butt",
                    zorder=5,
                )
            if xs:
                ax.plot(
                    xs,
                    [glyco_ball_y] * len(xs),
                    linestyle="none",
                    marker="h",
                    markersize=4.0,
                    markerfacecolor=DEFAULT_GLYCO_COLOR,
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                    clip_on=False,
                    zorder=6,
                )
        y = reads_y0
        for g in groups:
            items, rows, nrows = gd[g]
            lines, lc = _pileup_segments(items, rows, y, hue[g], max_depth)
            if lines:
                ax.add_collection(
                    LineCollection(
                        lines,
                        colors=lc,
                        linewidths=line_width,
                        capstyle="butt",
                    )
                )
            if grouped and nrows > 0:
                ax.text(
                    lo - 0.01 * (hi - lo),
                    y + nrows / 2.0,
                    g,
                    ha="right",
                    va="center",
                    fontsize=6,
                    color=hue[g],
                )
            y += max(nrows, 1 if grouped else 0) + (grp_gap if grouped else 0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, reads_y0 + max(total, 1) + 1)
        ax.set_yticks([])
        ax.set_xlabel("residue position")
        if tick_step:
            ax.xaxis.set_major_locator(MultipleLocator(tick_step))
        else:
            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=12, integer=True, steps=[1, 2, 5, 10])
            )
        for spine in ("top", "left", "right"):
            ax.spines[spine].set_visible(False)

    if legend:
        handles = [
            Patch(facecolor=colors[CORRECT], label="correct"),
            Patch(facecolor=colors[INCORRECT], label="incorrect"),
            Patch(facecolor=colors[UNCOVERED], label="not covered"),
        ]
        if db_track is not None:
            handles.append(
                Patch(
                    facecolor=DB_TRACK_COLORS[True],
                    label="DB-search reachable (q<0.01)",
                )
            )
        if signal_peptide is not None:
            handles.append(
                Patch(
                    facecolor="white",
                    edgecolor="#3A3A3A",
                    hatch="////",
                    label="signal peptide (cleaved)",
                )
            )
        if glyco_sites:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    linestyle="none",
                    marker="h",
                    markerfacecolor=DEFAULT_GLYCO_COLOR,
                    markeredgecolor="white",
                    markersize=6,
                    color=DEFAULT_GLYCO_COLOR,
                    label="N-glycosylation",
                )
            )
        if grouped:
            for g in groups:
                handles.append(Line2D([0], [0], color=hue[g], lw=2.2, label=g))
        else:
            lbl = (
                "PSM span (darker = more reads)"
                if collapse
                else "matching PSM"
            )
            handles.append(
                Line2D(
                    [0],
                    [0],
                    lw=1.5,
                    label=lbl,
                    color=(
                        _depth_color(max_depth, base_rgb, max_depth)
                        if collapse
                        else psm_color
                    ),
                )
            )
        axes[0].legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0, 1.02),
            ncol=min(len(handles), 3),
            frameon=False,
            fontsize=8,
        )
    ttl = track.summary() if title is None else title
    if ttl:
        fig.suptitle(ttl, y=0.995, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98 if ttl else 1.0))
    return fig


def _resolve_ref_annotation(name, mapping):
    """Look up a per-reference annotation. Matches the track ``name`` exactly,
    else by any key that is a substring of it (so a bare accession like
    ``P06727`` resolves the FASTA id ``sp|P06727|APOA4_HUMAN``)."""
    if not mapping:
        return None
    if name in mapping:
        return mapping[name]
    for key, value in mapping.items():
        if key and key in name:
            return value
    return None


def render_tracks(
    tracks: Dict[str, ReferenceTrack],
    out_path: str,
    *,
    proteins: Optional[Sequence[str]] = None,
    signal_peptides: Optional[Dict[str, Tuple[int, int]]] = None,
    glyco_sites: Optional[Dict[str, Sequence[int]]] = None,
    db_tracks: Optional[Dict[str, Sequence[bool]]] = None,
    **plot_kw,
) -> List[str]:
    """Render selected ``tracks`` to ``out_path``. A ``.pdf`` target with
    several proteins becomes a multi-page PDF (one protein per page); other
    formats write one ``<stem>__<name>.<ext>`` file per protein (or exactly
    ``out_path`` for a single protein). Returns the paths written.

    ``signal_peptides`` / ``glyco_sites`` / ``db_tracks`` each map a reference
    id (or a substring/accession of it, see :func:`_resolve_ref_annotation`)
    to that protein's signal-peptide ``(start, end)`` span, N-glycosylation
    Asn positions, and per-position DB-search-reachable mask, respectively;
    each is passed to :func:`plot_reference_coverage`."""
    import os

    import matplotlib.pyplot as plt

    names = (
        list(proteins)
        if proteins
        else sorted(tracks, key=lambda n: tracks[n].covered_frac, reverse=True)
    )
    names = [n for n in names if n in tracks]
    if not names:
        raise ValueError("no matching reference with coverage to plot")

    def _fig(name):
        return plot_reference_coverage(
            tracks[name],
            signal_peptide=_resolve_ref_annotation(name, signal_peptides),
            glyco_sites=_resolve_ref_annotation(name, glyco_sites),
            db_track=_resolve_ref_annotation(name, db_tracks),
            **plot_kw,
        )

    stem, ext = os.path.splitext(out_path)
    written: List[str] = []
    if ext.lower() == ".pdf" and len(names) > 1:
        from matplotlib.backends.backend_pdf import PdfPages

        with PdfPages(out_path) as pdf:
            for n in names:
                fig = _fig(n)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
        written.append(out_path)
    elif len(names) == 1:
        fig = _fig(names[0])
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(out_path)
    else:
        for n in names:
            safe = n.replace("/", "_").replace("|", "_")
            path = f"{stem}__{safe}{ext}"
            fig = _fig(n)
            fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            written.append(path)
    return written


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="borgonovo-plot",
        description="Reference-coverage track plot for a known protein "
        "sequence (correct / incorrect / not-covered, plus the matching "
        "PSM pileup).",
    )
    parser.add_argument("consensus", help="consensus .npz from `assemble`")
    parser.add_argument(
        "-r", "--reference", required=True, help="reference FASTA"
    )
    parser.add_argument(
        "-o", "--out", required=True, help="output figure (.pdf/.png/.svg)"
    )
    parser.add_argument(
        "--protein",
        action="append",
        help="reference id to plot (repeatable; default: all covered)",
    )
    parser.add_argument(
        "--wrap",
        type=int,
        default=None,
        help="residues per panel row (default: whole protein on one row)",
    )
    parser.add_argument(
        "--no-collapse",
        action="store_true",
        help="draw every read (default: collapse identical-span reads)",
    )
    parser.add_argument(
        "--palette",
        choices=sorted(PALETTES),
        default=DEFAULT_PALETTE,
        help="reference-bar colour scheme (default: %(default)s)",
    )
    parser.add_argument(
        "--keep-duplicate-chains",
        action="store_true",
        help="plot every reference chain as given; by default a chain "
        "redundant with a longer one (an antibody heavy chain supplied "
        "with and without its C-terminal lysine, say) is collapsed onto "
        "it, since otherwise the two split the templates and each looks "
        "half covered",
    )
    parser.add_argument(
        "--no-title",
        action="store_true",
        help="omit the per-protein header (put the stats in the caption)",
    )
    parser.add_argument(
        "--no-legend",
        action="store_true",
        help="omit the legend (e.g. for stacked panels sharing one)",
    )
    parser.add_argument(
        "--tick-step",
        type=int,
        default=None,
        help="x-axis tick spacing in residues (default: coarse, auto)",
    )
    parser.add_argument(
        "--fig-width", type=float, default=11.0, help="figure width (inches)"
    )
    parser.add_argument(
        "--line-width", type=float, default=3.0, help="PSM line width (pt)"
    )
    parser.add_argument(
        "--signal-peptide",
        action="append",
        metavar="NAME:START-END",
        help="mark a cleaved signal peptide on a reference bar (1-based, "
        "inclusive; repeatable). NAME may be a substring/accession of the "
        "FASTA id, e.g. P06727:1-20",
    )
    parser.add_argument(
        "--glyco",
        action="append",
        metavar="NAME:POS[,POS...]",
        help="mark N-glycosylation Asn sites on a reference bar (1-based; "
        "repeatable). NAME may be a substring/accession of the FASTA id, "
        "e.g. P03951:90,126,163",
    )
    parser.add_argument("--min-identity", type=float, default=0.5)
    parser.add_argument("--min-overlap", type=int, default=10)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="cap stacked PSM rows per panel (subsample spans above it)",
    )
    parser.add_argument("--no-fold-il", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )
    assembly = load_assembly(args.consensus)
    references = read_fasta(args.reference)
    tracks = coverage_tracks(
        assembly,
        references,
        min_identity=args.min_identity,
        min_overlap=args.min_overlap,
        fold_il=not args.no_fold_il,
        collapse_duplicate_chains=not args.keep_duplicate_chains,
    )
    if not tracks:
        logger.warning(
            "no reference cleared --min-identity=%.2f; nothing to plot",
            args.min_identity,
        )
        return
    signal_peptides: Dict[str, Tuple[int, int]] = {}
    for spec in args.signal_peptide or []:
        try:
            name, span = spec.rsplit(":", 1)
            start, end = span.split("-")
            signal_peptides[name] = (int(start), int(end))
        except ValueError:
            parser.error(
                f"--signal-peptide expects NAME:START-END, got {spec!r}"
            )
    glyco_sites: Dict[str, List[int]] = {}
    for spec in args.glyco or []:
        try:
            name, poss = spec.rsplit(":", 1)
            glyco_sites[name] = [int(p) for p in poss.split(",") if p]
        except ValueError:
            parser.error(f"--glyco expects NAME:POS[,POS...], got {spec!r}")
    for t in sorted(tracks.values(), key=lambda x: -x.covered_frac):
        logger.info("%s", t.summary())
    written = render_tracks(
        tracks,
        args.out,
        proteins=args.protein,
        signal_peptides=signal_peptides or None,
        glyco_sites=glyco_sites or None,
        wrap=args.wrap,
        collapse=not args.no_collapse,
        palette=args.palette,
        tick_step=args.tick_step,
        fig_width=args.fig_width,
        line_width=args.line_width,
        max_rows=args.max_rows,
        title="" if args.no_title else None,
        legend=not args.no_legend,
    )
    for path in written:
        logger.info("wrote %s", path)


if __name__ == "__main__":
    main()
