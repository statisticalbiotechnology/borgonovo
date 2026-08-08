"""Tests for borgonovo.plotting.

The data half (coverage_tracks, read_fasta, interval packing) is numpy-only
and tested directly; the matplotlib renderer is exercised behind an
importorskip so the numpy-only CI still runs the rest.
"""

import numpy as np
import pytest

from borgonovo.assembly import Assembly
from borgonovo.plotting import (
    CORRECT,
    INCORRECT,
    UNCOVERED,
    _maximal_with_depth,
    _pack_intervals,
    coverage_tracks,
    read_fasta,
)

VOCAB = np.array(["A", "C", "D"])
# consensus chars per column: A C D A A D A C D  (position 4 is a miscall)
_CHAR_IDX = [0, 1, 2, 0, 0, 2, 0, 1, 2]
REF = "ACDACDACD"  # the true sequence; column 4 should read C, not A


def _toy_assembly():
    L, V = len(_CHAR_IDX), 3
    dist = np.full((L, V), 0.01)
    for c, idx in enumerate(_CHAR_IDX):
        dist[c, idx] = 1.0
    depth = np.full(L, 2, dtype=np.int64)
    return Assembly(
        dist=[dist],
        depth=[depth],
        vocab=VOCAB,
        token_masses=np.array([71.0, 103.0, 115.0]),
        decoding_order="N_to_C",
        placements={
            "f::1": (0, 0, 4),  # ref 0..4
            "f::2": (0, 3, 8),  # ref 3..8
        },
    )


def test_read_fasta(tmp_path):
    p = tmp_path / "r.fasta"
    p.write_text(">P1 desc here\nACDA\nCDACD\n>P2\nGGGG\n")
    seqs = read_fasta(str(p))
    assert seqs == {"P1": "ACDACDACD", "P2": "GGGG"}


def test_coverage_tracks_status_and_psms():
    tracks = coverage_tracks(
        _toy_assembly(), {"P1": REF}, min_identity=0.5, min_overlap=3
    )
    assert set(tracks) == {"P1"}
    t = tracks["P1"]
    assert t.length == 9
    # every position covered; exactly position 4 is incorrect.
    assert t.covered == 9
    assert t.status[4] == INCORRECT
    assert list(t.status).count(CORRECT) == 8
    assert UNCOVERED not in set(t.status.tolist())
    assert t.correct_of_covered == pytest.approx(8 / 9)
    # the two placed reads map to their reference spans.
    spans = sorted((s, e) for s, e, _src, _grp in t.psms)
    assert spans == [(0, 4), (3, 8)]


def test_coverage_tracks_groups_psms_by_source():
    # group_of tags each PSM; f::1 -> "A", f::2 -> "B".
    tracks = coverage_tracks(
        _toy_assembly(),
        {"P1": REF},
        min_overlap=3,
        group_of=lambda src: "A" if src.endswith("1") else "B",
    )
    t = tracks["P1"]
    groups = {grp for _s, _e, _src, grp in t.psms}
    assert groups == {"A", "B"}


def test_grouped_plot_smoke():
    pytest.importorskip("matplotlib")
    from borgonovo.plotting import plot_reference_coverage

    t = coverage_tracks(
        _toy_assembly(),
        {"P1": REF},
        min_overlap=3,
        group_of=lambda src: "A" if src.endswith("1") else "B",
    )["P1"]
    fig = plot_reference_coverage(t, group_order=["A", "B"])
    assert len(fig.axes) == 1
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_coverage_tracks_drops_low_identity_contaminant():
    # A reference the template does not match should get no track.
    tracks = coverage_tracks(
        _toy_assembly(), {"OTHER": "WWWWWWWWW"}, min_overlap=3
    )
    assert tracks == {}


def test_coverage_tracks_scores_a_template_overhanging_the_n_terminus():
    """A template that starts before the reference does must still cover
    it. Forcing it onto a contained window drops it below min_identity and
    reports the residues it recovers as uncovered - on nine-protease
    trastuzumab that was the whole heavy-chain N-terminus."""
    # the toy template reads ACDAADACD; hand the reference only its tail,
    # so the template overhangs the start by two residues.
    tail = REF[2:]
    tracks = coverage_tracks(_toy_assembly(), {"tail": tail}, min_overlap=3)
    tr = tracks["tail"]
    assert UNCOVERED not in list(tr.status)
    # the template's one miscall lands on this tail, the rest is correct
    assert list(tr.status).count(INCORRECT) == 1
    assert list(tr.status).count(CORRECT) == len(tail) - 1


def test_maximal_with_depth_collapses_subspans_and_counts():
    # (2,5) is contained in (0,9); (0,9) appears twice. Only the two maximal
    # spans (0,9) and (3,12) survive, and the depth profile counts every
    # contained read (including duplicates) per position.
    spans = [(0, 9), (0, 9), (2, 5), (3, 12)]
    out = _maximal_with_depth(spans)
    got = {(a, b): depth for a, b, depth in out}
    assert set(got) == {(0, 9), (3, 12)}
    d09 = got[(0, 9)]
    assert d09.size == 10  # positions 0..9
    # positions 2..5 are covered by both (0,9) copies + (2,5) = 3 reads;
    # position 0 only by the two (0,9) copies = 2.
    assert d09[0] == 2
    assert list(d09[2:6]) == [3, 3, 3, 3]
    # (3,12): containment needs start>=3 AND end<=12, so the (0,9) reads
    # (start 0) are NOT contained — only (3,12) itself is, depth all 1.
    d312 = got[(3, 12)]
    assert d312.size == 10  # positions 3..12
    assert (d312 == 1).all()
    assert (d09 >= 1).all()


def test_pack_intervals_rows():
    placed, nrows = _pack_intervals([(0, 4), (3, 8), (5, 9)])
    assert nrows == 2
    # (0,4) and (5,9) share row 0; (3,8) overlaps so goes to row 1.
    rows = {span[:2]: span[2] for span in placed}
    assert rows[(0, 4)] == rows[(5, 9)]
    assert rows[(3, 8)] != rows[(0, 4)]


def test_plot_reference_coverage_smoke():
    pytest.importorskip("matplotlib")
    from borgonovo.plotting import plot_reference_coverage

    t = coverage_tracks(_toy_assembly(), {"P1": REF}, min_overlap=3)["P1"]
    fig = plot_reference_coverage(t, wrap=5)
    # wrap=5 over 9 residues -> two panels.
    assert len(fig.axes) == 2
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_render_tracks_writes_file(tmp_path):
    pytest.importorskip("matplotlib")
    from borgonovo.plotting import render_tracks

    tracks = coverage_tracks(_toy_assembly(), {"P1": REF}, min_overlap=3)
    out = tmp_path / "cov.png"
    written = render_tracks(tracks, str(out))
    assert written == [str(out)]
    assert out.exists() and out.stat().st_size > 0


def test_resolve_ref_annotation_exact_and_substring():
    from borgonovo.plotting import _resolve_ref_annotation

    sps = {"P06727": (1, 20)}
    assert _resolve_ref_annotation("sp|P06727|APOA4_HUMAN", sps) == (1, 20)
    assert _resolve_ref_annotation("P06727", sps) == (1, 20)
    assert _resolve_ref_annotation("other", sps) is None
    assert _resolve_ref_annotation("anything", None) is None


def test_bool_runs():
    from borgonovo.plotting import _bool_runs

    mask = [True, True, False, True]
    assert list(_bool_runs(mask, 0, 4)) == [
        (0, 2, True),
        (2, 1, False),
        (3, 1, True),
    ]


def test_annotations_drawn_and_in_legend():
    pytest.importorskip("matplotlib")
    from borgonovo.plotting import plot_reference_coverage

    t = coverage_tracks(_toy_assembly(), {"P1": REF}, min_overlap=3)["P1"]
    db = [True] * 6 + [False] * 3
    fig = plot_reference_coverage(
        t, signal_peptide=(1, 3), glyco_sites=[5, 8], db_track=db
    )
    labels = [txt.get_text() for txt in fig.axes[0].get_legend().get_texts()]
    assert "signal peptide (cleaved)" in labels
    assert "N-glycosylation" in labels
    assert "DB-search reachable (q<0.01)" in labels
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_render_tracks_passes_annotations(tmp_path):
    pytest.importorskip("matplotlib")
    from borgonovo.plotting import render_tracks

    tracks = coverage_tracks(_toy_assembly(), {"P1": REF}, min_overlap=3)
    out = tmp_path / "cov.png"
    written = render_tracks(
        tracks,
        str(out),
        signal_peptides={"P1": (1, 3)},
        glyco_sites={"P1": [5, 8]},
        db_tracks={"P1": [True] * 6 + [False] * 3},
    )
    assert written == [str(out)]
    assert out.exists() and out.stat().st_size > 0


# ---- redundant reference chains --------------------------------------------
#
# Assignment is winner-takes-all per template, so two near-identical chains
# split the templates between them and each looks half covered. That is how
# the trastuzumab heavy chain, shipped with and without its C-terminal
# lysine, plotted at 18% instead of 96%.


def _seq_assembly(seqs):
    """Assembly whose templates spell ``seqs`` exactly, over VOCAB."""
    idx = {c: i for i, c in enumerate(VOCAB)}
    dists, depths = [], []
    for seq in seqs:
        d = np.full((len(seq), len(VOCAB)), 0.01)
        for c, ch in enumerate(seq):
            d[c, idx[ch]] = 1.0
        dists.append(d)
        depths.append(np.full(len(seq), 2, dtype=np.int64))
    return Assembly(
        dist=dists,
        depth=depths,
        vocab=VOCAB,
        token_masses=np.array([71.0, 103.0, 115.0]),
        decoding_order="N_to_C",
        placements={},
    )


# Non-periodic over VOCAB: a repeating reference would let every window
# match everywhere and no template would prefer one variant over the other.
_NONPER = "AACDDCADACCDAADCDDACAACDDCA"


def test_duplicate_chain_does_not_halve_coverage():
    """The trastuzumab case: one template reaches the C-terminus and so
    prefers the longer variant, the other fits both. Undeduplicated the two
    are assigned to different chains and each chain looks partly covered."""
    ref = _NONPER
    refs = {"hc": ref, "hc_plus_k": ref + "D"}
    head, tail = ref[:14], ref[13:] + "D"
    split = coverage_tracks(
        _seq_assembly([head, tail]), refs, collapse_duplicate_chains=False
    )
    assert len(split) == 2  # templates split across the two variants
    assert all(t.covered < len(ref) for t in split.values())  # each partial

    merged = coverage_tracks(_seq_assembly([head, tail]), refs)
    assert list(merged) == ["hc_plus_k"]  # collapsed onto the longer chain
    assert merged["hc_plus_k"].covered >= len(ref)  # whole chain covered


def test_distinct_chains_are_still_plotted_separately():
    hc = _NONPER
    lc = "CCCCCCCCCCCCCC"
    tracks = coverage_tracks(
        _seq_assembly([hc[:14], lc]), {"hc": hc, "lc": lc}
    )
    assert set(tracks) == {"hc", "lc"}
