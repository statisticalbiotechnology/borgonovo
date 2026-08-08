"""Unit tests for the per-contig panel scorer (manuscript Table 1).

Numpy-only, like the module under test: these run without casanovo.
"""

import numpy as np
import pytest

from borgonovo.panel_score import (
    _as_int,
    best_window,
    dedupe_chains,
    fold,
    format_table,
    read_fasta,
    score_panel,
    score_protein,
)

REF = "ACDEFGHKLMNPQRSTVWYACDEFGHKLMNPQRSTVWY"
#: Same length but *not* a tandem repeat: the overhang tests need a
#: reference where a shifted placement is not an equally good alternative.
NREF = "ACDEFGHKLMNPQRSTVWY" + "YWVTSRQPNMLKHGFEDCA"


def _write(tmp_path, name, entries):
    path = tmp_path / name
    path.write_text(
        "".join(">%s\n%s\n" % (k, v) for k, v in entries), encoding="utf8"
    )
    return path


# ---- primitives ------------------------------------------------------------


def test_fold_folds_isoleucine_onto_leucine():
    assert fold("iIlL") == "LLLL"


def test_read_fasta_folds_and_preserves_order(tmp_path):
    p = _write(tmp_path, "r.fasta", [("b", "IIII"), ("a", "CCCC")])
    seqs = read_fasta(str(p))
    assert list(seqs) == ["b", "a"]
    assert seqs["b"] == "LLLL"


def test_best_window_finds_exact_offset():
    ref = np.array([0, 1, 2, 3, 4], dtype=np.int16)
    start, idn = best_window(np.array([2, 3], dtype=np.int16), ref)
    assert (start, idn) == (2, 1.0)


def test_best_window_places_a_contig_overhanging_the_n_terminus():
    """A contig running off the start must keep its frame, not be forced
    onto a contained window (which strands the residues it recovers)."""
    start, idn = best_window(_as_int("WWW" + NREF[:20]), _as_int(NREF))
    assert start == -3
    assert idn == pytest.approx(20 / 23)


def test_best_window_places_a_contig_overhanging_the_c_terminus():
    start, idn = best_window(_as_int(NREF[-20:] + "WWW"), _as_int(NREF))
    assert start == len(NREF) - 20
    assert idn == pytest.approx(20 / 23)


def test_best_window_prefers_a_full_placement_over_a_terminal_sliver():
    """Ranking is by match count, not identity, so a short sliver hanging
    off the end at 100% must not beat a longer placement on the chain."""
    start, idn = best_window(_as_int(NREF[:19] + "H" * 11), _as_int(NREF))
    assert start == 0
    assert idn == pytest.approx(19 / 30)


def test_best_window_refuses_an_overlap_below_the_floor():
    """Half the contig has to land on the chain, so one hanging almost
    entirely off an end cannot be placed on its last few residues."""
    start, idn = best_window(_as_int(NREF[:3] + "W" * 30), _as_int(NREF))
    assert idn < 0.5
    assert start >= 0


def test_best_window_handles_contig_longer_than_reference():
    ref = np.array([0, 1, 2], dtype=np.int16)
    start, idn = best_window(np.array([0, 1, 2, 3], dtype=np.int16), ref)
    assert (start, idn) == (0, pytest.approx(0.75))


# ---- assignment semantics --------------------------------------------------


def test_perfect_contig_scores_one_and_covers_its_span():
    refs = {"p": REF}
    row = score_protein([REF[:10]], refs)
    assert row["fixed"] == pytest.approx(1.0)
    assert row["assigned"] == 1
    # 10 of 38 residues covered
    assert row["coverage"] == pytest.approx(100 * 10 / len(REF))


def test_contig_below_floor_is_dropped_from_both_ends():
    """An unassignable contig must not enter numerator or denominator."""
    refs = {"p": REF}
    junk = "WWWWWWWWWW"
    clean = score_protein([REF[:10]], refs)
    withjunk = score_protein([REF[:10], junk], refs)
    assert withjunk["assigned"] == 1
    assert withjunk["fixed"] == pytest.approx(clean["fixed"])
    assert withjunk["coverage"] == pytest.approx(clean["coverage"])


def test_returns_none_when_nothing_clears_the_floor():
    assert score_protein(["WWWWWWWWWW"], {"p": REF}) is None


def test_min_identity_is_configurable():
    refs = {"p": REF}
    # one substitution in 10 -> identity 0.9
    contig = "W" + REF[1:10]
    assert score_protein([contig], refs, min_identity=0.5)["assigned"] == 1
    assert score_protein([contig], refs, min_identity=0.95) is None


def test_contig_is_assigned_to_its_best_reference():
    """A contig matching chain b must be credited to b, not to a."""
    other = "WYWYWYWYWYWYWYWYWYWY"
    refs = {"a": other, "b": REF}
    row = score_protein([REF[:10]], refs)
    assert row["fixed"] == pytest.approx(1.0)
    assert row["reflen"] == len(REF)  # only the covered chain counts


# ---- multi-chain denominator ----------------------------------------------


def test_uncovered_chain_excluded_by_default_included_with_all_chains():
    """The flag acts on genuinely distinct chains, covered or not."""
    other = "WYWYWYWYWYWYWYWYWYWY"
    refs = {"hc": REF, "lc": other}
    contigs = [REF[:10]]
    default = score_protein(contigs, refs)
    every = score_protein(contigs, refs, all_chains=True)
    assert default["reflen"] == len(REF)
    assert every["reflen"] == len(REF) + len(other)
    assert every["coverage"] < default["coverage"]


def test_terminal_variant_chains_collapse_onto_the_longest():
    """trastuzumab ships its heavy chain with and without a C-terminal K.

    The two are one chain, not two, so only the longer enters the
    denominator - even under ``all_chains``, which is about *uncovered*
    chains rather than redundant ones.
    """
    refs = {"hc": REF, "hc_plus_k": REF + "K"}
    contigs = [REF[:10]]
    default = score_protein(contigs, refs)
    every = score_protein(contigs, refs, all_chains=True)
    assert default["reflen"] == len(REF) + 1
    assert every["reflen"] == len(REF) + 1


def test_redundant_chain_does_not_halve_coverage():
    """Regression: both variants attracting contigs must not double the
    denominator (96.4% -> 60.5% on 9-protease trastuzumab)."""
    refs = {"hc": REF, "hc_plus_k": REF + "K"}
    # one contig stops short of the C-terminus (matches either variant),
    # one runs through it (matches only the +K variant)
    contigs = [REF[:20], REF[18:] + "K"]
    row = score_protein(contigs, refs)
    assert row["reflen"] == len(REF) + 1
    assert row["coverage"] == pytest.approx(100.0)


def test_distinct_chains_are_never_merged():
    """A light chain is not a redundant variant of a heavy chain."""
    refs = {"hc": REF, "lc": "WYWYWYWYWYWYWYWYWYWY"}
    assert len(dedupe_chains(refs)) == 2


def test_short_chain_that_is_a_subsequence_survives():
    """Only near-equal-length containment is redundancy."""
    refs = {"long": REF, "short": REF[:10]}
    assert len(dedupe_chains(refs)) == 2


def test_single_chain_unaffected_by_all_chains():
    refs = {"p": REF}
    a = score_protein([REF[:10]], refs)
    b = score_protein([REF[:10]], refs, all_chains=True)
    assert a["reflen"] == b["reflen"]
    assert a["coverage"] == pytest.approx(b["coverage"])


# ---- panel driver ----------------------------------------------------------


def test_score_panel_discovers_both_contig_naming_conventions(tmp_path):
    refs_dir = tmp_path / "refs"
    asm_dir = tmp_path / "asm"
    refs_dir.mkdir()
    asm_dir.mkdir()
    _write(refs_dir, "P1.fasta", [("P1", REF)])
    _write(refs_dir, "P2.fasta", [("P2", REF)])
    _write(asm_dir, "P1.bestpath.fasta", [("c1", REF[:12])])
    _write(asm_dir, "P2.pooled.bestpath.fasta", [("c1", REF[:12])])
    rows = score_panel(str(asm_dir), str(refs_dir))
    assert [p for p, _ in rows] == ["P1", "P2"]


def test_score_panel_skips_short_contigs(tmp_path):
    refs_dir = tmp_path / "refs"
    asm_dir = tmp_path / "asm"
    refs_dir.mkdir()
    asm_dir.mkdir()
    _write(refs_dir, "P1.fasta", [("P1", REF)])
    _write(asm_dir, "P1.bestpath.fasta", [("short", REF[:4])])
    assert score_panel(str(asm_dir), str(refs_dir)) == []


def test_format_table_reports_unweighted_mean():
    rows = [
        (
            "A",
            {
                "reflen": 10,
                "assigned": 1,
                "coverage": 100.0,
                "fixed": 1.0,
                "fair": 1.0,
                "mass": 1.0,
            },
        ),
        (
            "B",
            {
                "reflen": 10,
                "assigned": 1,
                "coverage": 50.0,
                "fixed": 0.5,
                "fair": 0.5,
                "mass": 0.5,
            },
        ),
    ]
    last = format_table(rows).splitlines()[-1]
    assert last.startswith("mean")
    assert "75%" in last
    assert "0.750" in last
