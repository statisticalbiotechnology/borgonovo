"""Unit tests for the borgonovo template-bootstrap assembly."""

import numpy as np
import pytest

from borgonovo.assembly import (
    Assembly,
    Read,
    assembly_sequences,
    best_align,
    build_assembly,
    filter_by_closure,
    load_assembly,
    save_assembly,
)

# ---- helpers ---------------------------------------------------------------

# A 10-residue alphabet (+ stop) keeps toy truths non-repetitive so reads
# place at a unique offset. Masses are distinct so mass-closure works.
RES = "ACDEFGHKLM"
VOCAB = np.array(list(RES) + ["$"], dtype=object)
MASSES = np.array(
    [71.0, 103.0, 115.0, 129.0, 147.0, 57.0, 137.0, 128.0, 113.0, 131.0, 0.0]
)
CH2I = {c: i for i, c in enumerate(RES)}

# A non-repetitive length-20 truth over the alphabet.
TRUTH = "ACDEFGHKLMKHFGEDCMAL"


def _meta():
    return dict(
        vocab=VOCAB,
        token_masses=MASSES,
        decoding_order="N_to_C",
    )


def _make_read(seq, *, conf=0.9, src="r"):
    """Toy read whose argmax spells ``seq`` with confidence ``conf``."""
    idx = [CH2I[c] for c in seq]
    L = len(idx)
    P = np.full(
        (L, len(VOCAB)), (1 - conf) / (len(VOCAB) - 1), dtype=np.float32
    )
    for i, t in enumerate(idx):
        P[i] = (1 - conf) / (len(VOCAB) - 1)
        P[i, t] = conf
    cum = np.concatenate([[0.0], np.cumsum(MASSES[idx])])
    return Read(
        profile=P,
        cum_mass=cum,
        precursor_mass=float(cum[-1]),
        src=src,
    )


def _tiling_reads(truth=TRUTH, win=12, step=2, conf=0.9):
    """Reads tiling ``truth`` in overlapping windows."""
    reads = []
    k = 0
    for off in range(0, len(truth) - win + 1, step):
        reads.append(
            _make_read(truth[off : off + win], conf=conf, src=f"r{k}")
        )
        k += 1
    return reads


# ---- tests -----------------------------------------------------------------


def test_assembly_reconstructs_truth_from_overlapping_reads():
    """Overlapping reads sampling a truth sequence should assemble into a
    single template whose consensus is the truth."""
    reads = _tiling_reads()
    assembly = build_assembly(reads, _meta(), min_template_reads=1)
    assert assembly.n_templates == 1
    seqs = assembly_sequences(assembly)
    assert len(seqs) == 1
    seq, conf = seqs[0]
    assert seq == TRUTH
    assert conf.mean() > 0.85
    # Every read got a placement recorded for re-decoding.
    assert len(assembly.placements) == len(reads)


def test_assembly_empty_input():
    assembly = build_assembly([], _meta())
    assert assembly.n_templates == 0
    assert assembly_sequences(assembly) == []
    assert assembly.placements == {}


def test_assembly_corrects_a_minority_miscall():
    """A read with one wrong residue must not corrupt the consensus when
    the majority of overlapping reads are correct (column vote)."""
    reads = _tiling_reads(conf=0.9)
    # Corrupt one residue of one read (flip a middle position).
    bad = list(TRUTH[2:14])
    bad[5] = "M" if bad[5] != "M" else "A"
    reads.append(_make_read("".join(bad), conf=0.9, src="bad"))
    assembly = build_assembly(reads, _meta(), min_template_reads=1)
    seq, _ = assembly_sequences(assembly)[0]
    assert seq == TRUTH


def test_column_prior_points_at_consensus_residue():
    reads = _tiling_reads()
    assembly = build_assembly(reads, _meta(), min_template_reads=1)
    # Column 5 of template 0 should vote for TRUTH[5].
    prior = assembly.column_prior(0, 5)
    assert prior is not None
    assert prior.sum() == pytest.approx(1.0, abs=1e-5)
    top = str(VOCAB[int(prior.argmax())])
    assert top[0] == TRUTH[5]
    # Out-of-range column → no prior.
    assert assembly.column_prior(0, 10_000) is None


def test_column_prior_cache_matches_naive_normalization():
    # The memoized per-template normalisation must equal a fresh
    # column-by-column normalisation, and stay consistent across repeated
    # calls (the cache is filled on first access).
    reads = _tiling_reads()
    assembly = build_assembly(reads, _meta(), min_template_reads=1)
    d = assembly.dist[0]
    for col in range(d.shape[0]):
        cached = assembly.column_prior(0, col)
        s = float(d[col].sum())
        if assembly.depth[0][col] < 2 or s <= 0:
            assert cached is None
            continue
        naive = (d[col] / s).astype(np.float32)
        assert np.allclose(cached, naive, atol=1e-6)
        assert np.allclose(assembly.column_prior(0, col), naive, atol=1e-6)


def test_save_load_roundtrip(tmp_path):
    reads = _tiling_reads()
    assembly = build_assembly(reads, _meta(), min_template_reads=1)
    path = tmp_path / "c.npz"
    save_assembly(assembly, str(path))
    loaded = load_assembly(str(path))
    assert loaded.n_templates == assembly.n_templates
    assert (
        assembly_sequences(loaded)[0][0] == assembly_sequences(assembly)[0][0]
    )
    assert loaded.placements == assembly.placements
    # Column priors survive the round-trip.
    a = assembly.column_prior(0, 5)
    b = loaded.column_prior(0, 5)
    assert np.allclose(a, b, atol=1e-5)


def test_best_align_finds_offset_and_tolerates_substitution():
    cons = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int16)
    # Read matches cons[2:10] with one substitution at local index 3.
    read = np.array([2, 3, 4, 99, 6, 7, 8, 9], dtype=np.int16)
    res = best_align(cons, read, min_overlap=8)
    assert res is not None
    off, ident, ovl = res
    assert off == 2
    assert ovl == 8
    assert ident == pytest.approx(7 / 8)


def test_best_align_rejects_short_overlap():
    cons = np.array([0, 1, 2, 3], dtype=np.int16)
    read = np.array([2, 3], dtype=np.int16)
    assert best_align(cons, read, min_overlap=8) is None


# ---- mass closure (unchanged helper, retained) -----------------------------


def _open_read(seq, *, extra_mass, src):
    r = _make_read(seq, src=src)
    return Read(
        profile=r.profile,
        cum_mass=r.cum_mass,
        precursor_mass=r.precursor_mass + extra_mass,
        src=src,
    )


def test_mass_closure_filter_drops_open_reads():
    closing = [_make_read("ACDEF", src=f"c{i}") for i in range(4)]
    junk = [
        _open_read("ACD", extra_mass=50.0, src="j0"),
        _open_read("ACDE", extra_mass=-30.0, src="j1"),
    ]
    kept, dropped, offset = filter_by_closure(closing + junk, ppm=50.0)
    assert offset == pytest.approx(0.0, abs=0.05)
    assert {r.src for r in kept} == {"c0", "c1", "c2", "c3"}
    assert set(dropped) == {"j0", "j1"}


def test_closure_clean_reads_seed_scaffold():
    """Reads that fail closure are still recruited, but only closing reads
    seed the scaffold; assembly succeeds with a junk read mixed in."""
    reads = _tiling_reads()
    reads.append(_open_read(TRUTH[0:12], extra_mass=40.0, src="junk"))
    assembly = build_assembly(
        reads, _meta(), min_template_reads=1, closure_ppm=50.0
    )
    seq, _ = assembly_sequences(assembly)[0]
    assert seq == TRUTH


def test_consensus_prunes_low_depth_columns():
    """min_depth_frac drops columns below a fraction of the median depth
    (the low-coverage misframed tails), leaving the high-depth core."""
    V = len(VOCAB)
    dist = np.zeros((4, V), dtype=np.float32)
    for c, ch in enumerate("ACDE"):
        dist[c, CH2I[ch]] = 1.0
    depth = np.array([10, 10, 10, 1], dtype=np.int32)  # last col low-depth
    asm = Assembly(
        dist=[dist],
        depth=[depth],
        vocab=VOCAB,
        token_masses=MASSES,
        decoding_order="N_to_C",
    )
    assert asm.consensus(0)[0] == "ACDE"  # no pruning
    assert asm.consensus(0, min_depth_frac=0.4)[0] == "ACD"  # drops depth-1


def test_gapped_recruit_still_reconstructs_truth():
    """The gapped recruit path must reconstruct the truth on clean toy
    reads (parity with the ungapped default)."""
    reads = _tiling_reads()
    assembly = build_assembly(
        reads, _meta(), min_template_reads=1, gapped=True
    )
    seq, _ = assembly_sequences(assembly)[0]
    assert seq == TRUTH


def test_gapped_align_absorbs_insertion():
    from borgonovo.assembly import gapped_align

    cons = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int16)
    # read == cons[2:10] with an extra residue inserted at local index 3
    read = np.array([2, 3, 4, 99, 5, 6, 7, 8, 9], dtype=np.int16)
    res = gapped_align(cons, read, 2, 4, 6)
    assert res is not None
    pairs, overlap, ident = res
    # the inserted 99 (read idx 3) is not voted; the rest map in-frame
    assert ident == 1.0
    assert 3 not in {ri for ri, _ in pairs}


def test_mass_align_credits_isobaric_block_without_voting_it():
    """A read that tokenised a Q as the isobaric GA must keep its frame
    (high identity, so it places) yet cast no vote into the ambiguous Q
    column — the failure mode of both the ungapped and gapped aligners."""
    from borgonovo.assembly import _AA_MONO, best_align, mass_align

    alpha = "ACDEFGHKLMNPQRSTVWY"
    idx = {c: k for k, c in enumerate(alpha)}
    aa_mass = np.array([_AA_MONO[c] for c in alpha], dtype=np.float64)
    enc = lambda s: np.array([idx[c] for c in s], dtype=np.int16)  # noqa: E731

    cons = enc("PEPTLDEQKRVLNGFATSY")  # Q is template column 7
    read = enc("PEPTLDEGAKRVLNGFATSY")  # GA where the template has Q

    # the default ungapped aligner collapses on the isobaric length slip
    _off, ung_id, _ovl = best_align(cons, read, 8)
    assert ung_id < 0.7

    anchor = best_align(cons, read, 8)[0]
    res = mass_align(cons, read, anchor, 4, 8, aa_mass)
    assert res is not None
    pairs, overlap, ident = res
    assert ident > 0.95  # block credited -> read places (>= T_RECRUIT)
    cols = {col for _ri, col in pairs}
    assert 7 not in cols  # the Q column gets no (wrong) vote
    # frame maintained downstream: the read's K maps to template column 8
    k_to_8 = [ri for ri, col in pairs if col == 8]
    assert k_to_8 and read[k_to_8[0]] == idx["K"]


def test_mass_aware_recruit_still_reconstructs_truth():
    """Parity: the mass-aware recruit path reconstructs the truth on clean
    toy reads, exactly like the ungapped default and the gapped path."""
    reads = _tiling_reads()
    assembly = build_assembly(
        reads, _meta(), min_template_reads=1, mass_aware=True
    )
    seq, _ = assembly_sequences(assembly)[0]
    assert seq == TRUTH


def test_mass_aware_recruits_isobaric_reads():
    """End-to-end: reads tokenising a K as the isobaric GA (57+71==128 in
    the toy table) are recruited and vote in-frame, so the consensus still
    recovers the truth and the isobaric reads get a placement (recall)."""
    truth = "ACDEFHLMKCDEFHLMAC"  # single K (idx 8); no other 'G'/'GA'
    reads = []
    for k, off in enumerate(range(0, len(truth) - 10 + 1)):
        reads.append(_make_read(truth[off : off + 10], conf=0.95, src=f"k{k}"))
    iso_srcs = []
    for off in (3, 4, 5):  # windows spanning the K
        win = truth[off : off + 10]
        assert "K" in win
        src = f"iso{off}"
        iso_srcs.append(src)
        reads.append(_make_read(win.replace("K", "GA"), conf=0.9, src=src))

    asm = build_assembly(reads, _meta(), min_template_reads=5, mass_aware=True)
    seq0, _ = assembly_sequences(asm)[0]
    assert seq0 == truth
    placed = set(asm.placements)
    assert all(s in placed for s in iso_srcs)


def test_mass_block_accuracy_credits_isobaric_not_substitution():
    from borgonovo.assembly import mass_block_accuracy

    # exact match -> both 1.0
    aa, ma = mass_block_accuracy("ACDEFGHK", "ACDEFGHK")
    assert aa == pytest.approx(1.0)
    assert ma == pytest.approx(1.0)

    # Q (128.0586) == GA (128.0586): mass credits the isobaric block, the
    # exact-residue identity does not.
    aa, ma = mass_block_accuracy("PEPQK", "PEPGAK")
    assert ma > aa
    assert ma == pytest.approx(1.0, abs=1e-6)

    # K vs Q differ by 0.036 Da (not isobaric) -> a real substitution, so
    # mass accuracy gets no extra credit over AA identity.
    aa2, ma2 = mass_block_accuracy("PEPKK", "PEPQK")
    assert ma2 == pytest.approx(aa2)
    assert aa2 < 1.0


def test_mass_block_accuracy_absorbs_local_indel():
    from borgonovo.assembly import mass_block_accuracy

    # One inserted residue mid-contig: a fixed window would misframe the
    # tail, but the banded gapped score keeps the rest aligned.
    ref = "ACDEFGHKLMNPQRST"
    contig = "ACDEFGWHKLMNPQRST"  # extra 'W' after position 6
    aa, _ = mass_block_accuracy(contig, ref)
    assert aa > 0.85


def test_assembly_dataclass_consensus_skips_empty_columns():
    """An Assembly with a zero-depth column should drop it from the
    consensus string rather than emit a placeholder."""
    V = len(VOCAB)
    dist = np.zeros((3, V), dtype=np.float32)
    dist[0, CH2I["A"]] = 2.0
    dist[2, CH2I["C"]] = 1.0  # column 1 stays empty
    depth = np.array([2, 0, 1], dtype=np.int32)
    asm = Assembly(
        dist=[dist],
        depth=[depth],
        vocab=VOCAB,
        token_masses=MASSES,
        decoding_order="N_to_C",
    )
    seq, conf = asm.consensus(0)
    assert seq == "AC"
    assert conf.size == 2


def test_build_batch_priors_maps_placements_to_columns():
    """The shared prior-builder maps each placed spectrum's decode step to
    the right consensus column (reverse: c1-step, forward: c0+step) and
    returns None for unplaced spectra."""
    from borgonovo.assembly import build_batch_priors

    class _Asm:
        placements = {"f::1": (0, 2, 7), "f::2": (1, 0, 3)}

        def column_prior(self, tid, col):
            return np.array([tid, col], dtype=float)  # tag for checking

    a = _Asm()
    srcs = ["f::1", "f::2", "f::missing"]

    priors, n = build_batch_priors(a, srcs, reverse=True)
    assert n == 2
    assert priors[2] is None  # unplaced spectrum gets no prior
    np.testing.assert_array_equal(priors[0](0), [0, 7])  # c1=7 - step 0
    np.testing.assert_array_equal(priors[0](3), [0, 4])  # c1=7 - step 3
    np.testing.assert_array_equal(priors[1](0), [1, 3])  # c1=3 - step 0

    priors_f, n_f = build_batch_priors(a, srcs, reverse=False)
    assert n_f == 2
    np.testing.assert_array_equal(priors_f[0](0), [0, 2])  # c0=2 + step 0
    np.testing.assert_array_equal(priors_f[0](2), [0, 4])  # c0=2 + step 2
