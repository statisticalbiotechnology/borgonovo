"""Unit tests for the borgonovo template-bootstrap assembly."""

import numpy as np
import pytest

from borgonovo.assembly import (
    Assembly,
    Read,
    assembly_sequences,
    best_align,
    build_assembly,
    cross_protease_support,
    filter_by_closure,
    infer_protease,
    load_assembly,
    load_protease_map,
    peptide_repeats,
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


def _make_read(seq, *, conf=0.9, src="r", charge=2):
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
        charge=charge,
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


def _tier_reads(n_trusted=4, n_untrusted=8, charge_hi=6, len_hi=None):
    """``n_trusted`` clean charge-2 reads of TRUTH plus ``n_untrusted``
    high-charge reads carrying a miscall at position 5 — i.e. the untrusted
    tier is in the *majority* at that column."""
    mutant = TRUTH[:5] + "M" + TRUTH[6:]
    reads = [
        _make_read(TRUTH, src=f"lo{i}", charge=2) for i in range(n_trusted)
    ]
    reads += [
        _make_read(mutant, src=f"hi{i}", charge=charge_hi)
        for i in range(n_untrusted)
    ]
    return reads


def test_untrusted_majority_is_outvoted_by_trusted_minority():
    """A high-charge majority miscall wins the column with equal votes, but
    loses once the untrusted tier is down-weighted."""
    reads = _tier_reads()
    plain = build_assembly(reads, _meta(), min_template_reads=1)
    assert assembly_sequences(plain)[0][0][5] == "M"  # majority miscall wins

    tiered = build_assembly(
        reads,
        _meta(),
        min_template_reads=1,
        trust_max_charge=4,
        trust_weight=0.2,
        trust_mode="fixed",
    )
    assert assembly_sequences(tiered)[0][0] == TRUTH


def test_trust_tier_can_key_on_read_length_instead_of_charge():
    """The same mechanism keyed on decoded length: long reads are the
    untrusted tier regardless of charge."""
    short = [_make_read(TRUTH[:12], src=f"s{i}", charge=2) for i in range(4)]
    mutant = TRUTH[:5] + "M" + TRUTH[6:]
    long_bad = [_make_read(mutant, src=f"l{i}", charge=2) for i in range(8)]
    reads = short + long_bad
    plain = build_assembly(reads, _meta(), min_template_reads=1)
    assert plain.consensus(0)[0][5] == "M"

    tiered = build_assembly(
        reads,
        _meta(),
        min_template_reads=1,
        trust_max_length=12,
        trust_weight=0.1,
        trust_mode="fixed",
    )
    assert tiered.consensus(0)[0][5] == TRUTH[5]


def test_adaptive_trust_keeps_untrusted_only_columns():
    """Adaptive down-weighting must not cost coverage: where no trusted read
    reaches, the untrusted tier still carries the column at full weight."""
    trusted = [_make_read(TRUTH[:12], src=f"s{i}", charge=2) for i in range(4)]
    untrusted = [_make_read(TRUTH, src=f"h{i}", charge=7) for i in range(6)]
    asm = build_assembly(
        trusted + untrusted,
        _meta(),
        min_template_reads=1,
        trust_max_charge=4,
        trust_weight=0.1,
        trust_mode="adaptive",
    )
    seq, _ = asm.consensus(0)
    assert seq == TRUTH  # the untrusted-only tail survives
    # ... and the tail is recorded as untrusted-carried, with an effective
    # depth below the raw read count.
    assert asm.depth_hi[0][-1] > 0 and asm.depth_lo[0][-1] == 0
    assert asm.wdepth[0][0] < asm.depth[0][0]  # covered column: discounted
    assert asm.wdepth[0][-1] == asm.depth[0][-1]  # uncovered: full weight


def test_weighted_depth_pruning_targets_untrusted_only_columns():
    """--prune-weighted-depth judges a column by the evidence that actually
    backs it, so an untrusted-only tail prunes before a trusted one."""
    trusted = [_make_read(TRUTH[:12], src=f"s{i}", charge=2) for i in range(8)]
    untrusted = [_make_read(TRUTH, src=f"h{i}", charge=7) for i in range(6)]
    asm = build_assembly(
        trusted + untrusted,
        _meta(),
        min_template_reads=1,
        trust_max_charge=4,
        trust_weight=0.1,
        trust_mode="fixed",
    )
    raw = assembly_sequences(asm, min_depth_frac=0.4)[0][0]
    weighted = assembly_sequences(
        asm, min_depth_frac=0.4, weighted_depth=True
    )[0][0]
    assert len(weighted) < len(raw)


def test_low_seed_scaffold_extends_but_never_founds_a_template():
    """``low-seed``: an untrusted read may lengthen a template a trusted
    read established, but a template made only of untrusted reads (an
    unrelated background peptide) is never founded."""
    trusted = [_make_read(TRUTH[:12], src=f"s{i}", charge=2) for i in range(6)]
    # long reads: half extend TRUTH, half spell an unrelated sequence
    other = "MLKHGFEDCAMLKHGFEDCA"
    extending = [_make_read(TRUTH, src=f"e{i}", charge=7) for i in range(6)]
    background = [_make_read(other, src=f"b{i}", charge=7) for i in range(6)]
    reads = trusted + extending + background

    seeded = build_assembly(
        reads, _meta(), min_template_reads=1, trust_max_length=12
    )
    seeds = {s for s, _ in assembly_sequences(seeded)}
    assert any(other[:12] in s for s in seeds)  # background got a template

    low_seed = build_assembly(
        reads,
        _meta(),
        min_template_reads=1,
        trust_max_length=12,
        trust_scaffold="low-seed",
    )
    seqs = [s for s, _ in assembly_sequences(low_seed)]
    assert not any(other[:12] in s for s in seqs)  # no untrusted-only template
    assert any(s.startswith(TRUTH[:12]) and len(s) > 12 for s in seqs)


def test_trust_length_pct_sets_the_cut_from_the_data():
    """The length cut can be taken from a percentile of the run's own read
    lengths, so it adapts to the digest instead of being hard-coded."""
    short = [_make_read(TRUTH[:12], src=f"s{i}", charge=2) for i in range(8)]
    mutant = TRUTH[:5] + "M" + TRUTH[6:]
    long_bad = [_make_read(mutant, src=f"l{i}", charge=2) for i in range(2)]
    asm = build_assembly(
        short + long_bad,
        _meta(),
        min_template_reads=1,
        trust_length_pct=60,  # -> cut at 12 residues here
        trust_scaffold="low-only",
    )
    # the long reads no longer extend the template past the trusted core
    assert len(asm.consensus(0)[0]) == 12
    assert asm.depth_hi[0].sum() > 0  # ... but they did recruit and vote


def test_load_profiles_charge_range_and_read_charge(tmp_path):
    """load_profiles carries the precursor charge onto each Read and can
    restrict to a charge range (for per-charge-state model mixing)."""
    from borgonovo.assembly import load_profiles

    V = len(VOCAB)
    seqs = ["ACDEFGHKLM", "MLKHGFEDCA"]
    charges = [2, 6]
    profiles = []
    for s in seqs:
        P = np.zeros((len(s), V), dtype=np.float32)
        for i, ch in enumerate(s):
            P[i, CH2I[ch]] = 1.0
        profiles.append(P)
    path = tmp_path / "p.npz"
    np.savez(
        path,
        profiles_concat=np.concatenate(profiles),
        lengths=np.array([len(s) for s in seqs], dtype=np.int32),
        peak_file=np.array(["f.mzML", "f.mzML"]),
        scan_id=np.array(["1", "2"]),
        precursor_mz=np.array([500.0, 400.0]),
        precursor_charge=np.array(charges, dtype=np.int32),
        precursor_mass=np.array([1000.0, 2400.0]),
        token_masses=MASSES,
        vocab_tokens=VOCAB.astype(str),
        stop_int=np.int32(10),
        decoding_order="N_to_C",
    )
    reads, _meta_out = load_profiles([str(path)])
    assert [r.charge for r in reads] == charges
    low, _ = load_profiles([str(path)], max_charge=4)
    high, _ = load_profiles([str(path)], min_charge=5)
    assert [r.charge for r in low] == [2]
    assert [r.charge for r in high] == [6]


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


def test_mass_block_accuracy_scores_an_overhanging_contig():
    """A contig running off either terminus must be anchored on the
    diagonal it belongs to. Anchoring only wholly-contained diagonals
    misframes it entirely, and the band is far too narrow to recover."""
    from borgonovo.assembly import mass_block_accuracy

    ref = "ACDEFGHKLMNPQRSTVWY"
    # 8 junk residues (more than the band can absorb), then the
    # reference's first 15: anchored at 0 this used to score 0.0.
    aa, ma = mass_block_accuracy("W" * 8 + ref[:15], ref)
    assert aa == pytest.approx(15 / 23)
    assert ma == pytest.approx(15 / 23)
    # and the same off the C-terminus
    aa, _ = mass_block_accuracy(ref[-15:] + "W" * 8, ref)
    assert aa == pytest.approx(15 / 23)


def test_mass_block_accuracy_handles_contig_longer_than_reference():
    """The DP band must stay inside the reference: a contig longer than
    the chain used to strand every row at -inf and return a large
    negative 'identity'."""
    from borgonovo.assembly import mass_block_accuracy

    ref = "ACDEFGHKLMNPQRST"
    aa, ma = mass_block_accuracy(ref + "WWWWWWWWWWWW", ref)
    assert 0.0 <= aa <= 1.0
    assert aa == pytest.approx(len(ref) / (len(ref) + 12))
    assert 0.0 <= ma <= 1.0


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


# ---- scaffold ranking by cross-protease support -----------------------------


def test_cross_protease_support_counts_other_proteases_only():
    """A k-mer backs a read only if a *different* protease decoded it too;
    repeats within the read's own protease do not count."""
    a = np.array([CH2I[c] for c in "ACDEFGHK"])
    b = np.array([CH2I[c] for c in "ACDEFGHK"])
    c = np.array([CH2I[c] for c in "LMKHFGED"])
    same = cross_protease_support([a, b, c], ["tryp", "tryp", "tryp"])
    assert same.tolist() == [0.0, 0.0, 0.0]
    mixed = cross_protease_support([a, b, c], ["tryp", "chymo", "tryp"])
    assert mixed.tolist() == [1.0, 1.0, 0.0]
    short = cross_protease_support([a[:4], b], ["tryp", "chymo"])
    assert short.tolist() == [0.0, 0.0]


def test_infer_protease_and_map(tmp_path):
    assert infer_protease("Peng2021_Herceptin_aLP.mzML::17") == "aLP"
    assert infer_protease("/data/x/sample_tryp.mzML") == "tryp"
    p = tmp_path / "manifest.csv"
    p.write_text(
        "file,protein,protease\n"
        "mzml/run_BA1.mzML,PON1,krakatoa\n"
        "mzml/run_BA4.mzML,PON1,vesuvius\n"
    )
    assert load_protease_map(str(p)) == {
        "run_BA1": "krakatoa",
        "run_BA4": "vesuvius",
    }
    q = tmp_path / "map.tsv"
    q.write_text("run_BA1.npz\tkrakatoa\n")
    assert load_protease_map(str(q)) == {"run_BA1": "krakatoa"}


def _scaffold_choice(scaffold_rank, protease_map=None):
    """Truth tiled by two proteases, plus confident junk seen by one only.
    With room for two scaffold reads, which sequence founds the template?"""
    junk = "MLKHGFEDCAMK"
    reads = [
        _make_read(TRUTH[0:12], conf=0.80, src="s_tryp.mzML::1"),
        _make_read(TRUTH[0:12], conf=0.80, src="s_chymo.mzML::1"),
        _make_read(junk, conf=0.99, src="s_tryp.mzML::2"),
        _make_read(junk, conf=0.99, src="s_tryp.mzML::3"),
    ]
    asm = build_assembly(
        reads,
        _meta(),
        scaffold_topk=2,
        min_template_reads=2,
        iters=0,
        scaffold_rank=scaffold_rank,
        protease_map=protease_map,
    )
    return [s for s, _ in assembly_sequences(asm)]


def test_scaffold_rank_prefers_cross_protease_support():
    assert _scaffold_choice("confidence") == ["MLKHGFEDCAMK"]
    assert _scaffold_choice("cross-protease") == [TRUTH[0:12]]


def test_scaffold_rank_falls_back_with_one_protease():
    one = {"s_tryp": "tryp", "s_chymo": "tryp"}
    assert _scaffold_choice("cross-protease", one) == ["MLKHGFEDCAMK"]


def test_scaffold_rank_rejects_incomplete_map_and_bad_rank():
    with pytest.raises(ValueError, match="no entry"):
        _scaffold_choice("cross-protease", {"s_tryp": "tryp"})
    with pytest.raises(ValueError, match="scaffold_rank"):
        _scaffold_choice("support")


# ---- scaffold from repeatedly decoded peptides ------------------------------


def test_peptide_repeats_counts_within_a_protease():
    reps = peptide_repeats(
        [b"AC", b"AC", b"AC", b"DE", b"AC"],
        ["tryp", "tryp", "chymo", "tryp", "tryp"],
    )
    assert reps.tolist() == [3, 3, 1, 1, 3]


def _repeat_reads():
    """A confident peptide decoded once, and a truth peptide decoded three
    times with lower confidence."""
    junk = "MLKHGFEDCAMK"
    return [_make_read(junk, conf=0.99, src="s_tryp.mzML::0")] + [
        _make_read(TRUTH[0:12], conf=0.80, src=f"s_tryp.mzML::{i}")
        for i in (1, 2, 3)
    ]


def test_scaffold_min_repeats_keeps_only_repeated_peptides():
    kw = dict(min_template_reads=1, iters=0, scaffold_rank="confidence")
    both = build_assembly(_repeat_reads(), _meta(), **kw)
    assert both.n_templates == 2
    rep = build_assembly(
        _repeat_reads(), _meta(), scaffold_min_repeats=2, **kw
    )
    assert [s for s, _ in assembly_sequences(rep)] == [TRUTH[0:12]]
    # nothing is seen five times: warn and fall back, do not return empty
    none = build_assembly(
        _repeat_reads(), _meta(), scaffold_min_repeats=5, **kw
    )
    assert none.n_templates == 2
