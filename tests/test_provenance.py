"""Unit tests for artifact provenance (numpy-only, no casanovo needed)."""

import hashlib

import numpy as np
import pytest

from borgonovo.assembly import load_profiles
from borgonovo.provenance import PREFIX, read, record, sha256_file


def test_record_is_all_strings_and_prefixed():
    r = record(backend="casanovo", max_charge=4)
    assert r, "record must not be empty"
    assert all(k.startswith(PREFIX) for k in r)
    assert all(isinstance(v, str) for v in r.values())
    assert r[PREFIX + "backend"] == "casanovo"
    assert r[PREFIX + "max_charge_effective"] == "4"
    # the command line, which until now lived only in a separate log file
    assert PREFIX + "argv" in r


def test_sha256_matches_hashlib_and_tolerates_a_missing_file(tmp_path):
    p = tmp_path / "ckpt.bin"
    p.write_bytes(b"not really 577 MB")
    assert sha256_file(str(p)) == hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha256_file(str(tmp_path / "nope.bin")) == ""


def test_model_and_config_are_identified_by_content(tmp_path):
    """Six near-identical checkpoints differ by name; only the hash is
    load-bearing, so it must be recorded whenever a path is given."""
    m = tmp_path / "a.ckpt"
    m.write_bytes(b"weights")
    c = tmp_path / "cfg.yaml"
    c.write_text("k: v\n")
    r = record(backend="pairwise_dev", model=str(m), config=str(c))
    assert r[PREFIX + "model_sha256"] == sha256_file(str(m))
    assert r[PREFIX + "config_sha256"] == sha256_file(str(c))
    # a different file of the same name must not read as the same artifact
    m.write_bytes(b"other weights")
    assert record(backend="x", model=str(m))[PREFIX + "model_sha256"] != (
        r[PREFIX + "model_sha256"]
    )


def test_read_round_trips_without_pickle(tmp_path):
    r = record(backend="casanovo", max_charge=10)
    p = tmp_path / "p.npz"
    np.savez_compressed(
        p, x=np.zeros(3), **{k: np.str_(v) for k, v in r.items()}
    )
    got = read(str(p))
    assert got["backend"] == "casanovo"
    assert got["max_charge_effective"] == "10"
    assert "x" not in got  # only prov_ keys come back


def _minimal_profile(path, **extra):
    """The smallest .npz that load_profiles accepts: one 2-residue read."""
    vocab = np.array(["A", "C", "$"])
    prof = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]], dtype=np.float32)
    np.savez_compressed(
        path,
        profiles_concat=prof,
        lengths=np.array([2], dtype=np.int32),
        peak_file=np.array(["f.mzML"]),
        scan_id=np.array(["1"]),
        precursor_mz=np.array([100.0]),
        precursor_charge=np.array([2], dtype=np.int32),
        precursor_mass=np.array([198.0]),
        token_masses=np.array([71.0, 103.0, 0.0]),
        vocab_tokens=vocab,
        stop_int=np.int32(2),
        decoding_order="N_to_C",
        **extra,
    )


def test_provenance_keys_do_not_disturb_load_profiles(tmp_path):
    """The whole design rests on this: load_profiles reads its keys by
    name and never validates the key set, so a stamped profile stays
    readable by code that knows nothing about provenance."""
    plain = tmp_path / "plain.npz"
    stamped = tmp_path / "stamped.npz"
    _minimal_profile(plain)
    _minimal_profile(
        stamped,
        **{k: np.str_(v) for k, v in record(backend="casanovo").items()},
    )

    a_reads, a_meta = load_profiles([str(plain)])
    b_reads, b_meta = load_profiles([str(stamped)])
    assert len(a_reads) == len(b_reads) == 1
    assert np.allclose(a_reads[0].profile, b_reads[0].profile)
    assert a_reads[0].precursor_mass == pytest.approx(
        b_reads[0].precursor_mass
    )
    assert list(a_meta["vocab"]) == list(b_meta["vocab"])
    # and the stamp is still there to be read back
    assert read(str(stamped))["backend"] == "casanovo"
    assert read(str(plain)) == {}
