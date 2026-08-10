"""Unit tests for the pluggable-backend resolver (no casanovo needed)."""

import pytest
from click.testing import CliRunner

from borgonovo.assembly import Assembly
from borgonovo.backends import (
    available_backends,
    register_backend,
    resolve_backend,
)
from borgonovo.cli import main


def test_default_registry_has_casanovo():
    # The registry holds an import path string; it is not imported here.
    assert available_backends().get("casanovo") == (
        "borgonovo.runner:BorgonovoRunner"
    )


def test_default_registry_has_pairwise_dev():
    assert available_backends().get("pairwise_dev") == (
        "pairwise_borgonovo_backend:PairwiseBorgonovoRunner"
    )


def test_resolve_dotted_path_imports_class():
    # A 'module:Class' path resolves by lazy import (Assembly is numpy-only).
    assert resolve_backend("borgonovo.assembly:Assembly") is Assembly


def test_register_and_resolve_alias():
    register_backend("asm-test", "borgonovo.assembly:Assembly")
    assert resolve_backend("asm-test") is Assembly


def test_unknown_bare_name_raises_valueerror():
    with pytest.raises(ValueError):
        resolve_backend("definitely_not_a_backend")


def test_missing_class_raises_valueerror():
    with pytest.raises(ValueError):
        resolve_backend("borgonovo.assembly:NoSuchClass")


def test_global_backend_option_reaches_profile_parser():
    result = CliRunner().invoke(
        main,
        ["--backend", "pairwise_dev", "profile", "--help"],
    )
    assert result.exit_code == 0


def test_profile_backend_override_remains_accepted():
    result = CliRunner().invoke(
        main,
        ["profile", "--backend", "casanovo", "--help"],
    )
    assert result.exit_code == 0


# ---- the CLI must not assume a casanovo-shaped runner ----------------------
#
# `redecode` used to finish its work, write its results, and then reach for
# `runner.writer.psms` to print an annotation report. `writer` is a casanovo
# ModelRunner detail, not part of the backend contract, so every redecode
# with a third-party backend exited 1 *after* succeeding -- which aborts any
# caller running under `set -e`.


class _WriterlessRunner:
    """Minimal backend: exactly the documented contract, nothing more."""

    redecoded = False

    def __init__(self, output_dir, output_root):
        self.output_dir = output_dir
        self.output_root = output_root

    @classmethod
    def from_cli(cls, *, model, config, output_dir, output_root):
        return cls(output_dir, output_root)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def profile(self, peak_path, profile_path):
        pass

    def redecode(self, peak_path, consensus_path, results_path, alpha):
        type(self).redecoded = True
        with open(results_path, "w") as fh:
            fh.write("# stub\n")


def test_redecode_succeeds_for_a_backend_without_a_writer(tmp_path):
    pytest.importorskip("casanovo")  # the command imports casanovo's utils
    register_backend("writerless-test", f"{__name__}:_WriterlessRunner")
    consensus = tmp_path / "c.npz"
    consensus.write_bytes(b"")
    peaks = tmp_path / "s.mzML"
    peaks.write_text("")

    result = CliRunner().invoke(
        main,
        [
            "--backend",
            "writerless-test",
            "redecode",
            str(peaks),
            "--consensus",
            str(consensus),
            "-d",
            str(tmp_path),
            "-o",
            "out",
            "-f",
        ],
    )
    assert _WriterlessRunner.redecoded, result.output
    assert result.exit_code == 0, result.output
