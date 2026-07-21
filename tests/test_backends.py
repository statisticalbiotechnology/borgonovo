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
