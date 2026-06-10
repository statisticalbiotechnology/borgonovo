"""Tests for the prior-blended decoders (borgonovo.decode).

These need torch (the decode functions build torch tensors), so they are
skipped where torch is absent -- e.g. the numpy-only CI -- but cover the
subtle bits with a tiny fake Spec2Pep model (no casanovo): the
(1-alpha)*model + alpha*prior blend, the argmax path it steers, the
model-vs-blended profile emission, and the interior N-terminal-mod
stripping.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from borgonovo.decode import (  # noqa: E402
    decode_profiles_with_priors,
    decode_with_priors,
)


class _Tok:
    # token -> index; "[X]-" ends in '-' so it is an N-terminal modification
    index = {"A": 0, "C": 1, "$": 2, "[X]-": 3}
    reverse = True


class _FakeModel:
    """Minimal Spec2Pep stand-in: favours 'A', stops after 3 residues."""

    max_peptide_len = 8
    stop_token = 2
    vocab_size = 4
    device = torch.device("cpu")
    tokenizer = _Tok()

    def encoder(self, mzs, intensities):
        b = mzs.shape[0]
        return torch.zeros(b, 2, 1), torch.zeros(b, 2, dtype=torch.bool)

    def decoder(self, tokens, memory, memory_key_padding_mask, precursors):
        b = memory.shape[0]
        steps = tokens.shape[1] + 1
        lg = torch.full((b, steps, self.vocab_size), -10.0)
        lg[:, -1, 0] = 1.0  # favour "A"
        if tokens.shape[1] >= 3:
            lg[:, -1, self.stop_token] = 5.0  # stop after 3 residues
        return lg

    def softmax(self, x):
        return torch.softmax(x, dim=-1)


def _io(b):
    return torch.zeros(b, 2, 2), torch.zeros(b, 2, 2), torch.zeros(b, 3)


def _favour(tok):
    p = np.zeros(4)
    p[tok] = 1.0
    return lambda step: p


def test_decode_with_priors_blends_toward_prior():
    m = _FakeModel()
    mzs, ints, prec = _io(2)
    # spectrum 0: strong prior toward "C"; spectrum 1: no prior (model only)
    out = decode_with_priors(m, mzs, ints, prec, [_favour(1), None], alpha=0.9)
    ids0, _ = out[0]
    ids1, _ = out[1]
    assert ids0 and ids0[0] == 1  # prior wins -> "C"
    assert ids1 and ids1[0] == 0  # model wins -> "A"


def test_decode_with_priors_strips_interior_nterm_mod():
    m = _FakeModel()
    mzs, ints, prec = _io(1)
    out = decode_with_priors(m, mzs, ints, prec, [_favour(3)], alpha=0.95)
    ids, _ = out[0]
    # a reverse decoder keeps an N-term mod only at the terminus
    assert ids.count(3) <= 1


def test_decode_profiles_with_priors_emits_model_and_blended():
    m = _FakeModel()
    mzs, ints, prec = _io(1)
    model_p, blended_p = decode_profiles_with_priors(
        m, mzs, ints, prec, [_favour(1)], alpha=0.9
    )
    assert len(model_p) == 1 and len(blended_p) == 1
    assert model_p[0].shape == blended_p[0].shape  # same steered path
    assert int(model_p[0][0].argmax()) == 0  # raw model softmax -> "A"
    assert int(blended_p[0][0].argmax()) == 1  # blended -> "C" (prior steered)
    assert np.allclose(blended_p[0].sum(1), 1.0, atol=1e-5)  # valid dist
