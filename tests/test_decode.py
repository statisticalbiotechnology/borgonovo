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


# ---- the backend primitives -----------------------------------------------
#
# The point of greedy_decode is that a decoder unlike casanovo needs only
# two primitives to get the loop, the prior blending and the stop handling
# for free. This adapter deliberately shares nothing with Spec2Pep: no
# encoder/decoder/softmax attributes, a different context object, and an
# output pad token it must mask itself (as the pairwise-attention backend
# does).


class _AltAdapter:
    """A non-casanovo backend expressed as the two primitives."""

    PAD = 3

    def __init__(self, favour, length=4):
        self.favour = favour
        self._length = length
        self.calls = 0

    stop_token = 2
    max_length = 8

    def encode(self, n):
        return {"n": n}

    def next_dist(self, ctx, tokens):
        self.calls += 1
        n = ctx["n"]
        p = np.full((n, 4), 0.01, dtype=np.float32)
        step = tokens.shape[1]
        p[:, self.favour] = 1.0
        if step >= self._length:
            p[:, self.stop_token] = 5.0
        p[:, self.PAD] = 0.0  # backend masks its own pad token
        return p / p.sum(axis=1, keepdims=True)


def test_greedy_decode_drives_a_non_casanovo_adapter():
    from borgonovo.decode import greedy_decode

    a = _AltAdapter(favour=0)
    tok, raw, blended, lengths = greedy_decode(
        a, a.encode(2), 2, torch.device("cpu")
    )
    assert a.calls > 0
    assert tok.shape[0] == 2 and raw.shape[2] == 4
    assert blended is raw  # no prior -> no copy
    assert list(lengths) == [4, 4]  # stop emitted at step 4
    assert set(tok[0, :4].tolist()) == {0}  # favoured token throughout


def test_greedy_decode_blends_prior_for_any_adapter():
    from borgonovo.decode import greedy_decode

    a = _AltAdapter(favour=0)
    tok, raw, blended, _ = greedy_decode(
        a, a.encode(1), 1, torch.device("cpu"), [_favour(1)], alpha=0.9
    )
    assert int(raw[0, 0].argmax()) == 0  # model alone favours 0
    assert int(blended[0, 0].argmax()) == 1  # prior steers to 1
    assert int(tok[0, 0]) == 1  # path follows the blend
    assert blended is not raw


def test_greedy_decode_ignores_a_mismatched_prior_width():
    """A prior sized for another vocabulary must not be blended in."""
    from borgonovo.decode import greedy_decode

    a = _AltAdapter(favour=0)
    wrong = lambda step: np.ones(9) / 9.0  # noqa: E731
    _tok, raw, blended, _ = greedy_decode(
        a, a.encode(1), 1, torch.device("cpu"), [wrong], alpha=0.9
    )
    assert np.array_equal(raw, blended)  # left untouched


def test_casanovo_adapter_exposes_the_primitives():
    from borgonovo.decode import CasanovoAdapter

    a = CasanovoAdapter(_FakeModel())
    assert a.stop_token == 2 and a.max_length == 8
    mzs, ints, prec = _io(1)
    ctx = a.encode(mzs, ints, prec)
    d = a.next_dist(ctx, torch.zeros(1, 0, dtype=torch.int64))
    assert d.shape == (1, 4)
    assert np.allclose(d.sum(1), 1.0, atol=1e-5)
