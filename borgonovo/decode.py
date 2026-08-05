"""Greedy decoders for borgonovo's two model-touching passes.

borgonovo needs the same greedy loop three times: emitting the full
per-step softmax (first-pass profiles), emitting it along a prior-steered
path (iterative refinement), and emitting only the chosen path (the
second-pass re-decode). Every one of those differs from the others solely
in *what it records*; the loop, the prior blending, the stop handling and
the truncation are identical.

They are therefore written once, in :func:`greedy_decode`, against two
primitives that a decoding backend supplies:

* ``encode(...) -> ctx`` — run the spectrum encoder once per batch and
  return whatever opaque state the decoder needs afterwards;
* ``next_dist(ctx, tokens) -> (batch, vocab)`` — the next-token
  probability distribution given the tokens chosen so far.

plus ``stop_token`` and ``max_length``. :class:`CasanovoAdapter` supplies
those for a stock casanovo ``Spec2Pep`` using public attributes only
(``encoder``, ``decoder``, ``softmax``, ``device``, ``stop_token``,
``max_peptide_len``), so borgonovo still adds nothing to casanovo. A
backend whose model exposes a different API (different encoder signature,
positional decoder, an output pad token to mask) writes its own adapter of
a dozen lines and inherits the loop, rather than reimplementing it.

That matters for more than duplication. The prior is indexed in the
consensus vocabulary and anchored to the decode direction, so a backend
that reimplements the loop can blend a mis-indexed or mis-anchored prior
and still produce plausible output. Keeping the blend in one place keeps
those invariants in one place too.

The three public functions below are thin readouts of the shared loop and
keep their original signatures.
"""

from typing import Any, Callable, List, Optional, Protocol, Tuple

import numpy as np
import torch


class ModelAdapter(Protocol):
    """The two primitives a decoding backend must supply, plus metadata."""

    @property
    def stop_token(self) -> int:
        """Vocabulary index whose emission ends a peptide."""

    @property
    def max_length(self) -> int:
        """Hard cap on decoded peptide length."""

    def encode(self, *inputs: Any) -> Any:
        """Run the encoder once for a batch; return opaque decoder state."""

    def next_dist(self, ctx: Any, tokens: torch.Tensor) -> np.ndarray:
        """Next-token distribution, ``(batch, vocab)``, already normalised.

        ``tokens`` is the ``(batch, step)`` int64 tensor chosen so far and
        is empty at step 0; an adapter whose decoder wants ``None`` rather
        than a width-0 tensor converts it here.
        """


class CasanovoAdapter:
    """:class:`ModelAdapter` for a stock casanovo ``Spec2Pep``."""

    def __init__(self, model):
        self.model = model

    @property
    def stop_token(self) -> int:
        return int(self.model.stop_token)

    @property
    def max_length(self) -> int:
        return int(self.model.max_peptide_len)

    @property
    def device(self):
        return self.model.device

    def encode(self, mzs, intensities, precursors) -> Any:
        memories, mem_masks = self.model.encoder(mzs, intensities)
        return (memories, mem_masks, precursors)

    def next_dist(self, ctx, tokens) -> np.ndarray:
        memories, mem_masks, precursors = ctx
        logits = self.model.decoder(
            tokens=tokens,
            memory=memories,
            memory_key_padding_mask=mem_masks,
            precursors=precursors,
        )
        probs = self.model.softmax(logits)[:, -1, :]  # (batch, vocab)
        return probs.detach().cpu().numpy()


def greedy_decode(
    adapter,
    ctx: Any,
    batch: int,
    device,
    priors: Optional[
        List[Optional[Callable[[int], Optional[np.ndarray]]]]
    ] = None,
    alpha: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The greedy loop, shared by every pass and every backend.

    At step ``s`` the distribution for spectrum ``i`` is blended
    ``(1 - alpha) * model + alpha * priors[i](s)`` and renormalised;
    ``priors``, ``priors[i]`` or ``priors[i](s)`` may be ``None``, in which
    case that spectrum decodes on the model distribution alone. A spectrum
    that has already emitted the stop token is never blended again.

    Returns ``(tokens, raw, blended, lengths)`` with shapes ``(batch,
    steps)``, ``(batch, steps, vocab)``, ``(batch, steps, vocab)`` and
    ``(batch,)``. ``lengths`` is the position of each spectrum's stop
    token, so callers truncate rather than re-derive it. With no prior
    ``blended is raw``.
    """
    tokens = torch.zeros(batch, 0, dtype=torch.int64, device=device)
    finished = np.zeros(batch, dtype=bool)
    raw_steps: List[np.ndarray] = []
    blended_steps: List[np.ndarray] = []
    token_steps: List[np.ndarray] = []
    stop = adapter.stop_token

    for step in range(adapter.max_length):
        raw = adapter.next_dist(ctx, tokens)
        use = raw
        if priors is not None:
            use = raw.copy()
            for i in range(batch):
                if finished[i] or priors[i] is None:
                    continue
                prior = priors[i](step)
                if prior is None or len(prior) != raw.shape[1]:
                    continue
                mix = (1.0 - alpha) * raw[i] + alpha * prior
                total = mix.sum()
                if total > 0:
                    use[i] = mix / total

        chosen = use.argmax(axis=-1)
        raw_steps.append(raw)
        blended_steps.append(use)
        token_steps.append(chosen)

        tokens = torch.cat(
            [
                tokens,
                torch.from_numpy(chosen.astype(np.int64))
                .to(device)
                .unsqueeze(1),
            ],
            dim=1,
        )
        finished |= chosen == stop
        if finished.all():
            break

    token_seq = np.stack(token_steps, axis=1)
    raw_all = np.stack(raw_steps, axis=1)
    blended_all = (
        raw_all if priors is None else np.stack(blended_steps, axis=1)
    )
    lengths = np.empty(batch, dtype=np.int64)
    for b in range(batch):
        hit = np.where(token_seq[b] == stop)[0]
        lengths[b] = int(hit[0]) if hit.size else token_seq.shape[1]
    return token_seq, raw_all, blended_all, lengths


def decode_profiles(
    model,
    mzs: torch.Tensor,
    intensities: torch.Tensor,
    precursors: torch.Tensor,
) -> List[np.ndarray]:
    """Greedy decoding returning per-position token-probability profiles.

    Performs a single greedy forward pass and returns the full softmax
    distribution over the vocabulary at each decoding step, without
    committing to a sequence path via beam search.

    Returns
    -------
    List[np.ndarray]
        For each spectrum, an array of shape (peptide_length, vocab_size)
        with softmax probabilities at each decoded position, excluding the
        stop token.
    """
    adapter = CasanovoAdapter(model)
    ctx = adapter.encode(mzs, intensities, precursors)
    _tok, raw, _bl, lengths = greedy_decode(
        adapter, ctx, mzs.shape[0], model.device
    )
    return [raw[b, : lengths[b], :] for b in range(mzs.shape[0])]


def decode_profiles_with_priors(
    model,
    mzs: torch.Tensor,
    intensities: torch.Tensor,
    precursors: torch.Tensor,
    priors: List[Optional[Callable[[int], Optional[np.ndarray]]]],
    alpha: float = 0.5,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Greedy decode along a prior-steered path, emitting full per-step
    profiles for re-assembly (the iterative-refinement second pass).

    Like :func:`decode_with_priors` the next token at each step is the
    argmax of the blended ``(1-alpha)*model + alpha*prior`` distribution
    (so the consensus steers the decode path), but instead of returning
    only that path it returns, for every spectrum, the full softmax at
    each step in **two** forms:

    * ``model_profiles`` — the model's *raw* softmax along the steered
      path. Re-assembling these reflects the model's re-evaluation under
      the prior-guided path without re-injecting the consensus into the
      votes (the principled iteration).
    * ``blended_profiles`` — the blended softmax actually used to choose
      the path. Re-assembling these re-injects ``alpha*prior`` into every
      vote, i.e. deliberately double-counts the consensus (the naive
      iteration, expected to entrench correlated errors).

    Both share the same token path and length; the caller can re-assemble
    either (and compare). Stop token excluded.
    """
    adapter = CasanovoAdapter(model)
    ctx = adapter.encode(mzs, intensities, precursors)
    batch = mzs.shape[0]
    _tok, raw, blended, lengths = greedy_decode(
        adapter, ctx, batch, model.device, priors, alpha
    )
    model_profiles = [
        raw[b, : lengths[b], :].astype(np.float32) for b in range(batch)
    ]
    blended_profiles = [
        blended[b, : lengths[b], :].astype(np.float32) for b in range(batch)
    ]
    return model_profiles, blended_profiles


def decode_with_priors(
    model,
    mzs: torch.Tensor,
    intensities: torch.Tensor,
    precursors: torch.Tensor,
    priors: List[Optional[Callable[[int], Optional[np.ndarray]]]],
    alpha: float = 0.5,
) -> List[Tuple[List[int], np.ndarray]]:
    """Greedy decoding with a per-spectrum, per-step prior.

    At decode step ``s`` the model softmax for spectrum ``i`` is blended
    ``(1 - alpha) * model + alpha * priors[i](s)``. The caller maps the
    raw decode step to the right consensus column (including any C→N
    orientation), so this function needs no mass tracking. ``priors[i]``
    or ``priors[i](s)`` may be ``None`` (fall back to the model softmax).

    Returns a list of ``(token_indices, per_step_max_probabilities)`` per
    spectrum, with the stop token stripped and interior N-terminal-mod
    tokens removed (they would make the ProForma unparseable).
    """
    adapter = CasanovoAdapter(model)
    ctx = adapter.encode(mzs, intensities, precursors)
    batch = mzs.shape[0]
    token_seq, _raw, blended, lengths = greedy_decode(
        adapter, ctx, batch, model.device, priors, alpha
    )
    prob_seq = blended[
        np.arange(batch)[:, None],
        np.arange(token_seq.shape[1])[None, :],
        token_seq,
    ]

    nterm_ids = {
        int(idx)
        for token, idx in model.tokenizer.index.items()
        if str(token).endswith("-")
    }
    keep_idx = (-1) if model.tokenizer.reverse else 0

    out: List[Tuple[List[int], np.ndarray]] = []
    for b in range(batch):
        length = int(lengths[b])
        ids = token_seq[b, :length]
        probs = prob_seq[b, :length]
        if nterm_ids and length > 0:
            terminus = length - 1 if keep_idx == -1 else 0
            mask = np.array(
                [
                    (int(t) not in nterm_ids) or (j == terminus)
                    for j, t in enumerate(ids)
                ],
                dtype=bool,
            )
            ids = ids[mask]
            probs = probs[mask]
        out.append((ids.tolist(), probs))
    return out
