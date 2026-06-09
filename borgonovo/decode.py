"""Greedy decoders operating on a (stock) casanovo ``Spec2Pep`` model.

These are the two novel decode passes borgonovo needs, written as free
functions that take a casanovo model object rather than as methods on it —
so borgonovo adds them externally without modifying casanovo:

* :func:`decode_profiles` — greedy decode emitting the full per-step
  softmax (the first-pass profiles fed to :mod:`borgonovo.assembly`).
* :func:`decode_with_priors` — greedy decode blending the model softmax
  with a per-step consensus-column prior (the second-pass refinement).

Both use only public ``Spec2Pep`` attributes (``encoder``, ``decoder``,
``softmax``, ``device``, ``tokenizer``, ``stop_token``,
``max_peptide_len``), so they work against an unmodified casanovo.
"""

from typing import Callable, List, Optional, Tuple

import numpy as np
import torch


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
        For each spectrum, a float32 array of shape
        (peptide_length, vocab_size) with softmax probabilities at each
        decoded position, excluding the stop token.
    """
    memories, mem_masks = model.encoder(mzs, intensities)
    batch = mzs.shape[0]
    device = model.device

    tokens = torch.zeros(batch, 0, dtype=torch.int64, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    step_probs = []

    for _ in range(model.max_peptide_len):
        logits = model.decoder(
            tokens=tokens,
            memory=memories,
            memory_key_padding_mask=mem_masks,
            precursors=precursors,
        )
        probs = model.softmax(logits)[:, -1, :]  # (batch, vocab)
        step_probs.append(probs.detach().cpu())

        next_tokens = probs.argmax(dim=-1)  # (batch,)
        tokens = torch.cat([tokens, next_tokens.unsqueeze(1)], dim=1)
        finished |= next_tokens == model.stop_token
        if finished.all():
            break

    all_probs = torch.stack(step_probs, dim=1)  # (batch, n_steps, vocab)
    token_seq = tokens.cpu()

    profiles = []
    for b in range(batch):
        stop_pos = (token_seq[b] == model.stop_token).nonzero()
        length = (
            stop_pos[0].item() if len(stop_pos) > 0 else token_seq.shape[1]
        )
        profiles.append(all_probs[b, :length, :].numpy())

    return profiles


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
    memories, mem_masks = model.encoder(mzs, intensities)
    batch = mzs.shape[0]
    device = model.device

    tokens = torch.zeros(batch, 0, dtype=torch.int64, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    model_steps: List[np.ndarray] = []
    blended_steps: List[np.ndarray] = []

    for step in range(model.max_peptide_len):
        logits = model.decoder(
            tokens=tokens,
            memory=memories,
            memory_key_padding_mask=mem_masks,
            precursors=precursors,
        )
        probs = model.softmax(logits)[:, -1, :]  # (batch, vocab)
        raw = probs.detach().cpu().numpy()
        blended = raw.copy()
        for i in range(batch):
            if finished[i] or priors[i] is None:
                continue
            prior = priors[i](step)
            if prior is None:
                continue
            mix = (1.0 - alpha) * raw[i] + alpha * prior
            s = mix.sum()
            if s > 0:
                blended[i] = mix / s
        model_steps.append(raw)
        blended_steps.append(blended)

        next_tokens = blended.argmax(axis=-1)
        tokens = torch.cat(
            [
                tokens,
                torch.from_numpy(next_tokens.astype(np.int64))
                .to(device)
                .unsqueeze(1),
            ],
            dim=1,
        )
        finished |= torch.from_numpy(next_tokens).to(device) == (
            model.stop_token
        )
        if finished.all():
            break

    model_all = np.stack(model_steps, axis=1)  # (batch, n_steps, vocab)
    blended_all = np.stack(blended_steps, axis=1)
    token_seq = tokens.cpu().numpy()

    model_profiles: List[np.ndarray] = []
    blended_profiles: List[np.ndarray] = []
    for b in range(batch):
        stop_pos = np.where(token_seq[b] == model.stop_token)[0]
        length = int(stop_pos[0]) if stop_pos.size > 0 else token_seq.shape[1]
        model_profiles.append(model_all[b, :length, :].astype(np.float32))
        blended_profiles.append(blended_all[b, :length, :].astype(np.float32))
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
    memories, mem_masks = model.encoder(mzs, intensities)
    batch = mzs.shape[0]
    device = model.device

    tokens = torch.zeros(batch, 0, dtype=torch.int64, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    max_probs_per_step: List[torch.Tensor] = []
    all_step_tokens: List[torch.Tensor] = []

    for step in range(model.max_peptide_len):
        logits = model.decoder(
            tokens=tokens,
            memory=memories,
            memory_key_padding_mask=mem_masks,
            precursors=precursors,
        )
        probs = model.softmax(logits)[:, -1, :]  # (batch, vocab)
        probs_np = probs.detach().cpu().numpy()

        for i in range(batch):
            if finished[i] or priors[i] is None:
                continue
            prior = priors[i](step)
            if prior is None:
                continue
            blended = (1.0 - alpha) * probs_np[i] + alpha * prior
            s = blended.sum()
            if s > 0:
                probs_np[i] = blended / s

        chosen = probs_np.argmax(axis=-1)
        sp = probs_np[np.arange(batch), chosen]
        all_step_tokens.append(torch.from_numpy(chosen.astype(np.int64)))
        max_probs_per_step.append(torch.from_numpy(sp))

        tokens = torch.cat(
            [
                tokens,
                torch.from_numpy(chosen.astype(np.int64))
                .to(device)
                .unsqueeze(1),
            ],
            dim=1,
        )
        finished |= torch.from_numpy(chosen).to(device) == model.stop_token
        if finished.all():
            break

    token_seq = torch.stack(all_step_tokens, dim=1).cpu().numpy()
    prob_seq = torch.stack(max_probs_per_step, dim=1).cpu().numpy()

    nterm_ids = {
        int(idx)
        for token, idx in model.tokenizer.index.items()
        if str(token).endswith("-")
    }
    keep_idx = (-1) if model.tokenizer.reverse else 0

    out: List[Tuple[List[int], np.ndarray]] = []
    for b in range(batch):
        stop_pos = np.where(token_seq[b] == model.stop_token)[0]
        length = int(stop_pos[0]) if stop_pos.size > 0 else token_seq.shape[1]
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
