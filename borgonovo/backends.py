"""Pluggable decoding backends.

borgonovo's assembly (stage 2) is model-agnostic, but the model-touching
stages — `profile` (stage 1) and `redecode` (stage 3) — are driven by a
*backend runner*. casanovo is the default backend; any other de novo
model (e.g. a pairwise-attention model) can be used instead by providing
a runner class that implements the same small contract and selecting it
with ``--backend``.

Selecting a backend
-------------------
``--backend`` accepts either a registered name (currently ``casanovo``)
or a ``"package.module:ClassName"`` import path, so a custom backend can
live in your own package without modifying borgonovo::

    borgonovo profile  spectra.mzML --backend mypkg.runner:PairwiseRunner
    borgonovo redecode spectra.mzML --consensus c.npz \
        --backend mypkg.runner:PairwiseRunner

You can also register a name at import time::

    from borgonovo.backends import register_backend
    register_backend("pairwise", "mypkg.runner:PairwiseRunner")

The runner contract
-------------------
A backend runner is a context manager exposing:

    classmethod from_cli(*, model, config, output_dir, output_root) -> runner
        Resolve/load the model+config (the backend owns weight loading)
        and return a ready runner. ``model``/``config`` are the raw
        ``--model``/``--config`` CLI values (interpret them as you like).

    profile(peak_path: Iterable[str], profile_path: str) -> None
        Greedy-decode every spectrum and write the borgonovo profile
        ``.npz`` (keys: ``profiles_concat`` (sum_len, vocab) float32,
        ``lengths`` (n,), ``peak_file`` (n,), ``scan_id`` (n,),
        ``precursor_mz/charge/mass`` (n,), ``token_masses`` (vocab,),
        ``vocab_tokens`` (vocab,), ``stop_int``, ``decoding_order``
        in {"C_to_N","N_to_C"}). ``src`` keys used downstream are
        ``f"{peak_file}::{scan_id}"``.

    redecode(peak_path, consensus_path, results_path, alpha) -> None
        Re-decode each spectrum biased by the consensus and write the
        results. Build the per-step prior from the placement recorded for
        ``f"{peak_file}::{scan_id}"`` via
        ``borgonovo.assembly.build_batch_priors(assembly, srcs, reverse)``,
        which also handles the C→N anchoring.

Do not write the decode loop
----------------------------
``profile`` and ``redecode`` are the same greedy loop, differing only in
whether a prior is blended and what is recorded. That loop lives once, in
:func:`borgonovo.decode.greedy_decode`, and a backend drives it by
supplying two primitives (see :class:`borgonovo.decode.ModelAdapter`):

    encode(*inputs) -> ctx
        Run the spectrum encoder once per batch; return opaque state.

    next_dist(ctx, tokens) -> np.ndarray  # (batch, vocab), normalised
        Next-token distribution given the tokens chosen so far. Mask any
        non-residue output token (a pad token, say) here.

plus ``stop_token`` and ``max_length``. :class:`~borgonovo.decode.
CasanovoAdapter` is the reference implementation, over public
``Spec2Pep`` attributes only. Reimplementing the loop instead is
possible but discouraged: the prior is indexed in the consensus
vocabulary and anchored to the decode direction, so a backend that gets
either wrong still produces plausible-looking output. Keeping the blend
in one place keeps those invariants in one place.

What stays backend-side is genuinely backend-specific: iterating spectra
into batches (each backend has its own loader) and writing results.

Stage 2 (``assemble``) never needs a backend — it runs on the profile
``.npz`` alone via :func:`borgonovo.runner.BorgonovoRunner.assemble`.
"""

import importlib
from typing import Dict

# name -> "module:Class" import path
_REGISTRY: Dict[str, str] = {
    "casanovo": "borgonovo.runner:BorgonovoRunner",
    "pairwise_dev": "pairwise_borgonovo_backend:PairwiseBorgonovoRunner",
}


def register_backend(name: str, dotted_path: str) -> None:
    """Register ``name`` as an alias for a ``"module:Class"`` runner."""
    _REGISTRY[name] = dotted_path


def available_backends() -> Dict[str, str]:
    """Copy of the name -> import-path registry."""
    return dict(_REGISTRY)


def resolve_backend(name: str):
    """Return the runner class for a backend name or ``module:Class`` path.

    Resolution is lazy (the target module is imported only when selected),
    so registering/using one backend never imports the others.
    """
    spec = _REGISTRY.get(name, name)
    if ":" not in spec:
        raise ValueError(
            f"Unknown backend {name!r}. Use a registered name "
            f"{sorted(_REGISTRY)} or a 'package.module:Class' import path."
        )
    module_name, _, class_name = spec.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - dependent on env
        if name == "pairwise_dev":
            raise ImportError(
                "Could not load the Pairwise backend. Clone pairwise_dev and "
                "add its src directory to PYTHONPATH, for example: "
                "export PYTHONPATH=/path/to/pairwise_dev/src:$PYTHONPATH"
            ) from exc
        raise ImportError(
            f"Could not import backend module {module_name!r} for "
            f"--backend {name!r}: {exc}"
        ) from exc
    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise ValueError(
            f"Backend module {module_name!r} has no class {class_name!r} "
            f"(--backend {name!r})."
        ) from exc
