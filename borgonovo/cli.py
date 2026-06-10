"""borgonovo command-line interface: ``profile`` / ``assemble`` /
``redecode`` / ``redecode-profiles``.

Reuses casanovo's shared CLI option groups, model download/setup and
output/logging helpers (it is a consumer of casanovo, not a fork), and
dispatches to :class:`borgonovo.runner.BorgonovoRunner`.
"""

import logging
import time
from typing import Optional, Tuple

import rich_click as click

from casanovo import utils
from casanovo.casanovo import (
    _SharedFileIOParams,
    _SharedParams,
    _setup_output,
)

from . import __version__
from .backends import resolve_backend
from .runner import BorgonovoRunner

logger = logging.getLogger("borgonovo")

_BACKEND_HELP = (
    "De novo backend driving profile/redecode: a registered name "
    "('casanovo') or a 'package.module:Class' runner path "
    "(e.g. your pairwise-attention model). See borgonovo.backends."
)


def _prep(
    output_dir: Optional[str],
    output_root: Optional[str],
    force_overwrite: bool,
    verbosity: str,
) -> Tuple["object", str]:
    """casanovo output/logging setup, then mirror its log handlers onto
    the ``borgonovo`` logger so our messages are shown too."""
    out_path, out_root = _setup_output(
        output_dir, output_root, force_overwrite, verbosity
    )
    cas = logging.getLogger("casanovo")
    bl = logging.getLogger("borgonovo")
    bl.handlers = cas.handlers
    bl.setLevel(cas.level)
    return out_path, out_root


@click.group(context_settings=dict(help_option_names=["-h", "--help"]))
@click.version_option(version=__version__, prog_name="borgonovo")
def main() -> None:
    """borgonovo — reference-free antibody assembly on top of casanovo.

    Aggregates casanovo's first-pass reads across redundant HTA-protease
    peptides into consensus templates, then re-decodes individual spectra
    biased by that consensus.
    """


@main.command(cls=_SharedParams)
@click.argument(
    "peak_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--backend", default="casanovo", show_default=True, help=_BACKEND_HELP
)
def profile(
    peak_path: Tuple[str],
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    backend: str,
) -> None:
    """First-pass greedy profiling for mass-ladder assembly.

    PEAK_PATH must be one or more mzML, mzXML, or MGF files. Emits an
    .npz of per-spectrum token-probability profiles plus precursor and
    vocabulary metadata — the input to reference-free assembly.
    """
    output_path, output_root_name = _prep(
        output_dir, output_root, force_overwrite, verbosity
    )
    start_time = time.time()
    utils.log_system_info()
    utils.check_dir_file_exists(output_path, f"{output_root_name}.npz")
    runner_cls = resolve_backend(backend)
    with runner_cls.from_cli(
        model=model,
        config=config,
        output_dir=output_path,
        output_root=output_root_name,
    ) as runner:
        logger.info("Profiling peptides (backend=%s) from:", backend)
        for peak_file in peak_path:
            logger.info("  %s", peak_file)
        profile_path = output_path / f"{output_root_name}.npz"
        runner.profile(peak_path, str(profile_path))
        logger.info("Profiling done in %.1f s", time.time() - start_time)


@main.command(cls=_SharedFileIOParams)
@click.argument(
    "profile_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--closure-ppm",
    default=50.0,
    type=float,
    show_default=True,
    help=(
        "Mass-closure ppm for selecting the clean scaffold reads (all "
        "reads are recruited afterwards). 0 seeds from all reads."
    ),
)
@click.option(
    "--prune-frac",
    default=0.0,
    type=float,
    show_default=True,
    help=(
        "Drop consensus columns below this fraction of a template's "
        "median depth before writing the contigs FASTA (~0.4 removes "
        "low-depth misframed tails). 0 disables."
    ),
)
@click.option(
    "--gapped/--no-gapped",
    default=False,
    show_default=True,
    help=(
        "Banded gapped recruit alignment (absorbs indels/isobaric length "
        "slips). Small accuracy gain at a large compute cost; off by "
        "default."
    ),
)
@click.option(
    "--mass-aware/--no-mass-aware",
    default=False,
    show_default=True,
    help=(
        "Isobaric-aware banded recruit alignment: a read that tokenised a "
        "residue differently from the template (Q vs GA, N vs GG) stays "
        "in-frame and abstains at the ambiguous column instead of "
        "frame-shifting or mis-voting it. Takes precedence over --gapped."
    ),
)
def assemble(
    profile_path: Tuple[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    closure_ppm: float,
    prune_frac: float,
    gapped: bool,
    mass_aware: bool,
) -> None:
    """Template-bootstrap assembly over first-pass profiles.

    PROFILE_PATH is one or more ``.npz`` files produced by
    ``borgonovo profile``. Writes ``<output_root>.consensus.npz`` (the
    consensus templates + per-spectrum placements) and
    ``<output_root>.bestpath.fasta`` (the per-template consensus contigs).
    """
    output_path, output_root_name = _prep(
        output_dir, output_root, force_overwrite, verbosity
    )
    start_time = time.time()
    utils.log_system_info()
    consensus_path = output_path / f"{output_root_name}.consensus.npz"
    bestpath_path = output_path / f"{output_root_name}.bestpath.fasta"
    utils.check_dir_file_exists(
        output_path, f"{output_root_name}.consensus.npz"
    )
    utils.check_dir_file_exists(
        output_path, f"{output_root_name}.bestpath.fasta"
    )

    logger.info("Assembling from:")
    for p in profile_path:
        logger.info("  %s", p)

    BorgonovoRunner.assemble(
        profile_path,
        str(consensus_path),
        fasta_path=str(bestpath_path),
        closure_ppm=closure_ppm if closure_ppm > 0 else None,
        gapped=gapped,
        mass_aware=mass_aware,
        prune_frac=prune_frac,
    )
    logger.info("Assembly done in %.1f s", time.time() - start_time)


@main.command(cls=_SharedParams)
@click.argument(
    "peak_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--consensus",
    "consensus_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help=".npz consensus assembly from `borgonovo assemble`.",
)
@click.option(
    "--alpha",
    default=0.5,
    type=float,
    show_default=True,
    help="Prior blend weight; 0=pure model, 1=pure consensus column.",
)
@click.option(
    "--backend", default="casanovo", show_default=True, help=_BACKEND_HELP
)
def redecode(
    peak_path: Tuple[str],
    consensus_path: str,
    alpha: float,
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    backend: str,
) -> None:
    """Second-pass biased decoding using a consensus assembly as prior.

    Re-runs the model on PEAK_PATH but, for each spectrum matched to a
    template placement, blends the softmax with the consensus column
    distribution at the placed position. Emits a casanovo-style mzTab.
    """
    output_path, output_root_name = _prep(
        output_dir, output_root, force_overwrite, verbosity
    )
    start_time = time.time()
    utils.log_system_info()
    utils.check_dir_file_exists(output_path, f"{output_root_name}.mztab")
    runner_cls = resolve_backend(backend)
    with runner_cls.from_cli(
        model=model,
        config=config,
        output_dir=output_path,
        output_root=output_root_name,
    ) as runner:
        logger.info(
            "Re-decoding (backend=%s, alpha=%.2f) from:", backend, alpha
        )
        for peak_file in peak_path:
            logger.info("  %s", peak_file)
        logger.info("  consensus: %s", consensus_path)
        results_path = output_path / f"{output_root_name}.mztab"
        runner.redecode(
            peak_path, consensus_path, str(results_path), alpha=alpha
        )
        utils.log_annotate_report(
            runner.writer.psms, start_time=start_time, end_time=time.time()
        )


@main.command(name="redecode-profiles", cls=_SharedParams)
@click.argument(
    "peak_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--consensus",
    "consensus_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help=".npz consensus assembly from `borgonovo assemble`.",
)
@click.option(
    "--alpha",
    default=0.5,
    type=float,
    show_default=True,
    help="Prior blend weight steering the re-decode path.",
)
@click.option(
    "--backend", default="casanovo", show_default=True, help=_BACKEND_HELP
)
def redecode_profiles(
    peak_path: Tuple[str],
    consensus_path: str,
    alpha: float,
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    backend: str,
) -> None:
    """Second-pass profiling for iterative-refinement experiments.

    Re-decodes each placed spectrum along the consensus-steered path and
    writes the per-step profiles in the `borgonovo profile` .npz schema, so
    the refined reads can be re-assembled (then scored). Emits two files:
    ``<output_root>.model.npz`` (the model's softmax along the steered path)
    and ``<output_root>.blended.npz`` (the prior-blended softmax). See the
    paper's iterative-refinement section; the result there is that
    re-assembling either does not improve the consensus.
    """
    output_path, output_root_name = _prep(
        output_dir, output_root, force_overwrite, verbosity
    )
    start_time = time.time()
    utils.log_system_info()
    model_npz = output_path / f"{output_root_name}.model.npz"
    blended_npz = output_path / f"{output_root_name}.blended.npz"
    utils.check_dir_file_exists(output_path, f"{output_root_name}.model.npz")
    utils.check_dir_file_exists(output_path, f"{output_root_name}.blended.npz")
    runner_cls = resolve_backend(backend)
    with runner_cls.from_cli(
        model=model,
        config=config,
        output_dir=output_path,
        output_root=output_root_name,
    ) as runner:
        logger.info(
            "Re-decode profiling (backend=%s, alpha=%.2f) from:",
            backend,
            alpha,
        )
        for peak_file in peak_path:
            logger.info("  %s", peak_file)
        logger.info("  consensus: %s", consensus_path)
        runner.redecode_profiles(
            peak_path,
            consensus_path,
            str(model_npz),
            str(blended_npz),
            alpha=alpha,
        )
    logger.info("Re-decode profiling done in %.1f s", time.time() - start_time)


if __name__ == "__main__":
    main()
