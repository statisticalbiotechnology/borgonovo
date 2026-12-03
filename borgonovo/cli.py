"""borgonovo command-line interface: ``profile`` / ``assemble`` /
``redecode`` / ``redecode-profiles``.

Reuses casanovo's shared CLI option groups, model download/setup and
output/logging helpers (it is a consumer of casanovo, not a fork), and
dispatches to :class:`borgonovo.runner.BorgonovoRunner`.
"""

import datetime
import inspect
import logging
import pathlib
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Tuple

import rich_click as click

try:
    from casanovo import utils
    from casanovo.casanovo import (
        _SharedFileIOParams,
        _SharedParams,
        _setup_output,
    )
except ModuleNotFoundError:

    class _SharedFileIOParams(click.RichCommand):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.params += [
                click.Option(
                    ("-d", "--output_dir"),
                    help="The destination directory for output files.",
                    type=click.Path(dir_okay=True),
                ),
                click.Option(
                    ("-o", "--output_root"),
                    help="The root name for all output files.",
                    type=str,
                ),
                click.Option(
                    ("-f", "--force_overwrite"),
                    help="Whether to overwrite output files.",
                    is_flag=True,
                    show_default=True,
                    default=False,
                ),
                click.Option(
                    ("-v", "--verbosity"),
                    help="Set the verbosity of console logging messages.",
                    type=click.Choice(
                        ["debug", "info", "warning", "error"],
                        case_sensitive=False,
                    ),
                    default="info",
                ),
            ]

    class _SharedParams(_SharedFileIOParams):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.params += [
                click.Option(
                    ("-m", "--model"),
                    help=(
                        "Model weights path or backend-specific model "
                        "selector."
                    ),
                ),
                click.Option(
                    ("-c", "--config"),
                    help="Backend-specific YAML configuration file.",
                    type=click.Path(exists=True, dir_okay=False),
                ),
            ]

    def _setup_basic_logging(log_file_path: Path, verbosity: str) -> None:
        levels = {
            "debug": logging.DEBUG,
            "info": logging.INFO,
            "warning": logging.WARNING,
            "error": logging.ERROR,
        }
        root = logging.getLogger()
        root.setLevel(logging.DEBUG)
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(levels[verbosity.lower()])
        console.setFormatter(
            logging.Formatter("{levelname}: {message}", style="{")
        )
        file_handler = logging.FileHandler(log_file_path, encoding="utf8")
        file_handler.setFormatter(
            logging.Formatter(
                "{asctime} {levelname} [{name}/{processName}] "
                "{module}.{funcName} : {message}",
                style="{",
            )
        )
        root.addHandler(console)
        root.addHandler(file_handler)

    def _check_dir_file_exists(
        directory: pathlib.Path, file_patterns: Iterable[str] | str
    ) -> None:
        if isinstance(file_patterns, str):
            file_patterns = [file_patterns]
        for pattern in file_patterns:
            if next(directory.glob(pattern), None) is not None:
                raise FileExistsError(
                    f"File matching wildcard pattern {pattern} already "
                    f"exist in {directory} and can not be overwritten."
                )

    def _setup_output(
        output_dir: Optional[str],
        output_root: Optional[str],
        overwrite: bool,
        verbosity: str,
    ):
        if output_root is None:
            output_root = (
                f"borgonovo_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
            )
        output_path = (
            Path.cwd()
            if output_dir is None
            else Path(output_dir).expanduser().resolve()
        )
        output_path.mkdir(parents=True, exist_ok=True)
        if not overwrite:
            _check_dir_file_exists(output_path, f"{output_root}.log")
        _setup_basic_logging(output_path / f"{output_root}.log", verbosity)
        return output_path, output_root

    class _FallbackUtils:
        check_dir_file_exists = staticmethod(_check_dir_file_exists)

        @staticmethod
        def log_system_info() -> None:
            logger.info("======= System Information =======")
            logger.info("Executed Command: %s", " ".join(sys.argv))
            logger.info("Host Machine: %s", socket.gethostname())
            logger.info("OS: %s", platform.system())
            logger.info("OS Version: %s", platform.version())
            logger.info("Python Version: %s", platform.python_version())

        @staticmethod
        def log_annotate_report(*args, **kwargs) -> None:
            logger.info(
                "Annotation report unavailable without Casanovo utilities."
            )

    utils = _FallbackUtils()

from . import __version__
from .backends import resolve_backend

logger = logging.getLogger("borgonovo")

_BACKEND_HELP = (
    "De novo backend driving profile/redecode: a registered name "
    "('casanovo', 'pairwise_dev') or a 'package.module:Class' runner path. "
    "See borgonovo.backends."
)

_MAX_CHARGE_HELP = (
    "Maximum precursor charge to include when building model inputs. "
    "The default Casanovo config is 4; widened checkpoints can use 10."
)


def _call_with_max_charge(method, *args, max_charge: int, **kwargs):
    if "max_charge" in inspect.signature(method).parameters:
        kwargs["max_charge"] = max_charge
    elif max_charge is not None:
        logger.warning(
            "Selected backend method %s does not expose max_charge; "
            "using backend default.",
            getattr(method, "__name__", method),
        )
    return method(*args, **kwargs)


def _selected_backend(
    ctx: click.Context, command_backend: Optional[str]
) -> str:
    """Use a command override, otherwise the root Borgonovo backend."""
    if command_backend is not None:
        return command_backend
    return ctx.find_root().obj.get("backend", "casanovo")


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
@click.option(
    "--backend", default="casanovo", show_default=True, help=_BACKEND_HELP
)
@click.pass_context
def main(ctx: click.Context, backend: str) -> None:
    """borgonovo — reference-free antibody assembly on top of casanovo.

    Aggregates casanovo's first-pass reads across redundant HTA-protease
    peptides into consensus templates, then re-decodes individual spectra
    biased by that consensus.
    """
    ctx.ensure_object(dict)
    ctx.obj["backend"] = backend


@main.command(cls=_SharedParams)
@click.argument(
    "peak_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--max-charge",
    default=10,
    type=int,
    show_default=True,
    help=_MAX_CHARGE_HELP,
)
@click.option("--backend", default=None, help="Override the global --backend.")
@click.pass_context
def profile(
    ctx: click.Context,
    peak_path: Tuple[str],
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    max_charge: int,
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
    backend = _selected_backend(ctx, backend)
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
        _call_with_max_charge(
            runner.profile,
            peak_path,
            str(profile_path),
            max_charge=max_charge,
        )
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
@click.option(
    "--max-charge",
    type=int,
    default=None,
    help="Exclude saved profile reads above this effective precursor charge.",
)
@click.option(
    "--min-charge",
    type=int,
    default=None,
    help=(
        "Exclude saved profile reads below this precursor charge. With "
        "--max-charge this restricts an input set to a charge range, so "
        "profiles decoded by different models per charge state can be "
        "pooled in one assembly."
    ),
)
@click.option(
    "--trust-max-charge",
    type=int,
    default=None,
    help=(
        "Reads above this precursor charge vote with reduced weight "
        "(--trust-weight) instead of being excluded. Combines with "
        "--trust-max-length (either criterion makes a read untrusted)."
    ),
)
@click.option(
    "--trust-max-length",
    type=int,
    default=None,
    help=(
        "Reads longer than this (residues) are the untrusted tier. Length "
        "is the strongest predictor of first-pass read accuracy (much "
        "stronger than charge), so this is the criterion to reach for."
    ),
)
@click.option(
    "--trust-length-pct",
    type=float,
    default=None,
    help=(
        "Set --trust-max-length from a percentile of this run's read "
        "lengths (e.g. 60 = the longest 40% are untrusted), so the cut "
        "adapts to the digest instead of being hard-coded."
    ),
)
@click.option(
    "--trust-weight",
    type=float,
    default=1.0,
    show_default=True,
    help=(
        "Vote weight of untrusted reads (1 = no down-weighting). The "
        "consensus of a column is the argmax of trusted + w * untrusted "
        "votes."
    ),
)
@click.option(
    "--trust-mode",
    type=click.Choice(["adaptive", "fixed"]),
    default="adaptive",
    show_default=True,
    help=(
        "adaptive: an untrusted read keeps full weight where no trusted "
        "read covers the column and decays to --trust-weight as trusted "
        "depth grows (coverage kept, accuracy protected). fixed: flat "
        "discount everywhere."
    ),
)
@click.option(
    "--trust-tau",
    type=float,
    default=8.0,
    show_default=True,
    help="Trusted-depth scale of the adaptive down-weighting.",
)
@click.option(
    "--trust-scaffold",
    type=click.Choice(["all", "low-first", "low-seed", "low-only"]),
    default="all",
    show_default=True,
    help=(
        "Which reads may seed/extend scaffold templates: all, trusted "
        "first (untrusted may still seed), low-seed (untrusted may extend "
        "a trusted template but never start one), or trusted only."
    ),
)
@click.option(
    "--trust-recruit-thresh",
    type=float,
    default=None,
    help="Placement identity floor for untrusted reads (default: same).",
)
@click.option(
    "--scaffold-rank",
    type=click.Choice(["cross-protease", "confidence"]),
    default="cross-protease",
    show_default=True,
    help=(
        "How the mass-closure survivors are ranked for the scaffold: by "
        "the fraction of a read's 6-mers also decoded from a different "
        "protease (ties by confidence), or by model confidence alone. "
        "Falls back to confidence when the input is a single protease."
    ),
)
@click.option(
    "--protease-map",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "CSV/TSV assigning each run to its protease (columns 'file' and "
        "'protease', or the first two columns), for --scaffold-rank "
        "cross-protease. Without it the protease is whatever follows the "
        "last underscore of the peak file name (sample_trypsin.mzML)."
    ),
)
@click.option(
    "--prune-weighted-depth/--prune-raw-depth",
    default=False,
    show_default=True,
    help="Apply --prune-frac to the trust-weighted depth, not read counts.",
)
@click.option(
    "--neutralize-precursor-mass/--use-stored-precursor-mass",
    default=False,
    show_default=True,
    help=(
        "Recompute neutral precursor mass as (m/z - proton) * charge. "
        "Use this for Pairwise profiles created before neutral-mass metadata "
        "was fixed."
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
    max_charge: Optional[int],
    min_charge: Optional[int],
    trust_max_charge: Optional[int],
    trust_max_length: Optional[int],
    trust_length_pct: Optional[float],
    trust_weight: float,
    trust_mode: str,
    trust_tau: float,
    trust_scaffold: str,
    trust_recruit_thresh: Optional[float],
    scaffold_rank: str,
    protease_map: Optional[str],
    prune_weighted_depth: bool,
    neutralize_precursor_mass: bool,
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

    import numpy as np
    from .assembly import (
        assembly_sequences,
        build_assembly,
        load_profiles,
        load_protease_map,
        save_assembly,
    )

    paths = list(profile_path)
    reads, meta = load_profiles(
        paths,
        max_charge=max_charge,
        neutralize_precursor_mass=neutralize_precursor_mass,
        min_charge=min_charge,
    )
    if max_charge is not None:
        logger.info("Applied effective profile charge cap <= %d", max_charge)
    if min_charge is not None:
        logger.info("Applied effective profile charge floor >= %d", min_charge)
    if neutralize_precursor_mass:
        logger.info("Recomputed neutral precursor masses from m/z and charge")
    logger.info(
        "Assembling %d reads from %d profile file(s)", len(reads), len(paths)
    )
    assembly = build_assembly(
        reads,
        meta,
        closure_ppm=closure_ppm if closure_ppm > 0 else None,
        gapped=gapped,
        mass_aware=mass_aware,
        trust_max_charge=trust_max_charge,
        trust_max_length=trust_max_length,
        trust_length_pct=trust_length_pct,
        trust_weight=trust_weight,
        trust_mode=trust_mode,
        trust_tau=trust_tau,
        trust_scaffold=trust_scaffold,
        t_recruit_untrusted=trust_recruit_thresh,
        scaffold_rank=scaffold_rank,
        protease_map=(
            load_protease_map(protease_map) if protease_map else None
        ),
    )
    save_assembly(assembly, str(consensus_path))
    logger.info(
        "Wrote consensus assembly (%d templates) to %s",
        assembly.n_templates,
        consensus_path,
    )
    seqs = assembly_sequences(
        assembly,
        min_depth_frac=prune_frac,
        weighted_depth=prune_weighted_depth,
    )
    with open(bestpath_path, "w") as fh:
        for k, (seq, conf) in enumerate(seqs):
            mean_conf = float(np.mean(conf)) if conf.size else 0.0
            fh.write(
                f">consensus_{k} len={len(seq)} mean_conf={mean_conf:.4f}\n"
            )
            for j in range(0, len(seq), 60):
                fh.write(seq[j : j + 60] + "\n")
    logger.info("Wrote %d consensus contig(s) to %s", len(seqs), bestpath_path)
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
    "--max-charge",
    default=10,
    type=int,
    show_default=True,
    help=_MAX_CHARGE_HELP,
)
@click.option("--backend", default=None, help="Override the global --backend.")
@click.pass_context
def redecode(
    ctx: click.Context,
    peak_path: Tuple[str],
    consensus_path: str,
    alpha: float,
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    max_charge: int,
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
    backend = _selected_backend(ctx, backend)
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
        _call_with_max_charge(
            runner.redecode,
            peak_path,
            consensus_path,
            str(results_path),
            alpha=alpha,
            max_charge=max_charge,
        )
        # The backend contract (see backends.py) is from_cli/profile/
        # redecode; a `writer` is a casanovo ModelRunner detail that a
        # third-party backend need not have. Reaching for it unguarded
        # made every redecode with a non-casanovo backend exit non-zero
        # *after* writing its results correctly, which silently aborts
        # any caller running under `set -e`.
        writer = getattr(runner, "writer", None)
        if writer is not None:
            utils.log_annotate_report(
                writer.psms, start_time=start_time, end_time=time.time()
            )
        else:
            logger.info(
                "Re-decoding done in %.2f s (backend %s reports no PSM "
                "writer, so no annotation report)",
                time.time() - start_time,
                backend,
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
    "--max-charge",
    default=10,
    type=int,
    show_default=True,
    help=_MAX_CHARGE_HELP,
)
@click.option("--backend", default=None, help="Override the global --backend.")
@click.pass_context
def redecode_profiles(
    ctx: click.Context,
    peak_path: Tuple[str],
    consensus_path: str,
    alpha: float,
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    max_charge: int,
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
    backend = _selected_backend(ctx, backend)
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
        _call_with_max_charge(
            runner.redecode_profiles,
            peak_path,
            consensus_path,
            str(model_npz),
            str(blended_npz),
            alpha=alpha,
            max_charge=max_charge,
        )
    logger.info("Re-decode profiling done in %.1f s", time.time() - start_time)


if __name__ == "__main__":
    main()
