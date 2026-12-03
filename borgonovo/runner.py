"""``BorgonovoRunner`` — casanovo's ``ModelRunner`` plus the three
borgonovo stages.

It subclasses the stock casanovo runner purely to reuse its model
download/caching, tokenizer/model/trainer/data-module setup and mzTab
writer; the novel logic lives in :mod:`borgonovo.decode` and
:mod:`borgonovo.assembly`. casanovo itself is not modified.
"""

import logging
from typing import Iterable, Optional

import numpy as np
import torch

from casanovo.data import ms_io, psm
from casanovo.denovo.model_runner import ModelRunner

from .provenance import record as provenance_record
from .assembly import (
    assembly_sequences,
    build_assembly,
    build_batch_priors,
    load_assembly,
    load_profiles,
    load_protease_map,
    save_assembly,
)
from .decode import (
    decode_profiles,
    decode_profiles_with_priors,
    decode_with_priors,
)

logger = logging.getLogger("borgonovo")


def _checkpoint_max_charge(model) -> Optional[int]:
    """Best-effort charge capacity for loaded Casanovo checkpoints."""
    hparams = getattr(model, "hparams", {})
    if "max_charge" in hparams:
        try:
            return int(hparams["max_charge"])
        except (TypeError, ValueError):
            pass
    charge_encoder = getattr(
        getattr(model, "encoder", None), "charge_encoder", None
    )
    if charge_encoder is not None:
        return int(charge_encoder.num_embeddings)
    return None


def _set_max_charge(config, model, max_charge: Optional[int]) -> None:
    """Apply a requested spectrum charge cutoff within model capacity."""
    if max_charge is None:
        return
    max_charge = int(max_charge)
    capacity = _checkpoint_max_charge(model)
    if capacity is not None and max_charge > capacity:
        logger.warning(
            "Requested max_charge=%d but checkpoint supports charge <=%d; "
            "using %d.",
            max_charge,
            capacity,
            capacity,
        )
        max_charge = capacity
    old = getattr(config, "max_charge", None)
    if old != max_charge:
        logger.info(
            "Using max_charge=%d for spectrum filtering (config was %s).",
            max_charge,
            old,
        )
        config.max_charge = max_charge


def _batch_file_scan(batch):
    """``(peak_file, scan_id)`` string lists for a batch. The single place
    these are stringified, so the ``.npz`` schema and the placement keys
    built from them stay byte-identical across stages."""
    files = [str(f) for f in batch["peak_file"]]
    scans = [
        str(s.item() if torch.is_tensor(s) else s) for s in batch["scan_id"]
    ]
    return files, scans


def _batch_srcs(batch) -> list:
    """``peak_file::scan_id`` placement keys for a prediction batch."""
    files, scans = _batch_file_scan(batch)
    return ["%s::%s" % (f, s) for f, s in zip(files, scans)]


def _token_masses(model) -> np.ndarray:
    """Return token masses across Casanovo versions."""
    masses = getattr(model, "token_masses", None)
    if masses is None:
        masses = model.tokenizer.masses
    if torch.is_tensor(masses):
        masses = masses.detach().cpu().numpy()
    return np.asarray(masses, dtype=np.float64)


def _write_profiles(
    path,
    profiles,
    lengths,
    peak_files,
    scan_ids,
    precursor_mz,
    precursor_charge,
    precursor_mass,
    model,
    provenance=None,
):
    """Serialize per-spectrum profiles + precursor/vocab metadata to the
    ``profile`` ``.npz`` schema (documented in :mod:`borgonovo.backends`).
    The single authoritative writer, shared by :meth:`BorgonovoRunner.profile`
    and :meth:`BorgonovoRunner.redecode_profiles`."""
    vocab_tokens = [""] * model.vocab_size
    for tok, idx in model.tokenizer.index.items():
        if 0 <= idx < model.vocab_size:
            vocab_tokens[idx] = tok
    concat = (
        np.concatenate(profiles, axis=0).astype(np.float32)
        if profiles
        else np.zeros((0, model.vocab_size), dtype=np.float32)
    )
    np.savez_compressed(
        path,
        profiles_concat=concat,
        lengths=np.asarray(lengths, dtype=np.int32),
        peak_file=np.asarray(peak_files),
        scan_id=np.asarray(scan_ids),
        precursor_mz=np.asarray(precursor_mz, dtype=np.float64),
        precursor_charge=np.asarray(precursor_charge, dtype=np.int32),
        precursor_mass=np.asarray(precursor_mass, dtype=np.float64),
        token_masses=_token_masses(model),
        vocab_tokens=np.asarray(vocab_tokens),
        stop_int=np.int32(model.stop_token),
        decoding_order=("C_to_N" if model.tokenizer.reverse else "N_to_C"),
        # Extra string keys: load_profiles reads its keys by name and
        # never validates the key set, so these are invisible to older
        # readers (see borgonovo.provenance).
        **{k: np.str_(v) for k, v in (provenance or {}).items()},
    )


class BorgonovoRunner(ModelRunner):
    """A casanovo ``ModelRunner`` extended with borgonovo's stages.

    This is the default borgonovo *backend* (see
    :mod:`borgonovo.backends`). An alternative de novo model can be driven
    instead by providing a runner that implements the same contract
    (``from_cli`` + ``profile`` + ``redecode``, usable as a context
    manager) and selecting it with ``--backend``.
    """

    @classmethod
    def from_cli(
        cls,
        *,
        model: Optional[str] = None,
        config: Optional[str] = None,
        output_dir=None,
        output_root: Optional[str] = None,
    ) -> "BorgonovoRunner":
        """Backend entry point: resolve/download the casanovo model and
        load the config, returning a ready runner. ``model``/``config``
        are the raw ``--model``/``--config`` CLI values."""
        from casanovo.casanovo import setup_model

        cfg, model_path = setup_model(
            model, config, output_dir, output_root, False
        )
        return cls(cfg, model_path, output_dir, output_root, False)

    def _device(self) -> torch.device:
        if self.config.accelerator == "cpu" or not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device("cuda")

    # -- stage 1: first-pass profiling --------------------------------------

    def profile(
        self,
        peak_path: Iterable[str],
        profile_path: str,
        max_charge: Optional[int] = 10,
    ) -> None:
        """Greedy-profile every spectrum and serialise the per-position
        token-probability profiles (+ precursor/vocab metadata) to a
        single ``.npz`` — the input to reference-free assembly."""
        self.initialize_trainer(train=False)
        self.initialize_tokenizer()
        self.initialize_model(train=False)
        _set_max_charge(self.config, self.model, max_charge)

        test_paths = self._get_input_paths(peak_path, False, "test")
        self.initialize_data_module(test_paths=test_paths)
        self.loaders.setup(stage="test", annotated=False)

        device = self._device()
        model = self.model.to(device)
        model.eval()

        profiles, lengths = [], []
        peak_files, scan_ids = [], []
        precursor_mz, precursor_charge, precursor_mass = [], [], []

        with torch.no_grad():
            for batch in self.loaders.predict_dataloader():
                mzs, ints, precursors, _ = model._process_batch(batch)
                batch_profiles = decode_profiles(
                    model,
                    mzs.to(device),
                    ints.to(device),
                    precursors.to(device),
                )
                pre = precursors.cpu().numpy()
                files, scans = _batch_file_scan(batch)
                for i, prof in enumerate(batch_profiles):
                    profiles.append(prof.astype(np.float32))
                    lengths.append(prof.shape[0])
                    peak_files.append(files[i])
                    scan_ids.append(scans[i])
                    precursor_mass.append(float(pre[i, 0]))
                    precursor_charge.append(int(pre[i, 1]))
                    precursor_mz.append(float(pre[i, 2]))

        _write_profiles(
            profile_path,
            profiles,
            lengths,
            peak_files,
            scan_ids,
            precursor_mz,
            precursor_charge,
            precursor_mass,
            model,
            provenance=provenance_record(
                backend="casanovo",
                model=self.model_filename,
                config=getattr(self.config, "file", None),
                max_charge=max_charge,
            ),
        )
        logger.info(
            "Wrote %d spectrum profiles to %s", len(lengths), profile_path
        )

    # -- stage 2: reference-free template-bootstrap assembly ----------------

    @staticmethod
    def assemble(
        profile_paths: Iterable[str],
        consensus_path: str,
        fasta_path: Optional[str] = None,
        closure_ppm: Optional[float] = 50.0,
        gapped: bool = False,
        mass_aware: bool = False,
        prune_frac: float = 0.0,
        max_charge: Optional[int] = None,
        trust_max_length: Optional[int] = None,
        trust_length_pct: Optional[float] = None,
        trust_max_charge: Optional[int] = None,
        trust_scaffold: str = "all",
        min_depth_abs: float = 0.0,
        scaffold_rank: str = "cross-protease",
        protease_map: Optional[str] = None,
    ) -> None:
        """Build consensus templates from first-pass profiles and serialise
        the assembly. Optionally write the per-template consensus contigs
        to a FASTA. Pure data stage — no model required (call without an
        instance: ``BorgonovoRunner.assemble(...)``).

        The ``trust_*`` arguments mirror the ``borgonovo assemble`` flags:
        they mark long (and/or highly charged) reads as the untrusted tier
        and, via ``trust_scaffold``, keep them from founding/extending
        templates while still letting them recruit and vote.
        ``scaffold_rank``/``protease_map`` (a CSV/TSV path) mirror
        ``--scaffold-rank``/``--protease-map``."""
        paths = list(profile_paths)
        reads, meta = load_profiles(paths, max_charge=max_charge)
        logger.info(
            "Assembling %d reads from %d profile file(s)",
            len(reads),
            len(paths),
        )
        assembly = build_assembly(
            reads,
            meta,
            closure_ppm=closure_ppm if (closure_ppm or 0) > 0 else None,
            gapped=gapped,
            mass_aware=mass_aware,
            trust_max_length=trust_max_length,
            trust_length_pct=trust_length_pct,
            trust_max_charge=trust_max_charge,
            trust_scaffold=trust_scaffold,
            scaffold_rank=scaffold_rank,
            protease_map=(
                load_protease_map(protease_map) if protease_map else None
            ),
        )
        save_assembly(assembly, consensus_path)
        logger.info(
            "Wrote consensus assembly (%d templates) to %s",
            assembly.n_templates,
            consensus_path,
        )
        if fasta_path is not None:
            seqs = assembly_sequences(
                assembly,
                min_depth_frac=prune_frac,
                min_depth_abs=min_depth_abs,
            )
            with open(fasta_path, "w") as fh:
                for k, (seq, conf) in enumerate(seqs):
                    mean_conf = float(np.mean(conf)) if conf.size else 0.0
                    fh.write(
                        f">consensus_{k} len={len(seq)} "
                        f"mean_conf={mean_conf:.4f}\n"
                    )
                    for j in range(0, len(seq), 60):
                        fh.write(seq[j : j + 60] + "\n")
            logger.info(
                "Wrote %d consensus contig(s) to %s", len(seqs), fasta_path
            )

    # -- stage 3: second-pass prior-biased re-decoding ----------------------

    def redecode(
        self,
        peak_path: Iterable[str],
        consensus_path: str,
        results_path: str,
        alpha: float = 0.5,
        max_charge: Optional[int] = 10,
    ) -> None:
        """Re-decode each spectrum with a per-step prior drawn from its
        recorded template placement, blended into the model softmax
        (``alpha``). Emits a casanovo-style mzTab."""
        self.writer = ms_io.MztabWriter(results_path)
        self.writer.set_metadata(
            self.config,
            model=str(self.model_filename),
            config_filename=self.config.file,
        )

        self.initialize_trainer(train=False)
        self.initialize_tokenizer()
        self.initialize_model(train=False)
        _set_max_charge(self.config, self.model, max_charge)

        test_paths = self._get_input_paths(peak_path, False, "test")
        self.writer.set_ms_run(test_paths)
        self.initialize_data_module(test_paths=test_paths)
        self.loaders.setup(stage="test", annotated=False)

        assembly = load_assembly(consensus_path)
        # Decoder may be C→N; templates/placements are N→C, so a reverse
        # decoder's step ``s`` maps to template column ``c1 - s`` (anchored
        # at the read's C-terminus, fixed regardless of re-decoded length),
        # a forward decoder's to ``c0 + s``.
        reverse_decoder = self.model.tokenizer.reverse
        n_total = n_placed = 0

        device = self._device()
        model = self.model.to(device)
        model.eval()

        with torch.no_grad():
            for batch in self.loaders.predict_dataloader():
                mzs, ints, precursors, _ = model._process_batch(batch)
                srcs = _batch_srcs(batch)
                priors, placed = build_batch_priors(
                    assembly, srcs, reverse_decoder
                )
                n_total += len(srcs)
                n_placed += placed
                files, scans = _batch_file_scan(batch)

                results = decode_with_priors(
                    model,
                    mzs.to(device),
                    ints.to(device),
                    precursors.to(device),
                    priors,
                    alpha=alpha,
                )

                charges = list(batch["precursor_charge"])
                mzs_pre = list(batch["precursor_mz"])
                for i, (tok_ids, step_probs) in enumerate(results):
                    if not tok_ids:
                        continue
                    seq = "".join(
                        self.model.tokenizer.detokenize(
                            torch.tensor([tok_ids]), join=False
                        )[0]
                    )
                    aa_scores = step_probs.astype(np.float32)
                    if reverse_decoder:
                        aa_scores = aa_scores[::-1]
                    pep_score = (
                        float(np.mean(aa_scores)) if aa_scores.size else 0.0
                    )
                    spec_match = psm.PepSpecMatch(
                        sequence=seq,
                        spectrum_id=(files[i], scans[i]),
                        peptide_score=pep_score,
                        charge=int(charges[i]),
                        calc_mz=float("nan"),
                        exp_mz=float(
                            mzs_pre[i].item()
                            if torch.is_tensor(mzs_pre[i])
                            else mzs_pre[i]
                        ),
                        aa_scores=aa_scores.tolist(),
                    )
                    try:
                        if not spec_match.aa_sequence:
                            continue
                        _ = spec_match.modifications
                    except Exception:
                        continue
                    self.writer.psms.append(spec_match)

        logger.info(
            "Re-decode priors: %d/%d spectra matched a consensus placement",
            n_placed,
            n_total,
        )
        self.writer.save()
        logger.info(
            "Wrote re-decoded mzTab (alpha=%.2f) to %s", alpha, results_path
        )

    # -- iterative refinement: second-pass profiling (re-assemble) -----------

    def redecode_profiles(
        self,
        peak_path: Iterable[str],
        consensus_path: str,
        model_profile_path: str,
        blended_profile_path: str,
        alpha: float = 0.5,
        max_charge: Optional[int] = 10,
    ) -> None:
        """Re-decode each placed spectrum along the consensus-steered path
        and serialise the resulting per-step profiles in the same ``.npz``
        schema as :meth:`profile`, so the assembly can be re-run on the
        refined reads (iterative refinement). Writes two files: the
        model-raw profiles (``model_profile_path``) and the blended
        profiles (``blended_profile_path``); see
        :func:`borgonovo.decode.decode_profiles_with_priors`. Unplaced
        spectra fall back to the plain model profile in both."""
        self.initialize_trainer(train=False)
        self.initialize_tokenizer()
        self.initialize_model(train=False)
        _set_max_charge(self.config, self.model, max_charge)
        test_paths = self._get_input_paths(peak_path, False, "test")
        self.initialize_data_module(test_paths=test_paths)
        self.loaders.setup(stage="test", annotated=False)

        assembly = load_assembly(consensus_path)
        reverse_decoder = self.model.tokenizer.reverse
        device = self._device()
        model = self.model.to(device)
        model.eval()

        m_profiles, b_profiles, lengths = [], [], []
        peak_files, scan_ids = [], []
        precursor_mz, precursor_charge, precursor_mass = [], [], []
        n_total = n_placed = 0

        with torch.no_grad():
            for batch in self.loaders.predict_dataloader():
                mzs, ints, precursors, _ = model._process_batch(batch)
                files, scans = _batch_file_scan(batch)
                srcs = _batch_srcs(batch)
                priors, placed = build_batch_priors(
                    assembly, srcs, reverse_decoder
                )
                n_total += len(srcs)
                n_placed += placed

                mprof, bprof = decode_profiles_with_priors(
                    model,
                    mzs.to(device),
                    ints.to(device),
                    precursors.to(device),
                    priors,
                    alpha=alpha,
                )
                pre = precursors.cpu().numpy()
                for i in range(len(mprof)):
                    m_profiles.append(mprof[i].astype(np.float32))
                    b_profiles.append(bprof[i].astype(np.float32))
                    lengths.append(mprof[i].shape[0])
                    peak_files.append(files[i])
                    scan_ids.append(scans[i])
                    precursor_mass.append(float(pre[i, 0]))
                    precursor_charge.append(int(pre[i, 1]))
                    precursor_mz.append(float(pre[i, 2]))

        meta = (
            lengths,
            peak_files,
            scan_ids,
            precursor_mz,
            precursor_charge,
            precursor_mass,
            model,
        )
        _write_profiles(model_profile_path, m_profiles, *meta)
        _write_profiles(blended_profile_path, b_profiles, *meta)
        logger.info(
            "redecode_profiles: %d/%d spectra placed; wrote %s, %s",
            n_placed,
            n_total,
            model_profile_path,
            blended_profile_path,
        )
