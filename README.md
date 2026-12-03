# borgonovo

Reference-free **antibody sequence assembly** on top of
[Casanovo](https://github.com/Noble-Lab/casanovo) de novo peptide
sequencing.

borgonovo is a *consumer* of casanovo — it imports casanovo's model,
runner, config and CLI helpers and adds all the novel logic externally
(it does **not** fork or modify casanovo). It targets antibody sequencing
from HCD spectra of broadly specific HTA-protease digests (Krakatoa,
Vesuvius), where ~23× redundant, overlapping peptides tile the Fab region
and can be aggregated to correct individual decodes — especially in the
hypervariable CDRs.

## Manuscript

The manuscript, its figures and the cover letter live in a separate,
private repository (`borgonovo-manuscript`) and are not part of this
release. Everything needed to reproduce the reported numbers is here: the
pre-registered protocols in `reproduce/protocols/`, the full parameter
grids in `reproduce/results/`, and the analysis and figure generators in
`reproduce/scripts/`.

## Method

1. **`borgonovo profile <peaks>`** → `.npz` of per-spectrum first-pass
   softmax profiles (casanovo greedy decode, full per-step distribution).
2. **`borgonovo assemble <profile.npz...>`** → `.consensus.npz`
   (consensus templates + per-spectrum placements) + `.bestpath.fasta`
   (per-template consensus contigs). Reference-free **template
   bootstrap**: scaffold clean templates from the mass-closure-survivor
   reads, then recruit *all* reads by substitution-tolerant sequence
   alignment and confidence-vote per column. No target reference is used.
3. **`borgonovo redecode <peaks> --consensus <consensus.npz>`** → mzTab.
   Re-decodes each spectrum, blending the model softmax with the
   consensus column distribution at the spectrum's template placement
   (`--alpha`, default 0.5).

On trastuzumab (Herceptin), reference-free: assembly consensus ~0.92 fair
(indel-absorbing) identity reconstructing the CDRs; redecode lifts AA
accuracy on the spectra it touches from 0.61 to 0.79 (12:1
improved:worsened).

## Install

```bash
pip install -e .        # requires casanovo importable in the same env
pip install -e .[dev]   # + pytest/black/flake8
```

Or take the pinned environment the manuscript was produced in:

```bash
conda env create -f environment.yml && conda activate borgonovo
```

## Reproducing the manuscript

`run_all.sh` regenerates every figure and table in the Results section of
`paper/borgonovo.tex` from the deposited first-pass profiles, and prints
each table body ready to paste:

```bash
./run_all.sh --list     # stage -> artefact map
./run_all.sh            # assemble, figures, tables, pdflatex
```

Every data path is a variable with the default it was run at
(`DATA_ROOT`, `REFS`, `TRAS_PROFILES`, …); override any of them from the
environment. The per-artefact generators live in `reproduce/scripts/` and each
runs standalone with the same defaults, so a single figure or table can be
regenerated without the whole pipeline. Assembly, scoring and plotting are **CPU-only and need no
casanovo or torch** — `borgonovo assemble` degrades gracefully without
them, so the whole reproduction runs on a laptop.

Two stages are not reproducible from this repository alone. Turning
spectra into profiles (`borgonovo profile`) and re-decoding them with the
consensus prior (`borgonovo redecode`) need a GPU, and the manuscript's
primary backend is a Pairwise Attention checkpoint whose runner module is
not public. Reproduction therefore starts from the deposited profile
`.npz` files, and the consensus-prior table is scored from the deposited
per-spectrum TSVs.

## Layout

| module | role |
|---|---|
| `borgonovo/assembly.py` | template-bootstrap assembler (`build_assembly`, `assemble_profiles`); re-exports the three modules below. **Standalone — numpy only**, no casanovo. |
| `borgonovo/alignment.py` | read-to-template aligners + the `mass_block_accuracy` scorer. |
| `borgonovo/profiles.py` | `Read`/`Assembly`, profile and assembly file I/O, consensus read-out. |
| `borgonovo/scaffold.py` | scaffold read selection: mass closure and cross-protease support. |
| `borgonovo/decode.py` | `decode_profiles` / `decode_with_priors` — free functions over a casanovo `Spec2Pep` model. |
| `borgonovo/runner.py` | `BorgonovoRunner(casanovo ModelRunner)` — `profile` / `assemble` / `redecode` stages. |
| `borgonovo/cli.py` | `borgonovo` CLI (reuses casanovo's shared options + model setup). |
| `borgonovo/backends.py` | backend registry + resolver (`--backend` name or `module:Class`). |
| `pipeline/main.nf` | Nextflow comparison harness (baseline casanovo vs borgonovo redecode/bestpath). |

`mass_block_accuracy(contig, references)` returns `(aa_identity,
mass_accuracy)` via a banded fitting alignment that credits isobaric
blocks (Q≡GA, GG≡N) and absorbs local indels — the fair way to score
de-novo MS contigs.

## Backends (use a model other than casanovo)

The assembly (stage 2) is model-agnostic; the model-touching stages
(`profile`, `redecode`) are driven by a pluggable **backend runner**.
casanovo is the default; select another with `--backend`, given either a
registered name or a `package.module:Class` import path:

```bash
borgonovo profile  spectra.mzML --backend mypkg.runner:PairwiseRunner
borgonovo redecode spectra.mzML --consensus c.npz \
    --backend mypkg.runner:PairwiseRunner
```

A backend runner is a context manager implementing:

```python
class PairwiseRunner:
    @classmethod
    def from_cli(cls, *, model=None, config=None,
                 output_dir=None, output_root=None) -> "PairwiseRunner":
        ...  # load YOUR model+config; return a ready runner

    def __enter__(self): return self
    def __exit__(self, *exc): ...

    def profile(self, peak_path, profile_path: str) -> None:
        ...  # greedy-decode; write the borgonovo profile .npz

    def redecode(self, peak_path, consensus_path: str,
                 results_path: str, alpha: float) -> None:
        ...  # re-decode biased by the consensus; write an mzTab
```

If your model exposes casanovo-style `encoder`/`decoder`/`softmax`, you
can reuse `borgonovo.decode.{decode_profiles, decode_with_priors}` and
the prior/placement plumbing directly; otherwise implement the two stages
against your own stack. The profile `.npz` schema and the prior-building
recipe are documented in `borgonovo/backends.py`. Register a short alias
with `borgonovo.backends.register_backend("pairwise", "mypkg.runner:PairwiseRunner")`.

## Compatibility

borgonovo is model-agnostic about the casanovo checkpoint — any casanovo
de novo model works (no specific weights are required or assumed). The
default backend's decode functions use only public `Spec2Pep` attributes
(`encoder`, `decoder`, `softmax`, `tokenizer`, `token_masses`,
`stop_token`, `max_peptide_len`); the CLI reuses
`casanovo.casanovo.{setup_model,_setup_output,_SharedParams,_SharedFileIOParams}`.

## License

Apache-2.0 (see `LICENSE`).
