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

## Layout

| module | role |
|---|---|
| `borgonovo/assembly.py` | template-bootstrap assembler + `mass_block_accuracy` scorer. **Standalone — numpy only**, no casanovo import. |
| `borgonovo/decode.py` | `decode_profiles` / `decode_with_priors` — free functions over a casanovo `Spec2Pep` model. |
| `borgonovo/runner.py` | `BorgonovoRunner(casanovo ModelRunner)` — `profile` / `assemble` / `redecode` stages. |
| `borgonovo/cli.py` | `borgonovo` CLI (reuses casanovo's shared options + model setup). |
| `pipeline/main.nf` | Nextflow comparison harness (baseline casanovo vs borgonovo redecode/bestpath). |

`mass_block_accuracy(contig, references)` returns `(aa_identity,
mass_accuracy)` via a banded fitting alignment that credits isobaric
blocks (Q≡GA, GG≡N) and absorbs local indels — the fair way to score
de-novo MS contigs.

## Compatibility

Developed against casanovo 4.x with the `casanovo_v5_0_0` weights. The
decode functions use only public `Spec2Pep` attributes (`encoder`,
`decoder`, `softmax`, `tokenizer`, `token_masses`, `stop_token`,
`max_peptide_len`); the CLI reuses `casanovo.casanovo.{setup_model,
_setup_output,_SharedParams,_SharedFileIOParams}`.
