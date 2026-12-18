# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in the **borgonovo**
repository.

## Overview

borgonovo is **reference-free antibody sequence assembly** layered on top
of [Casanovo](https://github.com/Noble-Lab/casanovo) de novo peptide
sequencing. It is a *consumer* of casanovo — it imports casanovo's model,
runner, config and CLI helpers and adds all novel logic externally; it
does **not** fork or modify casanovo. (borgonovo was extracted from an
earlier casanovo fork; that fork is being retired.)

Target: antibody sequencing from HCD spectra of broadly specific
HTA-protease digests (Krakatoa, Vesuvius), which produce long, highly
overlapping peptides with ~23 redundant reads per residue across the Fab.
The redundant first-pass reads are aggregated into consensus templates
that then inform/repair the decoding of individual spectra, especially in
the hypervariable CDRs. No target reference sequence is used.

## Method / pipeline

1. **First-pass profiling** — `borgonovo profile <peaks>` → `.npz` of
   per-spectrum softmax distributions (greedy decode of the backend
   model emitting the full per-step distribution). Profiles are
   path-dependent, variable length, and in the decoder's order (C→N for
   casanovo's reverse tokenizer); `load_profiles` reorients to N→C.

2. **Reference-free template-bootstrap assembly** —
   `borgonovo assemble <profile.npz...>` → `.consensus.npz` (consensus
   templates + per-spectrum placements) + `.bestpath.fasta` (per-template
   consensus contigs). Substitution-tolerant **ungapped sequence**
   alignment on base residues (mods stripped, I/L folded), **not** mass
   coordinate. The earlier mass-coordinate DAG and every flat placement
   primitive (sequence/mass overlap + union-find, incremental mass
   anchoring) collapse on short ~40%-accurate reads (a wrong residue
   shifts the cumulative-mass ladder; one spurious transitive overlap
   tangles distant regions). The working insight (verified by a reference
   oracle): aligning noisy reads to a *clean* template + per-column voting
   recovers ~95% accuracy, so the template is bootstrapped:
   - **scaffold**: grow consensus templates progressively from the
     cleanest reads (mass-closure survivors, top-K by cross-protease
     6-mer support, ties by confidence), k-mer-prefiltered;
   - **recruit**: align ALL reads to the fixed clean scaffold and
     confidence-vote into existing columns only (no end-extension, so
     junk cannot balloon a template), iterating additively;
   - each column's summed full-vocab softmax is both the consensus
     (argmax) and a directly-blendable decoding prior (normalised).
   Mass closure only *selects* the clean scaffold reads; it never
   assembles. Among the survivors, `--scaffold-rank cross-protease`
   (default) picks the top-K by the fraction of a read's 6-mers that a
   *different* protease also decoded; `confidence` is the pre-ranking
   behaviour. Proteases come from `--protease-map` (CSV/TSV, the data
   manifest works) or the peak-file name suffix; one protease falls back
   to confidence. The ranking only *selects* the scaffold reads — they
   are still placed most-confident first (placing in support order was
   worse on the panel). Nine-protease trastuzumab: F1 0.938 → 0.964;
   cost: sequence only one protease reaches (F11 N126 after PNGase F)
   can drop out of the scaffold.
   `--scaffold-min-repeats N` (off by default) is a precision dial: scaffold
   only from peptides that N reads of one protease decoded identically (a
   peptide seen once is exactly right 2-4% of the time, seen 2-3 times
   26-55%, 10+ ~90%). With `--closure-ppm 0`, panel means go 82% / 0.876
   fixed (default) -> 79% / 0.910 (N=2) -> 69% / 0.957 (N=3). Tried and
   dropped: letting repeated peptides *found* templates ahead of the closure
   survivors (no identity gain, panel fair identity -0.006 to -0.026), and
   collapsing or down-weighting repeated peptides (worse everywhere).

3. **Second-pass decoding** — two readouts:
   - `assembly_sequences` → the per-template consensus contigs, emitted
     as the `.bestpath.fasta` (no model needed).
   - `borgonovo redecode <peaks> --consensus <consensus.npz>` → mzTab.
     Each spectrum is matched to its recorded template placement (by
     `peak_file::scan_id`); at decode step *s* the model softmax is
     blended (`--alpha`, default 0.5) with the consensus **column**
     distribution at the placed position (anchored at the read's
     C-terminus for reverse decoders). Unplaced spectra decode normally.

## Architecture

borgonovo's assembly is model-agnostic; the model-touching stages are
driven by a pluggable **backend** (default casanovo).

| module | role |
|---|---|
| `borgonovo/assembly.py` | template store, `build_assembly`, and `assemble_profiles` (profiles in → consensus `.npz` + bestpath FASTA; all of `borgonovo assemble`). Re-exports everything in the three modules below, so `from borgonovo.assembly import …` still works for every former name. |
| `borgonovo/alignment.py` | aligners (`best_align`, `mass_align`, `gapped_align` alias, the numba-jitted `_mass_align_fill`) + the `mass_block_accuracy` scorer. |
| `borgonovo/profiles.py` | `Read`, `Assembly`, `load_profiles`, `save_assembly`/`load_assembly`, `assembly_sequences`, `write_contigs_fasta`, `build_batch_priors`. |
| `borgonovo/scaffold.py` | scaffold read selection: `filter_by_closure`, `cross_protease_support`, `peptide_repeats`, `infer_protease`, `load_protease_map`. |
| `borgonovo/decode.py` | `decode_profiles` / `decode_with_priors` — free functions over a casanovo `Spec2Pep` model (public attributes only). |
| `borgonovo/runner.py` | `BorgonovoRunner(casanovo ModelRunner)` — `profile` / `assemble` (staticmethod, backend-free) / `redecode`; `from_cli` is the casanovo backend entry point. |
| `borgonovo/backends.py` | backend registry + `resolve_backend` (`--backend` name or `module:Class`). |
| `borgonovo/cli.py` | `borgonovo` CLI; reuses `casanovo.casanovo.{setup_model,_setup_output,_SharedParams,_SharedFileIOParams}`. |
| `borgonovo/plotting.py` | reference-coverage track plots (`borgonovo-plot`): per-position correct/incorrect/uncovered bar + matching-PSM pileup for known-sequence benchmarks. **Standalone** — numpy + matplotlib (lazy) + the numpy-only `Assembly` loader, no casanovo, so it runs on a laptop. `coverage_tracks` (data, numpy-only) / `plot_reference_coverage` / `render_tracks`. `pip install .[plot]`. |
| `borgonovo/panel_score.py` | per-contig scoring of the known-protein panel (`borgonovo-score-panel`) — **the scorer behind the manuscript's Table 1**: assigns each contig to its best-matching reference, then reports coverage + fixed/fair/mass identity over the contigs clearing the 0.5 assignment floor (so host-cell background and well carry-over neither inflate nor penalise a protein). **Standalone** — numpy + the numpy-only `mass_block_accuracy`, no casanovo. Was `/tmp/panel_fairmass.py`; verified to reproduce the published table exactly. |
| `pipeline/main.nf` | Nextflow comparison harness (baseline casanovo vs borgonovo redecode/bestpath; reports fixed-window, gapped-AA, and mass accuracy). |

### Key data structures (importable from `borgonovo.assembly`)

- `Read` — one spectrum's N→C profile (`profile` (L,vocab), `cum_mass`,
  `precursor_mass`, `src`, `charge`).
- `Assembly` — `dist[t]` (L_t, V) summed-softmax per column, `depth[t]`
  (+ `depth_lo`/`depth_hi`/`wdepth` trust-tier bookkeeping),
  `placements: src -> (template_id, c0, c1)`. `consensus(tid,
  min_depth_frac, min_depth_abs, weighted_depth)`, `column_prior(tid, col)`.
- `build_assembly(reads, meta, closure_ppm=50, gapped=False,
  mass_aware=False, trust_*, ...)`, `assembly_sequences(assembly,
  min_depth_frac=0.0, min_depth_abs=0.0)`, `save_assembly` /
  `load_assembly`, `best_align`
  (ungapped) / `mass_align` (banded + isobaric-block re-anchor, votes only
  single diagonals) / `gapped_align` (now a thin alias for
  `mass_align(kmax=1)` — the isobaric-block move disabled; the dedicated
  `_gapped_align_fill` DP was removed, both share `_mass_align_fill`),
  `mass_block_accuracy(contig, references)` → `(aa_id, mass_acc)`.

### Read trust tiers: long reads may vote, but must not define templates

Widening the profiling charge gate (`z<=4` → `z<=10`) buys coverage and
costs identity. Measured on the 7-protein panel (158k reads, references
used only to score — `notes/read-trust-length-vs-charge.md`), the cause is
**peptide length, not charge**: length explains 12.8% of per-read identity
variance vs charge 5.8%, and *at fixed length* higher charge is often the
better read (at 36-50 aa: 0.178 for z=2 → 0.332 for z=7). z>=5 only looks
bad because those reads are 2.7x longer. Reads >25 aa are 27% of reads but
cast 51% of all column votes.

Down-weighting those votes does essentially nothing (<0.005 on every panel
metric, any weight, either criterion): per-column correctness *rises* with
untrusted vote share and is governed by depth instead — the consensus is
robust to noisy voters. The damage is in **template formation**: long reads
found and extend contigs (including background/carry-over peptides), and
that extra low-identity material is what drags the score. So the mechanism
is a tier that changes *scaffold eligibility*, not vote weight:

- `trust_max_length` / `trust_length_pct` (percentile of this run's read
  lengths) / `trust_max_charge` mark the untrusted tier;
- `trust_scaffold`: `all` (default, legacy) | `low-first` | `low-seed`
  (untrusted reads may extend a trusted template, never found one) |
  `low-only` (untrusted reads only recruit into the finished scaffold);
- `trust_weight`/`trust_mode`/`trust_tau` down-weight untrusted votes
  (adaptive = full weight where no trusted read reaches, decaying to the
  floor as trusted depth grows). Kept because it is the natural knob to
  reach for, but **1.0 (off) is the recommended setting** — it is the
  scaffold restriction that carries the whole gain;
- `min_depth_abs` — absolute (not median-relative) column depth floor.

Panel result (means over 6 proteins, model A): the previous operating
points `z<=4`/prune 0.4 (0.653 fixedAA, 80.3% cov) and `z<=10`/prune 0.4
(0.631, 81.6%) are both dominated by `--trust-length-pct 60
--trust-scaffold low-only --prune-frac 0.2` → **0.699 / 0.775 / 81.1%**
(and 0.689 / 82.5% at prune 0). The whole coverage-accuracy frontier moves
up 0.03-0.06 fixedAA at matched coverage; max coverage rises 83.5 → 85.5%
via `low-seed`. Replicated on the second 48k checkpoint. Accuracy improves
for all six proteins; coverage falls for APOA4 (-4.3 pt) and Herceptin
(-0.8), which genuinely need their long peptides — `low-seed` is the
compromise there.

`load_profiles(min_charge=, max_charge=)` additionally allows pooling
profiles decoded by **different models per charge state**; with the two
sibling 48k checkpoints this gave no gain (0.628/0.643 vs 0.631/0.641).

### Mass-aware accuracy: the local-reanchoring idea (design note)

`mass_block_accuracy` (and its core `_banded_credit`) scores a contig
against a reference *fairly* for de novo MS, where plain residue identity
is misleading: (a) one indel misframes the whole tail under a fixed-length
comparison, and (b) equal-mass tokenizations (Q≡GA, GG≡N, AG≡Q, I≡L) are
physically indistinguishable from the spectrum, so calling one is not an
error. The metric is a **banded fitting alignment** of contig→reference
around the fixed-window anchor offset, with three moves:

1. **diagonal match/substitution** — pair contig[i] with ref[j]
   regardless of mass; credit 1 iff same residue, else 0. This is the key
   trick: it **re-anchors the frame after a real substitution without a
   gap**, so a single wrong residue no longer collapses the rest.
2. **equal-mass block** — a block of ≤`Kmax` residues a side whose summed
   masses match within tol is credited (captures isobaric runs like
   Q↔GA).
3. **band (±W)** bounds drift so the alignment cannot cherry-pick a
   high-credit subsequence.

Run with `Kmax=1` → exact AA identity; `Kmax>1` → mass accuracy; the
difference is the **isobaric-ambiguity share**. On Herceptin: AA 0.92,
mass 0.93, isobaric ~0.01 — i.e. the residual is real (correlated model)
error, not tokenization, and the fixed-window 0.79/0.845 *under*-reports
by ~0.08 purely from indel-misframing.

**Two earlier formulations that FAILED (don't repeat them):**
- *cumulative-milestone overlap from a single anchor* — compares absolute
  cumulative masses; collapses after the first non-isobaric substitution
  (everything downstream shifts off-register) → wildly under-reports
  (~0.26). Fixed by pairing on alignment position, not absolute mass.
- *fitting DP with free/under-penalized reference skips and no
  substitution diagonal* — degenerates into a subsequence match → wildly
  over-reports (~0.98). Fixed by the banding (caps skipping) + the
  diagonal substitution step (no need to gap around errors).

Full write-up: the `mass_block_accuracy` docstring in `assembly.py` and
the "Mass-aware accuracy" subsection of `paper/borgonovo.tex`;
**Open**: a per-spectrum
(not just per-contig) mass-aware score, and folding it into the pipeline
accuracy tables as the primary metric.

### Mass-aware accuracy as a *placement* operation (`mass_align`, `--mass-aware`)

The same local-reanchoring move now also drives **recruitment**, not just
scoring — the Schulte/Snijder mass-based-placement idea the paper cites
but said borgonovo did *not* do. `mass_align` (assembly.py) is
`gapped_align` plus the equal-mass block move from `_banded_credit`: a
read that tokenised a residue differently from the template (decoded `GA`
where the template has the isobaric `Q`) keeps its frame and still places,
instead of the **ungapped** default frame-shifting the whole tail
(identity 1.0→0.58 on one isobaric split → rejected below `T_RECRUIT`) or
**gapped** absorbing it as an indel and voting a *wrong* single residue
into the ambiguous column while dropping its partner. The block is
credited (so the read places) but casts **no vote** — it abstains at the
physically ambiguous site rather than corrupt the column. Single diagonals
(match/substitution) still vote, so minority miscalls are still out-voted.
Wire: `build_assembly(mass_aware=True)` → `_TemplateStore.place` →
`runner.assemble` → `borgonovo assemble --mass-aware`; takes precedence
over `--gapped`. Recruit-only (scaffold stays ungapped), mirroring gapped.

**Benchmark** (real 9-protease Herceptin, 65 073 reads, reference used only
to score). The three recruit aligners
split into precision vs recall:

| recruit | reads placed | mean depth | raw fixed-AA | pruned fixed-AA | pruned mass-AA | pruned LC% | cost |
|---|---|---|---|---|---|---|---|
| ungapped (default) | 22 138 | 241 | 0.792 | 0.845 | 0.934 | 99.5 | 18 s |
| **mass-aware (band 8)** | 23 227 | 273 | **0.805** | **0.881** | **0.944** | 97.2 | 39 s* |
| gapped (pre-collapse) | 26 905 | 301 | 0.802 | 0.859 | 0.929 | 97.2 | 319 s |

> NOTE (collapse): `gapped_align` is now `mass_align(kmax=1)` at
> `GAP_BAND=4` — the dedicated unbanded-within-slice DP was removed. The
> gapped row above is the *old* loose DP; the new per-row-banded gapped is
> tighter (places fewer reads) and far cheaper (no 319 s slice DP), so its
> recall/depth edge over mass-aware no longer holds. Re-benchmark `--gapped`
> if those numbers are needed; mass-aware remains the
> recommended recruit either way.

Mass-aware (the baked-in `MASS_BAND=8`) wins **every identity metric** — it
abstains at ambiguous sites rather than mis-vote them — at coverage equal
to gapped. Gapped wins **raw recall/depth** (+21.5% reads, +25% depth) but
at lower identity: its loose, near-unbanded inner DP recruits more reads
but mis-votes indel/isobaric sites, and those extra reads don't improve the
consensus (same LC coverage, lower identity). The *fair* indel+isobaric
score is **~0.882 for all three** — the contigs carry the same underlying
sequence; the differences are purely frame-shift/mis-vote artifacts the
fixed-window metric sees and the fair metric forgives. Consistent with the
predicted ceiling (isobaric ambiguity ~1%; the ~7% residual is correlated
model error, not tokenisation), so the gain is real but modest: pruned
fixed-window 0.845→0.881 (+3.6 pt), best of any recruit. The banded DP
(`_mass_align_fill`, the single core now shared by both `mass_align` and
the `gapped_align`=`kmax=1` alias) is numba-jitted (optional
`pip install .[speed]`; plain-Python fallback keeps the numpy-only tests
working), which cut the full mass-aware assemble from 476 s to **39 s** —
~2x the ungapped recruit (was ~26x), making it viable as a default.
Band tuning (4→8) was the key:
band 4 under-recruited and the depth-relative `--prune-frac 0.4` trimmed
pruned LC coverage to 86.9%; band 8 recovers it to 97.2% **and** lifts
identity. **Open**: gapped still places ~3.7k more reads than mass-aware
(reads needing >8 drift) — but they lower identity at equal coverage, so
precision (mass-aware) beats recall (gapped) here; revisit if a coverage-
limited region needs them.

### Adding a backend (e.g. a pairwise-attention model)

Implement a context-manager runner with `from_cli(*, model, config,
output_dir, output_root)`, `profile(peak_path, profile_path)`, and
`redecode(peak_path, consensus_path, results_path, alpha)`; select it with
`--backend package.module:Class` (or `register_backend(name, path)`). If
your model exposes casanovo-style `encoder`/`decoder`/`softmax`, reuse
`borgonovo.decode`. The profile `.npz` schema and prior recipe are
documented in `borgonovo/backends.py`. Stage 2 (`assemble`) needs no
backend.

## Commands

```bash
pip install -e .[dev]          # requires casanovo importable in the env
pytest tests/                  # assembly + backends tests
pytest tests/test_assembly.py  # runs WITHOUT casanovo (numpy only)
black --line-length 79 borgonovo/ tests/
flake8 borgonovo/ tests/       # E203 (black slice style) is expected/ignored
```

No print statements in source (use the `borgonovo` logger). Line length
79.

## Running on real data

Stages 1 and 3 (`profile`, `redecode`) need casanovo, torch and a CUDA GPU;
stage 2 (`assemble`) and all scoring are numpy-only and run on a laptop, so
the assembly tests pass without casanovo installed.

```bash
pip install -e . --no-deps          # once, in an env that has casanovo
export CUDA_VISIBLE_DEVICES=0

MODEL=/path/to/casanovo.ckpt
OUT=/tmp/borg
# 1. profile (GPU); 2. assemble (CPU, ~20 s for 65k reads); 3. redecode (GPU)
borgonovo profile  Herceptin_tryp.mzML \
    --model $MODEL --output_dir $OUT --output_root tryp --force_overwrite
borgonovo assemble profiles/Peng2021_Herceptin_*.npz \
    --output_dir $OUT --output_root Herceptin --closure-ppm 50 \
    --prune-frac 0.4 --force_overwrite
borgonovo redecode Herceptin_tryp.mzML \
    --consensus $OUT/Herceptin.consensus.npz --model $MODEL \
    --output_dir $OUT --output_root redec_tryp --alpha 0.5 --force_overwrite
```

`run_all.sh` drives the whole reproduction and takes its data locations from
`DATA_ROOT`, `SHARE` and `REPRO`; the per-artefact generators in
`reproduce/scripts/` honour the same variables and each runs standalone.

## Current state & results (2026-06-08)

Reference-free on trastuzumab/Herceptin (reference used only to score):

- **Assembly**: 49 consensus templates from ~65k reads (9 enzymes) in
  ~20 s, reconstructing the HC/LC framework and CDRs. Length-weighted
  identity: fixed-window 0.79 → 0.845 with `--prune-frac 0.4` (LC coverage
  90→99.5%). A *fair* banded, indel-absorbing score (`mass_block_accuracy`)
  puts true identity at **~0.92**; mass-isobaric ambiguity (Q≡GA, GG≡N) is
  only **~1%** — the ~7% residual is correlated model miscalls (majority-
  wrong positions, beyond consensus), spread across residue pairs (mostly
  small/low-mass S/G/A/T swaps); Cam-C→A is the single most frequent at
  only ~3% of errors, though Cam-C is the hardest residue (correct 16/39).
  Not alignment/tokenisation.
- **Mass-aware recruit** (`--mass-aware`, the local-reanchoring idea moved
  from scoring into placement; see its subsection above): lifts pruned
  fixed-window identity **0.845 → 0.881** and pruned mass-AA 0.934 → 0.944
  at LC coverage 97.2%, beating both the ungapped default and `--gapped` on
  every identity metric by abstaining at ambiguous sites instead of
  mis-voting. With the numba-jitted DP (`.[speed]`) the full assemble is
  39 s (~2× ungapped; was ~26× as pure Python), so it can be a default.
- **Redecode** (tryptic Herceptin, α=0.5 vs α=0 control, identical greedy
  code path): all 8267 spectra mean AA acc 0.478 → 0.519; the 1955
  prior-changed spectra 0.611 → **0.786** (+0.175), 1715 improved / 146
  worsened, AA≥0.9 share 13.6→21.6%; 3437/8267 matched a placement. So the
  consensus prior **improves** per-spectrum accuracy where it acts.
- **Held-out-protease leakage control** (closes the reviewer's caveat;
  2026-06-11): consensus built from the 8
  **non-tryptic** proteases, tryptic reads placed against the *frozen*
  consensus **without voting** (no tryptic spectrum touches the column that
  primes it), then redecoded. The gain **survives and is marginally
  larger**: all 4511 placed 0.614→0.729 (+0.115); the 2806 prior-changed
  0.501→0.685 (**+0.185**), 2315 up / 195 down (~92% improve, same ratio as
  in-sample); AA≥0.9 28.5→49.0%. Same scorer on the leaky all-9 baseline:
  +0.153 on its 1955 changed (1628/146). ⇒ the redecode gain is **not**
  self-priming leakage; cross-protease redundancy carries it. The
  all-placed figure (not conditioned on the prior changing the output) also
  escapes the changed-subset selection bias. Paper §"consensus prior"
  updated from "described" to a reported result.
- Prior reference-free attempts (mass-coordinate DAG, sequence/mass OLC +
  union-find) topped out at 0.14–0.41 — the bootstrap is the key idea.

`--gapped` recruit is implemented but marginal (+0.01 AA at ~17× cost;
off by default): it only helps the indel-framing subset, and `--mass-aware`
now dominates it on identity (it abstains rather than mis-votes the
ambiguous columns gapped corrupts).

## Next steps / open

- **Aggregate run**: full 9-enzyme `--use_consensus`+`--compare` pipeline
  for aggregate redecode/bestpath numbers (redecode result above is the
  tryptic slice only).
- **Pairwise-attention backend**: wire the lab's pairwise-attention model
  via `--backend` (see `backends.py`).
- **Mixtures (2–4 mAbs)**: the v1 single-argmax-consensus / "don't fork"
  policy must change — preserving genuine clonal branches as distinct
  templates (per-column allele calling) becomes the central problem.
- **Mass-aware scoring in the pipeline**: `pipeline/main.nf` already
  reports `mass_block_accuracy`; a proper per-position metric belongs in
  any accuracy table going forward (fixed-window under-reports indels).
- **`--mass-aware` follow-ups** (placement use now landed, see its
  subsection): (1) speed — **done**: the recruit DPs are numba-jitted
  (`.[speed]`), 476 s → 39 s (~2× ungapped), so mass-aware can become the
  default and feed the redecode placements; (2) run it through
  `redecode`/`--compare` to see if the cleaner, deeper consensus improves
  per-spectrum decoding, not just contig identity; (3) make `--prune-frac`
  absolute (not depth-relative) so it composes with the depth gain.
- IMGT/germline databases remain optional (numbering/low-coverage rescue),
  never load-bearing for assembly.
```
