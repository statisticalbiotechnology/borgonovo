# Pre-registered protocol: ALPS reference-free baseline vs borgonovo

> **Path note (added after tagging, non-substantive).** This protocol and the
> scripts it names were originally committed under `paper/`; they now live
> under `reproduce/` so that they can be released publicly while the
> manuscript itself stays private. Every `paper/scripts/...` and
> `paper/results/...` path below should be read as `reproduce/scripts/...`
> and `reproduce/results/...`. Nothing else in this document has been changed
> since it was tagged, and the tagged revisions remain the authoritative text.

Status: pre-registered. Committed and tagged `alps-protocol-v1` before any
borgonovo-vs-ALPS comparison number was computed under this protocol.
Tag hash to be quoted in Methods.

## 0. Purpose and honest disclosure

The manuscript currently positions borgonovo against ALPS by quoting a
third party (AbNovoBench, an unrefereed preprint) rather than by
measurement: `borgonovo.tex:739-741` asserts ALPS is "substantially
limited for antibodies with unknown sequences" and its contigs "confined
to constant regions", and Table 4 carries the qualitative cells
"fragmented" / "constant-region only". This protocol replaces that
inherited claim with a measurement on identical reads.

**Disclosure of prior exploratory work.** During feasibility scoping
(2026-08-10/11) exploratory ALPS runs were performed with a
quickly-written converter, giving roughly 51% coverage / 0.735 identity
on the P1 reads and 71% / 0.806 on P2. Those numbers are **explicitly not
the reported result** and are **not** to be quoted. They were produced
before the ALC-encoding defect described in section 4 was understood, and
they are recorded here only so that this pre-registration cannot be
represented as having been written in ignorance of them. The definitive
run is the one specified below.

## 1. What is frozen and what is tuned (deliberate asymmetry)

**borgonovo is frozen.** It runs once, at exactly the published
configuration, and is swept over nothing:

    --closure-ppm 50 --prune-frac 0.4 --max-charge 4

(as recorded in `pa_primary/tras/assemble.log`: 65,176 reads at
`--max-charge 4`, 44 contigs). No retry, no tuning, no reselection.

**ALPS is oracle-tuned.** It gets a 375-cell grid (section 5) and its
reported configuration is selected to maximise its own score. This
asymmetry is intentional and in ALPS's favour, so that the Methods can
state: *ALPS's hyperparameters were selected using the reference sequence
being scored; borgonovo's were not.*

## 2. Read sets (frozen before scoring)

- **P1 (primary).** `/mnt/sde/users/lukask/data/borg_repro/out_herc_v3ft35/profiles/Peng2021_Herceptin_*.npz`,
  `--max-charge 4`, 65,176 reads. These are provably the reads behind the
  manuscript's published contigs.
- **P2 (declared robustness row).**
  `/home/lukask/git/lcasanovo/pipeline/results/profiles/pxd023419_raw/Peng2021_Herceptin_{aLP,aspN,chymo,elastase,gluC,lysC,lysN,thermolysin,tryp}.npz`,
  65,073 reads. Name the nine files explicitly; never glob that
  directory, it also holds anti-FLAG-M2.

Both assemblers run on both read sets and the full 2x2 is reported.
Reporting only one cell after both have been seen would be HARKing.

## 3. Reference and domain boundaries (pre-committed)

`/mnt/sde/users/lukask/data/borgonovo_denovo7_share/references/Herceptin.fasta`.
The 450-aa C-terminal-K heavy variant is deduplicated against the 449-aa
chain; scoring uses HC 449 aa and LC 214 aa.

| chain | segment | residues |
|---|---|---|
| HC | VH (variable) | 1-120 |
| HC | CH1 | 121-218 |
| HC | hinge | 219-233 |
| HC | CH2 | 234-343 |
| HC | CH3 | 344-449 |
| LC | VL (variable) | 1-107 |
| LC | CL | 108-214 |

Constant = HC 121-449 and LC 108-214. Variable = HC 1-120 and LC 1-107.

## 4. Exporter: profiles to ALPS CSV (`paper/scripts/export_alps.py`)

ALPS parses **positionally**, header discarded: col0 id, col1 peptide,
col2 space-separated per-residue confidence (exactly one token per
residue), col3 intensity (must be non-empty). Verified against the 2016
input `Scan,Peptide,local confidence (%),Area`.

**The ALC encoding is the critical design point.** Measured on ALPS's own
2016 input (370,256 residues): min 5, **zero** residues at 0, **zero** at
<=2, median 20, 11% at <=5. PEAKS ALC is floored near 5 and never
approaches zero. ALPS weights k-mers by a geometric mean of per-residue
confidence, which a single near-zero factor annihilates, and raw softmax
routinely emits ~1e-9. Feeding raw softmax is therefore **out of regime**
and would cripple ALPS for reasons that have nothing to do with its
assembly algorithm.

Pre-committed encodings, all five exported and swept:

1. `alc-floor5`: `min(100, max(5, round(100 * conf)))` (empirical floor).
2. `alc-floor1`: `min(100, max(1, round(100 * conf)))`.
3. `alc-raw`: `min(100, max(0, round(100 * conf)))` (no floor; the
   crippled control, included to quantify the effect).
4. `alc-quantile`: quantile-match the softmax confidence distribution
   onto the empirical PEAKS ALC distribution measured above.
5. `unit`: uniform rescale, used only for the invariance check.

Reads are dropped if the kept prefix contains `X`; drop counts logged.
Do not pre-fold I to L (ALPS does it). Assertions in code:
`rows_written + rows_dropped == rows_read`; no `X` in any emitted
peptide; `len(conf tokens) == len(peptide)` per row; no trailing comma. A
`--manifest` emits sha256 plus reads-in/out and drop reasons.

## 5. ALPS grid (375 cells per read set)

`k` in {5,6,7,8,9} x `c` in {10,20,50,100,200} x ALC encoding in the five
of section 4 x mean-ALC prefilter in {0,50,70} = **375 cells**, run as
`java -Xmx16g -jar ALPS.jar reads.csv <k> <c>` in a per-cell directory
(ALPS writes next to its input). Timed-out cells (600 s) are reported as
timed out, never silently dropped.

**Selection rule, fixed now:** maximise neutral F1 (section 6) on P1;
ties broken toward smaller `k`, then smaller `c`. Applied blind to
borgonovo's number.

Intensity is held at `one` across the main grid and swept separately over
{one, meanconf, sumconf} at the selected cell, so the grid stays at 375
rather than 1125 cells.

Four ALPS rows are reported, not one: best-of-grid, literature default
(k=7, c=20), worst-of-grid, and union-across-k in {6,7,8} at the best
remaining cell.

*Amendment 2026-08-11, before any comparison number: the prefilter list
was corrected from five values to three so that the cell count matches
the stated 375, and the intensity sweep was moved out of the main grid.
Tagged `alps-protocol-v1.1`.*

## 6. Primary metric (`paper/scripts/score_contigs.py`, no borgonovo import)

Biopython `PairwiseAligner`, `mode='local'`, BLOSUM62,
`open_gap_score=-11`, `extend_gap_score=-1` (NCBI BLASTP defaults). Both
sides upper-cased, I folded to L, mods stripped.

- **precision** = summed aligned identities over **all** contigs divided
  by the summed **full** length of all contigs, so junk, chimeric and
  unaligned residues count against the denominator. No assignment
  threshold is used.
- **recall** = union of reference positions matched by identity, over
  total reference length.
- **F1** = harmonic mean. F1 is the single scalar for ALPS model
  selection and for the headline.

Always printed alongside: contig count, total assembled residues, N50,
longest contig, and the fraction of assembled residues in contigs below
0.5 local identity.

borgonovo's own `panel_score` fixed/fair/mass is **secondary**, printed
with `contigs` and `assigned` so its 0.5 assignment floor is visible
(that floor drops 14 of 20 ALPS contigs but 1 of 44 borgonovo contigs,
which is exactly why it cannot be primary). If the neutral metric and
`panel_score` disagree on the ranking, that disagreement is reported, not
tuned away.

## 7. Gates and controls (run before any headline number is written)

- **(a) Perfect-reads positive control.** In-silico digest the reference
  with the nine protease specificities, emit through the identical
  exporter at confidence 1.0, run ALPS at k=7 c=20. ALPS must reconstruct
  both chains at near 100%. If it does not, the converter is broken and
  everything downstream is void.
- **(b) CONSTANT-REGION GATE.** Best-of-grid ALPS must reach recall
  >= 0.90 and precision >= 0.85 on the constant regions of section 3,
  because ALPS is documented to do well there. **If this gate fails the
  run is crippled: debug it, and publish nothing from the comparison.**
- **(c) Depth titration.** 10/25/50/75/100% of reads, 3 seeds, F1 vs
  depth for both assemblers. A monotone rising ALPS curve proves the
  pipeline is wired.
- **(d) Confidence shuffle.** Permute per-residue confidence tokens
  within each read; ALPS F1 must drop materially, or the ALC mapping is
  not being consumed.
- **(e) Rescale invariance.** `unit` vs `alc-floor5` k=7 FASTAs; ALPS's
  weight is geometric-mean(conf) x intensity, so a uniform rescale must
  be exactly invariant. Byte-identical diff is the proof.
- **(f) Single vs multi-protease.** ALPS on tryptic-only and on all nine,
  so nobody can claim it was starved of overlap.

## 8. Information-parity ablation (`paper/scripts/degrade_profiles.py`)

borgonovo consumes a full per-step softmax plus precursor mass; ALPS's
input format carries an argmax string, one scalar per residue, and no
mass field. Rebuild each profile as the ALPS-equivalent reconstruction
(p(argmax) = conf, remaining 1-conf spread uniformly over other residue
tokens) and re-run borgonovo unchanged.

Pre-committed interpretation: (full softmax - degraded) is the share of
the margin from the richer input; (degraded - ALPS) is the share from the
assembly algorithm.

## 9. Statistics

Bootstrap 95% CIs over reference positions (recall) and over contigs
(precision), 10,000 resamples, identical seed for both assemblers.
Report the paired difference dF1 with its interval, not two point
estimates. Replicate beyond n=1 over the existing six-protein panel that
`panel_score.py` already drives, with paired per-protein differences and
a sign test.

## 10. Pre-committed outcome table

Written before the numbers exist. The reported conclusion is whichever
row the data selects.

| outcome | what is written |
|---|---|
| Gate (7b) fails | Nothing is published from the comparison. The run is crippled and is debugged first. |
| borgonovo F1 > ALPS, CI excludes 0 | "On identical reads, borgonovo exceeds an oracle-tuned ALPS by dF1 [CI]", with the section-8 split of interface vs algorithm stated in the same paragraph. |
| CI includes 0 | The identity claim is **downgraded**: no identity win is claimed. Report only coverage/contiguity/assignable-fraction differences. |
| ALPS >= borgonovo overall | Reported as such. Fallback framing, prepared in advance: "borgonovo matches a tuned reference-free de Bruijn assembler on the constant regions and exceeds it in the CDRs", **if and only if** the region-resolved data support it; otherwise the positioning claim at `borgonovo.tex:743-755` is rewritten to concede. |
| ALPS wins on any region | That region is named explicitly in the main text, not in supplementary. |

Every grid cell is deposited, including ALPS-favourable ones.

## 10b. Amendment: matched borgonovo sweep (pre-committed 2026-08-11)

**Why this amendment exists.** The original design froze borgonovo and
oracle-tuned ALPS, to defuse "the authors tuned themselves and not the
competitor". It worked, and it bit in the opposite direction: over 465
cells a tuned ALPS reached F1 0.9856 against frozen borgonovo's 0.9376,
and the winning ALPS cell leans on a read-confidence prefilter keeping
only 17,855 of 65,176 reads (27%), a knob borgonovo was never offered.
The measured comparison is therefore currently *frozen borgonovo vs tuned
ALPS*, which is not the question the paper turns on.

Also disclosed: the reported ALPS optimum sits outside the originally
pre-registered axes. The optimum landed on two boundaries (k=9 maximum,
c=10 minimum) with F1 still rising, so the grid was extended to k in
{9,10,11,12,14,16}, c in {2,3,5,10,20} and prefilter in {70,80,90}, 90
further cells. The extension can only help ALPS and is reported as a
deviation.

**What is fixed here, before the matched run.**

1. **Identical read subsets.** For each prefilter threshold the read
   subset is computed once, by mean per-residue argmax confidence, and
   the *same* subset is given to both assemblers. Thresholds: mean
   confidence in {0, 50, 70, 80, 90} (x100), matching the ALPS grid.
   `paper/scripts/filter_profiles.py` writes the subset `.npz`; the ALPS
   CSV for the same threshold is exported from that same subset.
2. **borgonovo axes.** `--prune-frac` in {0.0, 0.2, 0.4, 0.6, 0.8}, the
   nearest analogue of ALPS's contig-count parameter `c`, crossed with
   recruit aligner in {ungapped (default), --mass-aware}. Held fixed:
   `--closure-ppm 50`, `--max-charge 4`. Grid = 5 x 5 x 2 = **50 cells**.
3. **Selection rule.** Identical to ALPS's: maximise neutral F1
   (section 6) on P1; ties broken toward the *default* configuration
   (prune-frac 0.4, ungapped), so ties never manufacture a borgonovo win.
4. **Both cells are reported, always.** The results table carries BOTH
   rows and neither is omitted:
   - **frozen-vs-default**: borgonovo at its published flags against ALPS
     at its literature default (k=7, c=20). Neither tuned.
   - **tuned-vs-tuned**: borgonovo best-of-50 against ALPS best-of-465.
     Note the remaining asymmetry in favour of ALPS (465 vs 50 cells) and
     do not present it as if it favoured borgonovo.
   Reporting only whichever cell flatters borgonovo is forbidden.
5. **Pre-committed outcome.** If tuned ALPS still exceeds tuned
   borgonovo, that is the reported result, the positioning claim at
   `borgonovo.tex:743-755` is rewritten to concede, and the paper's
   contribution is restated around where each method wins (contig
   contiguity, redundancy, CDR recovery, per-spectrum re-decoding) rather
   than around beating ALPS. No further tuning rounds are run to chase a
   win: this amendment authorises exactly one matched sweep.

**Already refuted by measurement, regardless of the above.** ALPS's
variable-region recall on these reads is 0.978-0.982, so it is neither
"fragmented" nor "confined to constant regions" here; the inherited
AbNovoBench characterisation at `borgonovo.tex:739-741` and the
flat-overlap stand-in at `753-755` must be corrected whichever way the
matched sweep lands.

## 11. Legal constraint

`ALPS.jar` carries no software licence and the weighted-de-Bruijn
algorithm is under patent US10309968B2 (Bioinformatics Solutions,
expires 2037-11-17). Benchmarking is fine. **Do not** vendor the jar into
the repo, a conda recipe or a container, and **do not** reimplement the
algorithm in borgonovo. Ship `paper/scripts/fetch_alps.sh` instead.

Provenance recorded in Methods: jar md5 `6e1062c08236723a9185f1c773976b84`,
supplement URL (Scientific Reports srep31730 MOESM2, CC BY 4.0), fetch
date, JVM version, the byte-identical reproduction diff of section 12,
the sha256 of the exported CSV, and this protocol's tag hash.

## 12. Reproduction control (already executed, 2026-08-11)

`java -jar ALPS.jar peptides_0.csv 6` on the bundled
`Data_Human_Light/peptides_0.csv` reproduces the published
`peptides_0.csv.k6.fasta` **and** `.k6.csv` **byte-identically** under
OpenJDK 21.0.11 on aeserv22a. Jar md5 matches the Springer supplement
copy. Recorded here as the installation-correctness proof.

## 13. Deposit

Commit: this protocol, `fetch_alps.sh`, `export_alps.py`,
`alps_sweep.py`, `score_contigs.py`, `degrade_profiles.py`, and
`paper/results/alps_grid_P{1,2}.csv`. Deposit exported input CSVs and raw
ALPS output FASTA/CSV in Zenodo. Everything except the two borgonovo runs
is CPU-only, so a referee can rerun the comparison without a GPU.
