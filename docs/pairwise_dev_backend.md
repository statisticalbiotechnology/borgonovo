# Pairwise Dev Backend

This guide runs the de novo kitchensink Pairwise checkpoint through Borgonovo's
normal profile and assembly workflow. Pairwise is selected as a Borgonovo
backend; it does not introduce a separate command-line interface.

## Required checkouts

Use a Borgonovo checkout containing the registered pairwise_dev backend and a
Pairwise checkout on branch ghostsuite-highcharge-selection.

The shared production checkpoint is:

~~~text
/proj/bedrock/checkpoints/pairwise_denovo_kitchensink_v1_20260721/pairwise_denovo_kitchensink_v1_last_borgonovo_charge_le4.ckpt
~~~

The sibling epoch-28 checkpoint is retained for comparison but was not used for
the reported Borgonovo result.

## Environment

~~~bash
module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate /proj/bedrock/users/x_alfni/conda-envs/pairwise_env

export PAIRWISE_DEV=/path/to/pairwise_dev
export PYTHONPATH="$PAIRWISE_DEV/src:$PYTHONPATH"

export PAIRWISE_MODEL=/proj/bedrock/checkpoints/pairwise_denovo_kitchensink_v1_20260721/pairwise_denovo_kitchensink_v1_last_borgonovo_charge_le4.ckpt
~~~

The Pairwise backend defaults to the bundled kitchensink downstream config:
configs/downstream/casanovo_general_vnext_16gpu.yaml. It loads the required
tokenizer manifest, including bare cysteine, and applies the checkpoint's
top-150 peak preprocessing. Do not set a peak-count override.

For a different Pairwise checkpoint, point this variable at its exact downstream
YAML before profiling:

~~~bash
export PAIRWISE_BORGONOVO_DOWNSTREAM_CONFIG=/path/to/checkpoint_downstream.yaml
~~~

## Single File Profile

The global --backend pairwise_dev form is the recommended syntax:

~~~bash
borgonovo --backend pairwise_dev profile input.mzML   --max-charge 4   -m "$PAIRWISE_MODEL"   -c "$PAIRWISE_DEV/configs/master_mskb.yaml"   -d profiles   -o sample   -f
~~~

--max-charge 4 is deliberate. The current Pairwise kitchensink Borgonovo
result uses charge 2-4; including charge 5-10 did not improve coverage and
reduced PON1 correctness.

## Assemble Existing Profiles

~~~bash
borgonovo assemble profiles/sample.npz \
  --closure-ppm 50 \
  --prune-frac 0.4 \
  --max-charge 4 \
  -d assemblies \
  -o sample \
  -f
~~~

The reported Pairwise result uses Borgonovo's author-compatible
`--prune-frac 0.4` assembly setting. Current Pairwise profiles write neutral
precursor masses. Use `--neutralize-precursor-mass` only when assembling legacy
Pairwise profiles created before the precursor-mass writer fix; it repairs old
metadata that stored m/z times charge.

## Smoke check

~~~bash
borgonovo --backend pairwise_dev profile --help
~~~

If this reports that pairwise_dev cannot be imported, confirm that
$PAIRWISE_DEV/src is present in PYTHONPATH and that the Pairwise checkout is
on the required branch.


## Author-Compatible Panel Runner

From the unpacked `borgonovo_denovo7_share` directory, run:

~~~bash
export BORGONOVO_ROOT=/path/to/borgonovo
export PAIRWISE_DEV=/path/to/pairwise_dev
export PYTHONPATH="$BORGONOVO_ROOT:$PAIRWISE_DEV/src:$PYTHONPATH"

"$PAIRWISE_DEV/scripts/run_borgonovo_pairwise_dev.sh" \
  "$PAIRWISE_MODEL" out_pairwise

python scripts/score_coverage.py out_pairwise/assemblies
~~~

This preserves the supplied runner's manifest selection, flat profile layout,
resume behavior, and primary assembly parameters (`--closure-ppm 50` and
`--prune-frac 0.4`). It changes profile execution to
`borgonovo --backend pairwise_dev profile`, supplies Pairwise's master
configuration, and gates raw input spectra at charge at most four. Add one
protein name as a third argument for a single-protein run.

## Reference Results

The primary comparison uses the author-compatible pruned assembly setting
(`--prune-frac 0.4`) and charge at most four:

~~~text
model                 fixedAA  fairAA  coverage
Casanovo v5.2 stock   0.588    0.720   76.1%
Pairwise kitchensink  0.639    0.741   77.5%
~~~

An unpruned sensitivity run (`--prune-frac 0.0`) gives:

~~~text
model                 fixedAA  fairAA  coverage
Casanovo v5.2 stock   0.539    0.681   78.3%
Pairwise kitchensink  0.599    0.715   80.1%
~~~

These are Borgonovo seven-protein panel results, not a broad standard de novo
benchmark claim.


## Install Pairwise Backend

Use a separate environment for Pairwise profiling. Updating an existing
Casanovo/Borgonovo environment in place can replace its Torch stack. The
verified stack is Python 3.10, Torch 2.1.2+cu121, PyTorch Lightning 2.1.1, and
the Pairwise Depthcharge submodule.

~~~bash
git clone --recursive git@github.com:statisticalbiotechnology/pairwise_dev.git
cd pairwise_dev
git checkout <PAIRWISE_COMMIT>
git submodule update --init --recursive

mamba env create -n pairwise_borgonovo -f environment.yml
conda activate pairwise_borgonovo
python -m pip install -e depthcharge
python -m pip install rich-click
~~~

Use a Borgonovo checkout containing the `pairwise_dev` backend commit:

~~~bash
git clone git@github.com:statisticalbiotechnology/borgonovo.git
cd borgonovo
git checkout <BORGONOVO_COMMIT>
python -m pip install -e . --no-deps
~~~

`--no-deps` avoids replacing Pairwise's tested Torch stack with an unpinned
Casanovo dependency. Pairwise profiling and assembly do not require Casanovo;
the Pairwise backend uses Borgonovo's source-level CLI fallback. Set
`BORGONOVO_ROOT` and `PAIRWISE_DEV` as in the panel-run command above.

If an existing Borgonovo environment already has the verified Torch and
Lightning versions, it can be used instead. Otherwise use the fresh
`pairwise_borgonovo` environment.
