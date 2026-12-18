#!/usr/bin/env bash
#
# run_all.sh - regenerate every figure and table in the Results section of
# paper/borgonovo.tex, from the deposited first-pass de novo profiles.
#
#   ./run_all.sh              # everything (CPU, ~10 min)
#   ./run_all.sh --list       # what each stage produces
#   ./run_all.sh --only tables
#   OUT=/scratch/repro ./run_all.sh
#
# WHAT IT DOES NOT DO BY DEFAULT. Stage 0 (profile) and stage 5 (redecode)
# turn spectra into per-spectrum softmax profiles and re-decode them with
# the consensus prior. Both need a GPU, and the manuscript's primary
# backend is a Pairwise Attention checkpoint whose runner module is not
# public, so a reviewer cannot re-run them from this repository alone.
# Everything downstream starts from the deposited profile .npz files, which
# is where reproduction of the reported numbers begins. Stage 5 is instead
# scored from the deposited per-spectrum TSVs.
#
# Everything else is CPU-only and needs nothing beyond numpy + matplotlib
# (+ optional numba): `borgonovo assemble` works without casanovo or torch
# installed. See environment.yml.
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Data. Every default is the path the manuscript's numbers were produced
# from on aeserv22a; override any of them from the environment.
# ---------------------------------------------------------------------------
DATA_ROOT="${DATA_ROOT:-/mnt/sde/users/lukask/data}"
SHARE="${SHARE:-$DATA_ROOT/borgonovo_denovo7_share}"
REPRO="${REPRO:-$DATA_ROOT/borg_repro}"

# references: one <protein>.fasta per panel protein
REFS="${REFS:-$SHARE/references}"
# protein -> mzML/well mapping for the six-protein panel
MANIFEST="${MANIFEST:-$SHARE/manifest.csv}"

# first-pass profiles (stage 0 output; deposited)
TRAS_PROFILES="${TRAS_PROFILES:-$REPRO/out_herc_v3ft35/profiles}"
PANEL_PROFILES="${PANEL_PROFILES:-$REPRO/out_v3ft35/profiles}"

# crux/percolator search, for the "database-reachable" track under each bar
CRUX="${CRUX:-$REPRO/crux_varcys}"
# per-spectrum redecode output (stage 5; deposited)
REDECODE_DIR="${REDECODE_DIR:-$REPRO/pa_primary/redecode}"
# krakatoa+PNGaseF runs, for Figure 3 (one profile per run)
PNGASEF_PROFILES="${PNGASEF_PROFILES:-$REPRO/out_pngasef_v3ft35/profiles}"

# where assemblies and logs land; figures default to reproduce/figures
OUT="${OUT:-$REPO/reproduction}"
FIGDIR="${FIGDIR:-$REPO/reproduce/figures}"

# the manuscript's operating point, quoted in the Experimental Section
CLOSURE_PPM="${CLOSURE_PPM:-50}"
PRUNE_FRAC="${PRUNE_FRAC:-0.4}"
MAX_CHARGE="${MAX_CHARGE:-4}"

PANEL_PROTEINS=(APOA4 PON1 F11 INHBC SERPING1 Herceptin)

ASM_TRAS="$OUT/tras"
ASM_PANEL="$OUT/panel6"
LOGS="$OUT/logs"

# ---------------------------------------------------------------------------

usage () {
    sed -n '3,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

Stages:
  assemble   nine-protease trastuzumab (default + mass-aware recruit) and
             the six-protein panel, from the deposited profiles
  figures    Figure 2 (coverage_hc/lc), Figure 4 (cov_* panel),
             Figure 3 (glycosite_recovery)
  tables     Table tab:accuracy (a) and (b), the redecode table in
             Figure 5 (fig:depth), the SI sequence listings, and the
             Discussion's uncovered-tail statistic
  paper      pdflatex + bibtex + pdflatex x2

  --only <stage>   run one stage (assemble|figures|tables|paper)
  --list           print the stage -> artefact map and exit
  --help
EOF
}

listing () {
    cat <<EOF
stage     artefact                              backed by
--------  ------------------------------------  ----------------------------
assemble  <out>/tras/Herceptin9.consensus.npz   borgonovo assemble
assemble  <out>/tras/Herceptin9_ma.*            borgonovo assemble --mass-aware
assemble  <out>/panel6/<protein>.consensus.npz  borgonovo assemble
figures   reproduce/figures/coverage_{hc,lc}.pdf    reproduce/scripts/tras_tracks.py
figures   reproduce/figures/cov_*.pdf               reproduce/scripts/regen_figures_and_table.py
figures   reproduce/figures/glycosite_recovery.pdf  reproduce/scripts/glycosite_figure.py
figures   reproduce/figures/depth_accuracy.pdf     reproduce/scripts/depth_accuracy.py
tables    tab:accuracy (b) + uncovered-tail stat  reproduce/scripts/regen_figures_and_table.py
tables    tab:accuracy (a)                      reproduce/scripts/assembly_table.py
tables    redecode table in fig:depth           reproduce/scripts/redecode_table.py
tables    tab:repeats                           reproduce/scripts/repeat_dial.py
tables    <out>/si_sequences.tex (SI listings)  reproduce/scripts/sequence_listing.py
paper     paper/borgonovo.pdf                   pdflatex/bibtex

Figure 1 (fig:pipeline) is drawn inline with TikZ and has no data behind it.
Table tab:secretome-si (Supporting Information) is not regenerated here: the
run that produced it is not identifiable from the deposited artefacts.
EOF
}

say () { printf '\n\033[1m== %s\033[0m\n' "$*"; }

need () {
    [ -e "$1" ] || { echo "missing: $1" >&2
                     echo "  (override the matching variable, see --help)" >&2
                     exit 1; }
}

# profiles belonging to one panel protein, from the deposited manifest
panel_profiles () {
    MANIFEST="$MANIFEST" PANEL_PROFILES="$PANEL_PROFILES" \
    python - "$1" <<'PY'
import csv
import os
import sys

prot = sys.argv[1]
root = os.environ["PANEL_PROFILES"]
out = []
with open(os.environ["MANIFEST"]) as fh:
    for row in csv.DictReader(fh):
        if row["protein"] != prot:
            continue
        stem = os.path.basename(row["file"]).rsplit(".", 1)[0]
        npz = os.path.join(root, stem + ".npz")
        if os.path.exists(npz):
            out.append(npz)
print("\n".join(sorted(out)))
PY
}

stage_assemble () {
    say "stage: assemble"
    need "$TRAS_PROFILES"
    need "$PANEL_PROFILES"
    need "$MANIFEST"
    mkdir -p "$ASM_TRAS" "$ASM_PANEL" "$LOGS"

    # Trastuzumab runs end in their protease (..._tryp.npz), which is
    # where the scaffold ranking reads it from when no map is given.
    echo "-- nine-protease trastuzumab (ungapped recruit, the default)"
    borgonovo assemble "$TRAS_PROFILES"/Peng2021_Herceptin_*.npz \
        --closure-ppm "$CLOSURE_PPM" --prune-frac "$PRUNE_FRAC" \
        --max-charge "$MAX_CHARGE" \
        -d "$ASM_TRAS" -o Herceptin9 -f 2>&1 | tail -3

    echo "-- nine-protease trastuzumab (--mass-aware recruit)"
    borgonovo assemble "$TRAS_PROFILES"/Peng2021_Herceptin_*.npz \
        --closure-ppm "$CLOSURE_PPM" --prune-frac "$PRUNE_FRAC" \
        --max-charge "$MAX_CHARGE" --mass-aware \
        -d "$ASM_TRAS" -o Herceptin9_ma -f 2>&1 | tail -3

    for prot in "${PANEL_PROTEINS[@]}"; do
        echo "-- panel: $prot"
        mapfile -t profs < <(panel_profiles "$prot")
        [ "${#profs[@]}" -gt 0 ] || { echo "   no profiles, skipping" >&2
                                      continue; }
        # The panel runs are named by plate well, not protease, so the
        # scaffold ranking takes each run's protease from the manifest.
        borgonovo assemble "${profs[@]}" \
            --closure-ppm "$CLOSURE_PPM" --prune-frac "$PRUNE_FRAC" \
            --max-charge "$MAX_CHARGE" --protease-map "$MANIFEST" \
            -d "$ASM_PANEL" -o "$prot" -f 2>&1 | tail -2
    done
}

stage_figures () {
    say "stage: figures"
    need "$ASM_TRAS/Herceptin9.consensus.npz"
    need "$REFS"
    mkdir -p "$FIGDIR" "$LOGS"

    echo "-- Figure 2: nine-protease trastuzumab coverage tracks"
    python "$REPO/reproduce/scripts/tras_tracks.py" \
        --consensus "$ASM_TRAS/Herceptin9.consensus.npz" \
        --refs "$REFS" --figdir "$FIGDIR" \
        2>&1 | tee "$LOGS/fig_coverage.log"

    echo "-- Figure 4 + Table tab:accuracy (b): six-protein panel"
    python "$REPO/reproduce/scripts/regen_figures_and_table.py" "$ASM_PANEL" \
        --crux "$CRUX" --refs "$REFS" --figdir "$FIGDIR" \
        2>&1 | tee "$LOGS/panel.log"

    echo "-- Figure 5: consensus identity vs read depth"
    python "$REPO/reproduce/scripts/depth_accuracy.py" \
        --refs "$REFS" --panel-asm "$ASM_PANEL" \
        --tras-consensus "$ASM_TRAS/Herceptin9.consensus.npz" \
        --figdir "$FIGDIR" \
        2>&1 | tee "$LOGS/fig_depth_accuracy.log" | tail -3

    echo "-- Figure 3: N-glycosite recovery (rebuilds its own assemblies)"
    need "$PNGASEF_PROFILES"
    python "$REPO/reproduce/scripts/glycosite_figure.py" --figdir "$FIGDIR" \
        --panel-profiles "$PANEL_PROFILES" \
        --pngasef-profiles "$PNGASEF_PROFILES" \
        --manifest "$MANIFEST" --refs "$REFS" \
        2>&1 | tee "$LOGS/glyco.log"
}

stage_tables () {
    say "stage: tables"
    need "$ASM_TRAS/Herceptin9.consensus.npz"
    mkdir -p "$LOGS"

    echo "-- tab:accuracy (b) and the uncovered-tail statistic"
    python "$REPO/reproduce/scripts/regen_figures_and_table.py" "$ASM_PANEL" \
        --crux "$CRUX" --refs "$REFS" --table-only \
        2>&1 | tee "$LOGS/tab_panel.log"

    echo "-- tab:accuracy (a) (default recruit, then --mass-aware)"
    consensi=("$ASM_TRAS/Herceptin9.consensus.npz")
    [ -e "$ASM_TRAS/Herceptin9_ma.consensus.npz" ] &&
        consensi+=("$ASM_TRAS/Herceptin9_ma.consensus.npz")
    python "$REPO/reproduce/scripts/assembly_table.py" "${consensi[@]}" \
        --refs "$REFS/Herceptin.fasta" \
        2>&1 | tee "$LOGS/tab_assembly.log"

    echo "-- tab:repeats (repetition as a precision dial; rebuilds assemblies)"
    python "$REPO/reproduce/scripts/repeat_dial.py" \
        --tras-profiles "$TRAS_PROFILES" --panel-profiles "$PANEL_PROFILES" \
        --manifest "$MANIFEST" --refs "$REFS" \
        2>&1 | grep -v 'INFO\|WARNING' | tee "$LOGS/tab_repeats.log"

    echo "-- SI: full reference-vs-reconstruction sequence listings"
    python "$REPO/reproduce/scripts/sequence_listing.py" \
        --refs "$REFS" --panel-asm "$ASM_PANEL" \
        --tras-consensus "$ASM_TRAS/Herceptin9.consensus.npz" \
        --tex "$OUT/si_sequences.tex" \
        2>&1 | tee "$LOGS/si_sequences.log" | tail -2

    echo "-- redecode table in fig:depth (from the deposited per-spectrum TSVs)"
    if [ -d "$REDECODE_DIR" ]; then
        python "$REPO/reproduce/scripts/redecode_table.py" \
            --redecode-dir "$REDECODE_DIR" --refs "$REFS" \
            2>&1 | tee "$LOGS/tab_redecode.log"
    else
        echo "   $REDECODE_DIR absent - skipping (needs the GPU redecode)"
    fi
}

stage_paper () {
    say "stage: paper"
    command -v pdflatex >/dev/null || { echo "pdflatex not found" >&2
                                        return 1; }
    cd "$REPO/paper"
    pdflatex -interaction=nonstopmode borgonovo.tex >/dev/null
    bibtex borgonovo >/dev/null || true
    pdflatex -interaction=nonstopmode borgonovo.tex >/dev/null
    pdflatex -interaction=nonstopmode borgonovo.tex > "$LOGS/pdflatex.log"
    echo "wrote $REPO/paper/borgonovo.pdf"
    grep -c '^!' "$LOGS/pdflatex.log" | sed 's/^/latex errors: /'
    cd "$REPO"
}

ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --only) ONLY="$2"; shift 2 ;;
        --list) listing; exit 0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

mkdir -p "$OUT" "$LOGS"
echo "data:    $DATA_ROOT"
echo "output:  $OUT"
echo "figures: $FIGDIR"

case "$ONLY" in
    "")         stage_assemble; stage_figures; stage_tables; stage_paper ;;
    assemble)   stage_assemble ;;
    figures)    stage_figures ;;
    tables)     stage_tables ;;
    paper)      stage_paper ;;
    *) echo "unknown stage: $ONLY" >&2; usage; exit 2 ;;
esac

say "done"
echo "table bodies and printed statistics are under $LOGS/"
