#!/usr/bin/env bash
# Proof of note 0006 (item 67): every power-law and lognormal fit takes the broadest exact width. Run on oort,
# from a checkout of this repository (DIR/repo, or a git worktree of an earlier commit), one stage at a time:
#
#   bash docs/decisions/0006-broadest-exact-width.sh STAGE        (cwd: the checkout to run in)
#
#   setup      copy in the inputs: item 27's 101-site results/ and data/ (dates kept), its ISRaD NPP cache, and
#              item 45's bare-fallow inputs (wave 2's results/experimental, the Fujisaki data)
#   tests      ruff on the changed files, then the whole test suite: its log in OUT/tests.log, every skipped and
#              failed test named, and the suite's exit status kept as the stage's
#   fallow     the imposed check, both error-map scans (Fm^c and bomb peak, timed) and the caps check, each fit
#              logged (EXACT_WIDTH_LOG); then the census of every logged fit
#   fig4b      Figure 4B (notebooks.depth_resolved_powerlaw, fig4b_powerlaw, fig4b_powerlaw_vegetation_age), logged
#   npp        the NPP sensitivity and its figure, logged
#   pipeline   the 101-site pipeline's fit rules and figS7 (Snakemake, only those rules, forced), the frozen
#              lognormal fits (experiment_run), the census of the pipeline's saved fits, experiment_run check-outputs
#   b          the experiments that route their own fits through the one search (B in note 0006), with the
#              figures that read their tables, and the frozen lognormal fits slow_tail_removal_experiment reads
#   item6      the bare-fallow collapses, the age-turnover check and the Rothamsted site calibration, with the
#              grassland inputs and rate fits they read
#   fig4a      the scripts whose own inversions now go through the one search (review round 1): Figure 4A's Fm
#              sensitivity (and its sibling, which interpolates smoothed curves) and the constraint isolines
#
# Each stage keeps the files it wrote under results/ and figures/ in DIR/out/<commit>/<stage>/ (paths kept) and
# its log in DIR/out/<commit>/<stage>.log. Compare two commits, or one with the record, with
#   python docs/decisions/0006-compare.py DIR/out/<old>/<stage> DIR/out/<new>/<stage>
#   python docs/decisions/0006-compare.py record DIR/out/<commit>/<stage>
set -euo pipefail

DIR=${DIR:-/home/yinonmb/projects/item67_broadest}
RUN=/home/yinonmb/projects/soil_diskin_rerun_101_20261216  # item 27's 101-site run, read only
W2=/home/yinonmb/projects/item45_wave2                      # item 45's bare-fallow runs and records, read only
W1=/home/yinonmb/projects/item45_wave1/wave1_table.csv
CORES=12
cd "$(git rev-parse --show-toplevel)"
# One environment for every checkout: a worktree of an earlier commit runs its own code (python -m puts the
# checkout first on the path) with this one's packages.
export UV_PROJECT_ENVIRONMENT=$DIR/repo/.venv MPLBACKEND=Agg
PY=$UV_PROJECT_ENVIRONMENT/bin/python
C=$(git rev-parse --short=7 HEAD)
OUT=$DIR/out/$C
STAGE=${1:-}
mkdir -p "$OUT"
echo "== $STAGE at $(git log --oneline -1), $(TZ=Asia/Jerusalem date)"
# Stages remake committed outputs under figures/ and results/; the code must be the commit's.
git diff --quiet HEAD -- . ':(exclude)figures' ':(exclude)results' || { echo 'tracked code differs from HEAD'; exit 3; }

begin() {  # a stage's start: outputs newer than this are the stage's; its fits are logged to OUT/logs/STAGE
  rm -rf "${OUT:?}/$STAGE" "$OUT/logs/$STAGE"
  mkdir -p "$OUT/logs/$STAGE"
  touch "$OUT/$STAGE.start"
  sleep 1
}

collect() {
  find results figures -type f -newer "$OUT/$STAGE.start" -not -path '*/.snakemake/*' | sort | while read -r f; do
    mkdir -p "$OUT/$STAGE/$(dirname "$f")"
    cp -p "$f" "$OUT/$STAGE/$f"
  done
  echo "collected $(find "$OUT/$STAGE" -type f | wc -l) files in $OUT/$STAGE"
}

census() {  # every fit the stage logged: how many have two exact widths, and how many took a narrower one
  start=$(date +%s)
  $PY -m notebooks.experimental.powerlaw_twin_roots "$OUT/logs/$STAGE" --n-jobs 22
  echo "census: $(( $(date +%s) - start )) s"
}

timed() {
  local label=$1; shift
  local start status=0; start=$(date +%s)
  "$@" || status=$?  # kept: set -e is off inside a || list, and the echo would hide the step's status
  echo "$label: $(( $(date +%s) - start )) s"
  return "$status"
}

case "$STAGE" in
setup)
  rsync -a "$RUN/repo/results/" results/
  rsync -a "$RUN/repo/data/" data/
  cp -p "$RUN"/repo-exp/results/experimental/israd_npp.{csv,json} results/experimental/
  rsync -a --exclude 'bare_fallow_ar_turnover_scan*' "$W2/repo/results/experimental/" results/experimental/
  rsync -a "$W2/repo/data/fujisaki2026/" data/fujisaki2026/
  # The shuffle run's lognormal fits, which the constraint isolines and their tests read (not in git).
  mkdir -p results/experimental/bulk_log_rate_shuffle_completed
  cp -p "$RUN"/repo-exp/results/experimental/bulk_log_rate_shuffle_completed/original_{inputs,refits}.csv \
    results/experimental/bulk_log_rate_shuffle_completed/
  uv run --no-sync python -m soil_diskin.experimental.experiment_run check-inputs --after-pipeline
  ;;

tests)
  "$UV_PROJECT_ENVIRONMENT/bin/ruff" check soil_diskin/exact_width.py soil_diskin/powerlaw_calibration.py \
    soil_diskin/calibration.py soil_diskin/experimental/lognormal.py soil_diskin/parallel.py \
    notebooks/experimental/{bulk,depth}_powerlaw_alpha_rmse.py notebooks/experimental/matched_century_perturbation.py \
    notebooks/experimental/slow_tail_removal_experiment.py notebooks/experimental/powerlaw_twin_roots.py \
    notebooks/experimental/fig4a_lognormal_fm_sensitivity_01.py notebooks/experimental/plot_lognormal_constraint_isolines.py \
    tests/test_exact_width.py tests/test_parallel.py tests/test_lognormal_narrow_basin.py
  start=$(date +%s)
  status=0
  $PY -m pytest -q -p no:cacheprovider -rsfE tests > "$OUT/tests.log" 2>&1 || status=$?
  echo "test suite: $(( $(date +%s) - start )) s, exit status $status"
  grep -E '^(SKIPPED|FAILED|ERROR) |^[0-9]+ (passed|failed)|^=+ .*(passed|failed)' "$OUT/tests.log" || true
  exit "$status"
  ;;

fallow)
  begin
  export EXACT_WIDTH_LOG=$OUT/logs/$STAGE
  timed 'imposed check' $PY -m notebooks.experimental.bare_fallow_imposed_check --n-jobs $CORES --wave1 "$W1" \
    --balesdent "$RUN/repo/results" > "$OUT/fallow_check.log"
  timed 'scan Fm^c' $PY -m notebooks.experimental.bare_fallow_ar_turnover_scan --n-jobs 22 > "$OUT/fallow_scan.log"
  timed 'scan bomb peak' $PY -m notebooks.experimental.bare_fallow_ar_turnover_scan --n-jobs 22 \
    --bomb-reference soil > "$OUT/fallow_scan_bomb.log"
  # Item 62's claim that every cell calibrated under the packages' caps keeps its fit fails, by design, at the
  # twin cells that now take the broadest width: its exit 1 is reported, and the stage goes on.
  timed 'caps check' $PY -m notebooks.experimental.bare_fallow_ar_turnover_scan_caps_check \
    "$W2/scan62_caps_round0" --n-jobs 22 > "$OUT/fallow_caps.log" 2>&1 || echo "caps check: exit $? (fallow_caps.log)"
  unset EXACT_WIDTH_LOG
  collect
  census
  ;;

fig4b)
  begin
  export EXACT_WIDTH_LOG=$OUT/logs/$STAGE
  timed 'Figure 4B' bash -c "$PY -m notebooks.depth_resolved_powerlaw && $PY -m notebooks.fig4b_powerlaw \
    && $PY -m notebooks.fig4b_powerlaw_vegetation_age" > "$OUT/fig4b_run.log" 2>&1
  unset EXACT_WIDTH_LOG
  collect
  census
  ;;

npp)
  begin
  export EXACT_WIDTH_LOG=$OUT/logs/$STAGE
  # Run directly: it reads the committed kinetics tables, which experiment_run accepts only from a step of the run.
  export LOKY_MAX_CPU_COUNT=$CORES N_JOBS=$CORES
  timed 'NPP sensitivity' bash -c "$PY -m notebooks.experimental.npp_scaling_sensitivity \
    && $PY -m notebooks.experimental.plot_npp_scaling_sensitivity" > "$OUT/npp_run.log" 2>&1 || echo "!! NPP exit $?"
  tail -3 "$OUT/npp_run.log"
  unset EXACT_WIDTH_LOG
  collect
  census
  ;;

pipeline)
  begin
  FITS=(calibrate_powerlaw calibrate_powerlaw_permuted_turnover calibrate_powerlaw_permuted_fm calibrate_powerlaw_israd
        calibrate_powerlaw_israd_permuted_turnover calibrate_lognormal_israd calibrate_lognormal_israd_permuted_turnover
        calibrate_generalized_powerlaw calibrate_soft_cutoff_powerlaw run_lognormal_calibration_python
        run_lognormal_calibration_permuted_turnover run_lognormal_calibration_permuted_fm
        run_layered_lognormal_calibration_python run_layered_lognormal_calibration_permuted calibrate_weibull
        calibrate_loguniform turnover_sensitivity_analysis_lognormal plot_figS7)
  # Rule names as targets, and the wildcard rule's three outputs; only these rules may run, each forced.
  TARGETS=("${FITS[@]/run_layered_lognormal_calibration_permuted}")
  TARGETS+=(results/03_calibrate_models/depth_resolved/lognormal_model_optimization_results_permuted_{turnover,fm,turnover_fm}.csv)
  timed 'pipeline fits' uv run --no-sync snakemake --cores $CORES --allowed-rules "${FITS[@]}" \
    --forcerun "${FITS[@]}" -- ${TARGETS[@]} > "$OUT/pipeline_snakemake.log" 2>&1 || echo "!! snakemake exit $?"
  grep -E '^[0-9]+ of [0-9]+ steps|Finished job|Error' "$OUT/pipeline_snakemake.log" | tail -3 || true
  timed 'frozen lognormal fits' uv run --no-sync python -m soil_diskin.experimental.experiment_run run \
    --logs "$OUT/experiments_$STAGE" --only frozen_bulk frozen_layers | tail -3 || echo "!! exit $? (a step failed or was skipped)"
  collect
  timed 'pipeline census' $PY -m notebooks.experimental.powerlaw_twin_roots "$OUT/census_pipeline" --pipeline results \
    --n-jobs 22
  uv run --no-sync python -m soil_diskin.experimental.experiment_run check-outputs
  ;;

b)
  begin
  timed 'B experiments' uv run --no-sync python -m soil_diskin.experimental.experiment_run run \
    --logs "$OUT/experiments_$STAGE" --only frozen_bulk bulk_powerlaw_alpha_rmse depth_powerlaw_alpha_rmse \
    plot_powerlaw_exact_scaling_optima powerlaw_full_match_range plot_powerlaw_alpha_rmse \
    plot_powerlaw_alpha_rmse_full_match slow_tail_removal_experiment matched_century_perturbation | tail -12 || echo "!! exit $? (a step failed or was skipped)"
  collect
  ;;

item6)
  begin
  timed 'collapse, age-turnover, Rothamsted' uv run --no-sync python -m soil_diskin.experimental.experiment_run run \
    --logs "$OUT/experiments_$STAGE" --only bare_fallow_grassland_inputs bare_fallow_rate_fits \
    bare_fallow_fl_collapse bare_fallow_lognormal_collapse \
    bare_fallow_age_turnover rothamsted_site_calibration rothamsted_site_calibration_turnover10 | tail -8 || echo "!! exit $? (a step failed or was skipped)"
  collect
  ;;

fig4a)
  begin
  status=0
  timed 'Figure 4A and the isolines' uv run --no-sync python -m soil_diskin.experimental.experiment_run run \
    --logs "$OUT/experiments_$STAGE" --only fig4a_lognormal_fm_sensitivity fig4a_lognormal_fm_sensitivity_01 \
    | tail -6 || { status=$?; echo "!! exit $status (a step failed or was skipped)"; }
  # experiment_run refuses the isolines: they read the shuffle run's fits, which a step outside this run makes.
  timed 'isolines' uv run --no-sync python -m notebooks.experimental.plot_lognormal_constraint_isolines \
    || { status=$?; echo "!! isolines exit $status"; }
  collect
  exit "$status"  # a failed step fails the stage, after what it wrote is collected
  ;;

*)
  echo "usage: $0 setup|tests|fallow|fig4b|npp|pipeline|b|item6|fig4a" >&2
  exit 2
  ;;
esac
