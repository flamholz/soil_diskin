#!/usr/bin/env bash
# Proof of note 0007 (item 84): the old failing checks. Run on oort from a checkout of this repository set up by
# note 0006's setup stage (DIR=<this folder's parent> bash docs/decisions/0006-broadest-exact-width.sh setup):
#
#   bash docs/decisions/0007-old-checks.sh STAGE        (cwd: the checkout to run in)
#
#   oldtail     the old-tail steps below, with only the atmosphere beyond the record set back to the mean of the
#               record's last 50,000 rows (1.359, as before the merge of main, 969cec3): a diagnostic patch to both
#               loaders, soil_diskin.radiocarbon_utils.load_atm14c and the experimental Mathematica port's
#               (notebooks/experimental/lognormal_radiocarbon.load_atm14c, whose default became main's tail in
#               c2c11e0), reverted when the stage ends. Its outputs should be the committed ones.
#   remake      the same steps at the commit, under main's tail: the committed outputs' replacements
#   constraint [REV]  tests/test_lognormal_constraint_plots.py as REV has it (default HEAD), in a git worktree of
#               REV, against the 101-record shuffle run (the setup's) and against October's 99-record one
#               (soil_diskin_tailclass_20261215)
#   jsbach [REV]  TestJSBACHFnewAccuracy as REV has it (default HEAD), in a git worktree of REV, with this
#               checkout's JSBACH forcing (data/model_params/JSBACH, not in git) linked in
#   clmslow [REV]  the slow monthly-forced CLM4.5 tracer tests (RUN_SLOW_TESTS=1), the sibling of the JSBACH
#               test, as REV has them (default HEAD), in a git worktree of REV, with this checkout's CLM4.5 global
#               input (data/CLM5_global_simulation/global_demo_in.nc, not in git) linked in (about 20 minutes)
#   tests       ruff on the changed tests, then the whole test suite: its log in OUT/tests.log, every skipped and failed test named
#
# Each stage keeps the files it wrote under results/ and figures/ in DIR/out/<commit>/<stage>/ (paths kept), as
# note 0006's stages do; compare with the committed outputs by
#   python docs/decisions/0006-compare.py record DIR/out/<commit>/<stage> --base HEAD
set -euo pipefail

DIR=${DIR:-/home/yinonmb/projects/item84_old_checks}
OCTOBER=/home/yinonmb/projects/soil_diskin_tailclass_20261215  # October's 99-record outputs, read only
CORES=12
cd "$(git rev-parse --show-toplevel)"
export UV_PROJECT_ENVIRONMENT=$DIR/repo/.venv MPLBACKEND=Agg LOKY_MAX_CPU_COUNT=$CORES
PY=$UV_PROJECT_ENVIRONMENT/bin/python
C=$(git rev-parse --short=7 HEAD)
OUT=$DIR/out/$C
STAGE=${1:-}
mkdir -p "$OUT"
echo "== $STAGE at $(git log --oneline -1), $(TZ=Asia/Jerusalem date)"

# The experiment steps whose committed outputs were drawn under the old tail and that no run since has committed
# (note 0007): every bare-fallow and Rothamsted step, and the multiroot recovery experiment. The bare-fallow steps
# that make no tracked output run too, since later steps read their tables.
STEPS=(bare_fallow_grassland_inputs bare_fallow_rate_fits bare_fallow_weighted_fits bare_fallow_lognormal_inert_fits
       bare_fallow_pool_plus_inert bare_fallow_fl_collapse bare_fallow_lognormal_collapse bare_fallow_age_turnover
       bare_fallow_log_time bare_fallow_prediction_scatter bare_fallow_prediction_scatter_inert
       bare_fallow_prediction_scatter_grassland bare_fallow_prediction_tests rothamsted_model_selection
       rothamsted_model_selection_report rothamsted_site_calibration rothamsted_site_calibration_turnover10
       rothamsted_calibration_diagnosis lognormal_recovery_experiment_multiroot matched_century_perturbation)

begin() {  # a stage's start: outputs newer than this are the stage's
  rm -rf "${OUT:?}/$STAGE"
  touch "$OUT/$STAGE.start"
}

collect() {  # copy what the stage wrote under results/ and figures/ to OUT/STAGE
  find results figures -type f -newer "$OUT/$STAGE.start" -not -path '*/.snakemake/*' | sort | while read -r f; do
    mkdir -p "$OUT/$STAGE/$(dirname "$f")"
    cp -p "$f" "$OUT/$STAGE/$f"
  done
  echo "collected $(find "$OUT/$STAGE" -type f | wc -l) files in $OUT/$STAGE"
}

steps() {  # run STEPS through the experiment runner; a failed or skipped step fails the stage after collecting
  local status=0
  uv run --no-sync python -m soil_diskin.experimental.experiment_run run --logs "$OUT/experiments_$STAGE" \
    --only "${STEPS[@]}" | tail -25 || status=$?
  collect
  return "$status"
}

case "$STAGE" in
oldtail)
  # Only the code must be the commit's: the stages rewrite tracked outputs under figures/ and results/.
  git diff --quiet -- . ':!figures' ':!results' || { echo "the checkout's code has changes" >&2; exit 1; }
  PORT=notebooks/experimental/lognormal_radiocarbon.py
  trap 'git checkout -- soil_diskin/radiocarbon_utils.py "$PORT"' EXIT
  # The pre-merge tail (2ba0883's load_atm14c): the mean R_14C of the last 50,000 rows in file order.
  sed -i 's/^    return AtmC14(a\[mask\], f\[mask\])$/    return AtmC14(a[mask], f[mask], float(raw_fm[-50_000:].mean()))/' \
    soil_diskin/radiocarbon_utils.py
  sed -i 's/^def load_atm14c(path: str = "data\/14C_atm_annot.csv", tail: str = "main") -> AtmC14:$/def load_atm14c(path: str = "data\/14C_atm_annot.csv", tail: str = "historical") -> AtmC14:/' "$PORT"
  [ "$(git diff --numstat -- soil_diskin/radiocarbon_utils.py "$PORT" | awk '{s += $1} END {print s}')" = 2 ] \
    || { echo "the patch did not apply" >&2; exit 1; }
  $PY -c 'from soil_diskin.radiocarbon_utils import load_atm14c; print("tail", load_atm14c().tail_fm)'
  $PY -c 'from notebooks.experimental.lognormal_radiocarbon import load_atm14c; print("port tail", load_atm14c().tail_fm)'
  begin
  steps
  ;;

remake)
  git diff --quiet -- . ':!figures' ':!results' || { echo "the checkout's code has changes" >&2; exit 1; }
  $PY -c 'from soil_diskin.radiocarbon_utils import load_atm14c; print("tail", load_atm14c().tail_fm)'
  $PY -c 'from notebooks.experimental.lognormal_radiocarbon import load_atm14c; print("port tail", load_atm14c().tail_fm)'
  begin
  steps
  ;;

constraint)
  RUN=results/experimental/bulk_log_rate_shuffle_completed
  REV=$(git rev-parse --short=7 "${2:-HEAD}")
  for source in "$PWD" "$OCTOBER"; do
    scratch=$(mktemp -d "$OUT/constraint-$REV-XXXX")
    git worktree add -q --detach "$scratch" "$REV"
    mkdir -p "$scratch/$RUN"
    cp -p "$source/$RUN"/original_{inputs,refits}.csv "$scratch/$RUN/"
    echo "-- the test at $REV, on the shuffle run of $source: $(( $(wc -l < "$scratch/$RUN/original_refits.csv") - 1 )) refit rows"
    (cd "$scratch" && $PY -m pytest -q -p no:cacheprovider -rfs tests/test_lognormal_constraint_plots.py 2>&1 \
      | grep -E '^E  .*(assert|shuffle-run|bulk-soil)|^(FAILED|SKIPPED)|passed|failed' || true)
    git worktree remove --force "$scratch"
  done
  ;;

jsbach)
  REV=$(git rev-parse --short=7 "${2:-HEAD}")
  scratch=$(mktemp -d "$OUT/jsbach-$REV-XXXX")
  git worktree add -q --detach "$scratch" "$REV"
  mkdir -p "$scratch/data/model_params"
  ln -s "$PWD/data/model_params/JSBACH" "$scratch/data/model_params/JSBACH"
  echo "-- TestJSBACHFnewAccuracy at $REV"
  (cd "$scratch" && $PY -m pytest -q -p no:cacheprovider -rfs --durations=3 tests/test_JSBACH_model.py \
    -k TestJSBACHFnewAccuracy 2>&1 | grep -E '^E  |^(FAILED|SKIPPED)|passed|failed|s (setup|call) ' || true)
  git worktree remove --force "$scratch"
  ;;

clmslow)
  REV=$(git rev-parse --short=7 "${2:-HEAD}")
  scratch=$(mktemp -d "$OUT/clmslow-$REV-XXXX")
  git worktree add -q --detach "$scratch" "$REV"
  ln -s "$PWD/data/CLM5_global_simulation/global_demo_in.nc" "$scratch/data/CLM5_global_simulation/global_demo_in.nc"
  echo "-- TestCLM45FnewAccuracyMonthlyForcing at $REV"
  (cd "$scratch" && RUN_SLOW_TESTS=1 $PY -m pytest -q -p no:cacheprovider -rfs --durations=5 tests/test_CLM_models.py \
    -k TestCLM45FnewAccuracyMonthlyForcing 2>&1 | grep -E '^E  |^(FAILED|SKIPPED)|passed|failed|s (setup|call) ' || true)
  git worktree remove --force "$scratch"
  ;;

tests)
  # ruff on the files this note changes (the repository as a whole has 689 findings from before it, at 2c6dbcf);
  # test_JSBACH_model.py's three (two unused imports, the name I) and test_CLM_models.py's four (two unused imports,
  # two unused locals) are from before it too.
  "$UV_PROJECT_ENVIRONMENT/bin/ruff" check tests/test_lognormal_constraint_plots.py || echo "!! ruff exit $?"
  "$UV_PROJECT_ENVIRONMENT/bin/ruff" check tests/test_JSBACH_model.py | tail -2 || true
  "$UV_PROJECT_ENVIRONMENT/bin/ruff" check tests/test_CLM_models.py | tail -2 || true
  start=$(date +%s)
  status=0
  $PY -m pytest -q -p no:cacheprovider -rsfE tests > "$OUT/tests.log" 2>&1 || status=$?
  echo "test suite: $(( $(date +%s) - start )) s, exit status $status"
  grep -E '^(SKIPPED|FAILED|ERROR) |^[0-9]+ (passed|failed)|^=+ .*(passed|failed)' "$OUT/tests.log" || true
  exit "$status"
  ;;

*)
  echo "usage: $0 oldtail|remake|constraint|jsbach|clmslow|tests" >&2
  exit 2
  ;;
esac
