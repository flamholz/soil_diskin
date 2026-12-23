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
#   constraint [REV [EXPECT_101 [EXPECT_99]]]  tests/test_lognormal_constraint_plots.py as REV has it (default
#               HEAD), in a git worktree of REV, against the 101-record shuffle run (the setup's) and against
#               October's 99-record one (soil_diskin_tailclass_20261215)
#   jsbach [REV [EXPECT]]  TestJSBACHFnewAccuracy as REV has it (default HEAD), in a git worktree of REV, with this
#               checkout's JSBACH forcing (data/model_params/JSBACH, not in git) linked in
#   clmslow [REV [EXPECT]]  the slow monthly-forced CLM4.5 tracer tests (RUN_SLOW_TESTS=1), the sibling of the
#               JSBACH test, as REV has them (default HEAD), in a git worktree of REV, with this checkout's CLM4.5
#               global input (data/CLM5_global_simulation/global_demo_in.nc, not in git) linked in (about 20 minutes)
#
#   EXPECT says how the focused run must end, as PASSES or PASSES:FAILED_TEST,FAILED_TEST... (test names without
#   their file and class): exactly PASSES tests pass and exactly the named ones fail, with no skip, error or other
#   result, else the stage fails. Without it every test must pass. The defaults are HEAD's outcomes; the commits
#   before the fixes fail as note 0007 records, e.g.
#     constraint 2c6dbcf 0:test_isolines_read_the_run_fits_and_redraw_the_committed_figure,test_slopes_refit_the_run_inputs_and_redraw_the_committed_figure 1:test_slopes_refit_the_run_inputs_and_redraw_the_committed_figure
#     jsbach 2c6dbcf 4:test_total_carbon_is_conserved_during_labeling
#     clmslow 2c6dbcf 3:test_analytical_fnew_at_the_labeling_duration,test_analytical_fnew_matches_monthly_forced_simulation
#   calendar [REV [EXPECT]]  this checkout's tests/test_month_index.py in a git worktree of REV (default HEAD),
#               PYTHONPATH and the working directory inside it, with the CLM4.5 global input linked in: before and
#               after a fix to the month index or to JSBACH.pA
#   skips STAGE docs/decisions/0007-month-skips.py STAGE (tests, sasu, jsbach, means or notebooks): which adaptive solves over the
#               calendar-month forcing step over months, against the exact monthly solve; tables in OUT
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

focused() {  # focused DIR LOG EXPECT PYTEST_ARGS...: pytest in DIR, all outcomes in LOG; fails unless they are EXPECT
  local dir=$1 log=$2 expect=$3 status=0
  shift 3
  (cd "$dir" && PYTHONPATH=$dir $PY -m pytest -q -p no:cacheprovider -rA --durations=3 "$@") > "$log" 2>&1 || status=$?
  grep -E '^E  |^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) |^[0-9]+ (passed|failed)|s (setup|call) ' "$log" || true
  echo "pytest exit status $status"
  local passes=${expect%%:*} names=""
  [[ $expect == *:* ]] && names=${expect#*:}
  local want_failed got_failed got_passes other
  want_failed=$(tr ',' '\n' <<< "$names" | sed '/^$/d' | sort)
  got_failed=$(sed -n 's/^FAILED [^ ]*::\([^ ]*\).*/\1/p' "$log" | sort)
  got_passes=$(grep -c '^PASSED ' "$log" || true)
  other=$(grep -cE '^(ERROR|SKIPPED|XFAIL|XPASS) |[0-9]+ errors?( in|,)|no tests ran' "$log" || true)
  local want_status=0
  [ -n "$want_failed" ] && want_status=1
  if [ "$status" != "$want_status" ] || [ "$got_failed" != "$want_failed" ] || [ "$other" != 0 ] \
     || { [ -n "$passes" ] && [ "$got_passes" != "$passes" ]; } || { [ -z "$passes" ] && [ "$got_passes" = 0 ]; }; then
    echo "!! not as expected ($expect): exit $status, $got_passes passed, failed [$(echo $got_failed)], $other other results"
    return 1
  fi
  echo "as expected: $got_passes passed, failed [$(echo $got_failed)]"
}

worktree() {  # worktree REV NAME: a fresh git worktree of REV under OUT, removed when the stage ends
  scratch=$(mktemp -d "$OUT/$2-$1-XXXX")
  git worktree add -q --detach "$scratch" "$1"
  trap 'git worktree remove --force "$scratch"' EXIT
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
  status=0
  for source in "$PWD" "$OCTOBER"; do
    if [ "$source" = "$PWD" ]; then expect=${3:-2}
    else expect=${4:-0:test_isolines_read_the_run_fits_and_redraw_the_committed_figure,test_slopes_refit_the_run_inputs_and_redraw_the_committed_figure}; fi
    worktree "$REV" constraint
    mkdir -p "$scratch/$RUN"
    cp -p "$source/$RUN"/original_{inputs,refits}.csv "$scratch/$RUN/"
    echo "-- the test at $REV, on the shuffle run of $source: $(( $(wc -l < "$scratch/$RUN/original_refits.csv") - 1 )) refit rows"
    focused "$scratch" "$OUT/constraint-$REV-$(basename "$source").log" "$expect" \
      tests/test_lognormal_constraint_plots.py || status=1
    git worktree remove --force "$scratch"
    trap - EXIT
  done
  exit "$status"
  ;;

jsbach)
  REV=$(git rev-parse --short=7 "${2:-HEAD}")
  worktree "$REV" jsbach
  mkdir -p "$scratch/data/model_params"
  ln -s "$PWD/data/model_params/JSBACH" "$scratch/data/model_params/JSBACH"
  echo "-- TestJSBACHFnewAccuracy at $REV"
  focused "$scratch" "$OUT/jsbach-$REV.log" "${3:-}" tests/test_JSBACH_model.py -k TestJSBACHFnewAccuracy
  ;;

clmslow)
  REV=$(git rev-parse --short=7 "${2:-HEAD}")
  worktree "$REV" clmslow
  ln -s "$PWD/data/CLM5_global_simulation/global_demo_in.nc" "$scratch/data/CLM5_global_simulation/global_demo_in.nc"
  echo "-- TestCLM45FnewAccuracyMonthlyForcing at $REV"
  export RUN_SLOW_TESTS=1
  focused "$scratch" "$OUT/clmslow-$REV.log" "${3:-}" tests/test_CLM_models.py \
    -k TestCLM45FnewAccuracyMonthlyForcing
  ;;

calendar)
  REV=$(git rev-parse --short=7 "${2:-HEAD}")
  worktree "$REV" calendar
  cp tests/test_month_index.py "$scratch/tests/test_month_index.py"
  ln -s "$PWD/data/CLM5_global_simulation/global_demo_in.nc" "$scratch/data/CLM5_global_simulation/global_demo_in.nc"
  echo "-- tests/test_month_index.py at $C in a worktree of $REV"
  (cd "$scratch" && PYTHONPATH=$scratch $PY -c 'import soil_diskin.compartmental_models as c; print("code from", c.__file__)')
  focused "$scratch" "$OUT/calendar-$REV.log" "${3:-}" tests/test_month_index.py
  ;;

skips)
  git diff --quiet -- . ':!figures' ':!results' || { echo "the checkout's code has changes" >&2; exit 1; }
  $PY docs/decisions/0007-month-skips.py "$2" "$OUT"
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
  echo "usage: $0 oldtail|remake|constraint|jsbach|clmslow|calendar|skips|tests" >&2
  exit 2
  ;;
esac
