#!/bin/bash
# Re-run main's pipeline on 101 sites, with Yinon's experiments (decision note 0002).
#
# Stages, in order; each runs where it says and stops at the first error:
#
#   mac-npp          Mac, Yinon's login: step 01, then the two Earth Engine NPP queries
#   oort-setup       Mac: puts this branch on oort and installs it there (repo/)
#   copy             Mac: copies the step 01 and NPP tables to oort, with checksums
#   oort-inputs      oort (light, through `on oort`): checks the copies, dates them, refuses any plan
#                    that would query Earth Engine again
#   oort-step02      oort job: step 02 (the bulk and layer turnover tables)
#   oort-pipeline    oort job: the whole pipeline, once oort-step02 has ended
#   oort-03g         oort job, one core, beside oort-pipeline once oort-step02 has ended: 03g (hours)
#   mac-israd-npp    Mac, Yinon's login: the ISRaD experiment's own NPP query (its own cohort), cached
#   oort-experiments-setup
#                    Mac: puts the branch's current head on oort in a checkout of its own (repo-exp/),
#                    beside repo/, which the pipeline and 03g keep using; copies the ISRaD cache there
#   oort-experiments oort job, once oort-pipeline has ended: in repo/, the final dry plan, Avi's three
#                    data tests and the two depth power-law targets outside the default graph; then, in
#                    repo-exp/ on a copy of repo/'s results, every experiment, one at a time
#                    (soil_diskin.experimental.experiment_run; the job fails when any experiment does)
#
# Run a Mac stage as   bash docs/decisions/0002-rerun-101-sites.sh STAGE   from the Mac checkout.
# An oort job stage is submitted from the Mac by the same command; the job then runs the copy of
# this script in the checkout the stage uses: `bash <checkout>/docs/decisions/0002-rerun-101-sites.sh STAGE --here`.
#
# Never: `ee.Authenticate` from a job, a pipeline run on the Mac, writing into ~/soil_diskin (its
# October results/ and data/processed/ are read-only), copying credentials anywhere.
set -euo pipefail

BRANCH=yinonbaron/101-site-rerun-code
BASE=origin/yinon-local-edits-20260629            # on GitHub, so oort can clone it; the rest goes as a bundle
MAC_DIR=${MAC_DIR:-$HOME/soil_diskin_rerun_101}    # a clean checkout for this run, never ~/soil_diskin
OORT_DIR=${OORT_DIR:-/home/yinonmb/projects/soil_diskin_rerun_101_20261216}  # the run's folder, on any date
OCTOBER=$HOME/soil_diskin                          # read-only: the bare-fallow site products come from here
JOB=~/station/bin/job
ON=~/station/bin/on
CORES=12   # the pipeline's; the experiments cap their own workers (experiment_run.CORES)
# Step 01's tables (the NPP query reads them) and the NPP tables: made on the Mac, copied to oort.
INPUT_TABLES=(
  results/processed_balesdent_2018.csv results/processed_balesdent_2018.json
  results/processed_balesdent_2018_sampled_soilgrids.csv results/processed_balesdent_2018_sampled_soilgrids.json
  results/israd/israd_profiles.csv results/israd/israd_profiles.json
  results/02_npp/site_npp.csv results/02_npp/site_npp.json
  results/02_npp/israd_npp.csv results/02_npp/israd_npp.json
)
# Rules that must not run on oort: they query Earth Engine or remake what the NPP query read.
UPSTREAM='^(preprocess_balesdent|preprocess_balesdent_layers|preprocess_israd|fetch_npp|fetch_npp_israd) '

submit() {  # submit STAGE CHECKOUT: run STAGE as an oort job in $OORT_DIR, with CHECKOUT's copy of this script
  $JOB submit --on oort --dir "$OORT_DIR" --name "rerun101-$1" --item 27 -- \
    "bash $2/docs/decisions/0002-rerun-101-sites.sh $1 --here"
}

bundle() {  # bundle NAME: the branch's commits beyond GitHub's, put on oort as $OORT_DIR/NAME
  # `on oort put` fails on the Mac (its openrsync lacks --info=stats1), so it is piped through `on oort`.
  # Cut from the main repository, whose origin/ refs are GitHub's.
  git -C "$OCTOBER" bundle create "$MAC_DIR/$1" "$BASE..$BRANCH"
  shasum -a 256 "$MAC_DIR/$1"
  $ON oort "mkdir -p $OORT_DIR && cat > $OORT_DIR/$1" < "$MAC_DIR/$1"
}

checkout() {  # $MAC_DIR at the branch's head, from the local repository (the branch is not on GitHub)
  [ -d "$MAC_DIR" ] || git clone --branch "$BRANCH" "$OCTOBER" "$MAC_DIR"
  cd "$MAC_DIR"
  git fetch -q "$OCTOBER" "$BRANCH" && git checkout -q --detach FETCH_HEAD
  git log --oneline -1
  uv sync --frozen
}

login() {  # the Earth Engine login, checked quietly: stops at once, naming the sign-in command, if missing or expired
  uv run --no-sync python -c "from soil_diskin.npp import initialize; initialize(interactive=False); print('Earth Engine login OK')"
}

SNAKEMAKE=${SNAKEMAKE:-uv run --no-sync snakemake}  # a test points this at a scratch workflow's snakemake

plan_rules() {  # a Snakemake dry run's output on stdin: each rule its job summaries list, once, in order
  # Snakemake 9 prints the summary twice in a dry run (before and after the job list). Only its job
  # rows count: a rule name and a whole-number count, between "Job stats:" and the "total" row.
  awk '/^Job stats:/ {inside = 1; next}
       inside && ($1 == "total" || NF == 0) {inside = 0; next}
       inside && NF == 2 && $1 ~ /^[A-Za-z_][A-Za-z0-9_]*$/ && $2 ~ /^[0-9]+$/ && !seen[$1]++ {print $1}'
}

dry_plan() {  # dry_plan SNAKEMAKE_ARGS...: one dry run; PLAN holds the rules it would run, one per line
  local out
  if ! out=$($SNAKEMAKE -n --rerun-triggers mtime "$@" 2>&1); then
    echo "STOP: the dry run failed (snakemake -n $*):"; tail -n 30 <<< "$out"; exit 3
  fi
  PLAN=$(plan_rules <<< "$out")
}

refuse_plan() {  # refuse_plan [RULE...]: stop if PLAN reruns step 01 or the NPP query, or holds a rule not named
  local rule
  while IFS= read -r rule; do
    [ -n "$rule" ] || continue
    if grep -Eq "$UPSTREAM" <<< "$rule "; then echo "STOP: the plan reruns step 01 or the NPP query: $rule"; exit 3; fi
    if [ $# -gt 0 ] && [[ " $* " != *" $rule "* ]]; then echo "STOP: the plan would also run $rule"; exit 3; fi
  done <<< "$PLAN"
}

guard_plan() {  # guard_plan SNAKEMAKE_ARGS...: one dry run, refused if it reruns step 01 or the NPP query
  dry_plan "$@"
  refuse_plan
}

# Sourced (tests/test_rerun_script.py), the script only defines the settings and functions above.
if [ "${BASH_SOURCE[0]}" != "$0" ]; then return 0; fi

stage=${1:?usage: $0 STAGE [--here]}
here=${2:-}

if [ "$here" != --here ]; then
# ---------------------------------------------------------------- on the Mac
case $stage in

mac-npp)
  # 1. A clean checkout of the branch.
  checkout
  # 2. The login, checked quietly.
  login
  # 3. Step 01 (Balesdent bulk and layers, ISRaD profiles; the backfill asks ISRIC's map service, not Earth Engine).
  uv run --no-sync snakemake --cores 2 -- results/processed_balesdent_2018.csv \
    results/processed_balesdent_2018_sampled_soilgrids.csv results/israd/israd_profiles.csv
  # 4. The two NPP queries, one at a time.
  uv run --no-sync snakemake --cores 1 -- results/02_npp/site_npp.csv results/02_npp/israd_npp.csv
  # 5. Cross-check (printed, not a stop): the bulk sites' NPP against the tracked 5 km MODIS table
  #    the October kinetics used.
  uv run --no-sync python - <<'EOF' || echo "cross-check could not run; compare the tables by hand"
import pandas as pd
new = pd.read_csv('results/02_npp/site_npp.csv')
old = pd.read_csv('data/balesdent_2018/modis_npp_5km_bulk.csv')
key = lambda t: t.assign(lat=t.latitude.round(6), lon=t.longitude.round(6))
both = key(new).merge(key(old), on=['lat', 'lon'], suffixes=('', '_5km'))
ratio = both.NPP / both.NPP_5km
print(f'NPP: {len(new)} locations, {new.NPP.isna().sum()} missing; {len(both)} match the 5 km table; '
      f'new/5 km median {ratio.median():.4f}, range {ratio.min():.4f} to {ratio.max():.4f}')
EOF
  shasum -a 256 "${INPUT_TABLES[@]}" | tee npp_inputs.sha256
  ;;

oort-setup)
  bundle rerun101.bundle
  $ON oort "cd $OORT_DIR && sha256sum rerun101.bundle \
    && git clone -q --branch ${BASE#origin/} https://github.com/flamholz/soil_diskin.git repo \
    && cd repo && git fetch -q ../rerun101.bundle $BRANCH && git checkout -q --detach FETCH_HEAD \
    && git log --oneline -1 && uv sync --frozen && uv run --no-sync python --version"
  ;;

copy)
  cd "$MAC_DIR"
  for f in "${INPUT_TABLES[@]}" npp_inputs.sha256; do
    dest=$OORT_DIR/repo/$f
    $ON oort "mkdir -p $(dirname "$dest") && cat > $dest" < "$f"
  done
  # The bare-fallow experiments need site products that an Earth Engine query made in October;
  # they do not depend on the Balesdent table or the atmosphere tail.
  for f in bare_fallow_site_inputs.csv bare_fallow_site_products.csv; do
    $ON oort "mkdir -p $OORT_DIR/repo/results/experimental && cat > $OORT_DIR/repo/results/experimental/$f" \
      < "$OCTOBER/results/experimental/$f"
  done
  ;;

oort-inputs)
  $ON oort "cd $OORT_DIR/repo && bash docs/decisions/0002-rerun-101-sites.sh oort-inputs --here"
  ;;

mac-israd-npp)
  # The ISRaD experiment's own cohort (41 locations on the 2026-12-16 download, not the pipeline's 57):
  # its NPP is queried here, where the login is; on oort the experiment reads only this cache.
  checkout
  login
  # The fetch stops (nonzero) when a cohort location has no usable NPP or SD; report it before going on.
  uv run --no-sync python -m notebooks.experimental.calibrate_lognormal_israd --fetch-npp
  uv run --no-sync python -m notebooks.experimental.calibrate_lognormal_israd --check-npp
  shasum -a 256 results/experimental/israd_npp.csv results/experimental/israd_npp.json | tee israd_npp_cache.sha256
  ;;

oort-experiments-setup)
  # A checkout of its own for the experiments, so repo/ (the pipeline's and 03g's) is never changed:
  # cloned once from repo/'s history without hard links, then moved to the branch's current head from a
  # new bundle (run again after a fix; git refuses the move if the experiments changed a file it would replace).
  bundle rerun101-experiments.bundle
  $ON oort "cd $OORT_DIR && sha256sum rerun101-experiments.bundle \
    && { [ -d repo-exp ] || git clone -q --no-hardlinks repo repo-exp; } && cd repo-exp \
    && git fetch -q ../rerun101-experiments.bundle $BRANCH && git checkout -q --detach FETCH_HEAD \
    && git log --oneline -1 && uv sync --frozen && mkdir -p results/experimental"
  cd "$MAC_DIR"
  for f in results/experimental/israd_npp.csv results/experimental/israd_npp.json israd_npp_cache.sha256; do
    $ON oort "cat > $OORT_DIR/repo-exp/$f" < "$f"
  done
  $ON oort "cd $OORT_DIR/repo-exp && sha256sum -c israd_npp_cache.sha256"  # its values: oort-experiments, --check-npp
  ;;

oort-step02|oort-pipeline|oort-03g)
  submit "$stage" repo
  ;;

oort-experiments)
  submit "$stage" repo-exp
  ;;

*) echo "unknown stage $stage"; exit 2 ;;
esac
exit 0
fi

# ---------------------------------------------------------------- on oort, in $OORT_DIR/repo (repo-exp later)
cd "$OORT_DIR/repo"
echo "commit $(git rev-parse HEAD)  $(date)  stage $stage"
mkdir -p ../logs
SM="uv run --no-sync snakemake --cores $CORES --rerun-triggers mtime"

case $stage in

oort-inputs)
  sha256sum -c npp_inputs.sha256
  # Each NPP table is the one its record describes (table_sha256), made from exactly these step 01
  # tables, which hold the agreed cohort (101 bulk records, 74 places, 754 layers).
  uv run --no-sync python -m soil_diskin.experimental.experiment_run check-inputs
  # Step 01's own inputs come first (downloads), then the copies are dated after them, step 01's
  # tables before the NPP tables, so Snakemake (mtime) sees all of them as up to date.
  $SM -- data/balesdent_2018/balesdent_2018_raw.xlsx data/ISRaD/.israd_download_complete
  touch results/processed_balesdent_2018.* results/processed_balesdent_2018_sampled_soilgrids.* results/israd/israd_profiles.*
  sleep 1; touch results/02_npp/*
  guard_plan --omit-from figSX_calcs
  echo "inputs ready"
  ;;

oort-step02)
  guard_plan -- results/all_sites_14C_turnover.csv results/all_sites_14C_turnover_depth_resolved.csv
  $SM -- results/all_sites_14C_turnover.csv results/all_sites_14C_turnover_depth_resolved.csv
  wc -l results/all_sites_14C_turnover.csv results/all_sites_14C_turnover_depth_resolved.csv
  ;;

oort-03g)
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  uv run --no-sync python notebooks/experimental/03g_calibrate_rate_distribution_models.py
  ;;

oort-pipeline)
  guard_plan --omit-from figSX_calcs
  uv run --no-sync snakemake --cores $CORES --rerun-triggers mtime --keep-going --omit-from figSX_calcs
  ;;

oort-experiments)
  # 1. In repo/, after the pipeline: nothing of the default graph is left to run, Avi's three data
  #    tests pass, and the two depth power-law targets outside that graph are made (rules
  #    depth_resolved_powerlaw and plot_fig4b_powerlaw; five experiments read the first).
  dry_plan --omit-from figSX_calcs
  if [ -n "$PLAN" ]; then echo "STOP: the pipeline has not finished; still to run:"; echo "$PLAN"; exit 3; fi
  uv run --no-sync pytest tests/test_01_preprocess_balesdent_data.py tests/test_radiocarbon_gap_filling.py -q -p no:cacheprovider
  EXTRA=(results/04_model_predictions/depth_resolved/power_law_model_predictions.csv figures/fig4b_powerlaw_alpha1.png)
  dry_plan -- "${EXTRA[@]}"  # one dry run for both checks: no step 01 or NPP query, and no rule but these two
  refuse_plan depth_resolved_powerlaw plot_fig4b_powerlaw
  echo "depth power-law plan: ${PLAN:-nothing left to make}"
  $SM -- "${EXTRA[@]}"
  # 2. In repo-exp/, on a copy of repo/'s results and downloads (dates kept, so this run's tables stay
  #    newer than its inputs), every experiment: the cohort and NPP checks, then each step in order.
  cd "$OORT_DIR/repo-exp"
  echo "experiments: commit $(git rev-parse HEAD)"
  rsync -a ../repo/results/ results/
  rsync -a ../repo/data/ data/
  # The ISRaD cache, now beside the ISRaD layers: every cohort location with a usable NPP and SD.
  uv run --no-sync python -m notebooks.experimental.calibrate_lognormal_israd --check-npp
  status=0
  #    Whatever the outcome, the run then writes the closing inventory (logs/experiments/inventory.md:
  #    the deployed commit, each step's files and times, tracked outputs not remade, named variants,
  #    figures to look at) and prints, as the output's last lines, the counts and each step not ok with its reason.
  uv run --no-sync python -m soil_diskin.experimental.experiment_run run --logs ../logs/experiments || status=$?
  exit $status
  ;;
esac
