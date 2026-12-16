#!/bin/bash
# Re-run main's pipeline on 101 sites, with Yinon's experiments (decision note 0002).
#
# Written, not yet run. Stages, in order; each runs where it says and stops at the first error:
#
#   mac-npp          Mac, Yinon's login: step 01, then the two Earth Engine NPP queries
#   oort-setup       Mac: puts this branch on oort and installs it there
#   copy             Mac: copies the step 01 and NPP tables to oort, with checksums
#   oort-inputs      oort (light, through `on oort`): checks the copies, dates them, refuses any plan
#                    that would query Earth Engine again
#   oort-step02      oort job: step 02 (the bulk and layer turnover tables)
#   oort-pipeline    oort job: the whole pipeline, once oort-step02 has ended
#   oort-03g         oort job, one core, beside oort-pipeline once oort-step02 has ended: 03g (hours)
#   oort-experiments oort job, once oort-pipeline has ended: every experiment, one at a time
#
# Run a Mac stage as   bash docs/decisions/0002-rerun-101-sites.sh STAGE   from the Mac checkout.
# An oort job stage is submitted from the Mac by the same command; the job then runs
# `bash repo/docs/decisions/0002-rerun-101-sites.sh STAGE --here` in $OORT_DIR on oort.
#
# Never: `ee.Authenticate` from a job, a pipeline run on the Mac, writing into ~/soil_diskin (its
# October results/ and data/processed/ are read-only), copying credentials anywhere.
set -euo pipefail

BRANCH=yinonbaron/101-site-rerun-code
BASE=origin/yinon-local-edits-20260629            # on GitHub, so oort can clone it; the rest goes as a bundle
MAC_DIR=${MAC_DIR:-$HOME/soil_diskin_rerun_101}    # a clean checkout for this run, never ~/soil_diskin
OORT_DIR=${OORT_DIR:-/home/yinonmb/projects/soil_diskin_rerun_101_$(date +%Y%m%d)}
OCTOBER=$HOME/soil_diskin                          # read-only: the bare-fallow site products come from here
JOB=~/station/bin/job
ON=~/station/bin/on
CORES=12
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

stage=${1:?usage: $0 STAGE [--here]}
here=${2:-}

submit() {  # submit STAGE: run STAGE as an oort job in $OORT_DIR
  $JOB submit --on oort --dir "$OORT_DIR" --name "rerun101-$1" --item 27 -- \
    "bash repo/docs/decisions/0002-rerun-101-sites.sh $1 --here"
}

guard_plan() {  # on oort, in repo/: refuse a plan that reruns step 01 or queries Earth Engine
  local plan
  plan=$(uv run --no-sync snakemake -n --rerun-triggers mtime "$@" | sed -n '/Job stats/,/^$/p')
  if grep -Eq "$UPSTREAM" <<< "$plan"; then
    echo "STOP: the plan reruns step 01 or the NPP query:"; grep -E "$UPSTREAM" <<< "$plan"; exit 3
  fi
}

if [ "$here" != --here ]; then
# ---------------------------------------------------------------- on the Mac
case $stage in

mac-npp)
  # 1. A clean checkout of the branch, from the local repository (the branch is not on GitHub).
  [ -d "$MAC_DIR" ] || git clone --branch "$BRANCH" "$OCTOBER" "$MAC_DIR"
  cd "$MAC_DIR"
  git fetch -q "$OCTOBER" "$BRANCH" && git checkout -q --detach FETCH_HEAD
  git log --oneline -1
  uv sync --frozen
  # 2. The login, checked quietly: stops at once, naming the sign-in command, if it is missing or expired.
  uv run --no-sync python -c "from soil_diskin.npp import initialize; initialize(interactive=False); print('Earth Engine login OK')"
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
  # The branch's commits beyond GitHub's go as a bundle (`on oort put` fails on the Mac: its
  # openrsync lacks --info=stats1), piped through `on oort`.
  # Cut from the main repository, whose origin/ refs are GitHub's.
  git -C "$OCTOBER" bundle create "$MAC_DIR/rerun101.bundle" "$BASE..$BRANCH"
  shasum -a 256 "$MAC_DIR/rerun101.bundle"
  $ON oort "mkdir -p $OORT_DIR && cat > $OORT_DIR/rerun101.bundle" < "$MAC_DIR/rerun101.bundle"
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

oort-step02|oort-pipeline|oort-03g|oort-experiments)
  submit "$stage"
  ;;

*) echo "unknown stage $stage"; exit 2 ;;
esac
exit 0
fi

# ---------------------------------------------------------------- on oort, in $OORT_DIR or its repo/
if [ -d repo ]; then cd repo; fi
echo "commit $(git rev-parse HEAD)  $(date)  stage $stage"
mkdir -p ../logs
SM="uv run --no-sync snakemake --cores $CORES --rerun-triggers mtime"

case $stage in

oort-inputs)
  sha256sum -c npp_inputs.sha256
  # The NPP query must have read exactly these step 01 tables.
  uv run --no-sync python - <<'EOF'
import json
from pathlib import Path
from soil_diskin.utils import file_digest
for meta in ('results/02_npp/site_npp.json', 'results/02_npp/israd_npp.json'):
    for name, source in json.loads(Path(meta).read_text())['sources'].items():
        local = Path('results') / source['path'].split('/results/', 1)[1]
        assert file_digest(local) == source['sha256'], f'{meta}: {local} is not the table the query read'
        print(f'{meta}: {local} matches')
EOF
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
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  LOGS=../logs/experiments; mkdir -p $LOGS
  SUMMARY=../logs/experiments.tsv; : > $SUMMARY
  x() {  # x LABEL COMMAND...: run one experiment, log it, record the outcome, carry on
    local label=$1; shift; local start=$SECONDS code=0
    "$@" > $LOGS/$label.log 2>&1 || code=$?
    printf '%s\t%s\t%ss\t%s\n' "$label" "$code" $((SECONDS-start)) "$(tail -1 $LOGS/$label.log | cut -c1-200)" | tee -a $SUMMARY
  }
  m() { local label=$1 name=$2; shift 2; x "$label" uv run --no-sync python -m notebooks.experimental.$name "$@"; }
  s() { m "$1" "$1"; }   # a script without a __main__ guard: python -m runs its body too
  O=--overwrite-figures   # October's committed figures in these folders are what this run remakes

  # The frozen lognormal fitter (bulk, layers): most experiments read its tables.
  x frozen_bulk uv run --no-sync python -m soil_diskin.experimental.lognormal --n-jobs $CORES
  x frozen_layers uv run --no-sync python -m soil_diskin.experimental.lognormal \
    --sites results/all_sites_14C_turnover_depth_resolved.csv --out-dir results/03_calibrate_models/depth_resolved --n-jobs $CORES

  # Kinetics tables, then what reads them.
  m plot_lognormal_kinetics plot_lognormal_kinetics
  m plot_powerlaw_kinetics plot_powerlaw_kinetics
  m npp_scaling_sensitivity npp_scaling_sensitivity
  m plot_npp_scaling_sensitivity plot_npp_scaling_sensitivity
  m age_moment_scaling_surface age_moment_scaling_surface
  m depth_paired_permutation depth_paired_permutation
  m vegetation_lag_sensitivity vegetation_lag_sensitivity
  m plot_vegetation_lag_sensitivity plot_vegetation_lag_sensitivity
  m binned_kinetics_rmse binned_kinetics_rmse
  m binned_curve_rmse binned_curve_rmse
  m depth_fnew_spearman depth_fnew_spearman
  m ar_turnover_scaling ar_turnover_scaling
  m ar_turnover_scaling_positive ar_turnover_scaling --positive-ages-only
  m ar_turnover_scaling_soil ar_turnover_scaling --bomb-reference soil
  m ar_turnover_scaling_atmosphere ar_turnover_scaling --bomb-reference atmosphere
  m ar_turnover_site_coverage ar_turnover_site_coverage
  m plot_ar_turnover_site_cutoff plot_ar_turnover_site_cutoff
  m plot_powerlaw_exact_scaling plot_powerlaw_exact_scaling
  m matched_century_perturbation matched_century_perturbation
  m depth_no_cutoff depth_no_cutoff $O

  # Figures from the bulk and layer fits.
  m 20261016_rothman_results 20261016_rothman_results
  m plot_sigma_vs_powerlaw_ratio plot_sigma_vs_powerlaw_ratio
  m plot_median_mode_illustration plot_median_mode_illustration
  m plot_lognormal_age_collapse plot_lognormal_age_collapse
  m plot_age_vs_radiocarbon_age plot_age_vs_radiocarbon_age
  m plot_site_rate_distributions plot_site_rate_distributions --site-row 0
  m plot_site_rate_distributions_log_density plot_site_rate_distributions --site-row 0 --log-density
  m plot_site_rate_distributions_log_y plot_site_rate_distributions --site-row 0 --log-y
  m fig_age_distributions_fnew_quintiles fig_age_distributions_fnew_quintiles
  m plot_bulk_log_rate_moments plot_bulk_log_rate_moments
  m plot_lognormal_parameters_climate plot_lognormal_parameters_climate
  m plot_mu_worldclim_correlations plot_mu_worldclim_correlations
  m plot_layered_lognormal_parameters plot_layered_lognormal_parameters
  m plot_layered_lognormal_parameters_binned plot_layered_lognormal_parameters --binned
  m plot_layered_lognormal_parameters_correlation plot_layered_lognormal_parameters --correlation-only
  m plot_site_turnover_overlay plot_site_turnover_overlay
  m predict_lognormal_worldclim predict_lognormal_worldclim
  m predict_lognormal_worldclim_random predict_lognormal_worldclim_random
  m rmse_by_land_use rmse_by_land_use
  m fig4_bulk_layers fig4_bulk_layers
  m fig4_bulk_layers_no_soilgrids fig4_bulk_layers --exclude-layered-soilgrids
  s fig4_stock_ratio
  s fig4_new
  m plot_raw_fnew_ols plot_raw_fnew_ols
  m plot_rate_approximations plot_rate_approximations
  s fig_weibull_vs_others
  s fig3_rate_models_calcs
  s fig3_rate_models

  # The power-law exponent sweeps, in the order their tables feed each other.
  m bulk_powerlaw_alpha_rmse bulk_powerlaw_alpha_rmse
  m depth_powerlaw_alpha_rmse depth_powerlaw_alpha_rmse
  m plot_powerlaw_exact_scaling_optima plot_powerlaw_exact_scaling_optima
  m powerlaw_full_match_range powerlaw_full_match_range
  m plot_powerlaw_alpha_rmse plot_powerlaw_alpha_rmse
  m soft_cutoff_alpha_sweep soft_cutoff_alpha_sweep $O
  m plot_soft_cutoff_scan_rates plot_soft_cutoff_scan_rates
  m soft_cutoff_powerlaw soft_cutoff_powerlaw $O

  # The log-rate shuffle and the constraint plots that read its fits.
  m bulk_log_rate_shuffle bulk_log_rate_shuffle --output-dir results/experimental/bulk_log_rate_shuffle_completed \
    --n-jobs $CORES $O
  m plot_lognormal_constraint_slopes plot_lognormal_constraint_slopes
  m plot_lognormal_constraint_isolines plot_lognormal_constraint_isolines

  # Lognormal experiments that fit or simulate.
  m slow_tail_shape_experiment slow_tail_shape_experiment $O
  m slow_tail_removal_experiment slow_tail_removal_experiment $O
  m slow_tail_identifiability_experiment slow_tail_identifiability_experiment $O
  m lognormal_randomization_experiment lognormal_randomization_experiment $O
  m lognormal_recovery_experiment lognormal_recovery_experiment
  m lognormal_recovery_experiment_direct lognormal_recovery_experiment_direct $O
  m lognormal_recovery_experiment_multiroot lognormal_recovery_experiment_multiroot
  m calibrate_lognormal_input_variability calibrate_lognormal_input_variability $O
  m simulate_lognormal_input_variability simulate_lognormal_input_variability
  m calibrate_lognormal_israd calibrate_lognormal_israd $O
  m generalized_lognormal_scan generalized_lognormal_scan $O
  m 03b_lognormal_age_scan 03b_lognormal_age_scan
  m fig4a_lognormal_fm_sensitivity fig4a_lognormal_fm_sensitivity
  m fig4a_lognormal_fm_sensitivity_01 fig4a_lognormal_fm_sensitivity_01

  # Weibull and generalized power law (03h writes its own files; the pipeline owns weibull_*).
  s 03h_calibrate_weibull_model
  s 04c_collect_weibull_predictions
  m 03f_calibrate_generalized_powerlaw_model_shared_alpha 03f_calibrate_generalized_powerlaw_model_shared_alpha
  m 03e_calibrate_generalized_powerlaw_model_fixed_tmin 03e_calibrate_generalized_powerlaw_model_fixed_tmin
  m 03b_lognormal_calibration 03b_lognormal_calibration

  # Bare fallow (the site products were copied from October's run), in dependency order.
  for name in grassland_inputs rate_fits weighted_fits lognormal_inert_fits pool_plus_inert fl_collapse \
              lognormal_collapse age_turnover log_time prediction_scatter; do
    m bare_fallow_$name bare_fallow_$name
  done
  m bare_fallow_prediction_scatter_inert bare_fallow_prediction_scatter --inert
  m bare_fallow_prediction_tests bare_fallow_prediction_tests

  # Rothamsted (model selection takes about 15 minutes).
  m rothamsted_model_selection rothamsted_model_selection
  m rothamsted_model_selection_report rothamsted_model_selection_report
  m rothamsted_calibration_diagnosis rothamsted_calibration_diagnosis
  m rothamsted_site_calibration rothamsted_site_calibration
  m rothamsted_site_calibration_turnover10 rothamsted_site_calibration --turnover 10

  # Atmospheric variants, through their own Snakefile.
  x atmospheric_variants uv run --no-sync snakemake -s notebooks/experimental/Snakefile.atmospheric --cores $CORES

  # Not run, each for a reason in decision note 0002: fig3_sasu, compare_sasu_fnew_methods,
  # clm45_sasu_spinup, 04_CLM45_model_predictions_sasu (SASU inputs), fig3_weibull and
  # 04_collect_continuum_model_predictions_julia, 04b_collect_experimental_model_predictions (code
  # main removed), fig3_julia, 04b_lognormal_predictions_fast_python, test_04b_python_port,
  # test_python_ports (Julia), fig_13C (fig2_calcs), fetch_site_env_data and bare_fallow_site_products
  # (Earth Engine), the notebooks, and modules other scripts import.
  echo "SUMMARY: $(awk -F'\t' '$2==0' $SUMMARY | wc -l) ok, $(awk -F'\t' '$2!=0' $SUMMARY | wc -l) failed; see logs/experiments.tsv"
  ;;
esac
