# 0002: Ready the code for the pipeline re-run on main's 101 sites

Date: 2026-12-16. Branch: `yinonbaron/101-site-rerun-code`, from `8a2c62c` (`yinon-local-edits-20260629`).

## Goal

Yinon ruled "Follow main's 101" (2026-12-16) and "Yes, Avi's atmosphere" (2026-12-15). The pipeline is re-run on main's step 01, which keeps 101 bulk records (two land uses apart at two locations), with real Earth Engine NPP, and Yinon's experiments are run on its outputs. This note records the code changes made before that run, the checks behind them, and the run script `0002-rerun-101-sites.sh`. Nothing here is the re-run: no pipeline ran and Earth Engine was not queried.

## Changes, one class each

| Class | Members | Fix | Commit |
|---|---|---|---|
| An experiment fails or mislabels whenever the site count differs from a number written in its code | `20261016_rothman_results`, `plot_age_vs_radiocarbon_age`, `plot_lognormal_age_collapse`, `plot_sigma_vs_powerlaw_ratio`, `plot_median_mode_illustration`, `npp_scaling_sensitivity` (named); beyond them `bulk_log_rate_shuffle`, `plot_lognormal_constraint_slopes`, `plot_lognormal_constraint_isolines`, `plot_soft_cutoff_scan_rates`, `predict_lognormal_worldclim`, `predict_lognormal_worldclim_random`, and the docstrings of `binned_curve_rmse`, `fig3_sasu`, `fig_weibull_vs_others`, `fig3_weibull`, `clm45_sasu_spinup` | each counts its table: checks compare tables with each other and with the turnover table, labels print the count, new output names drop `_99_sites` (the old `_99_sites` files stay). `npp_scaling_sensitivity` refuses a kinetics baseline made from other records and names the command that remakes it | `7fc3222` |
| An experiment overwrites a file whenever it writes to a path a Snakemake rule declares as output | `03h_calibrate_weibull_model` and `04c_collect_weibull_predictions` (named; rules `calibrate_weibull`, `weibull_model_predictions`); beyond them `04_collect_continuum_model_predictions_julia` (three power-law prediction tables; the script cannot import on main) | each writes its own file under `results/experimental/` (`03h_…`, `04c_…`, `…_julia.csv`); `fig3_weibull` therefore now reads the pipeline's Weibull predictions | `7fc3222` |
| A run without a terminal waits for a sign-in nobody can give whenever the Earth Engine login is missing or expired | `soil_diskin.npp.initialize` (named), and the two other ways in: `soilgrids_utils.initialize_earth_engine` and the experiments' `site_inputs.fetch_npp` | all three go through `initialize`, which without a terminal raises at once, naming the README's sign-in command; at a terminal it still signs in | `7fc3222` |
| An experiment stops whenever a fit the pipeline keeps as `approximate_fit` misses its turnover by more than the experiment's exact-fit tolerance | `plot_lognormal_age_collapse`, `plot_median_mode_illustration` (both stopped in check j_izdaip on one loguniform fit, 4.7e-6 short); beyond them `plot_soft_cutoff_scan_rates` (its site's loguniform fit) and `age_moment_scaling_surface` (the NPP-scaling fits) | `pipeline_tables.check_fit_turnover`: a calibrated fit must still be exact, an approximate fit must reach the T its own table reports, any other status raises; each experiment prints the approximate fits it kept | `f543b7c` |

Experiments that by design require every fit to be calibrated were left as they are: `plot_sigma_vs_powerlaw_ratio`, `plot_site_rate_distributions`, `vegetation_lag_sensitivity`, and the three slow-tail experiments. If the real NPP leaves a frozen-fitter or kinetics fit approximate, these stop, and whether to admit approximate fits there is Yinon's call.

## Tests

Run on the Mac by name. "Before" is `8a2c62c` (for the approximate-fit tests, `7fc3222` with the new shared check copied in).

| File | After | Before |
|---|---|---|
| `tests/test_experiment_site_counts.py` | 17 passed | 10 failed (every member), 7 passed (controls: a table one record short is still refused; the count finder) |
| `tests/test_pipeline_tables.py` | 14 passed (2 of them the write-path tests) | the scan fails, naming 03h, 04c and the Julia collector |
| `tests/test_npp.py` | 12 passed (5 of them the login tests) | 3 members failed; 2 controls (valid login; a person at a terminal) passed |
| `tests/test_approximate_fits.py` | 11 passed | 3 members failed; 3 controls failed for want of the check (the old code checked nothing or raised another message); the unit control passed |

All touched suites together:

```
uv run --no-sync pytest tests/test_approximate_fits.py tests/test_experiment_site_counts.py tests/test_pipeline_tables.py tests/test_npp.py tests/test_soilgrids_utils.py tests/test_experimental_site_inputs.py tests/test_age_vs_radiocarbon_age.py tests/test_lognormal_constraint_plots.py tests/test_bulk_log_rate_shuffle.py tests/test_bulk_log_rate_moments.py tests/test_experiment_module_attributes.py tests/test_experiment_figure_paths.py tests/test_untracked_inputs.py -q -p no:cacheprovider
```

108 passed. The constraint-plot tests need the shuffle run's two input tables (gitignored), copied from October's `results/experimental/bulk_log_rate_shuffle_completed/`.

## Code-path checks on oort

Both checks ran on a git checkout of the branch (Python 3.11.18) in `/home/yinonmb/projects/soil_diskin_rerun27_codecheck_20261216`. They used a copy of the 15 December rehearsal tables (job `j_h2fohh`: 101 bulk records, 754 layers), whose NPP is a made-up 500 g C/m²/yr. They show that the code runs on 101 records, not that any number is right.

- `j_izdaip` (`7fc3222`): `20261016_rothman_results`, `plot_sigma_vs_powerlaw_ratio` and `plot_age_vs_radiocarbon_age` ran on 101 records and wrote the new names beside the old `_99_sites` files. `plot_median_mode_illustration` and `plot_lognormal_age_collapse` stopped on the approximate loguniform fit (row 64, 26.75°N 115.07°E, one of the new records), which led to the fourth class above.
- `j_1n6ad6` (`f543b7c`), exit 0: `plot_median_mode_illustration` and `plot_lognormal_age_collapse` ran on all 101 records and named the one approximate loguniform fit they kept. `npp_scaling_sensitivity` on October's 99-record kinetics baselines stopped with the named refusal and the command that remakes them; after `plot_lognormal_kinetics` and `plot_powerlaw_kinetics` remade them (101 bulk records, 635 layers), it ran (175 s), and `age_moment_scaling_surface` ran on its records. `03h` then `04c` (about 18 minutes) wrote `results/experimental/03h_weibull_model_optimization_results.csv` and `…/04c_weibull_model_predictions.csv`; the pipeline's two Weibull tables kept their MD5 sums.

## The run script

`0002-rerun-101-sites.sh STAGE`, in order: `mac-npp` (Yinon's Mac: a clean checkout in `~/soil_diskin_rerun_101`; the quiet login check; step 01; the two NPP queries one at a time; a printed cross-check against `data/balesdent_2018/modis_npp_5km_bulk.csv`; SHA-256 sums), `oort-setup` (the branch as a bundle on top of GitHub's `yinon-local-edits-20260629`), `copy` (step 01's and the NPP tables, plus October's two bare-fallow site products, made by an Earth Engine query and independent of the Balesdent table and the tail), `oort-inputs` (checksums; that the NPP query read exactly these step 01 tables; dates the copies; refuses a plan that would rerun step 01 or query Earth Engine), then the jobs `oort-step02`, `oort-pipeline` (`snakemake --cores 12 --rerun-triggers mtime --keep-going --omit-from figSX_calcs`) together with `oort-03g` (one core, hours), and `oort-experiments` (the frozen fitter, then 85 experiment runs one at a time in dependency order, each logged to `logs/experiments/`, a failure recorded and the run carried on; `--overwrite-figures` where October's committed figures are the ones being remade).

If the login check stops, Yinon signs in at a terminal with `uv run python -c "import ee; ee.Authenticate()"` and runs `mac-npp` again.

Not run by the script, each for a reason: `fig3_sasu`, `compare_sasu_fnew_methods`, `clm45_sasu_spinup`, `04_CLM45_model_predictions_sasu` (SASU inputs not in the repository); `fig3_weibull` (its gamma predictions came from the Julia collector, which cannot import on main), `04_collect_continuum_model_predictions_julia`, `04b_collect_experimental_model_predictions` (code main removed); `fig3_julia`, `04b_lognormal_predictions_fast_python`, `test_04b_python_port`, `test_python_ports` (Julia); `fig_13C` (`fig2_calcs.npz`); `fetch_site_env_data`, `bare_fallow_site_products` and the notebook `plot_lognormal_param_env_corr.ipynb` (Earth Engine); figures whose producer is unknown (0001).

## Unproven until the real run

Everything scientific: the real NPP, the turnover tables made from it, every fit and prediction, and every figure. Which fits come out approximate, and so whether the experiments that require calibrated fits run, depends on the real NPP. 03g, 03e, 03f and the shuffle were not run to the end here. The NPP cross-check is printed, not judged.

## Left open

- From 0001, still open: figure folders across roots and concurrent writers (the run avoids the concurrency by running experiments one at a time), calibration tables read through a symlink, the input-variability plots' labels.
- `plot_site_rate_distributions --site-row 0` and `plot_soft_cutoff_scan_rates` (row 0) plot whichever record is first in main's table.
- `soil_diskin/soilgrids_utils.py` uses an undefined `soc_values` (Avi's code; reported, not changed).
- `Snakefile.atmospheric`'s two download rules write the same files as main's, from the same URLs.
- `~/station/bin/on oort put` fails on the Mac (its openrsync lacks `--info=stats1`); the script pipes files through `on oort` instead.
