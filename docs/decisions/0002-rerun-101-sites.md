# 0002: Ready the code for the pipeline re-run on main's 101 sites

Date: 2026-12-16. Branch: `yinonbaron/101-site-rerun-code`, from `8a2c62c` (`yinon-local-edits-20260629`).

## Goal

Yinon ruled "Follow main's 101" (2026-12-16) and "Yes, Avi's atmosphere" (2026-12-15). The pipeline is re-run on main's step 01, which keeps 101 bulk records (two land uses apart at two locations), with real Earth Engine NPP, and Yinon's experiments are run on its outputs. This note records the code changes made before that run, the checks behind them, and the run script `0002-rerun-101-sites.sh`. Nothing here is the re-run: no pipeline ran and Earth Engine was not queried.

## Changes, one class each

| Class | Members | Fix | Commit |
|---|---|---|---|
| An experiment fails or mislabels whenever the site count differs from a number written in its code | `20261016_rothman_results`, `plot_age_vs_radiocarbon_age`, `plot_lognormal_age_collapse`, `plot_sigma_vs_powerlaw_ratio`, `plot_median_mode_illustration`, `npp_scaling_sensitivity` (named); beyond them `bulk_log_rate_shuffle`, `plot_lognormal_constraint_slopes`, `plot_lognormal_constraint_isolines`, `plot_soft_cutoff_scan_rates`, `predict_lognormal_worldclim`, `predict_lognormal_worldclim_random`, and the docstrings of `binned_curve_rmse`, `fig3_sasu`, `fig_weibull_vs_others`, `fig3_weibull`, `clm45_sasu_spinup` | each counts its table: checks compare tables with each other and with the turnover table, labels print the count, new output names drop `_99_sites` (the old `_99_sites` files stay). `npp_scaling_sensitivity` refuses a kinetics baseline made from other records and names the command that remakes it | `7fc3222` |
| An experiment overwrites a file whenever it writes to a path a Snakemake rule declares as output | `03h_calibrate_weibull_model` and `04c_collect_weibull_predictions` (named; rules `calibrate_weibull` and `continuum_model_predictions`, which writes `weibull_model_predictions.csv`); beyond them `04_collect_continuum_model_predictions_julia` (three power-law prediction tables; the script cannot import on main) | 03h and 04c write their own files under `results/experimental/` (`03h_…`, `04c_…`); the Julia collector writes its three tables under new names (`…_julia.csv`) in `results/04_model_predictions/`, beside the pipeline's; `fig3_weibull` therefore now reads the pipeline's Weibull predictions | `7fc3222` |
| A run without a terminal waits for a sign-in nobody can give whenever the Earth Engine login is missing or expired | `soil_diskin.npp.initialize` (named), and the two other ways in: `soilgrids_utils.initialize_earth_engine` and the experiments' `site_inputs.fetch_npp` | all three go through `initialize`, which without a terminal raises at once, naming the README's sign-in command; at a terminal it still signs in | `7fc3222` |
| An experiment stops whenever a fit the pipeline keeps as `approximate_fit` misses its turnover by more than the experiment's exact-fit tolerance | `plot_lognormal_age_collapse`, `plot_median_mode_illustration` (both stopped in check j_izdaip on one loguniform fit, 4.7e-6 short); beyond them `plot_soft_cutoff_scan_rates` (its site's loguniform fit) and `age_moment_scaling_surface` (the NPP-scaling fits) | `pipeline_tables.check_fit_turnover`: a calibrated fit must still be exact, an approximate fit must reach the T its own table reports (since round 1: a table that reports no finite T for an approximate fit is refused; before, the check was skipped), any other status raises; each experiment prints the approximate fits it kept | `f543b7c`, round 1 |

Experiments that require calibrated lognormal fits were left as they are: every frozen-fitter fit in `plot_sigma_vs_powerlaw_ratio`, `plot_lognormal_age_collapse`, `plot_median_mode_illustration`, `plot_lognormal_constraint_slopes` and the three slow-tail experiments; the selected row's in `plot_site_rate_distributions`; the kinetics fits in `vegetation_lag_sensitivity`. Their other models' fits pass when valid, approximate ones included (`pipeline_tables` counts an approximate fit as valid). If the real NPP leaves a frozen-fitter or kinetics fit approximate, these stop, and whether to admit approximate fits there is Yinon's call.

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

- `j_izdaip` (`7fc3222`): `20261016_rothman_results`, `plot_sigma_vs_powerlaw_ratio` and `plot_age_vs_radiocarbon_age` ran on 101 records and wrote the new names beside the old `_99_sites` files. `plot_median_mode_illustration` and `plot_lognormal_age_collapse` stopped on the approximate loguniform fit of zero-based row 64 (26.75°N 115.07°E). That record is not new: it is October's row 62 (duration 19 years, total Fnew 0.27232298, stock 7.17242237), shifted by the two split pairs; the rehearsal's NPP was made up, so the approximate fit says nothing about a site. It led to the fourth class above.
- `j_1n6ad6` (`f543b7c`), exit 0: `plot_median_mode_illustration` and `plot_lognormal_age_collapse` ran on all 101 records and named the one approximate loguniform fit they kept. `npp_scaling_sensitivity` on October's 99-record kinetics baselines stopped with the named refusal and the command that remakes them; after `plot_lognormal_kinetics` and `plot_powerlaw_kinetics` remade them (101 bulk records; 635 layers, the same layer subset as October's, so the count alone does not tell the two apart), it ran (175 s), and `age_moment_scaling_surface` ran on its records. `03h` then `04c` (about 18 minutes) wrote `results/experimental/03h_weibull_model_optimization_results.csv` and `…/04c_weibull_model_predictions.csv`; the pipeline's two Weibull tables kept their MD5 sums.

## The run script

`0002-rerun-101-sites.sh STAGE`, in order: `mac-npp` (Yinon's Mac: a clean checkout in `~/soil_diskin_rerun_101`; the quiet login check; step 01; the two NPP queries one at a time; a printed cross-check against `data/balesdent_2018/modis_npp_5km_bulk.csv`; SHA-256 sums), `oort-setup` (the branch as a bundle on top of GitHub's `yinon-local-edits-20260629`, in `repo/`), `copy` (step 01's and the NPP tables, plus October's two bare-fallow site products, made by an Earth Engine query and independent of the Balesdent table and the tail), `oort-inputs` (checksums; each NPP table against its record's `table_sha256` and the step 01 tables it read; the agreed counts; dates the copies; refuses a plan that would rerun step 01 or query Earth Engine), then the jobs `oort-step02`, `oort-pipeline` (`snakemake --cores 12 --rerun-triggers mtime --keep-going --omit-from figSX_calcs`) together with `oort-03g` (one core, hours). Since round 1: `mac-israd-npp` (the ISRaD experiment's own NPP query on the Mac, after the same login check, into a cache with its checksum), `oort-experiments-setup` (the branch's current head in a checkout of its own, `repo-exp/`, beside `repo/`, which the running pipeline and 03g keep; the ISRaD cache copied there and checked), and `oort-experiments` (in `repo/`: a dry plan that must be empty, Avi's three data tests, then the depth power-law targets outside the default graph, whose plan must hold only their two rules; in `repo-exp/`, on a copy of `repo/`'s results and downloads: `python -m soil_diskin.experimental.experiment_run run`). The run's folder is fixed, `/home/yinonmb/projects/soil_diskin_rerun_101_20261216`, whatever the date.

The experiment schedule is `soil_diskin.experimental.experiment_run.STEPS`: 97 steps (the frozen fitter twice, 94 experiment commands, the atmospheric variants' Snakefile), each declaring the steps whose outputs it reads. Before any step it checks the cohort (101 bulk records at 74 places, 754 layers, 101-row turnover and fit tables) and the NPP tables against their records, and stops if either is wrong. Each step runs with every worker pool capped at 12 cores (`LOKY_MAX_CPU_COUNT`, `N_JOBS`, the scripts' own flags; BLAS one thread), so with 03g the run takes at most 13 of oort's cores once the pipeline has ended. A step whose producer failed or was skipped is skipped and the reason recorded; a step that exits nonzero, writes nothing, or reads a file under `results/` or `figures/` that neither this run's pipeline (a rule's output, not older than the run's inputs) nor an earlier step of this run made fails (its reads are recorded by `soil_diskin/experimental/trace_hook`); independent steps run on; the job exits 1 when anything failed or was skipped. Logs: `logs/experiments/<step>.log` and `summary.tsv`; `--overwrite-figures` where October's committed figures are the ones being remade.

If the login check stops, Yinon signs in at a terminal with `uv run python -c "import ee; ee.Authenticate()"` and runs `mac-npp` again.

Not run by the script, each for a reason: `fig3_rate_models_calcs` and `fig3_rate_models` (their Gamma, Gaussian-rate and log-uniform-rate predictions have no producer on main: the Julia collector cannot import and 03g writes parameter tables only; October's predictions are not substituted), `03b_lognormal_age_scan` (`03b_lognormal_calibration` writes the same three age scans on the same grid); `fig3_sasu`, `compare_sasu_fnew_methods`, `clm45_sasu_spinup`, `04_CLM45_model_predictions_sasu` (SASU inputs not in the repository); `fig3_weibull` (its gamma predictions came from the Julia collector, which cannot import on main), `04_collect_continuum_model_predictions_julia`, `04b_collect_experimental_model_predictions` (code main removed); `fig3_julia`, `04b_lognormal_predictions_fast_python`, `test_04b_python_port`, `test_python_ports` (Julia); `fig_13C` (`fig2_calcs.npz`); `fetch_site_env_data`, `bare_fallow_site_products` and the notebook `plot_lognormal_param_env_corr.ipynb` (Earth Engine); figures whose producer is unknown (0001).

Not remade, and so still October's in the final inventory: the two rate-model figures above; the `sigma_vs_powerlaw_{analytical_empirical,linearization,theory,tau_max}`, `site_kpk_distributions` and `sigma_vs_powerlaw_ratio_single_panel` figures (no producer); the soft-cutoff scan's unsuffixed and RMSE variants (`plot_soft_cutoff_scan_rates` makes only the KGE stem); the old `_99_sites` files. The run's report marks each so none is taken for a new result.

## Unproven until the real run

Everything scientific: the real NPP, the turnover tables made from it, every fit and prediction, and every figure. Which fits come out approximate, and so whether the experiments that require calibrated fits run, depends on the real NPP. 03g, 03e, 03f and the shuffle were not run to the end here. The NPP cross-check is printed, not judged.

## Left open

- From 0001, still open: figure folders across roots and concurrent writers (the run avoids the concurrency by running experiments one at a time), calibration tables read through a symlink, the input-variability plots' labels.
- `plot_site_rate_distributions --site-row 0` and `plot_soft_cutoff_scan_rates` (row 0) plot whichever record is first in main's table.
- `soil_diskin/soilgrids_utils.py` uses an undefined `soc_values` (Avi's code; reported, not changed).
- `Snakefile.atmospheric`'s two download rules write the same files as main's, from the same URLs.
- `~/station/bin/on oort put` fails on the Mac (its openrsync lacks `--info=stats1`); the script pipes files through `on oort` instead.

## Round 1 of review: the fixes

Review round 1 (`review-27-round1-findings.md`) found nine blocking faults, all in the experiment stage and its script. Each class, its fix and its test (red on `9074e74`, green after):

| # | Class: this fails whenever … | Fix | Test |
|---|---|---|---|
| 1 | an experiment identifies a bulk record by location and duration, and two land uses share them | `data_wrangling.BULK_RECORD_KEYS` (location, duration, land use), used by step 01; `rmse_by_land_use` takes each record's land use from the prediction tables, `fig4_stock_ratio` matches profiles to records by all four keys | `tests/test_bulk_record_identity.py`: both split pairs, same-use replicates, an unsplit record |
| 2 | a radiocarbon calculation goes through the Mathematica port's loader, which held the old tail | the port's `load_atm14c` holds main's tail by default; the original's (`tail="historical"`) only by name | `tests/test_lognormal_radiocarbon_tail.py`: a long-lived pool against main's atmosphere, the loader at every rate, a short-lived control |
| 3 | an experiment's NPP is not in a cache and the job machine has no login | `calibrate_lognormal_israd` reads only its cache and refuses a missing, altered or incomplete one; `--fetch-npp` (stage `mac-israd-npp`) makes it on the Mac | `tests/test_israd_npp_cache.py`, network closed |
| 4–8 | the stage runs a reader before its producer, reads what nothing in the run makes, leaves out a tracked variant, or reports success over a failure | the schedule and runner above: declared producers, the depth power-law targets before their readers, the two missing variants (`--log-density --log-y`, `--full-match`), the quintiles on the frozen fitter's table, the rate-model figures out, reads traced and checked, the cohort gate, a nonzero exit | `tests/test_experiment_run.py`: the schedule; a mock runner over all 97 steps from an empty folder, then with stale files and a failed producer; the cohort gate (101 passes, a self-consistent 99 is refused); the trace hook in a real process |
| 9 | a report infers counts, identity, ownership or acceptance from an unexpanded list, a row number or a summary | this note recounted from `STEPS` (a test holds it to the schedule's size), row 64 named as October's row 62, the rule and folder corrected, the calibrated-fit list read from the scripts, the approximate-fit check enforced | the same tests; `test_approximate_fits.py` |
| oort check | a gate or experiment dies on an input it should refuse in words | `check_inputs` names an NPP record that lacks `table_sha256` or `sources` (the rehearsal's stub record raised `KeyError`); `rmse_by_land_use` names a scale and land use left with no row to score (the rehearsal's all-NaN depth power law died in `np.concatenate`) | `test_an_npp_record_without_a_table_digest_is_refused_not_crashed_on`, `test_land_use_rmse_names_a_group_left_with_nothing_to_score` |

Also fixed: the residual written counts (`plot_median_mode_illustration`'s valid range, `fig4_new`'s and `plot_lognormal_constraint_slopes`' docstrings, the slopes subtitle and isolines legend now name the shuffle run's inputs; the count finder in `tests/test_experiment_site_counts.py` now catches each wording), and the duplicate age-scan writes.
