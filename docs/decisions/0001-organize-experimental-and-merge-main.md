# 0001: Sort experimental from primary work, and merge main into Yinon's branch

Date: 2026-12-15. Branch: `yinon-local-edits-20260629`.

## Goal

Yinon, 2026-12-15: "Yeah I think a good thing to do now is to try and organize all of the work that goes into the primary work. For that I think Avi also has some updates that I need to merge from the main branch into my branch. At the same time we have lots of work that is experimental and I want to put it in the experimental folder. I also want to link the figures that are created from the experimental folder into a subfolder in the figures directory that would be called experimental. I want to push all of these things into a separate branch that is not the main branch."

## The rule

- **Primary** is what the Snakemake pipeline runs or imports (`Snakefile`, its rules and the modules they load), the paper's numbered figures, and their tests.
- **Experimental** is every other script. It lives in `notebooks/experimental/`, and the figures it makes go to `figures/experimental/`.
- **Helper code used only by experiments** lives in `soil_diskin/experimental/`, so it stays importable and tested, apart from the package the pipeline uses.
- **Tests** stay in `tests/` whatever they test, so `uv run pytest tests/` runs them all.
- **Data** that a Snakemake rule downloads is never committed.

## Where each group went

| Group | Where |
|---|---|
| 30 analysis scripts in `notebooks/` that no rule runs, `20261016_rothman_results.py`, `Snakefile.atmospheric` | `notebooks/experimental/` |
| 4 scripts that Snakefile rules run (`depth_resolved_powerlaw`, `fig4b_powerlaw`, `fig4b_powerlaw_vegetation_age`, `plot_atmospheric_radiocarbon_comparison`) | stay in `notebooks/` |
| 328 figure files written by experimental scripts | `figures/experimental/` (subfolders kept) |
| Pipeline figures, numbered paper figures, hand-drawn graphics (`figure_*.svg`, `eppendorf_*`, `maize-*`, `layered_tree.svg`) | stay in `figures/` |
| `figure_3_v2.svg` | renamed `figure_S3_v2.svg` (identical bytes; 184693d's message says it is Fig. S3) |
| Modeling notes, two rendered PDFs | `docs/notes/`, `output/pdf/` |
| Experiment scripts that save a run folder under `results/experimental/` | tables stay there; figures go to `figures/experimental/<run>/` through a new `--figure-dir` option |

## Overlaps with Avi's main, and how each was settled

Main merged: `d7fe8ab` (origin/main on 2026-12-15). Where the two sides differ only in form, Avi's side was taken. Where they compute differently, Lead ruled (rulings 1-3).

**Lead's rulings**

1. **Soft-cutoff power law.** Both sides added a GIG rate model under the name `SoftCutoffPowerLawDisKin`. Avi's keeps the name in `soil_diskin/continuum_models.py`. Yinon's moves unchanged to `soil_diskin/experimental/soft_cutoff.py` as `GIGPowerLawDisKin(beta, epsilon, alpha)`. It is the same model at `t_min = beta`, `t_max = 1/epsilon`; `tests/test_soft_cutoff_powerlaw.py::test_matches_pipeline_soft_cutoff_at_mapped_parameters` checks that `s`, `cdfA`, `T` and `A` agree there to 1e-10.
2. **Lognormal.**
   - Main removed `soil_diskin/lognormal.py` and merged `LognormalDisKinFast` into `LognormalDisKin`. That class has exact rate-space radiocarbon and equals the old cached evaluator to 3e-16.
   - Yinon's module becomes the experiment-only `soil_diskin/experimental/lognormal.py`. It changes only where the merge forces it (`mean_R` → `tail_fm`).
   - The five `LognormalDisKinFast` calls now use `LognormalDisKin`.
   - Decision: the about 40 experiment files that import the experimental module are not ported to Avi's API. The experiments keep their own module, and this is not a follow-up.
   - On the same footing, and accepted by Lead, the old script 03b fitter is frozen in that module as `fit_observation(atm, fm_evaluator, turnover, fm)` and `calibrate_table(...)`. This is the same algorithm, bounds, starts, tolerances and output columns. Ten experiments and `tests/test_lognormal_calibration.py` call it. The pipeline fits with `soil_diskin.calibration.fit_observation(lognormal_spec(), ...)`.
3. **Fujisaki et al. (2026) tables.** Yinon's `data/fujisaki_2026/` is byte-identical to the archive that rule `download_fujisaki2026` fetches. The archive MD5 is `10d0ce57…cbf`; the files were checked on oort, all 7 MD5s equal. So `c_inputs_crop.csv` and `crop_allom.csv` were added to `FUJISAKI_FILES`, and the three bare-fallow scripts read `data/fujisaki2026/`. Yinon's copy stays uncommitted.

**Settled as form only (Avi's side taken)**

| File | Conflict | Settlement |
|---|---|---|
| `notebooks/02_get_turnover_14C.py`, `tests/test_02_get_turnover_14C.py` | Both fixed co-located sites' radiocarbon weights | Avi's script (f6b2459 has the same fix, tested by `test_rows_at_one_location_use_their_own_weights`); Yinon's test file removed as on main |
| `soil_diskin/radiocarbon_utils.py` | `AtmC14(mean_R)` against `AtmC14(tail_fm)`, `R()`, `laplace()` | Avi's whole file; Yinon's two helpers moved to `soil_diskin/experimental/radiocarbon.py` |
| `tests/test_radiocarbon_utils.py` | both added tests | Avi's file plus Yinon's `test_load_atm14c_reference_year_shifts_ages` |
| `notebooks/fig3.py` (was `fig4.py`) | Avi renamed it; Yinon added `metric_digits` | Avi's file plus Yinon's keyword-only `metric_digits=2` |
| `tests/test_soilgrids_layer_stocks.py` | Avi's version is the known failure he left in f4ceddd | Yinon's version, which passes against the unchanged soilgrids code |
| `notebooks/experimental/lognormal_recovery_experiment_multiroot.py` | figure paths on both sides | Avi's paths plus Yinon's one extra figure path |
| `soil_diskin/continuum_models.py` | ruling 1 | identical to main |
| `Snakefile` | both added rules | both kept; `notebooks/fig4.py` input renamed `fig3.py`; Fujisaki tables added (ruling 3) |
| `docs/notes/modeling/layered_lognormal_{design,usage}.md` | both edited | Avi's text in the conflicting paragraphs, Yinon's other edits kept |

**What the merge forced in Yinon's code**

- Imports repointed:
  - `soil_diskin.lognormal`, `generalized_lognormal` and `lognormal_quadrature` → `soil_diskin.experimental.*`;
  - `notebooks.fig4` → `notebooks.fig3`.
- Avi's API names:
  - `interp_r_14c=` → `atm=` (a constant atmosphere is `AtmC14([0], [1])`);
  - `.mean_R` → `.tail_fm`;
  - `GeneralPowerLawDisKin(..., beta=)` and `.beta` → `alpha`.
- Step 02 helpers the old script 02 held now live in `soil_diskin/experimental/site_inputs.py`:
  - `SHI_MD5`;
  - the old 10 km `fetch_npp`;
  - `sample_radiocarbon`, which returns two values as before.
  `depth_no_cutoff` and `bare_fallow_site_products` use them.
- `bulk_powerlaw_alpha_rmse` restates the 03c bounds and age grid that main moved into `soil_diskin.calibration`.
- `bulk_log_rate_shuffle` takes the atmosphere's knots from `default_atmosphere().ages`, because `INTERP_R_14C` is now `AtmC14.R` rather than an `interp1d`. It is the same step function.
- Numbers that move:
  - **The atmosphere beyond the record.** It is held at the last value, 1.5285, where it used to be held at `mean_R` = 1.359. `tests/test_ar_turnover_scaling.py`'s two references move by -5e-7. With the old tail they are reproduced to 3e-10.
  - **The old `LognormalDisKinFast` without an evaluator** used adaptive quadrature at rtol 1e-4. `LognormalDisKin` is exact.
- `tests/test_lognormal_calibration.py` now tests the frozen fitter. Its two pre-merge failures were in the old script 02's `prepare_turnover`, which main removed, so the layered test builds its table directly.

## Data committed on Lead's word

- `data/bare_fallow_literature/site_measurements.csv` (12.7 KB) is Yinon's hand compilation of site radiocarbon and stock measurements from the literature, with a source and link on each row. Five bare-fallow experiments read it.
- `data/balesdent_2018/modis_npp_5km_bulk.csv` (4 KB) holds MODIS NPP at the 74 bulk Balesdent sites. `npp_scaling_sensitivity` and `plot_raw_fnew_ols` read it.
  - No script in the repository writes it, and it has been untracked since it first appears in the work history (2026-12-10).
  - Its columns (`NPP`, `n_valid_pixels`, `valid_share`) and the scripts' description ("5 km native-pixel mean, MODIS MOD17A3HGF, 2001–2025") are what `soil_diskin/npp.py::fetch_modis_npp` writes. Avi introduced that function in f25741e ("Average NPP over a 5 km disk at native MODIS resolution", 2026-10-29).
  - So it most likely came from that query, run on the bulk sites before `02a_fetch_npp.py` wrote `results/02_npp/site_npp.csv`.

## Held back (not committed)

Third-party data that a Snakemake rule downloads stays uncommitted, as on main:

| Path | Size | Rule |
|---|---|---|
| `data/worldclim/` (19 tifs) | 50 MB | `download_worldclim` |
| `data/whittaker_biomes/biomes.csv` | 4.7 KB | `download_whittaker_biomes` |
| `data/balesdent_2018/balesdent_2018_raw.xlsx` | 1.2 MB | `download_balesdent_data` |
| `data/atmospheric_radiocarbon/hua_2022_monthly.xls` | 569 KB | `download_hua_2022_monthly` |
| `data/atmospheric_radiocarbon/graven_2017_supplement.zip` | 108 KB | `download_graven_2017` |
| `data/atmospheric_radiocarbon/hua_2022_summer.xls` | 78 KB | `download_hua_2022_summer`. This rule is new: the file is Hua et al. (2022) Tables S1a–c from the same publisher as the monthly file (supplement sup003). The URL serves the same bytes (SHA-256 `555ef1eb…2d`, checked on oort). No script reads it; `docs/notes/atmospheric_radiocarbon_comparison.md` uses it for verification. |
| `data/CLM5_global_simulation/{global_demo_in.nc, gcb_matrix_supp_data.zip, soildepth.mat}` | 154 MB, 12.9 MB, 829 B | `download_CLM45_conf` |
| `data/model_params/JSBACH/JSBACH_S3_{npp,pr,tas}.nc` | 286 MB each | `download_jsbach_data` |
| `data/fujisaki2026/` (7 files) | 1.3 MB | `download_fujisaki2026`; a copy of Yinon's tables, byte-identical to the archive |

Also held back, on Lead's word:

| Path | Size | Why |
|---|---|---|
| `data/fujisaki_2026/` (7 files) | 1.3 MB | Yinon's own copy of the Fujisaki tables. It is the same bytes as the archive and is kept, not deleted. |
| `output/pdf/powerlaw_radiocarbon_derivation.pdf` | 476 KB | Its links point to files on Yinon's Mac (absolute `file://` paths). Its source, `docs/notes/modeling/powerlaw_radiocarbon_derivation.md`, is committed and has no machine paths. |
| `notebooks/tracer_simulation_test copy.ipynb` | 287 KB | Its outputs carry absolute paths on Yinon's Mac. |

## Exit checks

| Step | Check | Result |
|---|---|---|
| Backup | archive on chemfarm holds every uncommitted file; sha256 equal on both sides | 576 of 576 files; `50026f66…a4cf` on both |
| Commit as is | `git status` shows only held-back files | done |
| Sort | every moved script compiles; doc links to moved figures resolve | done |
| Merge | `969cec3` has parents `2ba0883` and main `d7fe8ab`; every `soil_diskin`/`notebooks` import in `notebooks/`, `tests/` and `soil_diskin/` resolves (static check), except two files of Avi's that are broken the same way on main (`04_collect_continuum_model_predictions_julia.py`, `04b_collect_experimental_model_predictions.py`) and `notebooks/archive/` | done |
| Tests | `uv sync` (lock unchanged), then `uv run pytest tests/` on the Mac at `969cec3` | 310 passed, 4 failed, 7 skipped in 2 min 17 s. Before the merge (`2ba0883`): 172 passed, 3 failed, 5 skipped. The 4 failures: `test_wolfram_vs_python_lognormal` (no `wolframscript` on the Mac; failed before too). Also `test_processed_sites_link_to_the_layer_profiles` and both `test_warn_about_gap_filled_radiocarbon` cases. These three are Avi's tests, unchanged from main, and they read `results/` tables from October that lack `Identifier_1` and the step 02 radiocarbon-source columns. The step 01 test passes on a table made by main's step 01 from the raw workbook. |
| Snakemake | `uv run snakemake -n`; `snakemake --cores 1 -f figures/atmospheric_radiocarbon_comparison.png` | dry run plans 67 jobs, exit 0; the forced rule took 2.7 s and gave a byte-identical PNG, CSV and JSON (SVG and PDF differ only in date stamp and marker ids) |
| Re-runs | baseline copy of `results/experimental/` (193 files) outside the repo; six newest bare-fallow scripts re-run on the Mac; tolerance 1e-3 relative | largest change 1.8e-4 (`bare_fallow_pool_plus_inert_radiocarbon.csv`, an old pool's upper age bound); headline RMSEs unchanged at printed digits (FL collapse 0.037 fallow, 0.112 products; lognormal 0.036/0.028); figures differ by at most 426 pixels of one colour level. Shifts come from main's atmosphere tail (last value 1.5285 instead of mean 1.359). |
| Rothamsted selection | `rothamsted_model_selection.py` on oort, Python 3.11, from git checkouts of `2ba0883` (job `j_iqxq1t`) and `5836347` (job `j_xputz3`), same seed | ML fits move at most 0.00118 absolute (`z_turnover`, generalized power law, as measured, without turnover: −18.0274 → −18.0262); the largest relative move is 7.2%, on a near-zero `z_14C_1999` (power law + old pool, as measured, without 14C 1884: −0.00185 → −0.00172); −2 log L moves at most 1.1e-4 absolute (3.7e-6 relative); AIC and BIC ranks identical in all 90 cells. Posteriors: median shift 7.5e-4 against a median seed spread of 0.0196 (seed 1 against seed 2, pre-merge); 24 of 90 cells have a quantity moving over 10× the seed spread. Cause: main's atmosphere tail alone (see below). |
| Fresh-checkout imports | every script in `notebooks/experimental/` imported from a fresh clone on oort, module and file mode | at `f637061`: 95 ok, 13 data_missing, 2 import_error (removed APIs on main), 1 Earth Engine, the same in both modes; see "Imports" below |

### Rothamsted findings

- **The tail.** Main holds the atmosphere beyond the record at its last value, 1.5285; the branch's experiments used the mean of the last 50,000 rows, 1.359. The merged code with only that value set back (job `j_mmpx88`, a diagnostic patch, not committed) reproduced the pre-merge seed-1 output exactly, every fit and all 1,620 posterior quantities. The branch follows main. Asked whether the experiments should keep main's tail, Yinon answered on 2026-12-15: "Yes, Avi's atmosphere". The tail stays as main has it, and saved tables that a check compares against were remade with it (see "Review round 1" below). The Mathematica ports in `notebooks/experimental/lognormal_radiocarbon.py` and `.jl` still compute their own mean-of-the-last-50,000-rows tail, as the Mathematica script does; they were left as they are.
- **Two pools ("one pool + old pool").** As measured: AIC rank 3 of 9 (ΔAIC 0.62), BIC rank 3 (ΔBIC 0.14); best is power law + old pool. Coal-corrected: AIC rank 2 (ΔAIC 0.04, best lognormal + old pool), BIC rank 1. ML values unchanged by the merge (as measured τ 13.12 y, τ_old 7,361 y, share 0.567; coal-corrected 11.67 y, 1,531 y, 0.542). Hold-out coverage of this model unchanged, values move slightly (as measured, turnover held out: 23.12 [18.53, 30.25] → 23.19 [18.60, 30.73] y; coal-corrected identical); coal-corrected misses Fm 1884 and Fm 1999. Fourteen two-pool posterior quantities move over 3× the seed spread, e.g. as measured, all data, τ median 12.95 → 13.21 y. Across all nine models' 54 hold-outs, four coverage calls change (overlap test of `rothamsted_model_selection_report.py`): the generalized lognormal loses measured-turnover and coal-corrected-1884 coverage, the generalized power law gains coal-corrected-turnover coverage, and the lognormal gains measured-turnover coverage (upper bound 1.964 → 22.287 y against an observed lower bound of 15.575 y). No ranking changes.
- **The seed alone.** Pre-merge, seed 1 against seed 2, a 95% bound changes severalfold in loosely fitted cells: generalized power law, coal-corrected, without turnover, turnover upper bound 10.2 y against 90.5 y. The sampler (32 walkers, 900 steps) was not changed.
- **Yinon's 10 December output.** Not reproduced on oort; most likely a platform difference amplified by the sampler, the Mac not tried. Pre-merge fits come within 1.1e-5 of it, posteriors differ by up to 2.88. The same-platform 3.11 pair above is the before-and-after proof.
- **How the runs were made.** `j_rrqpt5`, `j_t8nixu`, `j_qhl815` and `j_mmpx88` ran from hand-packed copies on Python 3.12; their output is identical to the 3.11 git-checkout runs. An earlier hand-packed run, `j_dggzll`, failed with `ModuleNotFoundError: notebooks.03b_lognormal_calibration` because the copy left that file out (and `.python-version`). From then on every oort run came from a git checkout (a clone plus a bundle).

### Imports

Every script in `notebooks/experimental/` was imported in a fresh clone on oort, in two modes. Module mode is `import notebooks.experimental.X` from the root. File mode is what `python notebooks/experimental/X.py` sees: its own folder on the path, not the root. The checker is `import_check.py`; its outputs sit beside the clone on oort.

| Commit | Job | Module mode | File mode |
|---|---|---|---|
| `5836347` | `j_7jbp0i` | 93 ok, 11 data_missing, 6 import_error, 1 Earth Engine | not run |
| `4370485` | `j_o3mafp` | 95 ok, 12 data_missing, 3 import_error, 1 Earth Engine | 69 ok, 11 data_missing, 30 import_error, 1 Earth Engine |
| `f637061` | `j_v0awyx` | 95 ok, 13 data_missing, 2 import_error, 1 Earth Engine | identical to module mode (same TSV bytes) |

**Bare-name imports.** A script that imports `viz` or a sibling by bare name, or `notebooks` without the root on the path, works from only one folder. These are fixed in one place, not script by script. `pyproject.toml` now installs the `notebooks` package with `soil_diskin` (editable, through `uv sync`), so `notebooks` imports however a script is run. The seven bare imports in `notebooks/experimental/` became package imports, and the path inserts they relied on were removed (`f637061`). That includes Avi's `fig4_new.py`; `fig3_sasu.py`, `fig3_weibull.py`, `fig_weibull_vs_others.py`, `03h_calibrate_weibull_model.py` and `04c_collect_weibull_predictions.py` were also changed. `4370485` had already fixed `fig_13C.py` and the two `predict_lognormal_worldclim` scripts with per-script inserts; `f637061` removes those inserts too. Other experiments still carry their own repo-root inserts from before. These are now redundant and were left alone.

**Found and not fixed.** Two of Avi's scripts fail to import on main too, because main removed what they use: `04_collect_continuum_model_predictions_julia.py` (`GammaDisKin`) and `04b_collect_experimental_model_predictions.py` (`soil_diskin.continuum_models_experimental`).

**Missing inputs in a fresh clone** (the first file each script misses, and where it comes from):

| Script | Source |
|---|---|
| `rothamsted_model_selection`, `_report` | `data/fujisaki2026/soc.csv`: rule `download_fujisaki2026` |
| `03h_calibrate_weibull_model` | `results/all_sites_14C_turnover.csv`: rule `turnover_14C`, which needs `fetch_npp` (Earth Engine) |
| `fig4_new` | `lognormal_model_optimization_results.csv`: rule `run_lognormal_calibration_python` (Earth Engine upstream) |
| `fig_weibull_vs_others` | `weibull_model_predictions.csv`: rule `continuum_model_predictions` (Earth Engine upstream) |
| `04c_collect_weibull_predictions`, `fig4_stock_ratio` | `results/processed_balesdent_2018.csv`: rule `preprocess_balesdent`; after it, outputs that need Earth Engine |
| `fig3_weibull`, `fig3_julia`, `fig3_sasu` | `processed_balesdent_2018.csv`: rule `preprocess_balesdent`. After it, `gamma_model_predictions.csv` (only the import-broken `04_collect_continuum_model_predictions_julia` makes it), and for `fig3_julia` `fig3_calcs.csv`, for `fig3_sasu` `CASACNP`/`CORPSE`/`MIMICS.csv`, which no script makes. These exist only on Yinon's Mac. |
| `fig3_rate_models`, `fig3_rate_models_calcs` | as above, plus `gaussian_rate_model_predictions.csv` (only the import-broken `04b` makes it). This file is not on the Mac either. |
| `fig_13C` | `results/fig2_calcs.npz`: only the archived `notebooks/archive/fig2_calcs_old.py` writes it (not tried); on the Mac |

`fetch_site_env_data.py` stops at the Earth Engine login.


## Review round 1

Round 1 failed with eleven findings. Each was fixed as a class, in new commits from `de56428` to `93192f7`. The code fixes (1, 2–3, 5, 6–7, 9, 10) have a test that failed before the fix and passes after. Findings 4, 8 and 11 are checked by comparison, not by a test: remade tables against reruns, recomputed numbers against the raw outputs, and paths against the tree.

| Finding | Class | Where the fix sits | Check |
|---|---|---|---|
| 1. Depth power-law fit loses every layer | A step reads a column main renamed and fills it with NaN instead of failing | `fit_layers` in `notebooks/depth_resolved_powerlaw.py` reads `fm_obs` and raises on a missing required column; stock scenarios stay optional (`eebcb8c`, `15b70c0`) | on oort, main-format layers: 754 invalid before, 662 calibrated after; `tests/test_depth_resolved_powerlaw.py` feeds step 02c's real output |
| 2, 3. Experiments read old columns and file names | An experiment reads a pipeline output by main's old names | one reader, `soil_diskin/experimental/pipeline_tables.py`, through which every experiment reads every table (`62fb55d`, `a4a20ae`). It gives each quantity one name, the experiments' (`fm_obs` is read as `fm`), and refuses a table whose two names for one quantity disagree (round 2, `04ec725`); it names the rule to rerun for a pre-merge table, and names renamed or removed files. Only `soil_diskin.calibration`'s tables get calibration names (`591cdbb`); producers come from Snakemake's own rule table (`93192f7`) | `tests/test_pipeline_tables.py`, including a test that no experiment calls `pandas.read_csv` itself; the consumer check below. The reader covers CSV reads only: the Excel reads at `fig4_stock_ratio.py:33` and `rmse_by_land_use.py:34` and the `np.loadtxt` read of `CLM45_fnew.csv` at `plot_age_vs_radiocarbon_age.py:160` do not pass through it |
| 4. A baseline check fails under main's tail | A saved table that a check compares against, made with the old tail | the tables were remade with their own scripts (below) | each check passes under main's tail; with only the old tail patched back, each saved table is reproduced to 3e-14 |
| 5. HTTPS verification switched off | Global TLS state changed by a helper | the line is removed from `soil_diskin/experimental/site_inputs.py` (`de56428`) | `tests/test_experimental_site_inputs.py` |
| 6, 7. Runs overwrite each other's figures; figures land outside `figures/experimental` | A run's figure folder chosen apart from its table folder | `notebooks/experimental/figure_paths.py` derives it from the run folder and gives it the same emptiness check (`6f615db`) | `tests/test_experiment_figure_paths.py` |
| 8. Rothamsted numbers mislabelled | A number reported without saying absolute or relative | the note now gives both, as measured (`fcbff1a`) | recomputed from the 90 matched fit rows |
| 9. Tests need untracked inputs | A test reads an input that only a rule or a download makes | `tests/conftest.py`'s `require_inputs` skips and names the rule (`f56b46f`) | a fresh clone runs the suite with no failures from missing inputs; round 2 found three more members (an import-time data read, a test that assumed an unrun pipeline, matrix tests skipped for an input they do not use), fixed below |
| 10. Repeated reads in the bare-fallow scripts | The same file or curve recomputed per series | cached once per file and per year (`f56b46f`) | outputs byte-identical; `tests/test_bare_fallow_caching.py` counts reads |
| 11. Stale README paths, machine paths in this note | Text that names a path or API the merge changed | README and this note corrected (`f4568a4`) | paths checked against the tree |

Two more members of class 2–3 turned up in the consumer check and were fixed: `powerlaw_full_match_range` read an attribute the merge removed (`04c7c1b`; a test now checks every `module.attribute` one project module reads from another), and `depth_powerlaw_alpha_rmse` read pipeline tables through path constants from another module (`a4a20ae`).

### The atmosphere tail

Yinon chose main's tail on 2026-12-15 ("Yes, Avi's atmosphere"). Every experiment was run on oort on the Mac's real inputs, and each saved-table check that failed was rerun with only the old tail patched back, to separate the tail from other causes. These saved tables are the class; the tracked ones were remade:

| Saved table | Compared by | Remade |
|---|---|---|
| `figures/experimental/{lognormal,powerlaw_alpha1}_kinetics_{bulk,depth_resolved}.csv` | `npp_scaling_sensitivity.verify_baseline`, `vegetation_lag_sensitivity`, `depth_fnew_spearman`, `plot_powerlaw_exact_scaling` | `fcbff1a` |
| `figures/experimental/npp_scaling_sensitivity/records.csv` | `ar_turnover_scaling` (2e-7), `depth_paired_permutation`, `binned_kinetics_rmse`, `age_moment_scaling_surface` | `c62e803` |
| `figures/experimental/ar_turnover_scaling/surface.csv` | `ar_turnover_site_coverage` (1e-12) | `c62e803`, with its three variants |
| the tables derived from these: `fig4b_powerlaw_alpha1_5km`, `powerlaw_alpha1_exact_scaling_depth_resolved`, `vegetation_lag_sensitivity`, `depth_paired_permutation`, `binned_kinetics_rmse`, `age_moment_scaling` | later scripts | `fcbff1a`, `c62e803` |
| `figures/experimental/lognormal_constraint_slopes.*` | none | `c62e803` remade its centre under main's tail but kept old-tail fits for the scatter; `128c237` refits the scatter under main's tail (round 2, finding 3) |

Three members are untracked files in Yinon's `results/` and were not overwritten: the frozen fitter's `03b_lognormal_predictions_calcurve_python.csv` (checked by both slow-tail experiments; remade with `python -m soil_diskin.experimental.lognormal`, after which both pass), the depth power-law predictions (checked by `depth_powerlaw_alpha_rmse`; remade by rule `depth_resolved_powerlaw`, which needs step 02c and so Earth Engine), and the alpha-sweep scores in `results/experimental/generalized_powerlaw_alpha_sweep/` (on main-format outputs, made afresh, `plot_powerlaw_exact_scaling_optima` passes). The tables of six other scripts (`plot_bulk_log_rate_moments`, `plot_lognormal_parameters_climate`, `plot_layered_lognormal_parameters`, `plot_mu_worldclim_correlations`, `plot_site_turnover_overlay`, `fig4_bulk_layers`) differ from a rerun on the Mac's current `results/` by the same amount under either tail; they were made from an earlier state of those inputs and were left as they are.

### Experiments against main-format outputs

On oort, a checkout of `93192f7` was given main-format pipeline outputs (made by main's Snakemake rules with a constant stub NPP of 500 g C/m²/yr in place of Earth Engine) and every experiment was run (job `j_8mrfz6`). "Computing" means still running at the time limit: not proven to finish.

- The 62 experiments that the round-1 baseline (`j_opsxwe` at `e0f5e86`) ran, at 60 s each (the first two, `03b_lognormal_age_scan` and `04b_lognormal_predictions_fast_python`, at six times that): 18 ok, 24 stop for a named reason (23 a missing input, 1 a missing `julia` executable: `test_04b_python_port`), 11 computing, 9 errors (baseline: 9 ok, 31 named, 22 errors). Of the 22 baseline errors, 4 now run, 9 compute past their reads, 4 stop on a named input, 5 remain. No experiment that ran at the baseline fails now.
- A run at `04c7c1b` that logs each read (job `j_xdpgjp`) covered 13 scripts. Ten of them read main's `all_sites_14C_turnover.csv` (101 rows, `fm_obs` with its then `fm` alias) directly. The two slow-tail experiments read the frozen fitter's table instead, and `depth_no_cutoff` read the 754 layers. Of the 11 computing above, 9 read the bulk table directly (all but the two slow-tail experiments). Eight then finish, in the 88-script run below as well. `03f_calibrate_generalized_powerlaw_model_shared_alpha`, `03g_calibrate_rate_distribution_models` (about 9 minutes per site for its Gaussian model) and `03h_calibrate_weibull_model` (78 of 101 sites after 20 minutes) were still running: unproven.
- All 88 experiment scripts with a `__main__` guard (`03h` has none), at 900 s each: 41 ok, 39 named, 2 computing, 2 errors, 4 assertions; six fail loudly in all. Two of the named stops (`test_04b_python_port`, `test_python_ports`) are a missing `julia` executable, not a missing input. `bulk_powerlaw_alpha_rmse`, `depth_powerlaw_alpha_rmse`, `plot_powerlaw_exact_scaling_optima`, `powerlaw_full_match_range` and `plot_powerlaw_alpha_rmse`, run in that order, all exit 0.

The remaining failures, each loud:

| Experiment | Why | Since |
|---|---|---|
| `04_collect_continuum_model_predictions_julia`, `04b_collect_experimental_model_predictions` | use `GammaDisKin` and `soil_diskin.continuum_models_experimental`, which main removed | before the branch; fails on main too |
| `fetch_site_env_data` | needs an Earth Engine login | before the branch |
| `atmospheric_lognormal_variants` | `fit` needs `--source`; with `--source hua_2022` it stops on the held-back Hua 2022 file | before the branch (the check passes no source) |
| `20261016_rothman_results`, `plot_age_vs_radiocarbon_age`, `plot_lognormal_age_collapse`, `plot_sigma_vs_powerlaw_ratio` | assert exactly 99 bulk sites; main's step 01 keeps 101 | the merge (before, a missing file stopped them earlier) |
| `npp_scaling_sensitivity` | its baseline check compares 101 main-format sites with the 99-row kinetics tables | the merge; on the Mac's 99-site inputs it passes |

The 99-site checks are Yinon's science and were left as they are.

## Review round 2

Round 2 failed with eight findings. Each was fixed as a class, in commits from `04ec725` to `bcac3d5`. "Test" means a test that fails before the fix and passes after; "comparison" means the proof is a comparison, not a test.

| Finding | Class | Fix | Check |
|---|---|---|---|
| 1. A saved table holds two names for one quantity, and they disagree | A quantity read under two names | the reader keeps one name per quantity (`fm_obs` is read as `fm`; one name each for the calibration columns) and refuses a table whose two names disagree, naming what to rerun; experiments read the one name (`04ec725`) | test: step 02c's real output saved and read back gives each reader the extended Fm; a table with disagreeing names is refused. No saved table on the Mac holds disagreeing pairs |
| 2. A run's figures land in a folder another run uses | A figure path that drops what tells runs apart, or a shared figure file written without a check | `figure_dir_for` keeps the whole run path; `claim_figure_files` refuses figure files an earlier run made unless `--overwrite-figures` is passed; every script writing through the mapping claims its files (`1803b4b`) | test: a static test that each such script claims its files; two runs no longer share a folder; a rerun is refused and `--overwrite-figures` allows it; the atmospheric variants plot is guarded too |
| 3. A figure mixes the two atmosphere tails | A saved output made from fits under the old tail | the constraint-slopes figure refits its 99 pairs under main's tail and records the tail in its JSON (`128c237`); every other old-tail output is listed below and left as it is | comparison: under the old tail the refit reproduces the cached σ to 4.4e-16 and the old observed slope to 1.8e-15; under main's tail the observed slope moves from 3.979145 to 3.979141 (largest CSV change 5.3e-6) |
| 4. A test imports a module that reads data at import | A check that runs module bodies to read their names | the attribute check reads names from the modules' source (`3763a50`) | test: the check leaves `rothamsted_model_selection` and `fig3_julia` unimported |
| 5. A test assumes the pipeline has not run | A missing-file case read from the working tree | the case reads from a copy of the Snakefile in a temporary repository (`9b81e89`) | test: fails with a header-only file at the real path before, passes after |
| 6. Matrix tests skip for an input they do not use | A test gated on an input it does not read | CLM's matrix tests use tracked inputs (a tracked `soildepth.mat`, same SHA-256); the RC test drops an unused input; every other gate was checked to use its input (`24a399c`); CLM4.5's F-new tests read the same tracked `soildepth.mat` and skip only for `global_demo_in.nc`, which they use (`bcac3d5`) | test: in a fresh tree, the 3 matrix tests skipped before and pass after; with only `global_demo_in.nc` present, the 4 F-new tests skipped before and pass after |
| 7. The README's layered-recovery command fails | A command for code the branch removed | the README sends it to revision `4996c4e`, the last with the layered code, in its own worktree, and says the October soft-cutoff runs used 99 records while main's step 01 keeps 101 (`15e93f7`) | comparison: all three commands print `--help` at `4996c4e`; every other README command resolves at HEAD |
| 8. Counts and claims overstated | A number or claim not checked against its source | the counts above corrected: the probe's direct bulk reads, the six loud failures, the four Rothamsted coverage changes, which round-1 fixes have tests, and the reads the reader does not cover (`9af114f`) | comparison: each count recomputed from its source file |

`e0f5e86..d51aa36` holds 15 commits, the note's own commit among them.

### Atmosphere tail of each saved experimental output

Lead ruled on 2026-12-15 that the old-tail outputs are not remade in this round: Yinon is choosing between 99 and 101 sites, and either answer leads to a pipeline rerun that remakes the fits and these outputs. "Old" means made before the merge, under the mean-of-the-last-50,000-rows tail (1.359), or from fits made with it; "main" means made under main's last-value tail (1.5285). The fits in Yinon's `results/03_calibrate_models/` are from June to 29 October, before the merge, so old; the frozen fitter's `03b_lognormal_predictions_calcurve_python.csv` was remade under main's tail on 2026-12-15, after every old output below was made.

How this was made: each output stem under `figures/experimental/` was matched to the scripts that write it, the commit that last changed its content, whether the script reads the atmosphere, and which fits it reads (a static scan, then read by hand where unclear). No file under `results/experimental/` is tracked. The scan matched names literally, so names a script builds at run time were then traced by hand (review round 3), and one figure embedded in a note was added. The largest change is given where it was measured. "Unknown" means the producer or the tail could not be established.

**Main's tail, consistent:** the four kinetics tables and `fig4b_powerlaw_alpha1_5km` (`fcbff1a`; these fit themselves); `npp_scaling_sensitivity`, `ar_turnover_scaling`, `binned_kinetics_rmse`, `age_moment_scaling`, `depth_paired_permutation`, `powerlaw_alpha1_exact_scaling_depth_resolved`, `vegetation_lag_sensitivity` (`c62e803`); `lognormal_constraint_slopes` (`128c237`).

Every entry below is old, and each is **remade in the pipeline re-run that follows Yinon's answer on 99 or 101 sites**.

| Output | Fits it reads | Largest change, where known |
|---|---|---|
| `sigma_vs_powerlaw_ratio_99_sites` | lognormal (frozen fitter), power law α=1 | refitting its 99 lognormal pairs under main's tail moves σ by up to 3.9e-6 |
| `bulk_log_rate_moments` (+ `_correlations`) | lognormal, power law α=1, Weibull | the same refit: up to 3.9e-6 in σ |
| `age_vs_radiocarbon_age_99_sites` (+ `_fits`) | lognormal, power law α=1, general power law (α=e^−γ and e^−γ/2), Weibull, `CLM45_fnew` | the same refit: up to 3.9e-6 in σ; the other models not measured |
| `lognormal_age_collapse/` | lognormal, its predictions, power law and log-uniform fits and predictions | the same refit: up to 3.9e-6 in σ; the other models not measured |
| `bare_fallow_*` (all but `bare_fallow_log_time`, which uses no radiocarbon) | fit themselves | rerun on the Mac: 1.8e-4 relative at most (`bare_fallow_pool_plus_inert_radiocarbon.csv`); headline RMSEs unchanged |
| `rothamsted_*` | fit themselves | rerun on oort: fits move at most 0.00118 absolute, −2 log L at most 1.1e-4, no rank changes; 24 of 90 cells move over 10× the seed spread; four of 54 hold-out coverage calls change |
| `fig4a_lognormal_fm_sensitivity` (+ `_01`), `fig4_atmospheric_forcing`, `lognormal_recovery_*multiroot*` | fit themselves (the recovery runs start from the cached lognormal fits) | not measured |
| `lognormal_constraint_isolines` | the shuffle run's own lognormal fits (`results/experimental/bulk_log_rate_shuffle_completed/original_refits.csv`) | not measured |
| `rothamsted_site_calibration_turnover10` (`rothamsted_site_calibration.py --turnover 10`) | fits itself | not measured |
| `{bulk,layered}_lognormal_parameters_climate` (`plot_lognormal_parameters_climate.py`, 8 files) and `{bulk,layered}_mu_worldclim_scatter` (`plot_mu_worldclim_correlations.py`, 6 files) | the frozen fitter's lognormal fits, `figS2_calcs` | not measured |
| `lognormal_param_env_corr_*` (the notebook `plot_lognormal_param_env_corr.ipynb`) | `03b_lognormal_predictions_calcurve.csv` (the pre-merge 03b output), `site_env_covariates.csv` | not measured |
| `docs/notes/modeling/figures/sigma_vs_powerlaw_ratio_single_panel.png` (in `powerlaw_radiocarbon_derivation.md`; producer unknown) | the 99 old-tail site fits: its regression, 0.4669 per decade and 0.5354, is what `sigma_vs_powerlaw_ratio_99_sites.csv` gives | not measured |
| `median_mode`, `site_soft_cutoff_alpha_scan_rates_*`, `site_*rate_distributions_*`, `age_distributions_fnew_quintiles*`, `20261016_rothman_bulk_fnew`, `layered_lognormal_*`, `mu_worldclim_*`, `site_turnover_temperature_overlay`, `worldclim_prediction*` | the cached pipeline fits and predictions (lognormal, power law, log-uniform, Weibull, the alpha sweep, `figS2_calcs`) | not measured |

The 101-site remakes were committed by decision note 0005 (item 68). Where a name carried the count or the row, the remake replaced it: `sigma_vs_powerlaw_ratio_99_sites` is now `sigma_vs_powerlaw_ratio`, `age_vs_radiocarbon_age_99_sites` (+ `_fits`) is now `age_vs_radiocarbon_age` (+ `_fits`), and the row-named `site_*rate_distributions_0*`, `site_soft_cutoff_alpha_scan_rates_0_kge*` and `median_mode/*_record_{3,8,54}` are now named by site_id or by the records the median-mode figure picks on 101 rows.
| `fig3_sasu`, `fig3_weibull`, `fig_weibull_vs_others`, `rmse_by_land_use`, `fig4_bulk_layers*`, `fig_13C` | step 04 predictions, `fig2_calcs` | not measured |
| `generalized_powerlaw_alpha_rmse*`, `generalized_powerlaw_exact_scaling_optima` | the alpha-sweep scores in `results/experimental/generalized_powerlaw_alpha_sweep/` | not measured |
| `depth_fnew_spearman` | the kinetics tables as they were before `fcbff1a` | not measured |
| producer unknown (no code in the repository or its history names them): `sigma_vs_powerlaw_{analytical_empirical,linearization,theory,tau_max}*`, `site_kpk_distributions_*`, `powerlaw_radiocarbon_log_age` | unknown | unknown; tail unknown; no script here can remake them |

The tail does not touch these, because no atmospheric record enters them: `bare_fallow_log_time` and `raw_fnew_ols*` (no radiocarbon); `matched_century_perturbation` (a constant fraction modern with radioactive decay); `fig3_clm45_normalization` (observed new-carbon fractions and the two CLM4.5 predictions; its companion `fig3_sasu` does use fits, above).

## Review round 3

Round 3 was the tier's last review. What normal use meets, and what the round-2 fixes broke or left, was patched; the rest is put off below.

| Finding | Fix | Proof |
|---|---|---|
| 2. The slopes fix broke the isolines plot, which imported the same path constant | the slopes plot reads its own `INPUTS`; the isolines plot reads the shuffle run's fits again (`7f71c7b`) | test: both plots drawn from a copy of the shuffle run; the isolines PNG matches the committed one byte for byte |
| 3. The reader compared `model_T` with `modeled_tau` but not with `modeled_T`, which an earlier reader also wrote | every name of each calibration quantity, in each scenario, is compared; a disagreement is refused; one name is kept; 03e's own `modeled_T` is untouched (`861e8c9`) | test: the reviewer's saved-table fixture is refused |
| 4. The README's archival layered commands failed at their first data handoff | the README describes that code as archived at `4996c4e` and not supported on this branch (`6279d81`) | reading |
| 5. The documented direct atmospheric-variants plot stopped on the committed figure | the command passes `--overwrite-figures`, as the Snakefile does, and a second example writes to its own folder (`0048f5b`) | both run in a scratch archive |
| 6. The provenance list missed a note figure and misnamed producers | corrected above: producers of the run-time names, the note's single-panel figure, the isolines plot's input, "unknown" where unknown | the reviewer's checks, rerun |
| 7. The slopes subtitle said "same fits" | it says the same 99 inputs, refit under main's atmosphere; figure rebuilt (`b03f9e5`) | the slopes test compares the rebuilt figure |
| 8. One of the 62-run's named stops is a missing `julia`, not an input | corrected above | `consumers_final2.tsv` |

### Open items

These go into the pipeline re-run deliverable.

- **Figure folders across roots and at the same time** (round 3, finding 1). `figure_dir_for` maps a run under `results/experimental/X`, `results/X` and `X` to the same `figures/experimental/X`, and `claim_figure_files` checks existence without reserving the files, so two runs writing at once both pass the check. Preserve the source root in the folder name and reserve files atomically; test overlapping writers. `figure_paths.py` was not changed in round 3.
- **Calibration tables read through a symlink.** The reader resolves a path before asking Snakemake for its producer, so a linked table outside the repository loses its rule and its calibration names (`plot_sigma_vs_powerlaw_ratio` then fails on `params_valid`).
- **Input-variability plots.** The top-edge turnover labels of the two six-site plots touch the frame.
