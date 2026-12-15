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
| `output/pdf/powerlaw_radiocarbon_derivation.pdf` | 476 KB | Its links point to `file:///Users/yinonmb/...`. Its source, `docs/notes/modeling/powerlaw_radiocarbon_derivation.md`, is committed and has no machine paths. |
| `notebooks/tracer_simulation_test copy.ipynb` | 287 KB | Its outputs carry `/Users/yinonmb/soil_diskin` paths. |

## Exit checks

| Step | Check | Result |
|---|---|---|
| Backup | archive on chemfarm holds every uncommitted file; sha256 equal on both sides | 576 of 576 files; `50026f66…a4cf` on both |
| Commit as is | `git status` shows only held-back files | done |
| Sort | every moved script compiles; doc links to moved figures resolve | done |
| Merge | pending | |
| Tests | pending | |
| Re-runs | pending | |
