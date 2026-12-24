# 0008: Count the fits the bomb-peak fix left alone

Date: 2026-12-24. Branch: `yinonbaron/left-alone-count`, from `3513a5c` (`yinonbaron/old-checks`). Item 83.

## Goal

Note 0006 (item 67) made every power-law and lognormal fit take the broadest width that meets a record's turnover and Fm exactly. It left eight fits alone, and a jump of about 7e-4 in the 101-site run's computed Fm. Yinon chose to measure them first ("Measure first", 24 Dec) and then decide fit by fit whether to fix or leave each one.

This note counts, for each fit on its own inputs: how many inputs have two or more exact widths, how many saved fits took a narrower width than the broadest, and what fixing it would move. It changes no fit, table, figure or pipeline step.

## The class

**A fit goes wrong whenever its target is met at two exact widths and its own search ends on the narrower one.** The fits below search with a multi-start least squares, a simplex, a bounded one-dimensional minimum, or a coarse grid of sign changes. Nothing in them prefers the broader of two exact widths, or a coarse grid can miss both of a pair that lies inside one of its steps.

## How each fit is counted

At a fixed turnover each model has one free shape value, its width, which fixes the rest. An exact fit is a zero of Fm(width) − target. The counter finds every zero over the widths the fit's own bounds allow with the census's root finder (`powerlaw_twin_roots.all_roots`, item 67): Fm on a fine mesh, each extremum of the mesh refined by bounded Brent, and a root bracketed on every monotone piece whose ends straddle the target. So it finds a pair of roots inside one mesh step too.

Fm is counted on a smooth, accurate evaluation of the same model and atmosphere, never on a quadrature that jumps. Where a fit's own Fm is smooth (a fixed set of nodes), that is the fit's own Fm. Where the fit uses adaptive quadrature over ages (`calibration.exact_fm`, the turnover sensitivity's `quad`), the counter uses the model's Fm in closed form or on fixed nodes, and the jump is measured apart (row 3). A saved fit is matched to its nearest root. It **took a narrower width** when it is exact and its nearest root is not the broadest.

| Row | Fit (script) | Inputs | Width | Fm counted on | Saved output (oort) |
|---|---|---|---|---|---|
| 1 | Log-uniform, 101-site run (`03e_calibrate_loguniform_model.py`, Figure S8) | each record's central, q05 and q95 turnover | ln(k_max/k_min) in [1e-3, 5000], k_min in [1e-10, 1e4] | rate space: the log-uniform density against the atmosphere's exact Laplace response, its integral a cubic spline in ln k | `results/03_calibrate_models/loguniform_model_optimization_results.csv` |
| 2 | Turnover sensitivity (`06a_turnover_sensitivity.py`, Figure S4) | turnover × 0.5, 0.67, 1, 1.5, 2, for the central turnover and for the q05 and q95 turnover of the SoilGrids-backfilled records | ln(t_max/t_min) in (0, 60] (the simplex is unbounded) | the power law's exact sum over the atmosphere's steps (`PowerLawAtmosphere`, as in the census) | `results/06_sensitivity_analysis/powerlaw_turnover_sensitivity_results{,_q05,_q95}.csv` |
| 3 | The Fm jump | every saved power-law, Weibull and log-uniform fit of the 101-site run (three scenarios), and every general and soft-cutoff power-law fit | each model's own | as rows 1 and 2; Weibull and the general and soft-cutoff power laws on fixed Gauss–Legendre nodes over the atmosphere's steps | the run's `*_model_optimization_results.csv` and `*_alpha_sweep.csv` |
| 4 | Generalized lognormal scan (`generalized_lognormal_scan.py`) | each record × 20 shapes | its scale in [0.01, 32] | its own `AtmosphericResponse.fm` (192 fixed nodes) | `results/experimental/generalized_lognormal_scan/fits_and_predictions.csv` |
| 5 | Soft-cutoff (GIG) power law (`soft_cutoff_powerlaw.py`, `soft_cutoff_alpha_sweep.py`) | each record × its 2 exponents × 3 scenarios, and × the sweep's 19 exponents (central) | ln(1/(β ε)), within its bounds | its own `RateQuadrature.fm` (fixed log-rate grid) | `results/experimental/soft_cutoff_powerlaw/fits.csv`, `results/experimental/soft_cutoff_alpha_sweep_interior/fits_and_predictions.csv` |
| 6 | Power law, fixed shortest age (`03e_calibrate_generalized_powerlaw_model_fixed_tmin.py`) | each record × its 10 shortest ages | ln(t_max/t_min); the exponent α in (0, 1) then follows from the turnover | fixed Gauss–Legendre nodes | `results/03_calibrate_models/general_powerlaw_model_optimization_results_fixed_tmin_*.csv` |
| 7 | Log-uniform, experimental copy (`03g_calibrate_rate_distribution_models.py`) | each record's central turnover, and q05 and q95 for the backfilled records | ln(k_max/k_min) for log10 ratio in [4.3e-10, 300] | as row 1 | `results/03_calibrate_models/loguniform_rate_model_optimization_results.csv` |
| 8 | Hockey stick, log-rate shuffle (`bulk_log_rate_shuffle.py`) | every pair of a distinct turnover and a distinct Fm | the shape α in [0.08, 1]; the broadest is the smallest α | its own evaluator (fixed Gauss–Legendre nodes) | `results/experimental/bulk_log_rate_shuffle_completed/hockey_stick_pair_fits.csv` |
| 9 | Power law, shared α (`03f_…_shared_alpha.py`) | — | — | reasoning, and the saved table read | `results/03_calibrate_models/general_powerlaw_model_optimization_results_shared_alpha_fixed_tmin.csv` |

The pipeline's tables are item 27's 101-site run (`soil_diskin_rerun_101_20261216/repo/results`), which item 67's rerun reproduced byte for byte; the experiments' are the same run's `repo-exp/results`. Since that run (`1bfd1e6`), only `calibration.py` and `experimental/lognormal.py` changed among the code these fits use, so these are this branch's outputs.

Details by row:

- **Row 2** saves only the predicted new-carbon fraction, not the fit. The counter reruns the script's own simplex (its objective and both `minimize` calls, copied) to get each fit's width, and checks that it reproduces each saved prediction. It also measures the fit's looseness apart from twins: each simplex fit's Fm error under the model's exact Fm, and how far each plotted new-carbon fraction and each panel's KGE and RMSE would move if the run's exact power-law fit (`calibration.fit_observation` with `power_law_spec`) replaced the simplex fit.
- **Row 3** evaluates each saved fit's Fm on a smooth evaluation at its own parameters and, where the fit is approximate, looks for an exact width: the smooth roots over the fit's family, and the fit's own `exact_fm` on 2,001 widths across the nearest root. A fit **stalls beside a jump** when an exact width exists and `exact_fm` crosses the target only by a jump, at no width within the fit's tolerance. For the general and soft-cutoff power laws, whose label uses tolerance 1e-3, a **label flips** when the smooth Fm would label a saved fit otherwise than `exact_fm` did.
- **Row 4** searches 1,281 scales (20 times its 65), geometric over its range.
- **Row 5**: β is the fast timescale and ε the slow rate; at a fixed exponent the turnover fixes √(β/ε) for each z = 2√(β ε). The mesh covers the widths where its quadrature resolves the density (its own mass check), so the sweep's relaxed lower bound on β is covered where the fit could go.
- **Row 6**: the turnover is monotone in α at fixed t_min and t_max, so each width has at most one α in (0, 1). Its fit is a least-squares compromise with no exact tolerance; it is called exact here when both relative errors are below 1e-6.
- **Row 8** searches 2,301 values of α (step 0.0004, 25 times finer than its 121).
- **Row 9**: t_min is fixed at 1, and α is one value for all records. At that α the turnover rises strictly with t_max, so each record's turnover is met at one t_max at most, and its Fm is matched only by a compromise of the two residuals. There are never two exact widths to choose between. The check reads the saved table's errors.

## What fixing would move

For each fit that took a narrower width: its parameters at the broadest root, and the quantity it plots (the new-carbon fraction at the record's labelling duration, or the scan's score), against the saved values.

## Exit check

1. **Tests of the counter** (`tests/test_left_alone_count.py`): it finds both widths of item 67's pipeline twin (turnover 1 year, Fm 1.12: 4.44 and 7.46), both of a pair that lies inside one 0.25 step of the pipeline's width grid (a target just under Fm's peak, where that grid shows no sign change), and exactly one in a nearby single-root case (turnover 1 year, Fm 1.08). The smooth Fm evaluations agree with closed forms: the exponential (Weibull at shape 1) and the power law's exact sum, to 1e-9, and the log-uniform rate-space Fm with a tight age quadrature.
2. **Every count runs on oort, on the real inputs at full size**, from `docs/decisions/0008-left-alone-count.sh` at a named commit, with the job ids recorded below. The script exits non-zero when a row's own check fails (a saved fit it cannot match, or a row of the sensitivity it cannot reproduce).
3. **Stop and ask** if the oort run looks likely to take more than four hours in total.

## Runs

All on oort, from `docs/decisions/0008-left-alone-count.sh`, each in a fresh `git archive` of its commit with `uv sync --frozen`:

| Job | Commit | What | Outcome |
|---|---|---|---|
| `j_uy2clp` | `131654b` | smoke, 3 inputs a row, 8 cores | jump row failed (a column name), and a guard test that needs a git checkout; both fixed |
| `j_kqkxjw` | `9c9d06c` | smoke | jump row failed: functions passed to the pool under `python -m` (note 0006's class); fixed by passing names |
| `j_x6d3st` | `329438f` | jump row, its first 400 records (every power-law, Weibull and log-uniform fit) | exit 0 |
| `j_z6rezj` | `329438f` | every row at full size, 16 cores | exit 0, 51 min (sensitivity 2,194 s of it, on a machine loaded to 50 by other jobs); 16 counter tests passed first |

The full run's tables are in `docs/decisions/0008-tables/` (one `.csv` and `.json` a row, and the run's log), and `summary.json` there comes from `python docs/decisions/0008-summarize.py docs/decisions/0008-tables SITES`, SITES the run's `results/processed_balesdent_2018.csv`.

## Results

**No fit has an input with two exact widths, so no saved fit took a narrower width.** Each input has at most one exact width under the fit's own bounds; the inputs without one are fits that are compromises by design.

| Row | Fit | Inputs | With an exact width | With two or more | Took a narrower width | Time |
|---|---|---|---|---|---|---|
| 1 | Log-uniform, 101-site run | 123 | 123 | 0 | 0 | 13 s |
| 2 | Turnover sensitivity | 615 | 615 | 0 | 0 | 2,194 s |
| 3 | The Fm jump | 3,444 records (369 width fits, 3,075 labels) | 369 | 0 | 0 | 210 s |
| 4 | Generalized lognormal scan | 2,020 | 2,020 | 0 | 0 | 32 s |
| 5 | Soft-cutoff (GIG) power law | 2,165 | 2,165 | 0 | 0 | 141 s |
| 6 | Power law, fixed shortest age | 1,010 | 583 | 0 | 0 | 355 s |
| 7 | Log-uniform, experimental copy | 123 | 119 | 0 | 0 | 53 s |
| 8 | Hockey stick, log-rate shuffle | 9,801 | 9,801 | 0 | 0 | 78 s |
| 9 | Power law, shared α | 101 | — (one width each) | 0 | 0 | 1 s |

Row 8 has 9,801 inputs, not the 7,178 the item named: its table pairs 99 distinct turnovers with 99 distinct Fm values.

**Row 3, the jump.** Two of the 369 power-law, Weibull and log-uniform fits are approximate, and each has one exact width that the jump hides from its search:

- the power law at N078 (central; turnover 39.71 years, Fm 0.73735): saved width 11.037033, exact width 11.037082. Along the family, `exact_fm` jumps by 7.8e-4 where it crosses the target and comes no closer than 1.8e-5 on widths 1e-5 apart.
- the log-uniform at N022 (central; turnover 10.91 years, Fm 0.88920): saved width 243.481, exact width 243.363. `exact_fm` jumps by 1.5e-4 and comes no closer than 5.3e-5.

Neither is a twin. Of the 3,075 general and soft-cutoff power-law labels, none flips when the smooth Fm replaces `exact_fm` (their largest difference is 5.7e-4, inside their tolerance of 1e-3).

**Row 2, the turnover sensitivity: no twin, but the simplex stops short, and Figure S4 would change.** The counter's copy of the script's simplex reproduced all 615 saved predictions (363 bit for bit, the rest within 8.3e-17). Each simplex fit misses its Fm by a median of 1.9e-4, but by more than 1e-3 at 22 inputs, all at records N102 to N112 and mostly at the high-stock turnover and the longer factors, up to 0.24. The script's objective adds the squared Fm error to the squared turnover error in years. At a turnover of hundreds of years the simplex ends where the turnover is met and Fm is not: at N105 (high stock, twice the turnover) the objective is 0.0507 where it stops and 2.6e-8 at the exact fit, and its own quadrature agrees with the exact Fm there to 3e-4 (checked on the Mac at those parameters). The run's exact fit (`calibration.fit_observation`, `power_law_spec`) moves 17 plotted new-carbon fractions by more than 0.01, the most from 0.47 to 0.75 at N105 (high stock, twice the turnover). Figure S4's central panels with the exact fit in place of the simplex:

| Turnover | KGE saved | KGE exact | RMSE saved | RMSE exact | Largest move |
|---|---|---|---|---|---|
| × 0.5 | 0.4479 | 0.4480 | 0.1377 | 0.1377 | 2.1e-4 |
| × 0.67 | 0.5046 | 0.5047 | 0.1284 | 0.1284 | 2.2e-4 |
| × 1 | 0.5904 | 0.5918 | 0.1175 | 0.1171 | 0.016 |
| × 1.5 | 0.6774 | 0.6856 | 0.1117 | 0.1096 | 0.076 |
| × 2 | 0.7335 | 0.7507 | 0.1118 | 0.1077 | 0.118 |

At × 1 the exact fit's KGE, 0.5918033458832244, is the pipeline's power-law KGE to every digit, which checks the exact side. This is a supplement figure that would change. It is not fixed here; fitting Figure S4 exactly is a new item.

## The pipeline's Fm misses the model's Fm (outside this item)

The count found a larger effect than the jump. `calibration.exact_fm` integrates the age density against the step-shaped atmosphere by adaptive quadrature (`quad`, limit 2000, `epsabs` 1e-6). It does not split at the atmosphere's steps, so it is off by up to about 1e-4 and jumps between nearby widths. Every fit it calibrates meets the target under `exact_fm`, and misses it under the model's true Fm:

| Model | Calibrated fits | True Fm off by more than 1e-6 | Median | Largest | Largest new-carbon move to the exact width | Central KGE, saved → exact width |
|---|---|---|---|---|---|---|
| Power law | 122 | 122 | 1.5e-5 | 1.9e-5 | 2.2e-5 | 0.59180 → 0.59180 |
| Weibull | 123 | 123 | 1.6e-5 | 2.2e-5 | 3.2e-5 | 0.57715 → 0.57719 |
| Log-uniform | 122 | 122 | 1.0e-5 | 9.8e-5 | 1.1e-4 | −0.50988 → −0.50977 |

An independent check at record N053's log-uniform fit (checked on the Mac): `exact_fm` − target = −1.2e-14, while a rate-space quadrature gives −9.8431e-5, an age quadrature split at every atmospheric step −9.8531e-5, and the fixed nodes −9.8431e-5. Its power-law fit: `exact_fm` 1.1e-16 off, the power law's exact sum −1.414e-5.

**What it moves is small.** Moving each fit to its true exact width moves a plotted new-carbon fraction by at most 1.1e-4, and each model's central KGE in its fourth decimal at most. The class is every fit calibrated through `calibration.exact_fm` or an adaptive age quadrature of the same kind: the 101-site power law, Weibull and log-uniform, the general and soft-cutoff power laws, and the quadratures of the experimental `03e`, `03f` and `03g` scripts. This note reports it and changes nothing; whether to fix it is a new item.
