# 0008: Count the fits the bomb-peak fix left alone

Date: 2026-12-24. Branch: `yinonbaron/left-alone-count`, from `3513a5c` (`yinonbaron/old-checks`). Item 83.

## Goal

Note 0006 (item 67) made every power-law and lognormal fit take the broadest width that meets a record's turnover and Fm exactly. It left eight fits alone, and a jump of about 7e-4 in the 101-site run's computed Fm. Yinon chose to measure them first ("Measure first", 24 Dec) and then decide fit by fit whether to fix or leave each one.

This note counts, for each fit on its own inputs: how many inputs have two or more exact widths, how many saved fits took a narrower width than the broadest, and what fixing it would move. It changes no fit, table, figure or pipeline step.

## The class

**A fit goes wrong whenever its target is met at two exact widths and its own search ends on the narrower one.** The fits below search with a multi-start least squares, a simplex, a bounded one-dimensional minimum, or a coarse grid of sign changes. Nothing in them prefers the broader of two exact widths, or a coarse grid can miss both of a pair that lies inside one of its steps.

## How each fit is counted

At a fixed turnover each model has one free shape value, its width, which fixes the rest. An exact fit is a zero of Fm(width) − target. The counter finds every zero over the widths the fit's own bounds allow with the census's root finder (`powerlaw_twin_roots.all_roots`, item 67): Fm on a fine mesh, each extremum of the mesh refined by bounded Brent, and a root bracketed on every monotone piece whose ends straddle the target. So it finds a pair of roots inside one mesh step too.

**Where the search ends, and its resolution.** A width outside a fit's bounds, or one where its Fm cannot be evaluated, is not allowed. Where a run of allowed mesh samples meets one that is not, the counter bisects to the allowed set's real end, to within a relative 1e-12 of its one-sided limit (inside it, because `all_roots` solves a piece spanning a decade in log width, and exp(log(end)) can round one double past the end), and searches the piece between the last allowed sample and that end in eight steps, so a root there counts, and so does a run of a single allowed sample. An allowed stretch that holds no mesh sample at all is not seen. Two roots closer than a relative 1e-6 are counted as one (at turnover 1 year and Fm 1e-14 below its peak, the two roots 5.834302904643622 and 5.834305440546754 count as one; at 1e-7 below, 0.008 apart, both count). Two roots inside one mesh step count only where the mesh's values turn inside that step or next to it, as in the census (`all_roots`): the mesh is fine, but it is no proof that no narrower pair exists.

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

The saved fits compared are item 27's 101-site run, taken as the saved baseline: the pipeline's tables in `soil_diskin_rerun_101_20261216/repo/results` and the experiments' in the same run's `repo-exp/results`. Since that run's commit (`1bfd1e6`), the code these fits use has changed in `soil_diskin/calibration.py`, `exact_width.py`, `powerlaw_calibration.py`, `compartmental_models.py` and `experimental/lognormal.py` (item 67's broadest-width fix among them). This note compares the counts with those saved tables; it does not check that this branch would write the same tables, byte for byte or otherwise.

Details by row:

- **Row 2** saves only the predicted new-carbon fraction, not the fit. The counter reruns the script's own simplex (its objective and both `minimize` calls, copied) to get each fit's width, and checks that it reproduces each saved prediction. It records the simplex's own status at each fit (its success flag, evaluations, iterations and message). It also measures the fit's looseness apart from twins: each simplex fit's Fm error under the model's exact Fm, and how far each plotted new-carbon fraction and each panel's KGE and RMSE would move if **the pipeline's fit** (`calibration.fit_observation` with `power_law_spec`, which marks each fit calibrated or approximate) replaced the simplex fit. Each moved prediction is named by its turnover scenario. Figure S4 (`figS4.py`) draws the central predictions as markers; the q05 and q95 predictions set the error bars, but a drawn cap need not be one of them (note 0009).
- **Row 3** evaluates each saved fit's Fm on a smooth evaluation at its own parameters and looks for an exact width: the smooth roots over the fit's family. Every power-law, Weibull and log-uniform fit, calibrated or approximate, is then scanned on the pipeline's own `exact_fm` at 2,001 widths across its nearest smooth root (and the saved width). Each sign change of `exact_fm` − target between neighbouring widths is bisected on `exact_fm` itself (to two widths a double apart, or 60 halvings), and its residual is the smaller |`exact_fm` − target| at the two: a crossing **meets the target** when that residual is within the pipeline's tolerance (1e-6), and **jumps over it** otherwise. The scan's crossings are reported apart from the smooth model's roots. A fit **stalls beside a jump** when an exact width exists and `exact_fm` crosses the target only by a jump, at no width within the fit's tolerance. For the general and soft-cutoff power laws, whose label uses tolerance 1e-3, a **label flips** when the smooth Fm would label a saved fit otherwise than `exact_fm` did.
- **Row 4** searches 1,281 scales (20 times its 65), geometric over its range.
- **Row 5**: β is the fast timescale and ε the slow rate; at a fixed exponent the turnover fixes √(β/ε) for each z = 2√(β ε). The mesh covers the widths where its quadrature resolves the density (its own mass check), so the sweep's relaxed lower bound on β is covered where the fit could go.
- **Row 6**: the turnover is monotone in α at fixed t_min and t_max, so each width has at most one α in (0, 1). Its fit is a least-squares compromise with no exact tolerance; it is called exact here when both relative errors are below 1e-6.
- **Row 8** searches 2,301 values of α (step 0.0004 against its own 121 values' 0.00767: 2,300/120, about 19 times finer).
- **Row 9**: t_min is fixed at 1, and α is one value for all records. At that α the turnover rises strictly with t_max, so each record's turnover is met at one t_max at most, and its Fm is matched only by a compromise of the two residuals. There are never two exact widths to choose between. The check reads the saved table's errors.

## What fixing would move

For each fit that took a narrower width: its parameters at the broadest root, and the quantity it plots (the new-carbon fraction at the record's labelling duration, or the scan's score), against the saved values.

## Exit check

1. **Tests of the counter** (`tests/test_left_alone_count.py`): it finds both widths of item 67's pipeline twin (turnover 1 year, Fm 1.12: 4.44 and 7.46), both of a pair that lies inside one 0.25 step of the pipeline's width grid (a target just under Fm's peak, where that grid shows no sign change), and exactly one in a nearby single-root case (turnover 1 year, Fm 1.08). The smooth Fm evaluations agree with closed forms: the exponential (Weibull at shape 1) and the power law's exact sum, to 1e-9, and the log-uniform rate-space Fm with a tight age quadrature.
   After the review (task_6773df77d390), tests of where the search ends, each red at `6d721f0` and green after: a root between the last allowed sample and the upper end, one between the lower end and the first allowed sample, a second root near a bound, a run of a single allowed sample, and a control whose second root lies outside the bound (one root, both before and after); the review's case (fixed shortest age 1.291549665014884, turnover 12.9077955683723, Fm 0.8791602508255012: one width, 10.570925866746075); and the log-uniform at a k_min bound (a second width, a width just above the lower end, and a control), against widths found apart by Brent's method. A test of the scan tells a crossing that meets the target from one that jumps over it, and a test finds a root just inside the end of a piece that `all_roots` solves in log width (red at `b2f02e6` with the brentq NaN error the GIG row hit on oort).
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
| `j_xxhrk7` | `34e8156` | after the review: smoke, 3 inputs a row | jump row failed: a `--limit` run stops before the label rows; guarded (`b2f02e6`) |
| `j_mbcbwi` | `b2f02e6` | smoke, jump row | exit 0 |
| `j_gxgrvi`, `j_muq1h2` | `b2f02e6` | full run (jump; every other row) | cancelled: the GIG row hit a NaN in brentq one double past an allowed set's end (fixed in `0a9a2f5`, below) |
| `j_nd5ta8` | `0a9a2f5` | tests and every row but the jump, 9 cores | exit 0, 27 counter tests passed first; 90 min, sensitivity 4,247 s of it (oort loaded to 30–57) |
| `j_vcg6t8` | `0a9a2f5` | the jump row with its full scan, 13 cores | exit 0, 8,563 s |

The tables in `docs/decisions/0008-tables/` are now the `0a9a2f5` run's (`j_nd5ta8`, `j_vcg6t8`). The first full run's (`j_z6rezj`) are in git at `6d721f0`; `python docs/decisions/0008-compare.py OLD NEW` compares the two, row by row, into `compare.json`. The full run's tables are in `docs/decisions/0008-tables/` (one `.csv` and `.json` a row, and the run's log), and `summary.json` there comes from `python docs/decisions/0008-summarize.py docs/decisions/0008-tables SITES`, SITES the run's `results/processed_balesdent_2018.csv`.

## Results

**No fit has an input with two exact widths, so no saved fit took a narrower width.** Each input has at most one exact width under the fit's own bounds; the inputs without one are fits that are compromises by design.

The first full run (`j_z6rezj`, `329438f`) searched only between allowed mesh samples, so a root between the last allowed sample and the end of the allowed widths was lost (the review's finding). The rerun at `0a9a2f5` searches to each allowed set's real end. Before is `j_z6rezj`, after is `j_nd5ta8` and `j_vcg6t8`; times are the rerun's.

| Row | Fit | Inputs | With an exact width, before → after | With two or more, before → after | Took a narrower width, before → after | Time |
|---|---|---|---|---|---|---|
| 1 | Log-uniform, 101-site run | 123 | 123 → 123 | 0 → 0 | 0 → 0 | 12 s |
| 2 | Turnover sensitivity | 615 | 615 → 615 | 0 → 0 | 0 → 0 | 4,247 s |
| 3 | The Fm jump | 3,444 records (369 width fits searched, 3,075 labels checked at their saved parameters) | 369 → 369 | 0 → 0 | 0 → 0 | 8,563 s (with the full scan) |
| 4 | Generalized lognormal scan | 2,020 | 2,020 → 2,020 | 0 → 0 | 0 → 0 | 58 s |
| 5 | Soft-cutoff (GIG) power law | 2,165 | 2,165 → 2,165 | 0 → 0 | 0 → 0 | 280 s |
| 6 | Power law, fixed shortest age | 1,010 | 583 → **584** | 0 → 0 | 0 → 0 | 558 s |
| 7 | Log-uniform, experimental copy | 123 | 119 → 119 | 0 → 0 | 0 → 0 | 97 s |
| 8 | Hockey stick, log-rate shuffle | 9,801 | 9,801 → 9,801 | 0 → 0 | 0 → 0 | 113 s |
| 9 | Power law, shared α | 101 | — (one width each) | 0 → 0 | 0 → 0 | 1 s |

The one input that changed is the review's: row 6, the table at shortest age 1.29 (row 99; turnover 12.9077955683723, Fm 0.8791602508255012), now has one exact width, 10.570925866746054, between the last mesh sample and the end of α's range. Its saved fit is a compromise with no exact tolerance and is not matched to it. Every other root in every row is unchanged, to 8.9e-14. The counts in the rows are of different kinds (searches of one input, scans of one saved fit, labels checked at saved parameters, cases reasoned) and are not added up.

Row 8 has 9,801 inputs, not the 7,178 the item named: its table pairs 99 distinct turnovers with 99 distinct Fm values.

**Row 3, the jump.** Two of the 369 power-law, Weibull and log-uniform fits are approximate, and each has one exact width that the jump hides from its search:

- the power law at N078 (central; turnover 39.71 years, Fm 0.73735): saved width 11.037033, exact width 11.037082. Along the family, `exact_fm` jumps by 7.8e-4 where it crosses the target and comes no closer than 1.8e-5 on widths 1e-5 apart.
- the log-uniform at N022 (central; turnover 10.91 years, Fm 0.88920): saved width 243.481, exact width 243.363. `exact_fm` jumps by 1.5e-4 and comes no closer than 5.3e-5.

Neither is a twin. At N078 the scan's one crossing is a jump of 7.8e-4 whose residual, bisected on `exact_fm`, is 9.1e-5; at N022 a jump of 1.5e-4 with residual 5.3e-5.

**Every fit scanned on the pipeline's Fm.** All 369 power-law, Weibull and log-uniform fits, calibrated and approximate, were scanned on `exact_fm` across their nearest smooth root (`j_vcg6t8`). Each has exactly one smooth root in its window. The crossings of the stepped `exact_fm`, apart from those roots:

| Model | Fits scanned | Crossings | Meet the target (residual ≤ 1e-6) | Jump over it | Largest residual where it meets | Smallest residual where it jumps | Fits with more crossings than smooth roots |
|---|---|---|---|---|---|---|---|
| Power law | 123 | 123 | 122 | 1 (N078) | 3.4e-15 | 9.1e-5 | 0 |
| Weibull | 123 | 127 | 123 | 4 | 6.7e-16 | 2.7e-3 | 2 (N008, N013) |
| Log-uniform | 123 | 129 | 123 | 6 | 9.2e-14 | 5.3e-5 | 3 (N095, N094, N079) |

At the five fits with extra crossings, all central, `exact_fm` steps across the target and back near the root. At four of them both extra crossings are jumps (residuals 7.1e-5 to 3.0e-3) and the fit sits at its one crossing that meets the target. At the log-uniform N095 the pipeline's Fm meets the target at a second width, 501.299, besides the saved 500.504 (its smooth root is 500.524); between them is a jump. At 501.299 the model's smooth Fm misses the target by −2.6e-4, so this is the quadrature's step, not a second width of the model; the broader width would move N095's new-carbon fraction from 0.04593568 to 0.04587690, by 5.9e-5 (both checked on the Mac). Every calibrated fit has a crossing that meets the target. Of the 3,075 general and soft-cutoff power-law labels, none flips when the smooth Fm replaces `exact_fm` (their largest difference is 5.7e-4, inside their tolerance of 1e-3).

**Row 2, the turnover sensitivity: no twin, but the simplex stops early, and Figure S4 would change.** The counter's copy of the script's simplex reproduced all 615 saved predictions (363 bit for bit, the rest within 8.3e-17). Each simplex fit misses its Fm by a median of 1.9e-4, but by more than 1e-3 at 22 inputs, all at records N102 to N112 and mostly at the high-stock turnover and the longer factors, up to 0.24.

**The cause: the simplex hits its evaluation cap.** At all 22 the simplex's own status says it stopped on its cap of 400 function evaluations (scipy's default, 200 per parameter): success False, "Maximum number of function evaluations has been exceeded." None of them went through the script's second, bounded `minimize`, which runs only when the first ends on invalid parameters (at 7 of the 615 fits). The script (`06a`, lines 79–90) uses the result without reading its status. The cap bites there because the objective adds the squared Fm error to the squared turnover error in years: at a turnover of hundreds of years the simplex spends its evaluations on the turnover and ends where the turnover is met and Fm is not. At N105 (high stock, twice the turnover) the objective is 0.0507 where it stops and 2.6e-8 at the exact fit, and its own quadrature agrees with the exact Fm there to 3e-4 (checked on the Mac at those parameters). Of the other 593 fits, 583 converged, and 10 also hit the cap but within 1e-3 of their Fm.

**What it moves.** Figure S4 (`figS4.py`) draws the central turnover's predictions as markers; the q05 and q95 turnovers' predictions set the error bars, but a drawn cap need not be one of them (note 0009), so the counts here are of scenario predictions, not of caps. Of the 22 loose fits, 5 are central and 17 are at the high-stock turnover (q95). Replacing the simplex with the pipeline's fit (`calibration.fit_observation`, `power_law_spec`; 613 of the 615 are calibrated, and 2 approximate: N079 at 1.5 times and N078 at once the turnover) moves 17 of the 615 scenario predictions by more than 0.01 from item 27's saved values: 4 central (N105 at 1, 1.5 and 2 times the turnover, N106 at twice) and 13 at the high-stock turnover (q95). The largest move, 0.47 to 0.75 at N105 (high stock, twice the turnover), is a q95 prediction; the largest move of a central one, a marker, is 0.118, at twice the turnover. Figure S4's central panels with the pipeline's fit in place of the simplex:

| Turnover | KGE saved | KGE, pipeline's fit | RMSE saved | RMSE, pipeline's fit | Largest marker move |
|---|---|---|---|---|---|
| × 0.5 | 0.4479 | 0.4480 | 0.1377 | 0.1377 | 2.1e-4 |
| × 0.67 | 0.5046 | 0.5047 | 0.1284 | 0.1284 | 2.2e-4 |
| × 1 | 0.5904 | 0.5918 | 0.1175 | 0.1171 | 0.016 |
| × 1.5 | 0.6774 | 0.6856 | 0.1117 | 0.1096 | 0.076 |
| × 2 | 0.7335 | 0.7507 | 0.1118 | 0.1077 | 0.118 |

At × 1 the pipeline's fit gives KGE 0.5918033458832244, the pipeline's own power-law KGE to every digit, which checks this side. This is a supplement figure that would change. It is not fixed here; it is refitted on a separate track (see Decisions).

## The pipeline's Fm misses the model's Fm (outside this item)

The count found a larger effect than the jump. `calibration.exact_fm` integrates the age density against the step-shaped atmosphere by adaptive quadrature (`quad`, limit 2000, `epsabs` 1e-6). It does not split at the atmosphere's steps, so it is off by up to about 1e-4 and jumps between nearby widths. Every fit it calibrates meets the target under `exact_fm`, and misses it under the model's true Fm:

| Model | Calibrated fits | True Fm off by more than 1e-6 | Median | Largest | Largest new-carbon move to the exact width | Central KGE, saved → exact width |
|---|---|---|---|---|---|---|
| Power law | 122 | 122 | 1.5e-5 | 1.9e-5 | 2.2e-5 | 0.59180 → 0.59180 |
| Weibull | 123 | 123 | 1.6e-5 | 2.2e-5 | 3.2e-5 | 0.57715 → 0.57719 |
| Log-uniform | 122 | 122 | 1.0e-5 | 9.8e-5 | 1.1e-4 | −0.50988 → −0.50977 |

An independent check at record N053's log-uniform fit (checked on the Mac): `exact_fm` − target = −1.2e-14, while a rate-space quadrature gives −9.8431e-5, an age quadrature split at every atmospheric step −9.8531e-5, and the fixed nodes −9.8431e-5. Its power-law fit: `exact_fm` 1.1e-16 off, the power law's exact sum −1.414e-5.

**What it moves is small.** Moving each fit to its true exact width moves a plotted new-carbon fraction by at most 1.1e-4, and each model's central KGE in its fourth decimal at most. The class is every fit calibrated through `calibration.exact_fm` or an adaptive age quadrature of the same kind: the 101-site power law, Weibull and log-uniform, the general and soft-cutoff power laws, and the quadratures of the experimental `03e`, `03f` and `03g` scripts. This note reports it and changes nothing; it stays (see Decisions).

## Decisions

Yinon read the count and chose, on 24 Dec 2026:

- **The nine fits stay as they are.** None has an input with two exact widths, so none took a narrower width, and there is nothing for the broadest-width rule to fix.
- **The pipeline's Fm error stays** ("Leave it", 24 Dec). `calibration.exact_fm` misses the model's true Fm by a median of 1.0e-5 to 1.6e-5 per model and at most 9.8e-5 (the log-uniform fits). Moving every power-law, Weibull and log-uniform fit to its true exact width would move a plotted new-carbon fraction by at most 1.1e-4 and each model's central KGE by at most 1.1e-4, and flips none of the 3,075 general and soft-cutoff power-law labels. The second width it gives the log-uniform N095 moves its new carbon by 5.9e-5.
- **Figure S4's fits are refitted on a separate track**, with its own decision note (0009, to come): the 22 sensitivity fits that miss their Fm by more than 1e-3 (all among the 32 whose simplex stopped on its evaluation cap), and the figure they change. Nothing in this note's branch changes Figure S4.

Figure S4's refit is decision note 0009 (`docs/decisions/0009-refit-figS4.md`): step 06a now fits its power-law row with the pipeline's fit; row 2 of this note's counter still reads item 27's saved simplex tables, which stay as they were.
