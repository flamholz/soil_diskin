# 0009: Refit Figure S4's power-law turnover sensitivity with the pipeline's fit

Date: 2026-12-24. Branch: `yinonbaron/s4-refit`, from `f330c5c` (`yinonbaron/left-alone-count`). Item 83.

## Goal

Figure S4 shows how the power-law and lognormal models' predicted new-carbon fraction changes when each
record's turnover is scaled by 0.5, 0.67, 1, 1.5 and 2, for the central, low (q05) and high (q95) stock
scenarios. Its power-law row comes from step 06a (`notebooks/06a_turnover_sensitivity.py`), which fit each
input with an unbounded Nelder–Mead simplex and never read whether it converged. Note 0008 found that 22 of
its 615 fits stopped on scipy's cap of 400 evaluations and miss their Fm by more than 1e-3 (up to 0.24, all at
records N102 to N112). Yinon chose on 24 Dec 2026 to refit it ("Refit S4").

The power-law row is refitted with the pipeline's own fit (`calibration.calibrate` with `power_law_spec`, as
script 03a fits the model), so each fit matches its input's turnover and Fm as the pipeline's fits do, and the
figure is redrawn.

## The class

**This fails whenever a fit uses its optimizer's result without checking that it reached a solution.**

Members, from the pre-flight's sweep of every optimizer call under `notebooks/` and `soil_diskin/` outside the
experimental and archive folders, and what this note does with each:

| Member | Checks its fit? | Here |
|---|---|---|
| 06a power law (`06a_turnover_sensitivity.py`), Figure S4's top row | no: the simplex's result is used whatever its status | replaced by the pipeline's fit; every fit's label is written; the script stops on `fit_failed` |
| 06a lognormal (`06a_lognormal_turnover_sensitivity.py`), Figure S4's bottom row | the fit labels itself (`calibrate`), but the script uses a fit whatever its label | stops on `fit_failed`; approximate fits stay, as in the pipeline's figures |
| `calibration.fit_observation` (03a–03f, figS7) | yes: judges each fit by its own errors and labels it | unchanged |
| `powerlaw_calibration.fit_model` (Figure 4b) | yes: `success` and its errors set the label | unchanged |
| `figS5.py` (`minimize_scalar`) | yes: raises when it does not succeed | unchanged |
| `exact_width.py` (root finding) | roots are checked against the caller's tolerance | unchanged |

## Decisions

- **The pipeline's fit replaces the simplex.** For each ratio, 06a scales the central, q05 and q95 turnover and
  fits them with `calibrate(power_law_spec(), ...)` on the project's default atmosphere, as 03a does. At ratio 1
  the fits are therefore 03a's fits.
- **Every fit's label is written.** 06a writes a fourth table, `powerlaw_turnover_sensitivity_fits.csv`: one
  row per record, scenario and ratio, with the target, the fit's parameters, its errors, its
  `calibration_status` and its prediction. The three tables Figure S4 reads keep their layout.
- **Approximate fits stay in the figure**, as in the pipeline's own figures; they are named in the report.
- **Both halves of 06a stop on any `fit_failed`**, with an error that names the fits, before writing anything.
- **The 06a rule lists its code and takes threads**, as the lognormal rule does, so an edited script reruns
  under `--rerun-triggers mtime`.
- **Note 0008's counter is left as it is.** Its row 2 reads item 27's saved tables, which stay on oort
  untouched; it measures the simplex this note retires.

Rejected:

- **Raising the simplex's evaluation cap.** It moves the stop, not the missing check: a fit that ends on the new
  cap is still used without a word, and the simplex still has no tolerance of its own on Fm.
- **Reweighting the simplex's objective** (its squared Fm error is added to a squared turnover error in years,
  so at turnovers of hundreds of years the simplex spends its evaluations on the turnover). It makes the 22
  stops rarer but keeps a second fit beside the pipeline's, with its own tolerance and no label.

## Exit check

`docs/decisions/0009-exit-check.py RESULTS` reads 06a's three power-law tables and the record of their fits.
For every plotted prediction it finds its fit, checks that the prediction is that fit's new-carbon fraction,
and recomputes the fit's turnover and Fm (the pipeline's `calibration.exact_fm`) against the target taken from
the input table. It fails when any fit misses its target by more than the pipeline's tolerance (1e-6, relative
turnover and absolute Fm, as `fit_observation` labels a fit) without the label `approximate_fit`, when any fit
is labelled `fit_failed`, or when a plotted prediction has no fit or is not its fit's.

**Before the fix, on item 27's saved tables** (copied from oort's `soil_diskin_rerun_101_20261216/repo/results`,
md5 `71dca72b…`, `dff62d5a…`, `0cabfa53…`), at `f330c5c` with the check added, 2026-12-24:

```
$ python docs/decisions/0009-exit-check.py ITEM27_RESULTS --n-jobs 4
plotted predictions: 615 ({'central': 505, 'q05': 55, 'q95': 55})
FAIL: no record of the fits (powerlaw_turnover_sensitivity_fits.csv): none of the 615 plotted predictions can show that its fit met its target
exit code: 1
```

The old script wrote no record of its fits. With note 0008's reproduction of them (its counter reran the
script's simplex and matched each saved prediction):

```
$ python docs/decisions/0009-exit-check.py ITEM27_RESULTS --fits-from-0008 docs/decisions/0008-tables/sensitivity.csv --n-jobs 4
plotted predictions: 615 ({'central': 505, 'q05': 55, 'q95': 55})
fits in the record: 615, by label {'no label': 615}
plotted predictions that are their fit's: 615 of 615 (largest difference 1.11e-16)
fits behind plotted predictions, by label and whether they meet the target (relative turnover and absolute Fm error below 1e-06, Fm by calibration.exact_fm):
calibration_status  meets
no label            False    615
FAIL: 615 fits miss their target without the label approximate_fit; |Fm error| median 0.00021, largest 0.24; 22 miss Fm by more than 1e-3 (at ['N102', 'N103', 'N104', 'N105', 'N106', 'N108', 'N109', 'N112']); largest relative turnover error 7.1e-05
...
FAIL: 615 failures
exit code: 1
```

Every simplex fit misses the pipeline's tolerance (its own quadrature uses `epsabs` 1e-3), and 22 miss Fm by
more than 1e-3, as note 0008 counted.

**After the fix** it passes on the refitted tables (Results, below).

Tests (`tests/test_turnover_sensitivity.py`), each red at `f330c5c` in a git worktree of that commit and green
after: the refit's ratio-1 predictions equal 03a's fits on the same input; a fit the simplex stopped short of
(N105's high-stock turnover at twice its value) is refitted to its target, and a fit the pipeline cannot meet
(N078 at its turnover) is labelled approximate and kept; and a `fit_failed` stops each half of 06a.

## Runs

All on oort, each in a fresh `git archive` of its commit (`COMMIT` in the folder), with `uv sync --frozen`,
inputs copied from item 27's run folder as note 0005 did (that folder is only read):

| Job | Commit | Folder (`/home/yinonmb/projects/`) | What | Outcome |
|---|---|---|---|---|
| `j_ctckz9` | `caf333e` | `item83_figS4_refit_caf333e` | setup: item 27's `results/` and `data/` (rsync, dates kept), dry runs under item 27's triggers | exit 0; this commit's Snakefile reruns all three rules, the 06a power law for its updated code |
| `j_4owftk` | `caf333e` | same | smoke: 06a power law at ratio 1, all 101 records, into `smoke/` | exit 0; 100 calibrated, N078 approximate; parameters, labels and predictions bit-equal to item 27's 03a table |
| `j_ddxplt` | `caf333e` | same | `0009-refit-figS4.sh run`: both halves of 06a and `plot_figS4`, 12 cores | exit 0; power law 38 min on a loaded machine (load 20–56) |
| `j_onpl42` | `caf333e` | same | `check` | failed: the exit check's merge renamed the record's own `fnew` column (fixed in `3f229d3`) |
| `j_dhbdq7` | `3f229d3` | `item83_figS4_check_3f229d3` | exit check and comparison on `j_ddxplt`'s tables | exit 0, both PASS |

`figures/figS4.png` is `j_ddxplt`'s (md5 `a04f4f3b…`), brought back with `on oort get`.

## Results

**The exit check passes on the refitted tables** (`j_dhbdq7`):

```
plotted predictions: 615 ({'central': 505, 'q05': 55, 'q95': 55})
fits in the record: 1515, by label {'invalid_input': 900, 'calibrated': 613, 'approximate_fit': 2}
plotted predictions that are their fit's: 615 of 615 (largest difference 0)
calibration_status  meets
approximate_fit     False      2
calibrated          True     613
approximate fits, kept in the figure:
site_id scenario ratio  fm_error  relative_T_error     fnew
   N078  central   1.0  0.000018      1.492893e-06 0.136296
   N079  central   1.5 -0.000027     -8.065754e-07 0.204460
PASS
```

The 900 `invalid_input` rows are the q05 and q95 scenarios of the 90 records without a backfilled stock, which
plot nothing. The two approximate fits are the ones note 0008 named, and are kept in the figure.

**What moved** (`docs/decisions/0009-compare.py`, item 27's tables against the refit's). Every one of the 615
plotted power-law predictions moved; 235 by more than 1e-4, 17 by more than 0.01, the largest 0.27. The refit
equals note 0008's pipeline-fit column (`exact_fnew`) at all 615 to 0, and the 17 moves over 0.01 are exactly
the points note 0008 predicted:

| Record | Scenario | Turnover | Point in Figure S4 | Before | After |
|---|---|---|---|---|---|
| N105 | q95 | × 2 | error-bar end | 0.4722 | 0.7452 |
| N106 | q95 | × 2 | error-bar end | 0.4351 | 0.6830 |
| N105 | q95 | × 1.5 | error-bar end | 0.5111 | 0.7330 |
| N106 | q95 | × 1.5 | error-bar end | 0.4863 | 0.6798 |
| N105 | q95 | × 1 | error-bar end | 0.5946 | 0.7220 |
| N106 | q95 | × 1 | error-bar end | 0.5547 | 0.6770 |
| N105 | central | × 2 | marker (diamond) | 0.6032 | 0.7212 |
| N105 | central | × 1.5 | marker (diamond) | 0.6412 | 0.7174 |
| N112 | q95 | × 2 | error-bar end | 0.7749 | 0.8362 |
| N105 | q95 | × 0.67 | error-bar end | 0.6609 | 0.7168 |
| N106 | q95 | × 0.67 | error-bar end | 0.6217 | 0.6766 |
| N106 | central | × 2 | marker (diamond) | 0.6301 | 0.6768 |
| N109 | q95 | × 2 | error-bar end | 0.6698 | 0.7103 |
| N112 | q95 | × 1.5 | error-bar end | 0.8075 | 0.8270 |
| N105 | q95 | × 0.5 | error-bar end | 0.6967 | 0.7157 |
| N105 | central | × 1 | marker (diamond) | 0.7001 | 0.7157 |
| N106 | q95 | × 0.5 | error-bar end | 0.6651 | 0.6778 |

Figure S4's power-law panels:

| Turnover | KGE before | KGE after | RMSE before | RMSE after | Largest marker move |
|---|---|---|---|---|---|
| × 0.5 | 0.4479 | 0.4480 | 0.1377 | 0.1377 | 0.00021 |
| × 0.67 | 0.5046 | 0.5047 | 0.1284 | 0.1284 | 0.00022 |
| × 1 | 0.5904 | 0.5918 | 0.1175 | 0.1171 | 0.016 |
| × 1.5 | 0.6774 | 0.6856 | 0.1117 | 0.1096 | 0.076 |
| × 2 | 0.7335 | 0.7507 | 0.1118 | 0.1077 | 0.12 |

At × 1 the KGE is 0.5918033458832244, the pipeline's own power-law KGE, and every × 1 prediction equals the
new-carbon fraction of item 27's 03a fits to 0 (central, q05 and q95). As printed in the figure (two decimals)
the KGE changes at × 1.5 (0.68 to 0.69) and × 2 (0.73 to 0.75); the printed RMSE does not change.

**Nothing else moved.** The lognormal tables (`06a_lognormal_fnew{,_q05,_q95}.csv`) are identical to item
27's, every fit calibrated; in the figure, 14,549 pixels changed, all in rows 143 to 640 of 1,812 (the
power-law row), none in the lognormal row. No other rule ran.

**The rule's trigger.** Under item 27's command (`--rerun-triggers mtime`) in the fresh run folder, the dry run
with this commit's Snakefile reruns the 06a power law for its updated code inputs. With `f330c5c`'s Snakefile
it reruns it too, for "Code has changed since last execution", which Snakemake 9.1.9 counts as a provenance
trigger even under `--rerun-triggers mtime`; so the old rule would also have rerun in a fresh folder. Item 27's
own folder was not tried, to leave it untouched. The code inputs make the dependency explicit either way.

Rules that run a script they do not list as input, left for a later decision: preprocess_14C_data,
preprocess_balesdent_layers, loguniform_model_predictions, continuum_model_predictions, CLM45_model_predictions,
JSBACH_model_predictions, RC_model_predictions, steady_state_sensitivity_analysis_lognormal, plot_fig1,
plot_fig2, figSX_calcs, plot_figSX, fig2_old_calcs, plot_fig2_old, evaluate_model_predictions, plot_figS1,
plot_figS2, figS2_calcs, plot_figS3, plot_figS4, plot_figS5, plot_figS6, plot_figS8 (23, read from the
Snakefile's text).
