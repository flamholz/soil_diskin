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

**After the fix** the check must pass on the new tables (below).

Tests (`tests/test_turnover_sensitivity.py`), each red at `f330c5c` in a git worktree of that commit and green
after: the refit's ratio-1 predictions equal 03a's fits on the same input; a fit the simplex stopped short of
(N105's high-stock turnover at twice its value) is refitted to its target, and a fit the pipeline cannot meet
(N078 at its turnover) is labelled approximate and kept; and a `fit_failed` stops each half of 06a.

## Runs

(to come)

## Results

(to come)
