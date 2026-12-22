# 0006: Every power-law and lognormal fit takes the broadest exact width

Date: 2026-12-21. Branch: `yinonbaron/broadest-exact-width`, from `9c17c52` (`yinonbaron/kinetics-101-sites`). Item 67. The measurement is item 67's page `67-twin-roots.md` (oort `item67_twin_roots`).

## The class

A target Fm can be met at two exact widths: near the bomb peak, Fm turns over as the width grows (the power law's w = ln(t_max/t_min) at fixed turnover, or the lognormal's σ). **The fit goes wrong whenever a target is met at two exact widths and the fitter's own search ends on the narrower one, or keeps it: a least-squares fallback, a multi-start objective, or a set of lognormal starts.**

The measurement counted 1.89 million logged fits. Of these, 11,415 power-law fits had two exact widths, and none had three. Four fits took the narrower width, all on the bare-fallow error maps. No lognormal fit did (0 of 9,702 with two). A sibling outside the logs is the pipeline's power law at T = 1 year, Fm = 1.12: its multi-start takes width 4.44, while the broadest is 7.46.

## Decision

Yinon chose **"Fix it in one place"** (2026-12-21). One shared search, `soil_diskin/exact_width.py`, finds every exact width over a fitter's range, and every fitter takes the broadest. The search replaces the per-fitter tie rules (calibration's `prefer`, the lognormal's highest-σ exact fit among its starts), with no mode or switch beside it.

- **`exact_roots(error, grid)`**: the search.
  - Each grid step whose ends differ in sign holds one root, found by Brent's method.
  - A step can also hold two roots with no sign change between them. At each grid point that is a discrete extremum toward zero (same sign as both neighbours, no farther from zero than either), the extremum over its two steps is refined by bounded Brent. If the refined extremum crosses zero, it brackets a root on each side.
  - Measured twin separations are at least 0.0165 in w and 0.0094 in σ.
  - **A grid point whose error is exactly zero** is a root with no sign to compare, so neither test above sees a twin in a step beside it. Each step beside it is searched for a turn toward the sign of the step's far end, and a turn past zero brackets one more root. The zero's interval ends at that turn, so `pick` cannot keep the twin's value for it. Item 67's review found the gap (`ba25d96`). A target computed from the model at a grid width hits it: Colmar T = 0.591 at width 6.5 took 6.5, where the broadest is 6.6106; Askov T = 5.216 at width 3 took 3, where the broadest is 3.2295. In the mirror case (T = 7.027, width 2.5 the broad root) the grid root's interval reached into the narrow twin's step.
  - **Two neighbouring grid points that are both exact roots** used to skip each other, so the broader root's interval reached down to the narrower width and `pick` kept the narrower. They now part at the turn of the error between them (bounded Brent), and along a run of zeros at the midpoints. Item 67's review round 2 found it: at T = 5.9907, Fm = 1.15455 both lognormal fitters meet the target exactly at σ = 1 and 1.05 (Fm at 1.025 is 3.8e-5 above it), and from a start near σ = 1 they kept 1 (age 16.284) where the broadest is 1.05 (age 18.042).
  - The other exact comparisons in the search hide no root. With a target one ulp either side, no grid error is zero, and the sign-change or extremum test finds the broadest, before and after `ba25d96`. A flat run (three or more exactly equal errors) is skipped only because equal floats there mean Fm has saturated. A run of zeros is a run of roots and is still recorded.
  - **A root must meet the caller's own tolerance for an exact fit** (`tol`: `spec.exact_tol` in calibration, 1e-10 in `fit_model` and the experimental lognormal, each B script's own). A sign change alone is not a root. The quadrature Fm (`calibration.exact_fm`, adaptive `quad` over ages) jumps by about 7e-4 between nearby widths, and Brent's method then ends at the jump. Without this check, two approximate pipeline fits moved to such a width (Fm error −9.1e-5 and −5.6e-5; `d70b6d4`). The jump was there before item 67.
  - Where no root passes, the fitter falls back as before. `fit_model` also falls back when its grid's sign changes hold no root.
- **`pick(roots, candidates)`**: a fitter's own result is kept only when it is exact and lies on the broadest root's piece. Otherwise the fit is the broadest root. With no root, the fitter's lowest objective wins, as before.
  - Several starts can end at the broadest root, a few ulps apart. Among them the fitter keeps its order from before item 67: the lognormal's highest σ (`Width.highest_first`), otherwise the lowest objective. Ranking them by objective instead moved 255 of 520 probe fits in their last digits at `9ccd56d`.
  - Where the grid's error is constant over three or more points (the power law's Fm past widths of about 10^18), no extremum is searched. Searching that flat run took the Fm^c scan from 1,088 s to 2,503 s (`57d95f5`).
  - So a fit with one exact width, or already on the broadest, keeps its value of record bit for bit.

Routed through it (the class covered):

- **A, the package fitters:**
  - `powerlaw_calibration.fit_model`, the bare-fallow check and scan, and Figure 4B. Its grid is the widths it already evaluates.
  - `calibration.fit_observation`, the 101-site pipeline: `power_law_spec`, `general_powerlaw_spec` and `soft_cutoff_powerlaw_spec` with their width (`Width`, at fixed α), and `lognormal_spec` with σ. Each searches the widths its bounds allow at the turnover (`within`).
  - `experimental.lognormal.fit_observation`, the frozen fits, the NPP sensitivity and the check's lognormal.
- **B, experiments with their own fitters:** `depth_powerlaw_alpha_rmse`, `bulk_powerlaw_alpha_rmse`, `slow_tail_removal_experiment` and `matched_century_perturbation`. Each keeps its own result unless `pick` refuses it.
  - Added in review round 1: `plot_lognormal_constraint_isolines` (its reference σ, at the shuffle run's mean Fm and geometric-mean turnover) and `fig4a_lognormal_fm_sensitivity_01`'s fits outside its age grid (σ = √ln(A/T), over the ages its bracket reaches; tolerance 1e-5, ten times its quadrature's relative tolerance). Each keeps its own root when that is the broadest.
  - Left: the paths that read an age off a smoothed calibration curve (`fig4a_lognormal_fm_sensitivity_01` inside its grid, `fig4a_lognormal_fm_sensitivity`). They interpolate a LOWESS curve that they require to be monotone, so one Fm gives one age by construction. They seek no exact root of the model.
- **D, the Balesdent scan** (`scaled_fl_radiocarbon`, `scaled_lognormal_radiocarbon`) **keeps its own search.** It is already complete: it finds every extremum of Fm on a fine mesh of ln(1 + w) through a spline, and keeps the broadest interval that holds the target. It is vectorized over about 10^6 targets per map, where the shared search goes one fit at a time. A test pins it at the four cells (`test_the_fl_search_takes_the_broadest_width_at_the_four_twin_cells`): it returns the broadest to within 5e-9.
- **C, put off to item 67's report:** `generalized_lognormal_scan` (its scale), `soft_cutoff_powerlaw`'s GIG fit (β, ε), and the experimental calibrations 03e, 03f and 03g. The report lists each one with its parameter and whether it can have two exact solutions.

### Rejected

- **Leave it and record it.** The four cells are four of 1.89 million fits, but Yinon asked that every fit take the broadest. A recorded exception would stay true only until the next fitter.
- **A tie rule per fitter.** That is what existed: `prefer` in calibration and the highest-σ exact fit among the lognormal's starts. Each rule only sorts the fits its own search reached, so it cannot see a twin that no start reaches. `fit_model` had the same gap without a rule: it took the broadest root where its grid showed a sign change, and otherwise kept whatever its least-squares fallback reached. That is how all four cells went wrong.

## Exit checks

All run on oort with `docs/decisions/0006-broadest-exact-width.sh`, at the commit named in each run. Outputs are compared with `docs/decisions/0006-compare.py`, at note 0005's tolerance (rtol 1e-9, atol 1e-12), which also counts every cell that differs at all.

1. **Census** (`notebooks/experimental/powerlaw_twin_roots.py`, independent fine-mesh roots). After the fix, no logged power-law or lognormal fit takes a narrower width. The counts of fits with two widths match the measurement's, or each difference is explained.
2. **Error maps, both scans.**
   - Before the fix (Part 2's commit), the grids and the caps check are identical to item 45's record.
   - After it, only the four cells and the two pooled cells that hold them change, to the broadest widths. Every minimum, (1, 1) value and free-fit entry is identical. The changed pixels of each regenerated map are counted.
3. **Imposed check and Figure 4B**: identical to the record.
4. **101-site pipeline.** Its fit rules and figS7 are rerun on the 101 sites. Their tables are compared by value with item 27's, and `experiment_run check-outputs` is run. Expected: identical.
5. **NPP sensitivity**: rerun, with its records compared to the committed ones.
6. **B experiments**: rerun before and after. Each committed output that moves is reported.
   - Stop-and-ask if `matched_century_perturbation`'s `summary.csv` or the α-sweep figures (`plot_powerlaw_alpha_rmse`) move beyond tolerance. The same applies to items 3–5.
7. **Bare-fallow collapses, age-turnover check and Rothamsted site calibration**: run at `9c17c52` (a git worktree) and after; what moves is reported.
8. **The scan's runtime** before and after.
9. **Tests.**
   - `tests/test_exact_width.py`.
   - The four cells take the broadest; this fails at `9c17c52`.
   - Fallback twins that were already right stay right.
   - A one-width cell keeps its fit of record bit for bit.
   - Band targets take the broadest for the pipeline's power law (T = 1, Fm = 1.12), the pipeline's lognormal (T = 3, Fm = 1.13) and the experimental lognormal.
   - The Balesdent scan at the four cells.
   - Then the whole suite.

## Part 2: work sent to joblib by module and function name

The census failed on oort on 19 December (`j_vadsg6`). A function defined in `__main__` that calls a `functools.cache` helper cannot be sent to a loky worker:

- cloudpickle sends the function by value, but sends the cached wrapper by reference to `__main__`;
- in the worker, `__main__` is loky's `popen_loky_posix`, so the lookup fails with `Can't get attribute 'factor'`.

`soil_diskin.parallel.run_parallel` sends each call as (module, function name, arguments) instead. A script run as `python -m` or by path is found under its own module name. Code read from stdin or `-c` is refused, with the reason.

- The error-map scan, item 62's caps check and the census use it (`637a8a3`).
- `tests/test_parallel.py` runs a program as `__main__` both ways. Run by hand, the old `Parallel(delayed(f))` call fails both ways (`.reports`, `old_pattern_control.py`).
- Other scripts that hand `__main__` functions to a process pool are the same class. They work today under fork on Linux and are listed in item 67's report; this change does not move them.
