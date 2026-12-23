# 0007: The old failing checks: two pinned tests, two loose tracer solves, and figures from the old atmosphere tail

Date: 2026-12-23. Branch: `yinonbaron/old-checks`, from `2c6dbcf` (`yinonbaron/broadest-exact-width`). Item 84.

## Goal

Every proof run showed "3 failed" and pixel differences that each builder had to explain away. Item 67 found all of them at its base, `9c17c52`, so they were older than its change. The suite's failures and the committed check figures should say something true about the current code.

## 1. The constraint-plot tests expected October's 99 inputs

- **Seen:** `test_isolines_read_the_run_fits_and_redraw_the_committed_figure` asserted `'99 shuffle-run fits'`, and the figure's legend said `'101 shuffle-run fits'`. `test_slopes_refit_the_run_inputs_and_redraw_the_committed_figure` asserted `'The 99 bulk-soil inputs ...'`; its table and JSON comparisons passed (the committed JSON says `n_records: 101`).
- **Cause:** both plots count their inputs. Item 68 committed them on the 101-record cohort, but the tests kept October's count as a number written in the test. They skip wherever the shuffle run's tables are missing, so only oort ever ran them.
- **Class:** a test fails whenever it states the record count of the run it reads as a number written in the test, rather than the agreed cohort's. A search of `tests/` for 99, 101, 74 and 635 found no other test that pins a real run's count. The other hits are the cohort's own definition, synthetic fixtures built to be refused, and prose.
- **Fix:** both assertions take the count from `experiment_run.cohort()` (`c52ad5c`). That count is the agreed 101, so the test also fails on a shuffle run of another cohort.
- **Proof** (stage `constraint`, each test file in a git worktree of its commit):

| Test file at | Shuffle run | Isolines | Slopes |
|---|---|---|---|
| `2c6dbcf` | 101 records (item 27's) | fails | fails |
| `fb69f42` | 101 records | passes | passes |
| `2c6dbcf` | October's 99 (`soil_diskin_tailclass_20261215`) | passes (a stale run accepted) | fails (tables differ) |
| `fb69f42` | October's 99 | fails: `'101 shuffle-run fits'` not in `['99 shuffle-run fits', ...]` | fails |

## 2. The JSBACH tracer's labeled + unlabeled carbon fell 2.1% short, and the slow CLM tracer missed by 1.6e-3

- **Seen:** `TestJSBACHFnewAccuracy.test_total_carbon_is_conserved_during_labeling`: the totals were 11,214 to 11,077 against sum(X_ss) 11,318, 2.12% short at 25 years, against a 2% bound.
- **Cause:** the monthly-forced tracers ran at LSODA's default tolerance (rtol 1e-3, atol 1e-6), on a forcing that jumps 144 times a year. The labeled run and the unlabeled run are solved apart, and their errors add. Measured on oort (jobs `j_myxctl`, `j_ahbpzm`; scipy 1.15.3):
  - At the default tolerance their sum fell 0.9% to 2.1% short, while one run of the same system from the spun-up state stayed within 0.23%. The system is linear, so the two must agree exactly.
  - At rtol = atol = 1e-8 the sum was within 0.12%.
  - The forcing did not change at `b5118d9`, where the test's sampler did: the old and the new sampler give the same I, T and P at this cell.
- **Also found:** the same loose solve moved the tracer's F_new by up to 1.7e-2. With tight solves the analytical F_new is within 3.6e-4 of the monthly-forced tracer, and within 2e-5 when the spin-up is tight too. The test credited a 1.5e-2 gap at 200 years to the annual-mean approximation and allowed 2.5e-2. That gap was the solver's.
- **Class:** a tracer check fails whenever the labeled and unlabeled runs are solved apart at the default tolerance, and the check's bound is tighter than that solve's error. The one other member is `TestCLM45FnewAccuracyMonthlyForcing` (`tests/test_CLM_models.py`), which skips unless `RUN_SLOW_TESTS=1` and takes about 20 minutes on oort. At `2c6dbcf` it failed 2 of 5: F_new missed the analytical one by up to 1.6e-3, against a 1e-3 bound. With the spin-up unchanged and the tracers at 1e-8, the miss is at most 3.8e-4, and the total moves at most 3.7e-4 (job `j_omkle6`, `.reports/clm_diag.py`). The docstring's physics bound held; the solve did not.
- **Fix** (`08ce159`):
  - The two 200-year tracer solves run at rtol = atol = 1e-8. This adds about 17 s to the class setup on oort (17 s to 34 s). The spin-up keeps the default, since a tight one takes 150 s.
  - The bounds now come from the measurements: conservation 5e-3 (4x headroom) and analytical against monthly 2e-3 (5x). Under the old month index a return to the default tolerance would fail both. With the calendar month it passes both (the review's job `j_ggwuap`), so they are physics bounds only; a numerical control added after the review checks the solve itself (part 5, "Review fixes").
  - The docstrings say what was measured, and the count of informative records is now 92 of 101.
- **The CLM fix** (`79577d5`): the same, for its two 4,000-year tracer solves, about 5 more minutes. Its conservation bound goes from 1e-2 to 1e-3, which the default solve's 1.7e-3 would fail; the F_new bound stays at 1e-3.
- **Proof** (stages `jsbach` and `clmslow`, in git worktrees): at `2c6dbcf` the JSBACH conservation test fails and 4 pass; at `3f5694e` all 5 pass. The mean-operator test, already tight, passes in both (the control). The CLM class fails 2 and passes 3 at `2c6dbcf`; its run at this note's last commit is in the item's report.

## 3. The bare-fallow, Rothamsted and multiroot figures were drawn under the old atmosphere tail

- **Seen:** the age-turnover check differed from the committed PNG in 499 pixels, the FL collapse in 23, and the Rothamsted site calibration in 85. Every changed pixel differs by one colour level of 255. The SVGs' text is identical, and their coordinates move by at most 6e-4 pt.
- **Cause:** the merge of main (`969cec3`, 15 Dec) changed the atmosphere beyond the record from 1.359 (the mean of the record's last 50,000 rows) to main's last value, 1.5285. Yinon chose main's tail that day ("Yes, Avi's atmosphere", note 0001). Note 0001 listed every `bare_fallow_*` and `rothamsted_*` output as old-tail, to be remade in the re-run that followed. Item 68 (note 0005) remade only the steps that read the Balesdent cohort, so these stayed old.
  - **Machine or code?** The first draws of the Rothamsted calibration, fitted on the Mac with `2c6dbcf`'s code, equal oort's to 1e-14, and differ from Yinon's Dec 7 table by 4.7e-6 in mu. So the machine is not the cause.
  - **Which commit?** Bisected in git worktrees: `2ba0883` (Yinon's code) reproduces his Dec 7 table to the bit; `969cec3` gives today's values.
  - **The tail alone:** today's code with only the tail set back reproduces the Dec 7 table to the bit (sigma in 12 of 12 draws, t_max within 1.8e-12).
- **Class:** a committed experimental output differs from what its script draws today whenever it was drawn under the old tail and no run since has committed a remake.
  - **Members:** the tracked files under `figures/experimental` that no commit has changed since the sort (`2ba0883`): 102 files. Of these, 46 come from scheduled steps that read the atmosphere: every `bare_fallow_*` and `rothamsted_*` output, and the multiroot recovery experiment. The rest are note 0005's "left as they are" (no scheduled producer, or producer unknown).
  - The multiroot experiment reaches the tail through a second loader, `notebooks/experimental/lognormal_radiocarbon.load_atm14c`, whose default became main's tail in `c2c11e0`.
- **Proof that the tail explains each member** (stage `oldtail`: both loaders' tail set back, a patch reverted at the stage's end):
  - Against the committed files, every difference that remains is machine rounding: SVG coordinates within 5e-6 pt (most) or 5e-4 pt, and PNGs within 2 colour levels. The multiroot candidates match to 3.6e-12, and the Rothamsted site calibration tables to 1e-10.
  - Two remainders were traced. The bare-fallow fits differ from Yinon's Mac tables by 1e-7. Yinon's own code (`2ba0883`) run on oort gives the same 1e-7, and matches today's old-tail fits to 4e-16, so this is the machine. The model-selection holdout's posterior intervals differ more. Its ML fits match Yinon's to 1.5e-6, but the seeded sampler starts from them, so a 1e-6 change in the start draws another chain. This is Monte Carlo resampling (note 0001 measured the seed spread): of the holdout's 54 coverage calls (does the 95% interval hold the observed value?), none differs between Yinon's Dec 15 table and today's old-tail run (`.reports/holdout_coverage.py`).
- **Fix** (`3f13516`): the 20 steps were remade on oort at `3f5694e` (stage `remake`, job `j_gvny57`, 20 of 20 ok), byte-identical to item 67's run of the same steps at `2c6dbcf`. 39 tracked files are replaced. The 7 outputs of the same steps that did not move (log time, weighted fits, matched CENTURY perturbation) are left as committed.
- **What a reader sees move:** only `rothamsted_model_selection_holdout.png` (155,562 pixels). Under main's tail its interval ends shift, and 2 of its 54 coverage calls change. With 14C as measured, the lognormal + old pool's held-out turnover interval, [9.2, 22.7] years, no longer holds the observed 23.9 (it was [7.4, 29.2]). Coal-corrected, the generalized power law's, [0.07, 93.8], now holds it (it was [0.07, 10.2]). The lognormal's own interval with 14C as measured now reaches 22.3 years, where it stopped at 2.0 under the old tail (Yinon's Dec 15 table: 2.0), so this one is the tail and not resampling; it still misses 23.9. Every other PNG moves by at most 2 colour levels.

## 4. Process pools that send a script's own functions (read only)

Item 67's census failed because a function defined in a script run as `__main__`, sent to a loky worker, reached a `functools.cache` helper defined in that same script. cloudpickle sends the function by value, but sends the cache by reference to `__main__`, which the worker cannot resolve. Of the 15 scripts item 67 named, none would fail today. Only `bare_fallow_imposed_check.py` defines a cache of its own (`radiocarbon_tools`, line 182), and it already sends `run_job` by module name (line 1499). `bulk_log_rate_shuffle` uses threads. `bulk_powerlaw_alpha_rmse` uses a ProcessPoolExecutor, which sends `__main__.score` by name and resolves under fork and spawn. The others send functions whose cached helpers are imported from other modules, and those resolve. Five of them (six steps) ran in this note's `remake` stage. Moving them to `run_parallel` has no failure to fix; the item's report lists each with its line.

## 5. The month index in `_dX`: measured, stopped twice, then fixed

Yinon's lead asked for the month index to be fixed as a class, after measuring what the fix does to the tracer tests. The measurement found a test bound the correct index breaks, so by the lead's rule the work stopped twice before any model code changed. On 23 Dec the lead decided the fix lands (see "Landed" below).

- **The bug:** `_dX` takes the month as `int((t % (1/12)) * 144)`, with t in years. That runs through all 12 months inside each month, so the forcing switches 144 times a year. The month meant at time t is `int((t % 1) * 12)`.
- **Class:** every place that turns a time in years into a month index by `(t % (1/12)) * 144`, or describes the forcing as cycling 144 times a year.
- **Members in code** (`soil_diskin/compartmental_models.py`): `CLM5._dX` (line 407, when `tres='Y'`), `CLM5_jax._dX` (689, a class nothing uses), and JSBACH's `_dX` (1066), `_impulse` (1081) and `pA` (1100). No scheduled step calls any of them: the JSBACH and CLM4.5 predictions, and every figure that draws those models, use the annual-mean operator. The callers are the two tracer test classes, `notebooks/experimental/compare_sasu_fnew_methods.py` (not scheduled) and `age_dist_utils.predict_fnew` (no caller).
- **Members in text:** the class docstrings in `tests/test_CLM_models.py` (lines 397-398 and 443) and `tests/test_JSBACH_model.py` (160 and 218); the note in `notebooks/experimental/04_CLM45_model_predictions_sasu.py` (lines 46-55: "agreement to ~2e-4" and the 144-a-year note); `compare_sasu_fnew_methods.py` (line 73); `docs/notes/modeling/clm45_fnew_sasu_normalization.md` ("Month indexing"); `docs/notes/modeling/jsbach_fnew_sasu_normalization.md` (section 4); and this note's "Left as they are".
- **In `notebooks/archive/`, left alone:** `original_script.py:416` and `original_scroipt.py:416` (the same index, in JAX), and `04_model_predictions.py`, which calls `_dX` at lines 158, 175 and 369.
- **Measured** on oort (job `j_ytqs4i`, `.reports/month_diag.py`; job `j_yxnl2t`, `.reports/month_pools.py`). Both indexes drive the model's own `_dX`; the correct month m is reached through it by the time m/144. Spin-up at the solver's defaults as the tests do it, tracers at rtol = atol = 1e-8, Balesdent site 19:

| Quantity | Test bound | Today's index | Correct index |
|---|---|---|---|
| JSBACH: analytical F_new against the tracer, largest gap | 2e-3 | 3.6e-4 | 7.2e-4 |
| JSBACH: same, with the spin-up also at 1e-8 | | 2.3e-5 | 6.8e-4 |
| JSBACH: labeled + unlabeled against sum(X_ss) | 5e-3 | 1.2e-3 | 1.5e-3 |
| JSBACH: spun-up total against sum(X_ss) | 2e-2 | 1.4e-3 | 2.8e-3 |
| CLM4.5: analytical F_new against the tracer, largest relative gap | 1e-3 | 3.8e-4 | 6.4e-4 |
| CLM4.5: same, with the spin-up also at 1e-8 | | not run (too slow) | 1.3e-4 |
| CLM4.5: labeled + unlabeled against its age-10 value | 1e-3 | 3.7e-4 | 3.3e-4 |
| CLM4.5: spun-up total against sum(X_ss) | 5e-3 | 3.2e-4 | 8.5e-5 |
| **CLM4.5: largest spun-up pool against X_ss** | **1e-1** | **5.0e-2** | **1.18e-1: fails** |

- **Why the pool bound breaks:** the test's 10% was set from the pools' orbit under the 144-a-year forcing. Started at X_ss and run for 30 years at 1e-8, the fast litter pool (Litter1) swings 2.8% over a year under today's index, 5.5% in its worst layer. Under the correct index it swings 23.9%, and 42% in its worst layer. The spun-up state is one phase of that orbit, so whether the test passes depends on the phase of the year the spin-up ends in. With the spin-up at 1e-8 too (39 minutes), the pool still lands 11.8% off, so this is the orbit, not the solver. Widening the bound to pass is not allowed, so the fix stops here.
- **What else the correct index does:** the F_new gaps double but stay inside their bounds. For JSBACH the gap with a tight spin-up, 6.8e-4 against 2.3e-5 today, is the real cost of the annual-mean approximation, which the 144-a-year forcing hid. The runs get faster: the CLM spin-up takes 343 s instead of 1306 s, its tracers 41 s instead of 391 s.
- **Second step, stopped again (23 Dec).** The lead decided the fix goes in, with the CLM pool check replaced by two: each pool ends the spin-up where it stood a year before (measured 2.0e-3 at the default tolerance, 1.7e-8 at 1e-8, so the bound would be 1e-2), and each pool's mean over the last year sits within the kept 10% of X_ss. At the tests' site both hold (yearly means within 2.1%, job `j_hpcksh`), and so does every other tracer bound once each spin-up ends on a whole year, the January the tracers start in. But the lead's condition was that no pool's yearly mean be more than 10% off, and across the 101 Balesdent records it is: Litter1's yearly mean, summed over layers, sits more than 10% from X_ss at 50 records, up to 110% (twice X_ss in layer 0) at -6.78, -35.10. A run at 1e-8 from X_ss confirms it is the seasons, not the solver (job `j_h0l7on`, `.reports/month_clm_means.py`). Single layer-pool cells more than 10% off hold 0.0995% of the stock at the median record and at most 4.86% (59 records have one); pools summed over layers more than 10% off hold none at the median record and at most 5.30% (the review's recomputation, job `j_t5jqoo`; this sentence first gave the cells' numbers as the pools'). The total's yearly mean stays within 1.2%. The same per-site runs (job `j_fvz0jn`, `.reports/month_sites.py`) put the annual-mean approximation's cost in F_new at the labeling duration at a median 1.7e-3 and at most 2.1e-2 for CLM4.5, and a median 8.1e-4 and at most 8.2e-3 for JSBACH; a JSBACH water-soluble litter pool's yearly mean is 13.5% off at -4.07, 12.22. No model code changed then; the unfinished fix was kept on `yinonbaron/old-checks-month-index` (`e50f5ab`).
- **Landed (23 Dec).** The lead decided the calendar-month fix lands: it is correct code, and no scheduled step reaches it. The 10% condition was meant for the tests' site, where it holds at 2.1%. What the 101 records show is a separate question, for a new item: what the yearly-average forcing costs the paper's CLM4.5 and JSBACH predictions. The fix is `e50f5ab` brought onto this branch as `20d0ac5` (its message still reads "work in progress, stopped"), then `a0e2943` and `3975753`:
  - `month_index(t)` in `soil_diskin/compartmental_models.py` returns `int((t % 1) * 12)` (an integer array for a numpy or JAX array), and all five sites take their month from it.
  - `JSBACH.run` had three faults: it called `_dX(X, t)` with the arguments swapped, read a start state its environment never carries, and joined plain arrays with `xr.concat`, which fails. This step fixed the first and the third only: it still read `env_params.X0`, which a four-field environment lacks, so an ordinary run raised AttributeError, and its test passed only because it built a five-field environment. The review caught it; the fix is in "Review fixes" below.
  - The slow CLM class's pool check is the two checks above, bounds as built: each pool within 1e-2 of where it stood a year before, and each pool's yearly mean within 10% of X_ss.
  - Both tracer tests end their spin-up on a whole year, so the unlabeled tracer starts on 1 January, as its forcing does.
  - Every text that describes the month index or quotes the agreement gives the numbers below: the test docstrings, the note in `04_CLM45_model_predictions_sasu.py`, `compare_sasu_fnew_methods.py`, and both modeling notes.
- **The cost across the 101 records, exact.** `notebooks/experimental/monthly_orbit.py` (`a0e2943`) reads each month's affine map off the models' own `_dX`, composes the year through matrix exponentials and solves for the orbit, so the orbit, its yearly mean and F_new under the calendar month carry no solver error. Run as a script it makes the table `.reports/p5_orbit_table.csv` (job `j_h2bkbp`, about a minute on oort). It has one row per record and model, with F_new from the annual mean and from the calendar month at the labeling duration, and each pool's yearly-mean offset from X_ss (CLM4.5's summed over layers). Its stock shares were first only for single layer-pool cells; since the review it gives both (`stock_share_over_10pct` for cells, `stock_share_in_pools_over_10pct` for pools summed over layers). The script is there for the next builder to reuse.

| | CLM4.5 | JSBACH |
|---|---|---|
| F_new cost at the labeling duration (annual mean minus calendar month), median of \|.\| | 1.6e-3 | 1.0e-3 |
| same, largest | 2.1e-2 (record 43, 6.22, -5.03, 16 yr) | 9.2e-3 (record 44, 7.55, 36.58) |
| records with a pool's yearly mean over 10% from X_ss | 50 (Litter1; Litter2 at 10, Litter3 at 12) | 2 (below-ground water-soluble non-woody litter) |
| largest pool offset | 110% (Litter1, record 21, -6.78, -35.10) | 13.3% (record 28, -4.07, 12.22) |
| records with a single layer-pool cell over 10% | 59 | 2 (no layers: cells are pools) |
| share of the stock in pools summed over layers over 10% | median 0%, largest 5.30% (record 29) | median 0%, largest 0.45% |
| share of the stock in single layer-pool cells over 10% | median 0.0995%, largest 4.86% (record 29) | the same |
| total's yearly mean against sum(X_ss), largest | 1.3% | 0.44% |
| at the tests' site (record 20): F_new cost over the tests' ages | 1.3e-4 relative | 1.6e-4 to 7.9e-4 |

  Checks on the table: one year of `_dX` at rtol 1e-10 from the orbit's start returns to it within 4.9e-9 at every record. The pool offsets agree with `j_h0l7on` to 5e-4. The F_new costs agree with `j_fvz0jn` to 3.7e-4 (CLM4.5) and 1.0e-3 (JSBACH, whose default-tolerance spin-up `j_fvz0jn` carried), and at the CLM4.5 tests' site with the tight spin-up of `j_hpcksh` (1.3e-4, job `j_kosupf`). The 50 records over 10% are 38 of the 74 distinct sites.
- **`compare_sasu_fnew_methods.py` compares like with like.** It divided the labeled tracer by sum(X_ss), the annual-mean steady state, so with seasons it measured the season too. It now takes labeled / (labeled + unlabeled), the unlabeled tracer from the orbit's state on 1 January, as the tests do; the orbit's start comes exact from `monthly_orbit.py` instead of a 350 kyr spin-up. Largest \|analytical − tracer at 1e-8\| over the 101 records: 3.9e-3 under the old index (`j_ctmk2r`); 5.2e-2 with the calendar month and the old measure (`j_sohcgy`); **2.1e-2 (median 1.6e-3) with the fix** (`j_1mf3nv`, 57 s), the same as the table. The tight tracer and the exact orbit agree to 3.1e-8; the default tolerance adds up to 7.6e-4. At site 0, the agreement quoted in `04_CLM45_model_predictions_sasu.py` (t = 4-200 yr) was 5.9e-4 under the old index, 8.8e-3 with the old measure, and is 5.7e-3 now, the exact orbit's value (`j_kuw7e8`).
- **Proof.** The calendar check, `tests/test_month_index.py`, writes each expected month from the calendar for `CLM5._dX`, JSBACH's `_dX`, `_impulse`, `pA` and `run`, at years 0 to 3999 and three points in every month. On oort (job `j_wv2xa0`), copied into a git worktree at `a969835`, it fails 543 cases and passes 54: the year-start controls and the cases where the old index happens to give the right month. At `3975753` all 597 pass. At `3975753` (job `j_sczx0u`) the JSBACH tracer tests pass 5 of 5, and the slow CLM class 6 of 6 in 7.3 minutes. The whole suite failed one test: `test_no_experiment_writes_a_record_count_into_its_code`, because the new `compare_sasu_fnew_methods.py` docstring wrote "101 records". The next commit rewords it; the run at the final commit is in the item's report.
- **Nothing scheduled changes:** a search of the 99 steps of the experiment runner and every script the Snakefile runs (142 scripts, `.reports/scheduled_search.txt`) finds no `_dX`, `_impulse`, `CLM5_jax` or `month_index`. `predict_fnew` appears only as `06a_lognormal_turnover_sensitivity.py`'s own function of that name. The `.pA(` hits are continuum models', and the scheduled scripts that build JSBACH or CLM5 use only their annual-mean operators.
- **The paper and supplement text were not checked:** neither is in the repository, and the lead has no record of where they live. No pipeline step behind a paper or supplement figure or table passes through the index.
- **Found on the way:** `docs/notes/modeling/jsbach_fnew_sasu_normalization.md` still quoted the default-tolerance gap from part 2 (1.49e-2 at 200 years) as the annual-mean cost, and built a Jensen's-inequality argument on it. It now gives the tight-solve numbers. `JSBACH.run` called `self._dX(X, t)` with its arguments swapped; nothing calls it (fixed on landing, below).

## Runs (oort, `/home/yinonmb/projects/item84_old_checks`; setup by note 0006's `setup` stage, job `j_dwbtch`)

| Stage | Job | Commit | Result |
|---|---|---|---|
| JSBACH diagnosis (`.reports/jsbach_diag.py`, `jsbach_diag2.py`) | `j_myxctl`, `j_ahbpzm` | `2c6dbcf`, `fb69f42` | above |
| `constraint 2c6dbcf`, `constraint HEAD`, `oldtail` (soil_diskin's loader only) | `j_6l9aa1` | `fb69f42` | above; 20 of 20 steps ok |
| rate fits at Yinon's code (`.reports/rate_fits_2ba0883.sh`) | `j_rixwl5` | `2ba0883` | 1e-7 against his Mac table, 4e-16 against today's old-tail fits |
| `jsbach 2c6dbcf`, `jsbach HEAD`, `oldtail` (both loaders), `remake` | `j_gvny57` | `3f5694e` | 1 failed, 4 passed; 5 passed; 20 of 20 ok; 20 of 20 ok |
| `clmslow` (in the checkout) | `j_xrd2os` | `3f13516` | 2 failed, 3 passed |
| `clmslow 2c6dbcf`, CLM diagnosis (`.reports/clm_diag.py`) | `j_omkle6` | `b72e348` | 2 failed, 3 passed; above |
| `clmslow HEAD` | see the item's report | final | see the item's report |
| month index, both models (`.reports/month_diag.py`) | `j_ytqs4i` | `a969835` | part 5 |
| CLM4.5 pool orbit (`.reports/month_pools.py`) | `j_yxnl2t` | `a969835` | part 5 |
| CLM4.5 spin-up checks, calendar month (`.reports/month_spun.py`) | `j_hpcksh`, `j_sohcgy` | `a969835`, `60dfa6f` | part 5 |
| every site, both models (`.reports/month_sites.py`) | `j_fvz0jn` | `bfc745f` | part 5 |
| CLM4.5 pool yearly means at 1e-8 (`.reports/month_clm_means.py`) | `j_h0l7on` | `bfc745f` | part 5 |
| exact orbit table (`notebooks/experimental/monthly_orbit.py`) | `j_h2bkbp` | `a0e2943` | `.reports/p5_orbit_table.csv`; part 5 |
| `compare_sasu_fnew_methods.py`, like with like | `j_1mf3nv` | `a0e2943` | 2.1e-2 at most; part 5 |
| tests' sites and site 0 on the exact orbit (`.reports/p5_exact_checks.py`); CLM4.5 relative gaps | `j_kuw7e8`, `j_kosupf` | `a0e2943` | part 5 |
| calendar check at `a969835` in a worktree, then at the fix (`.reports/proof_calendar.sh`) | `j_wv2xa0` | `3975753` | 543 failed, 54 passed; then 597 passed |
| JSBACH tracer tests, slow CLM class, whole suite (`.reports/proof_suite.sh`) | `j_sczx0u` | `3975753` | 5 passed; 6 passed; 1 failed (a record count in a docstring), 1186 passed, 13 skipped |
| `tests` | see the item's report | final | see the item's report |

## Left as they are

- What the annual-mean approximation costs the paper's CLM4.5 and JSBACH predictions: measured per record in part 5, judged on a new item.
- The 56 other old tracked files under `figures/experimental` that note 0005 left as they are: no scheduled step makes them, or their producer is unknown.
