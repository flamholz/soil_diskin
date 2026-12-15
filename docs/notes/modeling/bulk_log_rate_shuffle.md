# Does the bulk log-rate correlation survive shuffled radiocarbon?

Yes. After 1,000 permutations of radiocarbon across fixed turnover records,
both models retain strong mean–SD correlations. The original Pearson
correlations and regression slopes are typical of the shuffled results.
The original rank correlations are lower than most shuffled results, so
this does not mean that the original pairing contains no information.

## Experiment

Use the same 99 bulk records at 74 locations as the
[analytical moment comparison](bulk_log_rate_moments.md). Keep every observed
turnover time in its original row and randomly permute the 99 fraction-modern
(Fm) values without replacement. This preserves both empirical marginal
distributions, including duplicate values, while breaking their pairing.
Use 1,000 permutations from NumPy's default generator with seed 20261019.
Original pairings can recur by chance; these are ordinary permutations,
not forced derangements. Both models use exactly the same permutations.

There are 97 distinct turnover values and 74 distinct Fm values, hence
7,178 possible distinct pairs. Fit each pair once per model (14,356 total
fits), and assemble each permutation using the resulting exact fit table.
This is a repeated **refitting experiment**, with memoization of identical
inputs; it does not use a linear surrogate or parameter interpolation.

Refit the original pairs with the same solver used for the shuffled pairs.
Compute Pearson correlation, Spearman rank correlation, and ordinary
least-squares slope and intercept. The regression orientation matches the
figure: **SD of ln(k) on mean of ln(k)**. Natural logarithms and rates in
yr⁻¹ are used throughout.

## Main results

The intervals below contain the central 95% of the shuffled reference
distribution; they are not confidence intervals on the original statistics.

| Model / statistic | Original refit | Shuffle median | Shuffle 2.5–97.5% range | Fraction of shuffles below original |
|---|---:|---:|---:|---:|
| Lognormal / Pearson r | 0.928167 | 0.932580 | 0.904834–0.953740 | 0.346 |
| Lognormal / SD-on-mean slope | 0.216502 | 0.213494 | 0.200461–0.224500 | 0.690 |
| Hockey stick / Pearson r | 0.982762 | 0.984185 | 0.977463–0.989119 | 0.317 |
| Hockey stick / SD-on-mean slope | 0.440481 | 0.436372 | 0.427300–0.444748 | 0.811 |

Both original Pearson correlations and both original slopes are inside
their shuffled 95% ranges. Destroying the actual turnover–Fm pairing
therefore does not destroy either the strong positive correlation or its
approximate slope. In particular, the shallower slope relative to the
fixed-turnover curve is also reproduced by the shuffled inputs.

The ranking contains an additional nuance:

| Model / statistic | Original refit | Shuffle median | Shuffle 2.5–97.5% range | Fraction of shuffles below original |
|---|---:|---:|---:|---:|
| Lognormal / Spearman rho | 0.871551 | 0.924422 | 0.882399–0.951137 | 0.014 |
| Hockey stick / Spearman rho | 0.969251 | 0.981540 | 0.969580–0.988089 | 0.023 |

The actual pairings produce somewhat less monotonic ordering than the
shuffles, especially for lognormal. This leaves room for data-specific
structure in the scatter, but the original pairing does not make the
overall Pearson correlation unusually strong. The hockey-stick rank result
is near the reference interval boundary and should not be overstated.

## Interpretation

This supports a **model-and-marginal-distribution explanation** for the
strong parameter correlation. The calibration maps the observed ranges of
turnover and radiocarbon into a narrow, positively sloped region of
log-rate moment space, even when those measurements are paired randomly.
An additional biological law relating mean log rate to log-rate spread is
not needed to obtain this pattern.

This is not a demonstration that the measurements are spurious, that soil
heterogeneity is unreal, or that the fitted distributions are physically
correct. The shuffled experiment retains the real marginal distributions,
which themselves contain environmental and biological information. It
tests whether the *specific pairing* is necessary for the observed summary
correlation, conditional on those marginals, the models, atmospheric history,
and calibration procedure.

There are repeated locations in the 99-record pool. The fractions and ranges
above are descriptive record-level reference results, not formal significance
claims under spatial independence or a clustered sampling design. The
experiment does not simulate measurement uncertainty, identify true rate
distributions, or provide independent predictive validation.

## Calibration and numerical checks

### Lognormal

Reuse `notebooks.03b_lognormal_calibration.fit_observation` unchanged, including
its three initial guesses, parameter bounds, strict stopping tolerances,
atmospheric-response cache, and preference for the higher-sigma exact solution.
All 7,178 pair fits have status `calibrated`. Maximum absolute Fm residual is
1.16e-14, and maximum relative turnover residual is 1.18e-14.
The 99 original refits reproduce the saved mu/sigma values exactly at the
precision inspected.

### Hockey stick

For any alpha, pin the measured turnover exactly with

\[
k_0=\frac{\Gamma(1+1/\alpha)}{T}.
\]

Scan 121 alpha values between 0.08 and 1, then Brent-refine every sign-changing
Fm residual bracket. Select the broadest solution if several are found.
Every one of the 7,178 pairs has exactly one detected root, so no tie-breaker
is exercised. Fitted alpha ranges from 0.124460 to 0.387626, well inside the
search bounds and the valid nonnegative rate-mixture domain.

The original hockey-stick implementation integrates across a discontinuous
annual atmospheric curve with adaptive infinite-interval quadrature. During
verification it reported roundoff/integration warnings, and its saved Fm
predictions differ from an annual-interval-resolved integral by up to
0.001617. To avoid carrying this integration error into the shuffle test,
use four Gauss–Legendre nodes per atmospheric interval, a geometric sub-year
grid, and a geometric far-tail grid to one million years. Preserve the
original hockey-stick atmospheric interpolator and its extrapolation.
Production calibration files are unchanged.

Doubling the quadrature order from four to eight changes predicted Fm by
at most 5.71e-9 over 18 check combinations spanning the full search shape
range and the observed turnover range. The omitted tail is negligible from
radioactive decay. Additional checks verify the exact single-rate,
constant-atmosphere Fm and recover a known synthetic hockey-stick fit.

All 7,178 fitted pairs match target Fm to within 1.61e-12 and turnover to
relative error below 8.9e-16. Original and shuffled pairs both use this same
resolved integration, so the comparison is internally consistent.

Refitting the originals changes Pearson r from the saved 0.982739 to
0.982762, and the slope from 0.440575 to 0.440481. These changes are small
relative to the shuffle ranges. The maximum individual changes in mean
and SD of log rate are 0.06851 and 0.03864, respectively. The refitted
Spearman value is 0.969251 versus the saved 0.969993; this small numerical
change is one reason to treat the borderline rank-reference result cautiously.

## Reproduction and outputs

[Reproduction script](../../../notebooks/experimental/bulk_log_rate_shuffle.py):

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python notebooks/experimental/bulk_log_rate_shuffle.py \
  --output-dir results/experimental/bulk_log_rate_shuffle_reproduction \
  --n-permutations 1000 --seed 20261019 --n-jobs 4

.venv/bin/python -m pytest -q tests/test_bulk_log_rate_shuffle.py tests/test_bulk_log_rate_moments.py
```

Use a new output directory. Existing runs are preserved. The completed run
is in `results/experimental/bulk_log_rate_shuffle_completed`. An initial
attempt completed lognormal fits but failed when serializing a SciPy
function for the hockey-stick workers. The completed run uses threads and
reuses the unchanged, verified lognormal fit table from that attempt.
Input ordering, targets, fit statuses, and residuals are checked; source
and reused-table hashes are recorded. Both relevant tests and lint pass.

- [Comparison figure (PNG)](../../../results/experimental/bulk_log_rate_shuffle_completed/shuffle_comparison.png)
- [Comparison figure (PDF)](../../../results/experimental/bulk_log_rate_shuffle_completed/shuffle_comparison.pdf)
- [Summary statistics](../../../results/experimental/bulk_log_rate_shuffle_completed/summary.csv)
- [All 1,000 permutation statistics per model](../../../results/experimental/bulk_log_rate_shuffle_completed/permutation_statistics.csv)
- [Original refits and saved-value comparison](../../../results/experimental/bulk_log_rate_shuffle_completed/original_refits.csv)
- [First shuffled realization](../../../results/experimental/bulk_log_rate_shuffle_completed/first_shuffle_refits.csv)
- [All lognormal pair fits](../../../results/experimental/bulk_log_rate_shuffle_completed/lognormal_pair_fits.csv)
- [All hockey-stick pair fits](../../../results/experimental/bulk_log_rate_shuffle_completed/hockey_stick_pair_fits.csv)
- [Fm donor row indices](../../../results/experimental/bulk_log_rate_shuffle_completed/fm_donor_rows.npy)
- [Run metadata and validation](../../../results/experimental/bulk_log_rate_shuffle_completed/run.json)
