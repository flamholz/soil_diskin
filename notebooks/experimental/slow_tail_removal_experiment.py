"""Refit lognormal rate distributions after removing their slow tail.

Run: .venv/bin/python notebooks/experimental/slow_tail_removal_experiment.py

Input rates are lognormal conditioned on k >= 1/cutoff. Pin C/I (turnover)
exactly with the analytic truncated-lognormal moment, and fit sigma to Fm.
Search multiple roots and prefer the largest sigma, as in the bulk fitter.
The infinite-sigma Pareto limit is included, avoiding an arbitrary upper
width bound. If Fm is unattainable, retain the smallest-Fm-error compromise
and label it explicitly. New-carbon observations never enter fitting.

Evaluate 10 <= labeling duration <= 100 using the existing bulk observations.
Report all-record and calibration-matched comparisons against the saved full
lognormal fits. Primary RMSE gives each location equal weight. Paired bootstrap
resamples whole locations; its intervals describe sampling across this existing
development dataset, not measurement uncertainty or fresh validation.
"""

import argparse
import hashlib
from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.special import log_ndtr, ndtr, ndtri_exp, roots_legendre

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from soil_diskin.exact_width import exact_roots  # noqa: E402
from soil_diskin.experimental.lognormal import diskin_C_of_t, lognormal_radiocarbon  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir  # noqa: E402
from notebooks.experimental.slow_tail_shape_experiment import radio_response  # noqa: E402

INPUT = ROOT/'results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv'
OBS = ROOT/'results/processed_balesdent_2018.csv'
OUTPUT = ROOT/'results/experimental/slow_tail_removal'
CUTOFFS = [100., 300., 1000., 10000.]
FIT_TOL = 1e-7


def truncated_log_turnover(mu, sigma, cutoff):
    lc = -np.log(cutoff)
    return (-mu+sigma*sigma/2 + log_ndtr((mu-sigma*sigma-lc)/sigma)
            - log_ndtr((mu-lc)/sigma))


def pin_mu(turnover, sigma, cutoff):
    """Turnover decreases monotonically with mu, from cutoff toward zero."""
    if not 0 < turnover < cutoff or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('require 0 < turnover < cutoff and positive finite sigma')
    low = -np.log(cutoff)-10-sigma*sigma*cutoff/(cutoff-turnover)-10*sigma
    high = -np.log(turnover)+sigma*sigma
    return brentq(lambda mu: truncated_log_turnover(mu, sigma, cutoff)-np.log(turnover),
                  low, high, xtol=1e-10)


class TruncatedEvaluator:
    """Probability-space quadrature of resident carbon with cached atmosphere."""

    def __init__(self, atm, order=512):
        self.atm = atm
        nodes, weights = roots_legendre(order)
        self.probability, self.weights = (nodes+1)/2, weights/2
        self.log_rates = np.arange(-10., 30.001, .005)
        self.fm_response = PchipInterpolator(self.log_rates,
            [radio_response(atm, np.exp(u)) for u in self.log_rates])

    def predict(self, turnover, sigma, cutoff, times=()):
        if not 0 < turnover < cutoff:
            raise ValueError('turnover must be below the maximum component timescale')
        lc = -np.log(cutoff)
        if np.isinf(sigma):
            # At fixed turnover, the sigma -> infinity resident density is
            # Pareto(k_min, alpha), with alpha=cutoff/(cutoff-turnover).
            alpha = cutoff/(cutoff-turnover)
            u = lc-np.log1p(-self.probability)/alpha
            mu, turnover_error = np.nan, 0.
        else:
            mu = pin_mu(turnover, sigma, cutoff)
            m = mu-sigma*sigma
            log_survival = log_ndtr((m-lc)/sigma)
            u = m-sigma*ndtri_exp(log_survival+np.log1p(-self.probability))
            turnover_error = np.expm1(truncated_log_turnover(mu, sigma, cutoff)-np.log(turnover))
        assert u.min() >= lc-1e-8
        k = np.exp(u)
        fm = np.sum(self.weights*self.fm_response(np.clip(u, self.log_rates[0], self.log_rates[-1])))
        times = np.asarray(times)
        fnew = np.sum(self.weights*(-np.expm1(-times[:, None]*k)), axis=1)
        return dict(mu=mu, fm=float(fm), fnew=fnew, turnover_relative_error=float(turnover_error))

    def support_fm_floor(self, cutoff):
        """Necessary Fm floor for ANY rate mixture with this support (no T constraint).

        Search all local minima of the cached kernel and its fast-rate limit.
        Values above this floor are not automatically feasible at a given T.
        """
        u = np.r_[-np.log(cutoff), self.log_rates[self.log_rates > -np.log(cutoff)]]
        h = self.fm_response(u)
        candidates = [h[0], h[-1], self.atm.fm[0]]
        for i in np.flatnonzero((h[1:-1] < h[:-2]) & (h[1:-1] < h[2:]))+1:
            candidates.append(minimize_scalar(self.fm_response, bounds=(u[i-1], u[i+1]),
                                              method='bounded').fun)
        return float(min(candidates))


def fit_truncated(evaluator, turnover, fm, cutoff):
    """One-dimensional profile fit, including the broadest limiting distribution."""
    grid = np.geomspace(.01, 64., 161)

    def response(sigma):
        return evaluator.predict(turnover, sigma, cutoff)['fm']

    values = np.array([response(sigma) for sigma in grid])
    limit_fm = response(np.inf)
    # Only extend the finite scan if a root lies between its endpoint and limit.
    while (values[-1]-fm)*(limit_fm-fm) < 0 and grid[-1] < 2048:
        grid = np.r_[grid, 2*grid[-1]]
        values = np.r_[values, response(grid[-1])]
    roots = grid[np.abs(values-fm) < 1e-11].tolist()
    for i in np.flatnonzero((values[:-1]-fm)*(values[1:]-fm) < 0):
        roots.append(brentq(lambda s: response(s)-fm, grid[i], grid[i+1], xtol=1e-10))
    if abs(limit_fm-fm) < 1e-11:
        roots.append(np.inf)
    # Add the exact sigmas the scan's sign changes miss, two inside one grid step (soil_diskin.exact_width); a root
    # the scan found already keeps its value. The broadest is taken; the Pareto limit, when exact, is the broadest.
    for root in exact_roots(lambda s: response(s)-fm, grid, values-fm, tol=FIT_TOL):
        if not np.any(np.abs(np.array(roots) - root.x) <= 1e-9*max(1., root.x)):
            roots.append(root.x)
    if roots:
        sigma = max(roots)
    else:
        candidates = [(grid[0], abs(values[0]-fm)), (grid[-1], abs(values[-1]-fm)),
                      (np.inf, abs(limit_fm-fm))]
        error = np.abs(values-fm)
        for i in np.flatnonzero((error[1:-1] < error[:-2]) & (error[1:-1] < error[2:]))+1:
            fit = minimize_scalar(lambda log_sigma: (response(np.exp(log_sigma))-fm)**2,
                                  bounds=(np.log(grid[i-1]), np.log(grid[i+1])), method='bounded',
                                  options={'xatol': 1e-10})
            candidates.append((np.exp(fit.x), np.sqrt(fit.fun)))
        sigma = min(candidates, key=lambda x: x[1])[0]
    result = evaluator.predict(turnover, sigma, cutoff)
    return dict(mu=result['mu'], sigma=sigma, fm_pred=result['fm'], fm_residual=result['fm']-fm,
                turnover_relative_error=result['turnover_relative_error'], root_count=len(roots),
                pareto_limit=bool(np.isinf(sigma)),
                calibration_status='calibrated' if abs(result['fm']-fm) < FIT_TOL else 'fm_compromise')


def cluster_scores(frame, draws=10000, seed=20261023):
    """Paired whole-location bootstrap; each location has equal primary weight."""
    x = frame.copy()
    x['squared_error'] = (x.predicted_fnew-x.observed_fnew)**2
    x['baseline_squared_error'] = (x.baseline_fnew-x.observed_fnew)**2
    x['error'] = x.predicted_fnew-x.observed_fnew
    groups = x.groupby(['Latitude', 'Longitude'])[['squared_error', 'baseline_squared_error', 'error']].mean()
    n = len(groups)
    if not n:
        return dict(n_records=0, n_locations=0)
    rmse, baseline_rmse = np.sqrt(groups[['squared_error', 'baseline_squared_error']].mean())
    result = dict(n_records=len(x), n_locations=n, rmse=rmse, baseline_rmse=baseline_rmse,
                  delta_rmse=rmse-baseline_rmse, bias=groups.error.mean(),
                  record_rmse=np.sqrt(x.squared_error.mean()),
                  baseline_record_rmse=np.sqrt(x.baseline_squared_error.mean()))
    if n >= 2:
        donor = np.random.default_rng(seed).integers(n, size=(draws, n))
        boot = np.sqrt(groups.squared_error.to_numpy()[donor].mean(axis=1))
        base = np.sqrt(groups.baseline_squared_error.to_numpy()[donor].mean(axis=1))
        result.update(rmse_q025=np.quantile(boot, .025), rmse_q975=np.quantile(boot, .975),
                      delta_rmse_q025=np.quantile(boot-base, .025),
                      delta_rmse_q975=np.quantile(boot-base, .975))
    return result


def make_figures(predictions, scores, calibration, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    cut = calibration.cutoff_years.to_numpy()
    ax = axes[0]
    ax.bar(np.arange(4), calibration.n_calibrated, color='#237e96')
    ax.set(xticks=np.arange(4), xticklabels=[f'{c:,.0f}' for c in cut], ylim=(0, len(predictions.record.unique())*1.08),
           title='Can turnover and Fm still be fitted?', xlabel='Maximum component timescale (years)',
           ylabel='Records with matching calibration')
    for i, row in calibration.iterrows():
        ax.text(i, row.n_calibrated+2, f'{int(row.n_calibrated)}/{int(row.n_records)}', ha='center')
    ax = axes[1]
    all_scores = scores[scores.cohort.eq('all_10_100')]
    for row in all_scores.itertuples():
        x = CUTOFFS.index(row.cutoff_years)
        ax.errorbar(x, row.rmse*100, yerr=np.array([[row.rmse-row.rmse_q025], [row.rmse_q975-row.rmse]])*100,
                    fmt='o', color='#bf7638', capsize=4)
    baseline = all_scores.iloc[0].baseline_rmse
    ax.axhline(100*baseline, color='#333333', ls='--', label='Full lognormal')
    ax.set(xticks=np.arange(4), xticklabels=[f'{c:,.0f}' for c in cut],
           xlabel='Maximum component timescale (years)', ylabel='Location-balanced RMSE (percentage points)',
           title='10–100-year observations: all records')
    ax.legend(frameon=False, fontsize=9)
    ax = axes[2]
    sub = predictions[predictions.in_evaluation & predictions.cutoff_years.eq(10000)]
    ax.plot([0, 1], [0, 1], color='#888888', lw=1)
    ax.scatter(sub.observed_fnew, sub.baseline_fnew, s=22, alpha=.65, color='#333333', label='Full lognormal')
    ax.scatter(sub.observed_fnew, sub.predicted_fnew, s=24, alpha=.7, color='#237e96', label='No rates slower than 10,000 y')
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Observed new-carbon fraction', ylabel='Predicted new-carbon fraction',
           title='Deep-tail removal: paired predictions')
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.13)
        ax.set_axisbelow(True)
    fig.suptitle('Does removing slow carbon reduce predictive accuracy?', fontsize=17, y=.98)
    fig.text(.5, .04, 'Turnover fixed; radiocarbon refitted. Orange scores include Fm compromises.\n'
             'Error bars: paired location-bootstrap 95% intervals. Evaluation observations are excluded from fitting.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.065, right=.98, bottom=.23, top=.80, wspace=.32)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(output/f'tail_removal_comparison.{extension}', dpi=210)
    plt.close(fig)


def main(output=OUTPUT, limit=None, draws=10000, figure_dir=None, overwrite_figures=False):
    output = Path(output)
    require_empty_output(output)
    figures = run_figure_dir(output, figure_dir, overwrite_figures)
    inputs, observations = read_output(INPUT), read_output(OBS)
    align = ['Latitude', 'Longitude', 'Ctotal_0-100estim']
    np.testing.assert_allclose(inputs[align], observations[align], rtol=1e-12, atol=1e-12)
    if limit is not None:
        inputs, observations = inputs.iloc[:limit].copy(), observations.iloc[:limit].copy()
    assert inputs.calibration_status.eq('calibrated').all()
    output.mkdir(parents=True, exist_ok=True)
    inputs.to_csv(output/'input_fits.csv', index=False)
    observations.to_csv(output/'observations.csv', index=False)
    sources = [INPUT, OBS, Path(__file__), ROOT/'data/14C_atm_annot.csv',
               ROOT/'soil_diskin/experimental/lognormal.py', ROOT/'soil_diskin/radiocarbon_utils.py',
               ROOT/'notebooks/experimental/slow_tail_shape_experiment.py']
    metadata = dict(method=__doc__, cutoffs_years=CUTOFFS, n_records=len(inputs),
                    quadrature_order=512, check_order=1024, fm_match_tolerance=FIT_TOL,
                    bootstrap_draws=draws, bootstrap_seed=20261023,
                    scoring='Equal weight per location; paired whole-location bootstrap; record RMSE also saved.',
                    calibration='Turnover exactly pinned; minimum Fm error; broadest root preferred; sigma-infinity limit included.',
                    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    with run_record(output/'run.json', metadata):
        atm = load_atm14c(str(ROOT/'data/14C_atm_annot.csv'))
        evaluator, fine = TruncatedEvaluator(atm, 512), TruncatedEvaluator(atm, 1024)
        floors = {c: evaluator.support_fm_floor(c) for c in CUTOFFS}
        metadata['support_only_fm_floors'] = floors
        rows = []
        for i, row in inputs.iterrows():
            duration, observed = observations.loc[i, ['Duration_labeling', 'total_fnew']]
            baseline = diskin_C_of_t([duration], row.mu, row.sigma)[0]/row.turnover
            reference_fm = lognormal_radiocarbon(atm, row.turnover, row.pred, rtol=1e-9)
            assert abs(reference_fm-row.fm) < 1e-8
            for cutoff in CUTOFFS:
                fit = fit_truncated(evaluator, row.turnover, row.fm, cutoff)
                pred = evaluator.predict(row.turnover, fit['sigma'], cutoff, [duration])
                refined = fine.predict(row.turnover, fit['sigma'], cutoff, [duration])
                rows.append(dict(record=i, Latitude=row.Latitude, Longitude=row.Longitude,
                    cutoff_years=cutoff, turnover=row.turnover, fm_observed=row.fm,
                    duration_years=duration, observed_fnew=observed, baseline_fnew=baseline,
                    in_evaluation=bool(10 <= duration <= 100 and 0 <= observed <= 1),
                    baseline_tail_stock_fraction=ndtr((-np.log(cutoff)-row.mu+row.sigma**2)/row.sigma),
                    support_fm_floor=floors[cutoff], support_excluded=bool(row.fm < floors[cutoff]-FIT_TOL),
                    predicted_fnew=pred['fnew'][0], fm_quadrature_difference=refined['fm']-pred['fm'],
                    fnew_quadrature_difference=refined['fnew'][0]-pred['fnew'][0],
                    refined_fm_residual=refined['fm']-row.fm, **fit))
            if (i+1) % 10 == 0 or i+1 == len(inputs):
                print(f'Fitted {i+1}/{len(inputs)} records', flush=True)
                pd.DataFrame(rows).to_csv(output/'predictions.csv', index=False)
        predictions = pd.DataFrame(rows)
        score_rows, calibration_rows = [], []
        for cutoff, group in predictions.groupby('cutoff_years'):
            evaluation = group[group.in_evaluation]
            matched = group.calibration_status.eq('calibrated')
            calibration_rows.append(dict(cutoff_years=cutoff, n_records=len(group),
                n_calibrated=int(matched.sum()), n_support_excluded=int(group.support_excluded.sum()),
                n_pareto_limit=int(group.pareto_limit.sum()), median_abs_fm_residual=group.fm_residual.abs().median(),
                max_abs_fm_residual=group.fm_residual.abs().max(),
                n_evaluation=len(evaluation), n_evaluation_calibrated=int(evaluation.calibration_status.eq('calibrated').sum()),
                n_evaluation_support_excluded=int(evaluation.support_excluded.sum())))
            for cohort, frame in [('all_10_100', evaluation),
                                  ('calibrated_10_100', evaluation[evaluation.calibration_status.eq('calibrated')])]:
                score_rows.append(dict(cutoff_years=cutoff, cohort=cohort, **cluster_scores(frame, draws)))
        scores, calibration = pd.DataFrame(score_rows), pd.DataFrame(calibration_rows)
        predictions.to_csv(output/'predictions.csv', index=False)
        scores.to_csv(output/'scores.csv', index=False)
        calibration.to_csv(output/'calibration_summary.csv', index=False)
        metadata['max_quadrature_fm_difference'] = predictions.fm_quadrature_difference.abs().max()
        metadata['max_quadrature_fnew_difference'] = predictions.fnew_quadrature_difference.abs().max()
        metadata['max_turnover_relative_error'] = predictions.turnover_relative_error.abs().max()
        exact = predictions[predictions.calibration_status.eq('calibrated')]
        metadata['max_refined_fm_error_calibrated'] = exact.refined_fm_residual.abs().max()
        assert metadata['max_quadrature_fm_difference'] < 2e-6
        assert metadata['max_quadrature_fnew_difference'] < 2e-6
        assert metadata['max_turnover_relative_error'] < 1e-7
        assert metadata['max_refined_fm_error_calibrated'] < 2e-6
        assert not (exact.support_excluded).any()
        figures.mkdir(parents=True, exist_ok=True)
        make_figures(predictions, scores, calibration, figures)
        print(calibration.to_string(index=False), flush=True)
        print(scores.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    add_figure_arguments(parser)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--bootstrap-draws', type=int, default=10000)
    args = parser.parse_args()
    main(args.output_dir, args.limit, args.bootstrap_draws, figure_dir=args.figure_dir,
         overwrite_figures=args.overwrite_figures)
