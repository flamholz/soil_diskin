"""Pointwise SOC-response bounds over arbitrary nonnegative rate mixtures.

Run: MPLCONFIGDIR=/tmp/soil_diskin_mpl .venv/bin/python \
    notebooks/experimental/slow_tail_identifiability_experiment.py

At steady state resident weights q satisfy sum(q)=1, sum(k*q)=1/T,
and sum(H14(k)*q)=Fm. Optimize sum((1-exp(-k*t))*q) at 10, 30, 100
years, plus observed labeling durations in that range. Compare free tail
mass, mass fixed to the saved lognormal fit, and removal of k < 1/cutoff.
Also bound the tail mass itself using only T and Fm. All rates can change.

Use exact nominal measurements: these are identification bounds, not
confidence intervals. No observation of f_new enters any optimization.
Each extremum is a separate distribution; endpoints need not be attainable
simultaneously. Fixing lognormal tail mass is an additional model assumption.

Solve on a finite log-rate grid, then repeat EVERY LP on a nested grid with
half the spacing and expanded support. Report refined bounds and grid changes.
Arbitrary mixtures include sparse atoms and implausibly fast/slow components;
these are information limits under the existing steady-state model, not fits
or probability statements about biologically plausible distributions.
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
from scipy.optimize import linprog
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from soil_diskin.experimental.lognormal import diskin_C_of_t  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir  # noqa: E402
from notebooks.experimental.slow_tail_shape_experiment import radio_response  # noqa: E402

INPUT = ROOT/'results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv'
OBS = ROOT/'results/processed_balesdent_2018.csv'
OUTPUT = ROOT/'results/experimental/slow_tail_identifiability'
CUTOFFS = [100., 300., 1000., 10000.]
TIMES = [10., 30., 100.]


class RateMixture:
    """Well-scaled moment LP with resident weights recovered after solving.

    x_j = q_j*(1+T*k_j)/2 has unit mass. Then q_j=s_j*x_j,
    s_j=2/(1+T*k_j). Constraints sum(x)=sum(s*x)=1 enforce both
    resident normalization and T*sum(k*q)=1, with bounded coefficients.
    """

    def __init__(self, rates, fm_response, turnover, fm, cutoff=None, tail_mass=None):
        self.rates, self.fm_response = np.asarray(rates), np.asarray(fm_response)
        self.turnover, self.fm = turnover, fm
        self.scale = 2/(1+turnover*self.rates)
        self.matrix = np.array([np.ones(len(rates)), self.scale, self.scale*self.fm_response])
        self.target = np.array([1., 1., fm])
        if tail_mass is not None:
            self.matrix = np.vstack([self.matrix, self.scale*(self.rates < 1/cutoff)])
            self.target = np.r_[self.target, tail_mass]

    def extrema(self, response):
        # Necessary support checks also avoid degenerate infeasibility searches
        # when every candidate's radiocarbon response exceeds the measurement.
        if (self.fm < self.fm_response.min()-1e-12
                or self.fm > self.fm_response.max()+1e-12
                or 1/self.turnover < self.rates.min()-1e-12
                or 1/self.turnover > self.rates.max()+1e-12):
            return None
        response = np.asarray(response, dtype=float)
        cost = self.scale*response
        results = []
        for sign in [1., -1.]:
            fit = linprog(sign*cost, A_eq=self.matrix, b_eq=self.target,
                          bounds=(0., None), method='highs',
                          options={'primal_feasibility_tolerance': 1e-10,
                                   'dual_feasibility_tolerance': 1e-10})
            if fit.status == 4:
                # Dual simplex can report "Unknown" on an infeasible support;
                # obtain a definitive result with the independent IPM algorithm.
                fit = linprog(sign*cost, A_eq=self.matrix, b_eq=self.target,
                              bounds=(0., None), method='highs-ipm',
                              options={'primal_feasibility_tolerance': 1e-10,
                                       'dual_feasibility_tolerance': 1e-10})
            if fit.status == 2:
                return None
            if not fit.success:
                raise RuntimeError(f'Rate-mixture optimization failed: {fit.message}')
            # Restore tiny coefficients discarded by HiGHS on the active support.
            active = np.flatnonzero(fit.x > 0)
            polished = np.linalg.lstsq(self.matrix[:, active], self.target, rcond=None)[0]
            assert polished.min() >= -1e-11
            x = np.zeros(len(self.rates))
            x[active] = np.maximum(polished, 0.)
            q = self.scale*x
            residual = np.sum(self.matrix*x, axis=1)-self.target
            input_error = self.turnover*np.sum(self.rates*q)-1
            dual = fit.eqlin.marginals
            reduced = sign*cost-np.sum(self.matrix*dual[:, None], axis=0)
            gap = sign*np.sum(q*response)-np.sum(self.target*dual)
            assert np.max(np.abs(residual)) < 2e-9
            assert abs(input_error) < 2e-9
            assert abs(gap) < 2e-8 and reduced.min() > -2e-8
            results.append(dict(value=float(np.sum(q*response)), weights=q,
                max_moment_error=float(np.max(np.abs(residual))),
                input_relative_error=float(input_error), dual_gap=float(gap),
                dual_violation=float(max(0., -reduced.min()))))
        assert results[0]['value'] <= results[1]['value']+2e-9
        return results


def make_grids(atm, grid_size):
    coarse = np.linspace(-14., 5., grid_size)
    fine = np.linspace(-14., 5., 2*grid_size-1)
    extra_size = int(np.ceil(2/((coarse[1]-coarse[0])/2)))+1
    fine = np.r_[np.linspace(-16., -14., extra_size)[:-1], fine,
                 np.linspace(5., 6., extra_size//2+1)[1:]]
    # Separate sides of a strict cutoff: a boundary atom counts as fast. The
    # next representable rate below it approximates the slow-side limiting atom.
    boundaries = 1/np.asarray(CUTOFFS)
    grids = []
    for log_rates in [coarse, fine]:
        rates = np.unique(np.r_[10**log_rates, boundaries, np.nextafter(boundaries, 0.)])
        grids.append((rates, np.array([radio_response(atm, k) for k in rates])))
    return grids


def compare_grids(models, response_function):
    solutions = [model.extrema(response_function(model.rates)) for model in models]
    assert (solutions[0] is None) == (solutions[1] is None), 'Grid-dependent feasibility'
    if solutions[1] is None:
        return None
    coarse, fine = solutions
    # The refined grid contains the original candidates, so its range expands.
    assert fine[0]['value'] <= coarse[0]['value']+2e-8
    assert fine[1]['value'] >= coarse[1]['value']-2e-8
    return [(r, abs(r['value']-c['value'])) for c, r in zip(coarse, fine)]


def result_columns(results):
    if results is None:
        return dict(feasible=False)
    entry = dict(feasible=True)
    for bound, (solution, change) in zip(['min', 'max'], results):
        entry.update({f'value_{bound}': solution['value'], f'grid_change_{bound}': change})
    entry['max_moment_error'] = max(s['max_moment_error'] for s, _ in results)
    entry['max_input_relative_error'] = max(abs(s['input_relative_error']) for s, _ in results)
    entry['max_dual_gap'] = max(abs(s['dual_gap']) for s, _ in results)
    entry['max_dual_violation'] = max(s['dual_violation'] for s, _ in results)
    return entry


def summarize(bounds, mass_bounds, output):
    horizons = bounds[bounds.purpose.eq('horizon')].copy()
    horizons['width_pp'] = 100*(horizons.value_max-horizons.value_min)
    summary = horizons.groupby(['mode', 'cutoff_years', 'time_years'], dropna=False).agg(
        n_records=('record', 'size'), n_feasible=('feasible', 'sum'),
        median_lower=('value_min', 'median'), median_upper=('value_max', 'median'),
        median_width_pp=('width_pp', 'median'), max_width_pp=('width_pp', 'max')).reset_index()
    summary.to_csv(output/'summary.csv', index=False)
    observation = bounds[bounds.purpose.eq('observation')].copy()
    observation['inside_bounds'] = (observation.feasible
        & (observation.observed_fnew >= observation.value_min-1e-7)
        & (observation.observed_fnew <= observation.value_max+1e-7))
    observation['distance_to_bounds'] = np.where(observation.feasible,
        np.maximum(np.maximum(observation.value_min-observation.observed_fnew,
                              observation.observed_fnew-observation.value_max), 0.), np.nan)
    observation.to_csv(output/'observation_compatibility.csv', index=False)
    coverage = observation.groupby(['mode', 'cutoff_years'], dropna=False).agg(
        n_observations=('record', 'size'), n_calibration_feasible=('feasible', 'sum'),
        n_observations_compatible=('inside_bounds', 'sum'),
        median_distance=('distance_to_bounds', 'median')).reset_index()
    coverage.to_csv(output/'observation_summary.csv', index=False)
    mass_summary = mass_bounds.groupby('cutoff_years').agg(n_records=('record', 'size'),
        n_requiring_tail=('value_min', lambda s: int((s > 1e-7).sum())),
        median_lower=('value_min', 'median'), median_upper=('value_max', 'median'),
        median_lognormal_mass=('baseline_tail_mass', 'median')).reset_index()
    mass_summary.to_csv(output/'tail_mass_summary.csv', index=False)
    return summary, coverage, mass_summary


def make_figures(bounds, mass_bounds, summary, coverage, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    modes = [('free', '#333333', 'Free tail'), ('fixed', '#287b99', 'Tail mass fixed'),
             ('removed', '#c06d36', 'Tail removed')]
    for ax, cutoff in zip(axes, [300., 1000., 10000.]):
        for mode, color, label in modes:
            sub = summary[summary['mode'].eq(mode)
                          & (summary.cutoff_years.eq(cutoff) | summary.cutoff_years.isna())]
            if not sub.n_feasible.any():
                continue
            count = int(sub.iloc[0].n_feasible)
            ax.plot(sub.time_years, sub.median_lower*100, color=color, lw=1.7)
            ax.plot(sub.time_years, sub.median_upper*100, color=color, lw=1.7,
                    label=f'{label} ({count} feasible)')
            ax.fill_between(sub.time_years, sub.median_lower*100, sub.median_upper*100,
                            color=color, alpha=.06)
        ax.set(title=f'Slow tail: 1/k > {cutoff:,.0f} years', xscale='log', ylim=(0, 100),
               xticks=TIMES, xticklabels=['10', '30', '100'], xlabel='Prediction horizon (years)')
        ax.legend(fontsize=8, frameon=False, loc='upper left')
    axes[0].set_ylabel('Median lower / upper new-carbon fraction (%)')
    fig.suptitle('Turnover and radiocarbon permit a wide range of SOC responses', fontsize=16, y=.98)
    fig.text(.5, .045, 'Each line summarizes pointwise bounds over feasible records; cohorts differ when the tail is removed.\n'
             'Nominal constraints, arbitrary rate mixtures. Fixed masses come from the original lognormal fits.',
             ha='center', fontsize=10)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    fig.subplots_adjust(left=.07, right=.99, top=.8, bottom=.23, wspace=.2)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(output/f'response_bounds.{ext}', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    ax = axes[0]
    for i, cutoff in enumerate(CUTOFFS):
        group = mass_bounds[mass_bounds.cutoff_years.eq(cutoff)]
        ax.plot([i, i], [100*group.value_min.median(), 100*group.value_max.median()],
                lw=9, color='#287b99', alpha=.5)
        ax.scatter([i], [100*group.baseline_tail_mass.median()], color='#333333', s=40,
                   label='Original lognormal mass' if i == 0 else None, zorder=3)
    ax.set(xticks=range(4), xticklabels=[f'{c:,.0f}' for c in CUTOFFS], ylim=(0, 100),
           xlabel='Slow-tail threshold 1/k (years)', ylabel='Resident carbon in the slow tail (%)',
           title='Median feasible tail-mass ranges')
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    sub = coverage[coverage['mode'].eq('removed')]
    x = np.arange(len(sub))
    ax.bar(x-.17, sub.n_calibration_feasible, .32, color='#287b99', label='Turnover + Fm compatible')
    ax.bar(x+.17, sub.n_observations_compatible, .32, color='#c06d36', label='Also compatible with observed f_new')
    for xx, a, b in zip(x, sub.n_calibration_feasible, sub.n_observations_compatible):
        ax.text(xx-.17, a+1, str(a), ha='center', fontsize=10)
        ax.text(xx+.17, b+1, str(b), ha='center', fontsize=10)
    n = int(sub.iloc[0].n_observations)
    ax.set(xticks=x, xticklabels=[f'{c:,.0f}' for c in sub.cutoff_years], ylim=(0, n*1.22),
           xlabel='Maximum allowed component timescale (years)', ylabel=f'Records out of {n}',
           title='What remains possible after tail removal?')
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle('Slow-carbon mass is only partly identified by the data', fontsize=16, y=.98)
    fig.text(.5, .04, 'Compatibility asks whether some distribution can reproduce each observation; it is not a prediction score.\n'
             'Observed f_new is checked after optimization and is never used to constrain the bounds.', ha='center', fontsize=10)
    fig.subplots_adjust(left=.07, right=.98, top=.8, bottom=.23, wspace=.28)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(output/f'tail_mass_and_compatibility.{ext}', dpi=200)
    plt.close(fig)


def main(output=OUTPUT, grid_size=3601, limit=None, figure_dir=None, overwrite_figures=False):
    output = Path(output)
    require_empty_output(output)
    figures = run_figure_dir(output, figure_dir, overwrite_figures)
    inputs, observations = read_output(INPUT), read_output(OBS)
    align = ['Latitude', 'Longitude', 'Ctotal_0-100estim']
    np.testing.assert_allclose(inputs[align], observations[align], atol=1e-12, rtol=1e-12)
    if limit is not None:
        inputs, observations = inputs.iloc[:limit].copy(), observations.iloc[:limit].copy()
    assert grid_size >= 101
    assert inputs.calibration_status.eq('calibrated').all()
    output.mkdir(parents=True, exist_ok=True)
    inputs.to_csv(output/'input_fits.csv', index=False)
    observations.to_csv(output/'observations.csv', index=False)
    sources = [INPUT, OBS, Path(__file__), ROOT/'data/14C_atm_annot.csv',
               ROOT/'soil_diskin/experimental/lognormal.py', ROOT/'soil_diskin/radiocarbon_utils.py',
               ROOT/'notebooks/experimental/slow_tail_shape_experiment.py']
    metadata = dict(method=__doc__, cutoffs_years=CUTOFFS, times_years=TIMES,
        n_records=len(inputs), n_locations=len(inputs[align[:2]].drop_duplicates()),
        grid_size=grid_size, coarse_rate_support=[1e-14, 1e5], fine_rate_support=[1e-16, 1e6],
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    with run_record(output/'run.json', metadata):
        atm = load_atm14c(str(ROOT/'data/14C_atm_annot.csv'))
        grids = make_grids(atm, grid_size)
        metadata['actual_grid_sizes'] = [len(k) for k, _ in grids]
        rows, mass_rows, atoms = [], [], []
        for record, row in inputs.iterrows():
            duration, observed = observations.loc[record, ['Duration_labeling', 'total_fnew']]
            queries = [('horizon', t) for t in TIMES]
            if 10 <= duration <= 100 and 0 <= observed <= 1:
                queries.append(('observation', duration))
            times = sorted(set(t for _, t in queries))
            baseline = dict(zip(times, diskin_C_of_t(times, row.mu, row.sigma)/row.turnover))
            masses = {c: ndtr((-np.log(c)-row.mu+row.sigma**2)/row.sigma) for c in CUTOFFS}
            key = dict(record=record, Latitude=row.Latitude, Longitude=row.Longitude,
                       turnover=row.turnover, fm=row.fm)
            cases = [('free', np.nan)] + [(m, c) for m in ['fixed', 'removed'] for c in CUTOFFS]
            record_results = []
            free_results = {}
            for mode, cutoff in cases:
                models = []
                for k, h in grids:
                    keep = k >= 1/cutoff if mode == 'removed' else np.ones(len(k), dtype=bool)
                    models.append(RateMixture(k[keep], h[keep], row.turnover, row.fm,
                        cutoff=cutoff, tail_mass=masses[cutoff] if mode == 'fixed' else None))
                if mode == 'free':
                    for c in CUTOFFS:
                        result = compare_grids(models, lambda k: k < 1/c)
                        assert result is not None
                        mass_rows.append(dict(**key, cutoff_years=c, baseline_tail_mass=masses[c],
                                              **result_columns(result)))
                cache = {}
                for time in times:
                    cache[time] = compare_grids(models, lambda k: -np.expm1(-time*k))
                    if mode != 'removed':
                        assert cache[time] is not None
                        lo, hi = [s['value'] for s, _ in cache[time]]
                        assert lo-2e-5 <= baseline[time] <= hi+2e-5, 'Baseline outside feasible bounds'
                    record_results.append((mode, time, cache[time]))
                if mode == 'free':
                    free_results = cache
                for purpose, time in queries:
                    result = cache[time]
                    entry = dict(**key, mode=mode, cutoff_years=cutoff, time_years=time, purpose=purpose,
                        baseline_fnew=baseline[time], observed_fnew=observed if purpose == 'observation' else np.nan,
                        fixed_tail_mass=masses[cutoff] if mode == 'fixed' else np.nan,
                        **result_columns(result))
                    rows.append(entry)
                    if result is not None:
                        for bound, (solution, _) in zip(['min', 'max'], result):
                            for j in np.flatnonzero(solution['weights'] > 0):
                                k, q = models[1].rates[j], solution['weights'][j]
                                atoms.append(dict(record=record, mode=mode, cutoff_years=cutoff,
                                    time_years=time, purpose=purpose, bound=bound, rate_per_year=k,
                                    resident_weight=q, input_weight=row.turnover*k*q))
            # Restricted/fixed feasible sets must be subsets of the free one.
            for mode, time, result in record_results:
                if result is None or mode == 'free':
                    continue
                free = free_results[time]
                assert result[0][0]['value'] >= free[0][0]['value']-2e-8
                assert result[1][0]['value'] <= free[1][0]['value']+2e-8
            if (record+1) % 10 == 0 or record+1 == len(inputs):
                print(f'Bounded {record+1}/{len(inputs)} records on both grids', flush=True)
                pd.DataFrame(rows).to_csv(output/'bounds.csv', index=False)
                pd.DataFrame(mass_rows).to_csv(output/'tail_mass_bounds.csv', index=False)
                pd.DataFrame(atoms).to_csv(output/'extremal_weights.csv', index=False)
        bounds, mass_bounds = pd.DataFrame(rows), pd.DataFrame(mass_rows)
        all_results = pd.concat([bounds, mass_bounds], ignore_index=True)
        metadata['max_grid_change'] = all_results[['grid_change_min', 'grid_change_max']].max().max()
        for name in ['max_moment_error', 'max_input_relative_error', 'max_dual_gap', 'max_dual_violation']:
            metadata[name] = all_results[name].max()
        assert metadata['max_grid_change'] < 2e-5
        summary, coverage, mass_summary = summarize(bounds, mass_bounds, output)
        figures.mkdir(parents=True, exist_ok=True)
        make_figures(bounds, mass_bounds, summary, coverage, figures)
        print(mass_summary.to_string(index=False), flush=True)
        print(coverage.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    add_figure_arguments(parser)
    parser.add_argument('--grid-size', type=int, default=3601)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    main(args.output_dir, args.grid_size, args.limit, figure_dir=args.figure_dir,
         overwrite_figures=args.overwrite_figures)
