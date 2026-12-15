"""Change only the slow tail of each saved bulk lognormal rate distribution.

Run: .venv/bin/python notebooks/experimental/slow_tail_shape_experiment.py

Resident carbon has q(k)=p(k)/(k*T). Freeze q above k_c; below k_c preserve
its mass and first rate moment (therefore total stock and input allocation).
Minimize/maximize f_new at 10, 30, 100 years with and without preserving the
tail's Fm contribution. No observations are refitted, and no f_new data enter.
The bounds are pointwise: different horizons can select different tails.

Use nonnegative conditional tail weights on a log-rate grid, including the
effective rate. Linear programming permits arbitrary shapes, including atoms.
Continuous lognormal targets use adaptive quadrature, not the candidate grid.
Repeat all optimizations on a twice-dense grid with a lower minimum rate.
The unconstrained-Fm envelope also bounds any finite Fm tolerance scenario.
"""

import argparse
import hashlib
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from soil_diskin.experimental.lognormal import C14_MEAN_LIFE, diskin_C_of_t, inner_integral  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir  # noqa: E402

INPUT = ROOT / "results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv"
OUTPUT = ROOT / "results/experimental/slow_tail_shape"
TIMES = np.array([10., 30., 100.])
CUTOFFS = [300., 1000., 10000.]


def radio_response(atm, k):
    return k * inner_integral(atm, k + 1 / C14_MEAN_LIFE)


def tail_targets(mu, sigma, cutoff_years, atm, times=TIMES):
    """Continuous targets, plus independent full-response quadrature checks."""
    tau = np.exp(-mu + sigma**2 / 2)
    resident_mu = mu - sigma**2
    kc = 1 / cutoff_years
    zc = (np.log(kc) - resident_mu) / sigma
    stock_mass = ndtr(zc)
    input_mass = ndtr((np.log(kc) - mu) / sigma)

    def integrate(response, upper=zc):
        return quad(lambda z: np.exp(-z*z/2) / np.sqrt(2*np.pi)
                    * response(np.exp(resident_mu + sigma*z)),
                    -14., upper, epsabs=2e-13, epsrel=2e-11, limit=200)[0]

    tail_fnew = np.array([integrate(lambda k: -np.expm1(-k*t)) for t in times])
    baseline = diskin_C_of_t(np.asarray(times), mu, sigma) / tau
    full_check = np.array([integrate(lambda k: -np.expm1(-k*t), 14.) for t in times])
    np.testing.assert_allclose(baseline, full_check, atol=2e-11, rtol=2e-10)
    return dict(tau=tau, stock_mass=stock_mass, input_mass=input_mass,
                mean_rate=input_mass/(tau*stock_mass),
                mean_fm=integrate(lambda k: radio_response(atm, k))/stock_mass,
                tail_fnew=tail_fnew, baseline=baseline,
                full_fm=integrate(lambda k: radio_response(atm, k), 14.),
                quadrature_error=float(np.max(np.abs(baseline-full_check))))


def solve_tail(rates, fm_response, mean_rate, mean_fm, time, match_fm):
    """Return conditional-tail response extrema and their nonnegative weights."""
    kc = rates[-1]
    matrix = np.array([np.ones(len(rates)), rates/kc, fm_response])
    target = np.array([1., mean_rate/kc, mean_fm])
    if not match_fm:
        matrix, target = matrix[:2], target[:2]
    response = -np.expm1(-time*rates)
    # Subtract the fixed first-order moment and scale to resolve small curvature.
    cost = (response-time*rates)/(time*kc)**2
    solutions = []
    for sign in [1., -1.]:
        fit = linprog(sign*cost, A_eq=matrix, b_eq=target, bounds=(0., None),
                      method="highs", options={"primal_feasibility_tolerance": 1e-10,
                                               "dual_feasibility_tolerance": 1e-10})
        if not fit.success:
            raise RuntimeError(f"Tail optimization failed: {fit.message}")
        w = fit.x
        # Polish the sparse solution with the original moments: HiGHS drops tiny
        # matrix coefficients, relevant when testing nearly inert rate classes.
        active = np.flatnonzero(w > 0)
        polished = np.linalg.lstsq(matrix[:, active], target, rcond=None)[0]
        assert polished.min() >= -1e-12
        w[:] = 0.
        w[active] = np.maximum(polished, 0.)
        np.testing.assert_allclose(np.sum(matrix*w, axis=1), target, atol=2e-9, rtol=0)
        assert w.min() >= -1e-12
        solutions.append(dict(value=float(np.sum(w*response)), weights=w,
                              mass_error=float(w.sum()-1),
                              input_relative_error=float(np.sum(w*rates)/mean_rate-1),
                              fm_error=float(np.sum(w*fm_response)-mean_fm)))
    return solutions


def evaluate_case(target, base_rates, base_fm, atm, time, match_fm):
    # Include the exact effective rate: the no-Fm upper bound is then analytic.
    i = np.searchsorted(base_rates, target['mean_rate'])
    rates = np.insert(base_rates, i, target['mean_rate'])
    response = np.insert(base_fm, i, radio_response(atm, target['mean_rate']))
    result = solve_tail(rates, response, target['mean_rate'], target['mean_fm'], time, match_fm)
    if not match_fm:
        mean, lo, hi = target['mean_rate'], rates[0], rates[-1]
        upper = -np.expm1(-time*mean)
        lower = ((hi-mean)*(-np.expm1(-time*lo))
                 + (mean-lo)*(-np.expm1(-time*hi)))/(hi-lo)
        np.testing.assert_allclose([x['value'] for x in result], [lower, upper], atol=2e-10, rtol=0)
    return rates, result


def plot_results(bounds, atoms, inputs, output):
    colors = {'stock_input': '#b76a20', 'stock_input_fm': '#187d96'}
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))
    for ax, cutoff in zip(axes, CUTOFFS):
        frame = bounds[bounds.cutoff_years.eq(cutoff)]
        for mode in colors:
            sub = frame[frame.constraints.eq(mode)].groupby('time_years')
            lo, hi = sub.delta_min_pp.median(), sub.delta_max_pp.median()
            style = '--' if mode == 'stock_input' else '-'
            label = 'Stock + input' if mode == 'stock_input' else 'Stock + input + Fm'
            ax.plot(TIMES, lo, style, color=colors[mode], lw=2, label=label)
            ax.plot(TIMES, hi, style, color=colors[mode], lw=2)
            if mode == 'stock_input_fm':
                ax.fill_between(TIMES, sub.delta_min_pp.min(), sub.delta_max_pp.max(),
                                color=colors[mode], alpha=.14, label='All records, Fm fixed')
        ax.axhline(0, color='#777777', lw=.7)
        ax.set(title=f'Tail: 1/k ≥ {cutoff:,.0f} years', xlabel='Prediction horizon (years)',
               xscale='log', xticks=TIMES, xticklabels=['10', '30', '100'])
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 3), useMathText=True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Change in new-carbon fraction (percentage points)')
    axes[0].legend(frameon=False, fontsize=9, loc='lower left')
    fig.suptitle('How much can slow-tail shape change the prediction?', fontsize=17, y=.98)
    fig.text(.5, .895, f'{len(inputs)} bulk records · Faster rates fixed · Separate vertical scales', ha='center', fontsize=11)
    fig.text(.5, .04, 'Lines: median lower/upper bounds across records. Shading: full range with Fm fixed.\n'
             'Each horizon is optimized separately; these are sensitivity envelopes, not confidence intervals.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, bottom=.22, top=.77, wspace=.35)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(output/f'tail_shape_envelopes.{extension}', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4))
    for ax, cutoff in zip(axes, CUTOFFS):
        sub = bounds[(bounds.cutoff_years == cutoff) & (bounds.time_years == 100)
                     & (bounds.constraints == 'stock_input_fm')]
        chosen = sub.loc[sub.max_abs_delta_pp.idxmax()]
        row = inputs.iloc[int(chosen.record)]
        k = np.geomspace(1e-14, 1/cutoff, 1000)
        z = (np.log(k)-(row.mu-row.sigma**2))/row.sigma
        ax.plot(k, ndtr(z)/chosen.tail_stock_fraction, color='#333333', lw=2, label='Original lognormal tail')
        select = atoms[(atoms.record == chosen.record) & (atoms.cutoff_years == cutoff)
                       & (atoms.time_years == 100) & (atoms.constraints == 'stock_input_fm')]
        for bound, color in [('min', '#187d96'), ('max', '#c56c38')]:
            a = select[select.bound == bound].sort_values('rate_per_year')
            ax.step(np.r_[k[0], a.rate_per_year, k[-1]],
                    np.r_[0., a.conditional_tail_weight.cumsum(), 1.], where='post',
                    color=color, lw=1.8, label=f'{bound.capitalize()} 100-year response')
        ax.set(xscale='log', ylim=(-.025, 1.025), xlim=(k[0], k[-1]),
               title=f'1/k ≥ {cutoff:,.0f} years · record {int(chosen.record)}',
               xlabel='Decomposition rate k (year⁻¹)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Cumulative fraction within the slow tail')
    axes[0].legend(frameon=False, fontsize=9, loc='upper left')
    fig.suptitle('Very different tail shapes can satisfy the same constraints', fontsize=17, y=.97)
    fig.text(.5, .055, 'For each cutoff: the record with the largest 100-year response change.\n'
             'Both alternative tails preserve stock, input allocation, and bulk radiocarbon.', ha='center', fontsize=10)
    fig.subplots_adjust(left=.07, right=.98, top=.80, bottom=.23, wspace=.25)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(output/f'example_tail_shapes.{extension}', dpi=200)
    plt.close(fig)


def main(output=OUTPUT, grid_size=2001, limit=None, figure_dir=None, overwrite_figures=False):
    output = Path(output)
    require_empty_output(output)
    figures = run_figure_dir(output, figure_dir, overwrite_figures)
    inputs = read_output(INPUT)
    if limit is not None:
        inputs = inputs.iloc[:limit].copy()
    assert inputs.calibration_status.eq('calibrated').all()
    assert np.isfinite(inputs[['mu', 'sigma', 'turnover', 'fm']]).all().all()
    if grid_size < 101:
        raise ValueError('grid_size must be at least 101')
    output.mkdir(parents=True, exist_ok=True)
    inputs.to_csv(output/'input_fits.csv', index=False)
    sources = [INPUT, ROOT/'data/14C_atm_annot.csv', Path(__file__),
               ROOT/'soil_diskin/experimental/lognormal.py', ROOT/'soil_diskin/radiocarbon_utils.py']
    metadata = dict(n_records=len(inputs), n_locations=len(inputs[['Latitude', 'Longitude']].drop_duplicates()),
                    cutoffs_years=CUTOFFS, times_years=TIMES.tolist(), grid_size=grid_size,
                    fine_grid_size=2*grid_size-1, min_rate=1e-14, fine_min_rate=1e-16,
                    constraints=['stock_input', 'stock_input_fm'], input_step_fraction=.2,
                    method=__doc__,
                    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    with run_record(output/'run.json', metadata):
        atm = load_atm14c(str(ROOT/'data/14C_atm_annot.csv'))
        grids = {}
        for cutoff in CUTOFFS:
            grids[cutoff] = []
            for size, minimum in [(grid_size, 1e-14), (2*grid_size-1, 1e-16)]:
                k = np.geomspace(minimum, 1/cutoff, size)
                grids[cutoff].append((k, np.array([radio_response(atm, x) for x in k])))
        rows, atoms, targets = [], [], []
        for record, row in inputs.iterrows():
            for cutoff in CUTOFFS:
                target = tail_targets(row.mu, row.sigma, cutoff, atm)
                np.testing.assert_allclose(target['tau'], row.turnover, rtol=1e-10)
                assert abs(target['full_fm']-row.fm) < 1e-9
                targets.append(dict(record=record, cutoff_years=cutoff,
                                    **{k: v for k, v in target.items() if np.ndim(v) == 0},
                                    omitted_stock_below_grid=ndtr((np.log(1e-14)-row.mu+row.sigma**2)/row.sigma)))
                for j, time in enumerate(TIMES):
                    for mode in ['stock_input', 'stock_input_fm']:
                        match_fm = mode == 'stock_input_fm'
                        k, result = evaluate_case(target, *grids[cutoff][0], atm, time, match_fm)
                        _, fine = evaluate_case(target, *grids[cutoff][1], atm, time, match_fm)
                        base, mass = target['baseline'][j], target['stock_mass']
                        key = dict(record=record, Latitude=row.Latitude, Longitude=row.Longitude,
                                   cutoff_years=cutoff, time_years=time, constraints=mode)
                        entry = dict(**key, baseline_fnew=base, tail_stock_fraction=mass,
                                     tail_input_fraction=target['input_mass'],
                                     baseline_tail_fnew=target['tail_fnew'][j])
                        for bound, solution, refined in zip(['min', 'max'], result, fine):
                            predicted = base-target['tail_fnew'][j]+mass*solution['value']
                            entry[f'fnew_{bound}'] = predicted
                            entry[f'delta_{bound}_pp'] = 100*(predicted-base)
                            entry[f'input20_stock_change_{bound}_pct'] = 20*predicted
                            entry[f'fm_change_{bound}'] = mass*solution['fm_error']
                            entry[f'stock_fraction_error_{bound}'] = mass*solution['mass_error']
                            entry[f'tail_input_relative_error_{bound}'] = solution['input_relative_error']
                            entry[f'refinement_change_{bound}_pp'] = 100*mass*abs(solution['value']-refined['value'])
                            for idx in np.flatnonzero(solution['weights'] > 0):
                                atoms.append(dict(**key, bound=bound, rate_per_year=k[idx],
                                                  conditional_tail_weight=solution['weights'][idx],
                                                  fraction_of_total_stock=mass*solution['weights'][idx]))
                        assert entry['fnew_min'] <= base+2e-8
                        assert base <= entry['fnew_max']+2e-8
                        entry['max_abs_delta_pp'] = max(abs(entry['delta_min_pp']), abs(entry['delta_max_pp']))
                        entry['width_pp'] = entry['delta_max_pp']-entry['delta_min_pp']
                        entry['max_abs_input20_stock_delta_pct'] = .2*entry['max_abs_delta_pp']
                        rows.append(entry)
            if (record+1) % 10 == 0 or record+1 == len(inputs):
                print(f'Completed {record+1}/{len(inputs)} records', flush=True)
        bounds, atom_frame = pd.DataFrame(rows), pd.DataFrame(atoms)
        summary = bounds.groupby(['cutoff_years', 'time_years', 'constraints']).agg(
            n_records=('record', 'size'), median_tail_stock_fraction=('tail_stock_fraction', 'median'),
            median_baseline_fnew=('baseline_fnew', 'median'),
            median_max_abs_delta_pp=('max_abs_delta_pp', 'median'),
            max_abs_delta_pp=('max_abs_delta_pp', 'max'), median_width_pp=('width_pp', 'median'),
            max_width_pp=('width_pp', 'max'),
            max_abs_input20_stock_delta_pct=('max_abs_input20_stock_delta_pct', 'max')).reset_index()
        metadata['max_grid_refinement_change_pp'] = float(bounds.filter(like='refinement_change_').max().max())
        metadata['max_stock_fraction_error'] = float(bounds.filter(like='stock_fraction_error_').abs().max().max())
        metadata['max_tail_input_relative_error'] = float(bounds.filter(like='tail_input_relative_error_').abs().max().max())
        exact = bounds[bounds.constraints.eq('stock_input_fm')]
        metadata['max_exact_fm_error'] = float(exact.filter(like='fm_change_').abs().max().max())
        metadata['max_baseline_quadrature_error'] = max(t['quadrature_error'] for t in targets)
        metadata['max_omitted_stock_below_grid'] = max(t['omitted_stock_below_grid'] for t in targets)
        bounds.to_csv(output/'bounds.csv', index=False)
        atom_frame.to_csv(output/'extremal_tail_weights.csv', index=False)
        pd.DataFrame(targets).to_csv(output/'tail_targets.csv', index=False)
        summary.to_csv(output/'summary.csv', index=False)
        assert metadata['max_grid_refinement_change_pp'] < 2e-5
        assert metadata['max_exact_fm_error'] < 2e-9
        assert metadata['max_tail_input_relative_error'] < 2e-8
        figures.mkdir(parents=True, exist_ok=True)
        plot_results(bounds, atom_frame, inputs, figures)
        print(summary[summary.time_years.eq(100)].to_string(index=False), flush=True)
        print(f'Saved results to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    add_figure_arguments(parser)
    parser.add_argument('--grid-size', type=int, default=2001)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    main(args.output_dir, args.grid_size, args.limit, figure_dir=args.figure_dir,
         overwrite_figures=args.overwrite_figures)
