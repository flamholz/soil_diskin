"""Repeat the 100-draw lognormal recovery experiment with the current 03b fitter.

Run: python notebooks/experimental/lognormal_recovery_experiment_direct.py --n-jobs 4

Use the original independent draws: mu ~ U(-4, 6), sigma ~ U(1, 4), seed 42.
Generate noiseless turnover and Fm using adaptive forward quadrature, then pass
only these observations to 03b's direct fitter. Its usual bounds, starts, and
higher-sigma branch preference are unchanged; truth is used only for evaluation.
This differs from the historical LOWESS inversion and closest-to-truth root pick.
Save all draws, fit diagnostics, errors, and true-versus-fitted parameter plots.
"""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from soil_diskin.experimental.lognormal import cached_radiocarbon, lognormal_radiocarbon  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402

fit_observation = import_module('soil_diskin.experimental.lognormal').fit_observation
OUTPUT = ROOT/'results/experimental/lognormal_recovery_direct'
FIGURES = ROOT/'figures/experimental/lognormal_recovery_direct'
MU_RANGE, SIGMA_RANGE = (-4., 6.), (1., 4.)
MU_TOLERANCE, SIGMA_TOLERANCE = .1, .05


def recover_one(atm, fm_evaluator, mu, sigma):
    """Generate synthetic observations and fit without passing truth to the fitter."""
    turnover = float(np.exp(sigma**2/2-mu))
    age = float(np.exp(3*sigma**2/2-mu))
    fm = lognormal_radiocarbon(atm, turnover, age, rtol=1e-10)
    fit = fit_observation(atm, fm_evaluator, turnover, fm)
    return {'mu_true': mu, 'sigma_true': sigma, 'turnover_true': turnover,
            'age_true': age, 'fm_true': fm, 'mu_fit': fit.pop('mu'),
            'sigma_fit': fit.pop('sigma'), 'age_fit': fit.pop('pred'), **fit}


def plot_recovery(table, seed, output_dir):
    finite = np.isfinite(table[['mu_fit', 'sigma_fit']]).all(axis=1)
    with plt.style.context(ROOT/'notebooks/style.mpl'):
        plt.rcParams.update({'font.size': 10, 'axes.labelsize': 12, 'axes.titlesize': 12,
                             'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9})
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
        for ax, parameter in zip(axes, ['mu', 'sigma']):
            x, y = table.loc[finite, parameter+'_true'], table.loc[finite, parameter+'_fit']
            for recovered, color, label in [(True, '#277a9e', 'Both parameters recovered'),
                                            (False, '#d55e00', 'Outside recovery tolerance')]:
                rows = table.loc[finite & table.recovered.eq(recovered)]
                if len(rows):
                    ax.scatter(rows[parameter+'_true'], rows[parameter+'_fit'], s=32,
                               color=color, alpha=.75, linewidths=.4, edgecolors='white',
                               label=f'{label} (n = {len(rows)})', zorder=3)
            if len(x):
                lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
                pad = max((hi-lo)*.06, .1)
                limits = (lo-pad, hi+pad)
                ax.plot(limits, limits, '--', color='#555555', linewidth=1.2, label='1:1')
                ax.set(xlim=limits, ylim=limits)
                rmse = np.sqrt(np.mean((y-x)**2))
                ax.text(.96, .04, f'RMSE = {rmse:.3f}', transform=ax.transAxes,
                        ha='right', va='bottom', fontsize=10)
            ax.set(xlabel=rf'True $\{parameter}$', ylabel=rf'Fitted $\{parameter}$', aspect='equal')
            ax.grid(alpha=.18, linewidth=.6)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .09),
                   ncol=3, frameon=False)
        fig.suptitle('Lognormal parameter recovery with the current fitter', fontsize=15, y=.98)
        fig.text(.5, .90, rf'{len(table)} noiseless draws | $\mu\sim U(-4,6)$, '
                 rf'$\sigma\sim U(1,4)$ | Seed = {seed}', ha='center', fontsize=11)
        fig.text(.5, .035, rf'Recovered: $|\Delta\mu|<{MU_TOLERANCE}$ and '
                 rf'$|\Delta\sigma|<{SIGMA_TOLERANCE}$. '
                 f'Finite fits: {finite.sum()}/{len(table)}. No truth-based solution selection.',
                 ha='center', fontsize=9, color='#555555')
        fig.subplots_adjust(left=.08, right=.98, bottom=.23, top=.81, wspace=.26)
        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(output_dir/f'true_vs_fitted.{extension}', dpi=300, bbox_inches='tight')
        plt.close(fig)


def main(output_dir=OUTPUT, seed=42, n_draws=100, n_jobs=4, figure_dir=None):
    if n_draws < 1:
        raise ValueError('n_draws must be positive')
    output_dir = Path(output_dir)
    require_empty_output(output_dir)
    rng = np.random.default_rng(seed)
    mus = rng.uniform(*MU_RANGE, size=n_draws)
    sigmas = rng.uniform(*SIGMA_RANGE, size=n_draws)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {'seed': seed, 'n_draws': n_draws, 'mu_range': MU_RANGE, 'sigma_range': SIGMA_RANGE,
                'measurement_noise': 0, 'forward_rtol': 1e-10,
                'fitter': 'soil_diskin.experimental.lognormal.fit_observation',
                'branch_selection': 'Existing higher-sigma exact-fit preference; truth not used.',
                'recovery_tolerances': {'mu': MU_TOLERANCE, 'sigma': SIGMA_TOLERANCE}}
    with run_record(output_dir/'run.json', metadata):
        print('Preparing atmospheric radiocarbon quadrature', flush=True)
        atm = load_atm14c(str(ROOT/'data/14C_atm_annot.csv'))
        fm_evaluator = cached_radiocarbon(atm)
        print(f'Generating and fitting {n_draws} synthetic observations', flush=True)
        rows = Parallel(n_jobs=n_jobs)(delayed(recover_one)(atm, fm_evaluator, mu, sigma)
                                       for mu, sigma in zip(mus, sigmas))
        table = pd.DataFrame(rows)
        table.insert(0, 'draw', np.arange(n_draws))
        for parameter in ['mu', 'sigma']:
            table[parameter+'_error'] = table[parameter+'_fit']-table[parameter+'_true']
        table['recovered'] = table.mu_error.abs().lt(MU_TOLERANCE) & table.sigma_error.abs().lt(SIGMA_TOLERANCE)
        table.to_csv(output_dir/'recovery.csv', index=False)
        finite = np.isfinite(table[['mu_fit', 'sigma_fit']]).all(axis=1)
        metadata.update(fit_status_counts=table.calibration_status.value_counts().to_dict(),
                        finite_fits=int(finite.sum()), recovered=int(table.recovered.sum()),
                        parameter_rmse={p: float(np.sqrt(np.mean(table.loc[finite, p+'_error']**2)))
                                        if finite.any() else None for p in ['mu', 'sigma']})
        figures = output_dir if figure_dir is None else Path(figure_dir)
        figures.mkdir(parents=True, exist_ok=True)
        plot_recovery(table, seed, figures)
        print(f'Recovered {table.recovered.sum()}/{n_draws}; {metadata["fit_status_counts"]}', flush=True)
        print(f'Parameter RMSE: {metadata["parameter_rmse"]}', flush=True)
    print(f'Saved recovery results and figures to {output_dir}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--figure-dir', type=Path, default=FIGURES, help='Folder for the figures; the tables stay in the output folder.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-draws', type=int, default=100)
    parser.add_argument('--n-jobs', type=int, default=4)
    main(**vars(parser.parse_args()))
