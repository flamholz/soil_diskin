"""Independently shuffle turnover and Fm, refit lognormal models, and plot mu vs sigma.

Run: python notebooks/experimental/lognormal_randomization_experiment.py --n-jobs 4

One permutation without replacement per variable, using seed 42 by default.
Bulk observations and depth-resolved observations are separate pools; layers
are pooled across sites AND depths (no depth stratification). Both inputs must
be positive and finite to enter the pool. Repeated observations retain their
weight, as in the main calibration; original pairings can recur by chance.

Reuse 03b's central-value fitter, bounds, tolerances, and higher-sigma solution
selection. Save donor row indices, original inputs, residuals, and fit status.
Refit the original pairs for the same usable rows and overlay them in orange
on the blue randomized fits. Original fit columns have an original_ prefix;
approximate fits use crosses in both groups. This is one randomized realization,
not a permutation significance test or an uncertainty interval.
Each group has an ordinary least-squares mu-on-sigma line, equation, and R²,
using all plotted fits (including approximate fits); coefficients are saved.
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
from soil_diskin.experimental.pipeline_tables import read_output
from joblib import Parallel, delayed
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from soil_diskin.experimental.lognormal import cached_radiocarbon  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir  # noqa: E402

fit_observation = import_module('soil_diskin.experimental.lognormal').fit_observation
BULK_INPUT = ROOT/'results/all_sites_14C_turnover.csv'
LAYERED_INPUT = ROOT/'results/all_sites_14C_turnover_depth_resolved.csv'
OUTPUT = ROOT/'results/experimental/lognormal_randomization'


def randomize_inputs(sites, seed):
    """Return shuffled usable rows and excluded rows; source_row is zero-based."""
    # read_output already gives fm next to fm_obs; keep one.
    sites = sites.drop(columns=['fm_obs'] if {'fm', 'fm_obs'} <= set(sites) else []).rename(columns={'fm_obs': 'fm', 'implied_turnover_years': 'turnover'}).copy()
    sites['source_row'] = np.arange(len(sites))
    sites[['turnover', 'fm']] = sites[['turnover', 'fm']].apply(pd.to_numeric, errors='coerce')
    valid = np.isfinite(sites[['turnover', 'fm']]).all(axis=1) & sites.turnover.gt(0) & sites.fm.gt(0)
    if valid.sum() < 2:
        raise ValueError('Need at least two observations with positive finite turnover and Fm.')
    # Keep identifying metadata, without attaching old stocks/NPP to synthetic pairs.
    identifiers = ['source_row', 'profile_id', 'Latitude', 'Longitude', 'latitude',
                   'longitude', 'source_excel_row', 'layer', 'z_top_cm', 'z_bottom_cm']
    out = sites.loc[valid, sites.columns.intersection(identifiers+['turnover', 'fm'])].copy()
    out = out.rename(columns={'turnover': 'original_turnover', 'fm': 'original_fm'}).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    for column in ['turnover', 'fm']:
        donors = rng.permutation(len(out))
        out[column] = out['original_'+column].to_numpy()[donors]
        out[column+'_source_row'] = out.source_row.to_numpy()[donors]
    out['seed'] = seed
    excluded = sites.loc[~valid].copy()
    excluded['exclusion_reason'] = 'nonpositive_or_nonfinite_turnover_or_fm'
    return out, excluded


def plot_parameters(tables, seed, output_dir, figures):
    """Compare original and shuffled fits, using crosses for compromises."""
    regressions = []
    with plt.style.context(ROOT/'notebooks/style.mpl'):
        plt.rcParams.update({'font.size': 10, 'axes.labelsize': 12, 'axes.titlesize': 12,
                             'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9})
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.8), sharex=True, sharey=True)
        for ax, (name, table) in zip(axes, tables.items()):
            counts = []
            for prefix, label, color, alpha in [
                ('', 'Randomized', '#277a9e', .45),
                ('original_', 'Original', '#d55e00', .65),
            ]:
                finite = np.isfinite(table[[prefix+'mu', prefix+'sigma']]).all(axis=1)
                status_column = table[prefix+'calibration_status']
                for status, marker, suffix in [('calibrated', 'o', ''),
                                                ('approximate_fit', 'x', ' approximate')]:
                    rows = table.loc[finite & status_column.eq(status)]
                    if len(rows):
                        ax.scatter(rows[prefix+'sigma'], rows[prefix+'mu'], s=24,
                                   alpha=alpha, color=color, marker=marker, linewidths=.7,
                                   label=f'{label}{suffix} (n = {len(rows)})')
                plotted = finite & status_column.isin(['calibrated', 'approximate_fit'])
                counts.append(f'{label}: {plotted.sum()} / {len(table)} fits')
                x, y = table.loc[plotted, prefix+'sigma'], table.loc[plotted, prefix+'mu']
                if len(x) >= 2 and x.nunique() > 1:
                    fit = linregress(x, y)
                    endpoints = np.array([x.min(), x.max()])
                    ax.plot(endpoints, fit.slope*endpoints+fit.intercept, color=color,
                            linestyle='--' if not prefix else '-', linewidth=2,
                            zorder=5 if not prefix else 4)
                    equation = (rf'{label}: $\mu = {fit.slope:.2f}\sigma {fit.intercept:+.2f}$'
                                rf'   ($R^2 = {fit.rvalue**2:.3f}$)')
                    ax.text(.01, -.23 if not prefix else -.32, equation,
                            transform=ax.transAxes, fontsize=10, color=color)
                    regressions.append({'dataset': name, 'group': label, 'n': len(x),
                                        'slope': fit.slope, 'intercept': fit.intercept,
                                        'r_squared': fit.rvalue**2})
            ax.set(title=f'{name} observations', xlabel=r'$\sigma$')
            ax.text(.04, .96, '\n'.join(counts),
                    transform=ax.transAxes, va='top', fontsize=9, color='#444444')
            ax.grid(alpha=.18, linewidth=.6)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            if ax.collections:
                ax.legend(loc='upper left', bbox_to_anchor=(.015, .83), frameon=False)
        axes[0].set_ylabel(r'$\mu$')
        fig.suptitle('Lognormal fits: original vs. randomized turnover and Fm', fontsize=15, y=.97)
        fig.text(.5, .89, f'Independent permutations without replacement | Seed = {seed}',
                 ha='center', fontsize=10, color='#444444')
        fig.text(.5, .025, 'OLS uses all shown points, including approximate fits (crosses). '
                 'Randomized: dashed; original: solid.\nLayers shuffled across sites and depths.',
                 ha='center', fontsize=9, color='#555555')
        fig.subplots_adjust(left=.08, right=.98, bottom=.30, top=.81, wspace=.12)
        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(figures/f'mu_vs_sigma.{extension}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(regressions).to_csv(output_dir/'mu_vs_sigma_linear_fits.csv', index=False)


def main(bulk_input=BULK_INPUT, layered_input=LAYERED_INPUT, output_dir=OUTPUT, seed=42, n_jobs=4, figure_dir=None,
         overwrite_figures=False):
    output_dir = Path(output_dir)
    require_empty_output(output_dir)
    figures = run_figure_dir(output_dir, figure_dir, overwrite_figures)
    inputs = {'Bulk': Path(bulk_input), 'Depth-resolved': Path(layered_input)}
    prepared = {name: randomize_inputs(read_output(path, dtype={'profile_id': str}), seed)
                for name, path in inputs.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {'seed': seed, 'n_jobs': n_jobs, 'n_permutations_per_variable': 1,
                'method': 'Independent permutations of turnover and Fm without replacement; original pairs refitted for comparison.',
                'layer_pool': 'All usable site-layer observations, across depths.',
                'source_row': 'Zero-based row position in the input CSV, excluding its header.',
                'inputs': {name: str(path.resolve()) for name, path in inputs.items()},
                'datasets': {}}
    with run_record(output_dir/'run.json', metadata):
        print('Preparing atmospheric radiocarbon quadrature', flush=True)
        atm = load_atm14c(str(ROOT/'data/14C_atm_annot.csv'))
        fm_evaluator = cached_radiocarbon(atm)
        tables = {}
        for name, (shuffled, excluded) in prepared.items():
            stem = 'bulk' if name == 'Bulk' else 'layered'
            shuffled.to_csv(output_dir/f'{stem}_randomized_inputs.csv', index=False)
            excluded.to_csv(output_dir/f'{stem}_excluded_inputs.csv', index=False)
            print(f'{name}: fitting {len(shuffled)} randomized pairs; {len(excluded)} excluded', flush=True)
            fits = Parallel(n_jobs=n_jobs)(
                delayed(fit_observation)(atm, fm_evaluator, tau, fm)
                for tau, fm in shuffled[['turnover', 'fm']].itertuples(index=False, name=None)
            )
            print(f'{name}: fitting {len(shuffled)} original pairs for the overlay', flush=True)
            original_fits = Parallel(n_jobs=n_jobs)(
                delayed(fit_observation)(atm, fm_evaluator, tau, fm)
                for tau, fm in shuffled[['original_turnover', 'original_fm']].itertuples(index=False, name=None)
            )
            tables[name] = pd.concat([shuffled, pd.DataFrame(fits),
                                      pd.DataFrame(original_fits).add_prefix('original_')], axis=1)
            tables[name].to_csv(output_dir/f'{stem}_fits.csv', index=False)
            counts = tables[name].calibration_status.value_counts().to_dict()
            metadata['datasets'][name] = {'included': len(shuffled), 'excluded': len(excluded),
                                          'fit_status_counts': counts,
                                          'original_fit_status_counts': tables[name].original_calibration_status.value_counts().to_dict()}
            print(f'{name}: {metadata["datasets"][name]}', flush=True)
        figures.mkdir(parents=True, exist_ok=True)
        plot_parameters(tables, seed, output_dir, figures)
    print(f'Saved experiment to {output_dir} and mu-versus-sigma figure to {figures}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bulk-input', type=Path, default=BULK_INPUT)
    parser.add_argument('--layered-input', type=Path, default=LAYERED_INPUT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT, help='Use a new or empty directory.')
    add_figure_arguments(parser)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-jobs', type=int, default=4)
    main(**vars(parser.parse_args()))
