"""Tables and figures for rothamsted_model_selection.py, from its saved results.

Run: python notebooks/experimental/rothamsted_model_selection_report.py
Reads results/experimental/rothamsted_model_selection_{fits,posteriors}.csv;
writes figures/experimental/rothamsted_model_selection.{png,svg} (fallow fits to all data
and AIC differences) and figures/experimental/rothamsted_model_selection_holdout.{png,svg}
(each data type predicted with that type held out).
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental import rothamsted_model_selection as selection  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import GRID, INK, MUTED, save  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

RESULTS = ROOT / 'results/experimental'
ORDER = list(selection.MODELS)
SCENARIO_COLORS = {'as measured': '#257de0', 'coal-corrected': '#f47230'}
CURVE_COLORS = {'lognormal': '#257de0', 'power law': '#f47230', 'lognormal + inert': '#00b894',
                'lognormal + old pool': '#6a4ce2', 'two pools (one pool + old pool)': '#ee7fac'}
CURVE_YEARS = np.linspace(0, 100, 101)
HELD_OUT = {'without turnover': ('turnover', 'turnover (years)'),
            'without 14C 1884': ('fm_1884', 'fraction modern 1870-1906'),
            'without 14C 1999': ('fm_1999', 'fraction modern 1999')}


def theta_of(row):
    names = selection.MODELS[row.model][1] + [selection.LN_S[0]]
    return np.array([row[n] for n in names], float)


def observed(key, scenario):
    if key == 'turnover':
        centre, log_sd = selection.TURNOVER
        return centre, centre * np.exp(-1.96 * log_sd), centre * np.exp(1.96 * log_sd)
    value, se = selection.RADIOCARBON[scenario][int(key[-4:])]
    return value, value - 1.96 * se, value + 1.96 * se


def print_tables(fits, posteriors):
    best = fits[fits.config == 'all data'].copy()
    best['delta_aic'] = best.aic - best.groupby('scenario').aic.transform('min')
    columns = ['scenario', 'model', 'neg2_log_likelihood', 'parameters', 'delta_aic', 'fallow_chi2', 'z_turnover',
               'z_14C_1884', 'z_14C_1999', 'turnover', 'fm_1884', 'fm_1999']
    print(best.sort_values(['scenario', 'delta_aic'])[columns].to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    rows = []
    for config, (key, _) in HELD_OUT.items():
        for p in posteriors[posteriors.config == config].itertuples():
            value, low, high = observed(key, p.scenario)
            median, lo, hi = getattr(p, key + '_median'), getattr(p, key + '_lo'), getattr(p, key + '_hi')
            rows.append(dict(scenario=p.scenario, model=p.model, held_out=key, observed=value,
                             predicted=f'{median:.3g} [{lo:.3g}, {hi:.3g}]', covers=bool(lo <= high and hi >= low)))
    table = pd.DataFrame(rows).pivot_table(index=['scenario', 'model'], columns='held_out',
                                           values=['predicted', 'covers'], aggfunc='first')
    print(table.to_string())


def plot_overview(fits):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained',
                                      gridspec_kw=dict(width_ratios=[1.15, 1]))
    years, stocks, se = selection.FALLOW_YEARS, selection.FALLOW_STOCKS, selection.FALLOW_SE
    scenario = 'as measured'
    for name, color in CURVE_COLORS.items():
        row = fits[(fits.model == name) & (fits.scenario == scenario) & (fits.config == 'all data')].iloc[0]
        remaining, _, _ = selection.predictions(name, theta_of(row)[:-1], CURVE_YEARS)
        left.plot(CURVE_YEARS, row.c0 * remaining, color=color, linewidth=2,
                  label=f'{name} (−2 log L {row.neg2_log_likelihood:.0f})')
    left.errorbar(years, stocks, yerr=1.96 * se, fmt='o', color=INK, markersize=4.5, capsize=3, elinewidth=1.1,
                  label='measured ± 1.96 SE', zorder=4)
    left.set(xlim=(-2, 100), xlabel='years since the fallow started (December 1959)',
             ylabel='SOC stock, t C/ha (0-23 cm, equivalent mass)')
    left.set_title('Fits to all data (fallow, turnover, both 14C dates as measured)', loc='left', fontsize=10.5, color=INK)
    left.legend(loc='upper right', fontsize=8, frameon=False)

    best = fits[fits.config == 'all data'].copy()
    best['delta_aic'] = best.aic - best.groupby('scenario').aic.transform('min')
    for offset, (scenario, color) in zip([-.15, .15], SCENARIO_COLORS.items()):
        rows = best[best.scenario == scenario].set_index('model').loc[ORDER]
        right.plot(rows.delta_aic, np.arange(len(ORDER)) + offset, 'o', color=color, markersize=7,
                   label=f'14C {scenario}')
    right.axvline(2, color=MUTED, linewidth=.8, linestyle=':')
    right.axvline(10, color=MUTED, linewidth=.8, linestyle=':')
    right.set_xscale('symlog', linthresh=2)
    right.set_yticks(range(len(ORDER)), ORDER)
    right.set_ylim(len(ORDER) - .4, -.6)
    right.set_xlabel('ΔAIC from the best model (dotted: 2 and 10)')
    right.set_title('Model comparison, all data', loc='left', fontsize=10.5, color=INK)
    right.legend(loc='lower right', bbox_to_anchor=(1, 1.06), ncols=2, fontsize=8, frameon=False)
    for ax in (left, right):
        ax.grid(color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, ROOT / 'figures/experimental/rothamsted_model_selection')


def plot_holdout(posteriors):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharey=True, layout='constrained')
    for r, scenario in enumerate(SCENARIO_COLORS):
        for c, (config, (key, label)) in enumerate(HELD_OUT.items()):
            ax = axes[r, c]
            value, low, high = observed(key, scenario)
            ax.axvspan(low, high, color=MUTED, alpha=.18, linewidth=0)
            ax.axvline(value, color=MUTED, linewidth=1)
            rows = posteriors[(posteriors.config == config) & (posteriors.scenario == scenario)].set_index('model').loc[ORDER]
            heights = np.arange(len(ORDER))
            ax.errorbar(rows[key + '_median'], heights,
                        xerr=[rows[key + '_median'] - rows[key + '_lo'], rows[key + '_hi'] - rows[key + '_median']],
                        fmt='o', color=SCENARIO_COLORS[scenario], markersize=5, elinewidth=1.6, capsize=2)
            if key == 'turnover':
                ax.set_xscale('log')
            ax.set_title(f'{label}, held out', loc='left', fontsize=10, color=INK)
            ax.grid(color=GRID, linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
        axes[r, 0].set_yticks(range(len(ORDER)), ORDER)
        axes[r, 0].set_ylabel(f'14C {scenario}', fontsize=9.5)
    axes[0, 0].set_ylim(len(ORDER) - .4, -.6)
    fig.suptitle('Each data type predicted from the others (posterior median, 95% interval); '
                 'grey: observed ± 1.96 SE', fontsize=11, color=INK, x=.01, ha='left')
    save(fig, ROOT / 'figures/experimental/rothamsted_model_selection_holdout')


def main():
    fits = read_output(RESULTS / 'rothamsted_model_selection_fits.csv')
    posteriors = read_output(RESULTS / 'rothamsted_model_selection_posteriors.csv')
    print_tables(fits, posteriors)
    plot_overview(fits)
    plot_holdout(posteriors)


if __name__ == '__main__':
    main()
