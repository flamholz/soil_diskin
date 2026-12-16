"""F_new RMSE by land use for the lognormal and power-law (alpha = 1) models.

Land use (CROP / FOREST / GRASSLAND) is the Balesdent et al. 2018 `Land_Use`
column for the labeled profile. A bulk record is the pipeline's: the Balesdent
profiles averaged by location, labeling duration and land use
(soil_diskin.data_wrangling.BULK_RECORD_KEYS), so each record has one land use,
which the prediction tables carry. Depth-resolved layers carry their profile's
land use directly.

95% intervals are percentile bootstraps that resample bulk sites, or whole
profiles for layers, within each group. The difference interval is paired:
power-law RMSE minus lognormal RMSE on the same resample.

Run from the repository root: python -m notebooks.experimental.rmse_by_land_use
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.data_wrangling import BULK_RECORD_KEYS
from soil_diskin.experimental.pipeline_tables import read_output

from notebooks.fig3 import ROOT
from notebooks.viz import color_palette

PREDICTIONS = ROOT/'results/04_model_predictions'
OUTPUT = ROOT/'figures/experimental/rmse_by_land_use'
MODELS = {'lognormal': 'lognormal', 'power_law': 'power law (α = 1)'}
GROUPS = {'CROP': 'Cropland', 'FOREST': 'Forest', 'GRASSLAND': 'Grassland', 'All': 'All'}
N_BOOT, SEED = 10_000, 0


def load_pairs():
    """One row per scored site or layer: unit, land use, observed and both predictions."""
    bulk, layers = [], []
    for model in MODELS:
        path = PREDICTIONS/f'{model}_model_predictions.csv'
        sites = read_output(path)
        if 'Land_Use' not in sites:
            raise ValueError(f'{path} has no Land_Use: it predates the pipeline that keeps land uses apart')
        if sites.duplicated(BULK_RECORD_KEYS).any() or sites.Land_Use.isna().any():
            raise ValueError(f'{path}: a bulk record without one land use')
        sites = sites.rename(columns={'Land_Use': 'land_use'})
        bulk.append(sites.assign(model=model, row=sites.index, unit=sites.index,
                                 observed=sites.total_fnew))
        depth = read_output(PREDICTIONS/f'depth_resolved/{model}_model_predictions.csv')
        if model == 'power_law' and not depth.alpha.eq(1).all():
            raise ValueError('Depth-resolved power law is not alpha = 1')
        layers.append(depth.assign(model=model, row=depth.index, unit=depth.profile_id,
                                   observed=depth.fnew_obs))
    keys = BULK_RECORD_KEYS[:-1] + ['land_use']
    pd.testing.assert_frame_equal(bulk[0][keys], bulk[1][keys])  # the models score the same records
    tables = {}
    for name, parts in [('bulk', bulk), ('depth-resolved', layers)]:
        table = pd.concat(parts).pivot(index='row', columns='model', values='predicted_fnew')
        meta = parts[0].set_index('row')[['unit', 'land_use', 'observed']]
        table = meta.join(table)
        # Score a row only if it has an observation and both models predict it.
        tables[name] = table[np.isfinite(table[['observed', *MODELS]]).all(axis=1)]
    return tables


def rmse(error):
    return float(np.sqrt(np.mean(error**2)))


def score(pairs, rng):
    """RMSE, bias, and cluster-bootstrap intervals for each model in one group."""
    error = {m: (pairs[m] - pairs.observed).to_numpy(float) for m in MODELS}
    units = pairs.unit.to_numpy()
    members = [np.flatnonzero(units == u) for u in pd.unique(units)]
    draws = {m: np.empty(N_BOOT) for m in MODELS}
    for b in range(N_BOOT):
        rows = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        for m in MODELS:
            draws[m][b] = rmse(error[m][rows])
    out = {'N': len(units), 'N_units': len(members)}
    for m in MODELS:
        out |= {f'{m}_RMSE': rmse(error[m]), f'{m}_bias': float(error[m].mean()),
                f'{m}_RMSE_lo': np.percentile(draws[m], 2.5),
                f'{m}_RMSE_hi': np.percentile(draws[m], 97.5)}
    difference = draws['power_law'] - draws['lognormal']
    out |= {'diff_RMSE': out['power_law_RMSE'] - out['lognormal_RMSE'],
            'diff_RMSE_lo': np.percentile(difference, 2.5),
            'diff_RMSE_hi': np.percentile(difference, 97.5)}
    return out


def summarize(tables):
    rng = np.random.default_rng(SEED)
    rows = []
    for scale, pairs in tables.items():
        for group in GROUPS:
            subset = pairs if group == 'All' else pairs[pairs.land_use.eq(group)]
            if subset.empty:
                raise ValueError(f'No {scale} rows to score for {group}: '
                                 'no row there has an observation and both models\' predictions')
            rows.append({'scale': scale, 'land_use': group, **score(subset, rng)})
    return pd.DataFrame(rows)


def plot(summary):
    palette = color_palette()
    style = {'lognormal': dict(color=palette['blue']),
             'power_law': dict(color=palette['dark_blue'], hatch='////')}
    plt.style.use(ROOT/'notebooks/style.mpl')
    plt.rcParams.update({'axes.titlesize': 10, 'axes.labelsize': 9, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'legend.fontsize': 8, 'hatch.color': 'white',
                         'hatch.linewidth': .6})
    fig, axes = plt.subplots(1, 2, figsize=(7.24, 3.2), sharey=True, layout='constrained')
    width = .38
    titles = {'bulk': 'bulk soil (0–100 cm)', 'depth-resolved': 'depth-resolved layers'}
    for label, ax, (scale, table) in zip('AB', axes, summary.groupby('scale', sort=False)):
        x = np.arange(len(table))
        for offset, model in zip([-width/2, width/2], MODELS):
            value = table[f'{model}_RMSE'].to_numpy()
            yerr = [value - table[f'{model}_RMSE_lo'], table[f'{model}_RMSE_hi'] - value]
            ax.bar(x + offset, value, width*.92, label=MODELS[model], edgecolor='white',
                   linewidth=0, **style[model], zorder=2)
            ax.errorbar(x + offset, value, yerr=yerr, fmt='none', ecolor=palette['dark_grey'],
                        elinewidth=.8, capsize=2, zorder=3)
        ax.set_xticks(x, [f'{GROUPS[g]}\nn = {n}' if scale == 'bulk' else
                          f'{GROUPS[g]}\nn = {n}\n({u} profiles)'
                          for g, n, u in zip(table.land_use, table.N, table.N_units)])
        ax.axvline(len(table) - 1.5, color=palette['light_grey'], linewidth=.8, zorder=0)
        ax.set_title(titles[scale])
        ax.grid(axis='y', color=palette['light_grey'], linewidth=.5, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.text(-.1, 1.04, label, transform=ax.transAxes, fontsize=11, fontweight='bold')
    axes[0].set_ylabel(r'RMSE of F$_{new}$')
    axes[0].set_ylim(0, .2)
    axes[0].legend(frameon=False, loc='upper left', ncols=2)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUTPUT.with_suffix('.'+extension), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    summary = summarize(load_pairs())
    summary.to_csv(OUTPUT.with_suffix('.csv'), index=False)
    plot(summary)
    shown = ['scale', 'land_use', 'N', 'N_units', 'lognormal_RMSE', 'power_law_RMSE',
             'lognormal_bias', 'power_law_bias', 'diff_RMSE', 'diff_RMSE_lo', 'diff_RMSE_hi']
    print(summary[shown].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
