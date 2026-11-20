"""Figure W: calibrated model parameters against climate.

figW.png: lognormal sigma and power-law t_max (alpha = 1) against mean annual
temperature (WorldClim 2.1 BIO1) and annual precipitation (BIO12), with
Spearman's rho per dataset.

figW_pearson.png and figW_spearman.png: heatmaps of the correlation of each
parameter (lognormal mu and sigma, power-law t_min and t_max) with each of the 19
WorldClim BIO variables, one panel per dataset. Pearson's r uses log10 t_min and
log10 t_max (mu is already a log); Spearman's rho is unaffected by the transform.
A star marks a correlation stronger, in absolute value, than in every replicate of
the dataset's permutation null (02b_permute_data.py), i.e. the same correlation
computed with the parameters fit to the shuffled data, each row keeping its own
site's climate. In both nulls turnover is shuffled across sites and radiocarbon
stays with its site, so a star means the correlation needs each site's own
pairing of turnover and radiocarbon, not just its radiocarbon. With R replicates the smallest attainable p-value is 1/(R + 1)
(1/11 for the 10 in config.yaml), so a star is p < 0.1, not p < 0.05.

Both datasets use WorldClim 2.1:
  * ISRaD: the calibrated pseudo-bulk 0-100 cm profiles
    (results/04_calibration_exports/*_israd.csv), joined back to the ISRaD database on
    entry_name, site_name and pro_name; climate is ISRaD's own gap-filled
    pro_BIO*_WC2.1 columns (ISRaD_extra_flat_layer). Profiles sampled after the
    atmospheric record ends are not fit and not used; open markers in figW.png
    flag fits that are not exact.
  * Balesdent: the calibrated sites (results/04_calibration_exports/*_balesdent.csv), with the
    10-arcminute WorldClim rasters in data/worldclim sampled at each site, as in
    figS2_calcs.py.
Points are not independent: ISRaD's profiles come from fewer locations and
studies, and Balesdent repeats locations across labeling durations, so the
nominal p-values in figW.png are optimistic.

Run from the project root directory:
    PYTHONPATH=notebooks python notebooks/figW.py
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.stats import spearmanr

import viz

EXPORT_DIR = 'results/04_calibration_exports'
ISRAD_EXTRA = 'data/ISRaD/ISRaD_extra_flat_layer_v 2.9.9.2025-08-14.csv'
PROFILE = ['entry_name', 'site_name', 'pro_name']
WORLDCLIM = 'data/worldclim/wc2.1_10m_bio_{}.tif'
BIO = {1: 'annual mean T', 2: 'mean diurnal T range', 3: 'isothermality', 4: 'T seasonality',
       5: 'max T warmest month', 6: 'min T coldest month', 7: 'T annual range',
       8: 'mean T wettest qtr', 9: 'mean T driest qtr', 10: 'mean T warmest qtr', 11: 'mean T coldest qtr',
       12: 'annual precip', 13: 'precip wettest month', 14: 'precip driest month',
       15: 'precip seasonality', 16: 'precip wettest qtr', 17: 'precip driest qtr',
       18: 'precip warmest qtr', 19: 'precip coldest qtr'}
CLIMATE_COLUMNS = [f'BIO{n}' for n in BIO]
MODELS = {'lognormal': ['mu', 'sigma'], 'powerlaw': ['t_min', 't_max']}
PARAMETER_LABELS = {'mu': r'$\mu$', 'sigma': r'$\sigma$', 't_min': r'$t_{min}$', 't_max': r'$t_{max}$'}
LOG_PARAMETERS = ['t_min', 't_max']  # log10 before Pearson's r
# scatter columns: (climate column, axis label)
SCATTER_CLIMATE = {'BIO1': r'mean annual temperature ($^\circ$C)', 'BIO12': 'annual precipitation (mm/yr)'}
# scatter rows: (model, axis label, log scale)
SCATTER_PARAMETERS = {'sigma': ('lognormal', r'lognormal $\sigma$', False),
                      't_max': ('powerlaw', r'power law $t_{max}$ (yr)', True)}
MAP_TICKS = [300, 1000, 3000]
OUTPUT = 'figures/figW.png'
HEATMAP_OUTPUT = 'figures/figW_{}.png'


def sample_worldclim(latitude, longitude, bio):
    """WorldClim 2.1 BIO variable at each point; NaN off the raster's data."""
    with rasterio.open(WORLDCLIM.format(bio)) as src:
        values = np.array([v[0] for v in src.sample(zip(longitude, latitude))], dtype=float)
        return np.where(values == src.nodata, np.nan, values)


def israd_climate():
    """ISRaD's WorldClim 2.1 BIO variables per profile, as columns BIO1-BIO19."""
    columns = pd.read_csv(ISRAD_EXTRA, nrows=0).columns
    names = {c: f'BIO{m.group(1)}' for c in columns if (m := re.fullmatch(r'pro_BIO(\d+)_.*WC2\.1', c))}
    if sorted(names.values()) != sorted(CLIMATE_COLUMNS):
        raise ValueError(f'unexpected ISRaD WorldClim columns: {sorted(names)}')
    climate = pd.read_csv(ISRAD_EXTRA, usecols=PROFILE + list(names), low_memory=False)
    if (climate.groupby(PROFILE)[list(names)].nunique() > 1).any().any():
        raise ValueError('climate varies within an ISRaD profile')
    return climate.drop_duplicates(PROFILE).rename(columns=names)


def load_fits(dataset, permuted=False):
    """Both models' calibrated parameters per site, or per (replicate, site) if permuted.

    Each model's calibration_status is kept as calibration_status_{model} where the
    export has it (ISRaD). Rows without a fit (ISRaD profiles sampled after the
    atmospheric record ends) are dropped.
    """
    suffix = '_permuted_turnover' if permuted else ''
    keys = (['replicate'] if permuted else []) + ['source_row']
    fits = None
    for model, parameters in MODELS.items():
        table = pd.read_csv(f'{EXPORT_DIR}/{model}_calibration_results{suffix}_{dataset.lower()}.csv')
        table = table.rename(columns={'calibration_status': f'calibration_status_{model}'})
        if fits is None:
            fits = table.drop(columns=['model_T', 'model_A'])
        else:
            columns = keys + parameters + [c for c in table if c.startswith('calibration_status')]
            fits = fits.merge(table[columns], on=keys, validate='one_to_one')
    return fits.dropna(subset=[p for parameters in MODELS.values() for p in parameters])


def with_climate(dataset, fits, climate=None):
    """fits with columns BIO1-BIO19 at each row's site."""
    if dataset == 'ISRaD':
        return fits.merge(climate, on=PROFILE, how='left', validate='many_to_one')
    fits = fits.copy()
    locations = fits[['latitude', 'longitude']].drop_duplicates()
    for n in BIO:
        locations[f'BIO{n}'] = sample_worldclim(locations.latitude, locations.longitude, n)
    return fits.merge(locations, on=['latitude', 'longitude'], how='left', validate='many_to_one')


def correlations(data, method):
    """Correlation of each parameter (rows) with each climate variable (columns)."""
    parameters = list(PARAMETER_LABELS)
    values = data[parameters + CLIMATE_COLUMNS].copy()
    if method == 'pearson':
        values[LOG_PARAMETERS] = np.log10(values[LOG_PARAMETERS])
    return values.corr(method=method).loc[parameters, CLIMATE_COLUMNS]


def permutation_test(real, permuted, method):
    """(observed correlations, empirical p-values against the permutation replicates).

    p = (1 + number of replicates with |r| >= the observed |r|) / (1 + replicates).
    """
    observed = correlations(real, method)
    null = np.array([correlations(group, method).to_numpy() for _, group in permuted.groupby('replicate')])
    exceed = (np.abs(null) >= np.abs(observed.to_numpy())).sum(axis=0)
    return observed, pd.DataFrame((1 + exceed)/(1 + len(null)), index=observed.index, columns=observed.columns)


def plot_scatter(datasets, pal):
    fig, axs = plt.subplots(len(SCATTER_PARAMETERS), len(SCATTER_CLIMATE), figsize=(6, 5),
                            sharex='col', sharey='row')
    for i, (parameter, (model, ylabel, log_y)) in enumerate(SCATTER_PARAMETERS.items()):
        for j, (climate, xlabel) in enumerate(SCATTER_CLIMATE.items()):
            ax = axs[i, j]
            for k, (label, (data, _, color)) in enumerate(datasets.items()):
                data = data.dropna(subset=[parameter, climate])
                status = data.get(f'calibration_status_{model}')
                exact = np.ones(len(data), bool) if status is None else (status == 'calibrated').to_numpy()
                ax.scatter(data[climate][exact], data[parameter][exact], color=color, s=10, linewidths=.3,
                           edgecolor=pal['dark_grey'], alpha=.8, label=f'{label} (N = {len(data)})')
                ax.scatter(data[climate][~exact], data[parameter][~exact], facecolor='white', s=10,
                           linewidths=.8, edgecolor=color)
                rho, p = spearmanr(data[climate], data[parameter])
                ax.text(.03, .97 - .08*k, rf'$\rho$ = {rho:.2f} (p = {p:.2g})', transform=ax.transAxes,
                        fontsize=6, va='top', color=color)
            if log_y:
                ax.set_yscale('log')
            if climate == 'BIO12':
                ax.set_xscale('log')
                ax.set_xticks(MAP_TICKS, [f'{t:g}' for t in MAP_TICKS])
            if i == len(SCATTER_PARAMETERS) - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.text(-0.15, 1.05, 'ABCD'[i*len(SCATTER_CLIMATE) + j], transform=ax.transAxes, fontsize=8,
                    va='top', ha='left')
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper center', ncol=len(datasets), fontsize=7,
               frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(OUTPUT, dpi=300)
    print(f'wrote {OUTPUT}')


def plot_heatmap(datasets, method, pal):
    """One heatmap panel per dataset; stars mark correlations beyond every permutation replicate."""
    tests = {label: permutation_test(real, permuted, method) for label, (real, permuted, _) in datasets.items()}
    symbol = 'r' if method == 'pearson' else r'\rho'
    fig, axs = plt.subplots(len(tests), 1, figsize=(7.5, 4.6), sharex=True)
    for k, (ax, (label, (observed, p))) in enumerate(zip(axs, tests.items())):
        image = ax.imshow(observed.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        for (i, j), r in np.ndenumerate(observed.to_numpy()):
            star = '*' if p.iat[i, j] <= 1/(1 + datasets[label][1].replicate.nunique()) else ''
            ax.text(j, i, f'{r:.2f}{star}', ha='center', va='center', fontsize=5,
                    color='white' if abs(r) > .6 else pal['dark_grey'])
        rows = [PARAMETER_LABELS[p] + (' (log)' if method == 'pearson' and p in LOG_PARAMETERS else '')
                for p in observed.index]
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xticks(range(len(BIO)), [f'BIO{n} {name}' for n, name in BIO.items()], rotation=60, ha='right',
                      rotation_mode='anchor')
        ax.tick_params(length=0)
        n_sites = len(datasets[label][0])
        ax.set_title(f'{label} (N = {n_sites}; {datasets[label][1].replicate.nunique()} permutation replicates)',
                     fontsize=7, loc='left')
        ax.text(-0.08, 1.12, 'AB'[k], transform=ax.transAxes, fontsize=8, va='top', ha='left')
    fig.colorbar(image, ax=axs, label=f'{method.capitalize()} ${symbol}$', shrink=.6)
    fig.savefig(HEATMAP_OUTPUT.format(method), dpi=300, bbox_inches='tight')
    print(f'wrote {HEATMAP_OUTPUT.format(method)}')
    return tests


def main():
    plt.style.use('notebooks/style.mpl')
    pal = viz.color_palette()
    climate = israd_climate()
    colors = {'Balesdent': pal['dark_blue'], 'ISRaD': pal['red']}
    datasets = {label: (with_climate(label, load_fits(label), climate),
                        with_climate(label, load_fits(label, permuted=True), climate), color)
                for label, color in colors.items()}
    plot_scatter(datasets, pal)
    for method in ['pearson', 'spearman']:
        for label, (observed, p) in plot_heatmap(datasets, method, pal).items():
            significant = observed.where(p <= p.min().min()).stack()
            print(f'{method} {label}: beyond every replicate: '
                  + (', '.join(f'{a}~BIO{b[3:]} {r:+.2f}' for (a, b), r in significant.items()) or 'none'))


if __name__ == '__main__':
    main()
