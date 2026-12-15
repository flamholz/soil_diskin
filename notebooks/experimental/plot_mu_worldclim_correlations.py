"""Correlate bulk and layer mu with BIO1–BIO19, using one median per location.

Run with .venv/bin/python notebooks/experimental/plot_mu_worldclim_correlations.py.
Spearman is the primary analysis; Pearson is included in the CSV. BH correction
is applied across both models' 38 tests, separately for each correlation method.
Layer medians summarize available layers; they are not adjusted for depth.
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'figures/experimental'
COORDS = ['latitude', 'longitude']
VARIABLES = [
    ('mean_annual_temp', 'Mean annual temperature (MAT)', '°C'),
    ('mean_diurnal_temp_range', 'Mean diurnal temperature range', '°C'),
    ('isothermality', 'Isothermality', '%'),
    ('temp_seasonality', 'Temperature seasonality', 'SD × 100'),
    ('max_temp_warmest_month', 'Max temperature, warmest month', '°C'),
    ('min_temp_coldest_month', 'Min temperature, coldest month', '°C'),
    ('temp_annual_range', 'Annual temperature range', '°C'),
    ('mean_temp_wettest_quarter', 'Mean temperature, wettest quarter', '°C'),
    ('mean_temp_driest_quarter', 'Mean temperature, driest quarter', '°C'),
    ('mean_temp_warmest_quarter', 'Mean temperature, warmest quarter', '°C'),
    ('mean_temp_coldest_quarter', 'Mean temperature, coldest quarter', '°C'),
    ('annual_precip', 'Annual precipitation (MAP)', 'mm'),
    ('precip_wettest_month', 'Precipitation, wettest month', 'mm'),
    ('precip_driest_month', 'Precipitation, driest month', 'mm'),
    ('precip_seasonality', 'Precipitation seasonality', 'CV (%)'),
    ('precip_wettest_quarter', 'Precipitation, wettest quarter', 'mm'),
    ('precip_driest_quarter', 'Precipitation, driest quarter', 'mm'),
    ('precip_warmest_quarter', 'Precipitation, warmest quarter', 'mm'),
    ('precip_coldest_quarter', 'Precipitation, coldest quarter', 'mm'),
]
MODELS = ['bulk', 'layered']


def save_figure(fig, name):
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUTPUT / f'{name}.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def main():
    columns = [column for column, _, _ in VARIABLES]
    climate = read_output(ROOT / 'results/figS2_calcs.csv').rename(columns={
        'Latitude': 'latitude', 'Longitude': 'longitude',
    })[COORDS + columns].drop_duplicates()
    assert not climate.duplicated(COORDS).any(), 'Conflicting climate at one location.'
    tables, rows = {}, []
    for model in MODELS:
        path = ROOT / 'results/03_calibrate_models'
        if model == 'layered':
            path /= 'depth_resolved'
        raw = read_output(path / '03b_lognormal_predictions_calcurve_python.csv').rename(
            columns={'Latitude': 'latitude', 'Longitude': 'longitude'})
        valid = (np.isfinite(raw[COORDS + ['mu', 'sigma']]).all(axis=1)
                 & raw.sigma.gt(0)
                 & raw.calibration_status.isin(['calibrated', 'approximate_fit']))
        if model == 'layered':
            valid &= (np.isfinite(raw[['z_top_cm', 'z_bottom_cm']]).all(axis=1)
                      & raw.z_top_cm.ge(0) & raw.z_bottom_cm.gt(raw.z_top_cm))
        sites = raw.loc[valid].groupby(COORDS, as_index=False).agg(
            mu=('mu', 'median'), n_fits=('mu', 'size'))
        assert sites.n_fits.sum() == valid.sum()
        sites = sites.merge(climate, on=COORDS, how='left', validate='one_to_one')
        assert not sites.duplicated(COORDS).any()
        assert np.isfinite(sites[['mu'] + columns]).all().all(), 'Missing climate or mu.'
        tables[model] = sites
        print(f'{model}: {valid.sum()} fits, {len(sites)} locations, {(~valid).sum()} excluded rows.')
        for bio, (column, label, _) in enumerate(VARIABLES, start=1):
            rho, p = spearmanr(sites[column], sites.mu)
            r, pearson_p = pearsonr(sites[column], sites.mu)
            rows.append(dict(model=model, bio=f'BIO{bio}', variable=column, label=label,
                             n_sites=len(sites), n_fits=int(sites.n_fits.sum()),
                             spearman_rho=rho, spearman_p=p,
                             pearson_r=r, pearson_p=pearson_p))
    assert set(map(tuple, tables['bulk'][COORDS].to_numpy())) == set(
        map(tuple, tables['layered'][COORDS].to_numpy()))
    result = pd.DataFrame(rows)
    assert len(result) == 38
    for method in ['spearman', 'pearson']:
        p = result[f'{method}_p'].to_numpy()
        assert np.isfinite(p).all()
        result[f'{method}_q'] = multipletests(p, method='fdr_bh')[1]
        assert result[f'{method}_q'].between(0, 1).all()
        assert np.all(result[f'{method}_q'] >= p - 1e-14)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT / 'mu_worldclim_correlations.csv', index=False)
    pd.concat([data.assign(model=model) for model, data in tables.items()],
              ignore_index=True).to_csv(OUTPUT / 'mu_worldclim_site_data.csv', index=False)

    plt.style.use(ROOT / 'notebooks/style.mpl')
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.titlepad': 10,
                         'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10})
    fig, ax = plt.subplots(figsize=(9.7, 10.4))
    rho = result.pivot(index='variable', columns='model', values='spearman_rho').loc[columns, MODELS]
    q = result.pivot(index='variable', columns='model', values='spearman_q').loc[columns, MODELS]
    heatmap = ax.imshow(rho, cmap='RdBu_r', vmin=-.5, vmax=.5, aspect='auto')
    ax.set_yticks(range(19), [f'BIO{i}   {label}' for i, (_, label, _) in enumerate(VARIABLES, 1)])
    ax.set_xticks([0, 1], ['Bulk μ', 'Layered μ'])
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', length=0, pad=9)
    for i in range(19):
        for j in range(2):
            value = rho.iloc[i, j]
            significant = q.iloc[i, j] < .05
            ax.text(j, i, f'{value:+.2f}' + (' *' if significant else ''),
                    ha='center', va='center', fontsize=12,
                    fontweight='bold' if significant else 'normal',
                    color='white' if abs(value) > .30 else '#222222')
    ax.set_yticks(np.arange(.5, 19, 1), minor=True)
    ax.grid(which='minor', axis='y', color='white', linewidth=1.8)
    ax.tick_params(which='minor', length=0)
    ax.axhline(10.5, color='#555555', linewidth=1.2)
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=.49, right=.87, top=.875, bottom=.13)
    cax = fig.add_axes([.90, .31, .021, .42])
    fig.colorbar(heatmap, cax=cax, label=r'Spearman correlation, $\rho$')
    fig.suptitle(r'$\mu$ correlations with all WorldClim variables', fontsize=18, y=.985)
    fig.text(.5, .945, f'{len(tables["bulk"])} locations · One median μ per location for each model',
             ha='center', fontsize=11)
    fig.text(.5, .085, '* BH-adjusted q < 0.05 across all 38 Spearman tests.', ha='center', fontsize=10)
    fig.text(.5, .055, 'Layered μ: median of available layer fits at each location; no depth adjustment.',
             ha='center', fontsize=10, color='#555555')
    fig.text(.5, .025, 'WorldClim v2.1, 10 arc-min · Pearson r, raw p, and adjusted q are saved in the CSV.',
             ha='center', fontsize=9, color='#555555')
    save_figure(fig, 'mu_worldclim_correlations')

    # All covariate scatters allow the correlation patterns to be inspected.
    for model, sites in tables.items():
        fig, axes = plt.subplots(5, 4, figsize=(15, 15), sharey=True)
        color = '#226b88' if model == 'bulk' else '#b6613b'
        stats = result.loc[result.model.eq(model)].set_index('variable')
        for bio, (ax, (column, label, unit)) in enumerate(zip(axes.flat, VARIABLES), 1):
            stat = stats.loc[column]
            dots = ax.scatter(sites[column], sites.mu, color=color, s=22, alpha=.75,
                              edgecolors='white', linewidths=.35)
            assert len(dots.get_offsets()) == stat.n_sites
            ax.set_title(f'BIO{bio}   {label}', fontsize=10, wrap=True)
            ax.set_xlabel(unit)
            if (bio - 1) % 4 == 0:
                ax.set_ylabel(r'Site-median $\mu$')
            ax.text(.04, .95, f'ρ = {stat.spearman_rho:+.2f}   q = {stat.spearman_q:.3f}',
                    transform=ax.transAxes, va='top', fontsize=9,
                    fontweight='bold' if stat.spearman_q < .05 else 'normal',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=2))
            ax.grid(alpha=.15, linewidth=.6)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.margins(y=.15)
        axes.flat[-1].axis('off')
        axes.flat[-1].text(.04, .7, f'{len(sites)} locations per panel\n\n'
                          'Spearman rank correlation\nBH correction across both models\n'
                          '(38 tests); bold: q < 0.05\n\nEach point is a location median.',
                          transform=axes.flat[-1].transAxes, va='top', fontsize=11, linespacing=1.6)
        fig.suptitle(f'{model.capitalize()} μ versus all 19 WorldClim variables', fontsize=19, y=.995)
        fig.tight_layout(rect=(0, .025, 1, .97), h_pad=2.3, w_pad=1.3)
        fig.text(.5, .008, 'WorldClim v2.1, 10 arc-min · Layer medians use available depths without depth adjustment.',
                 ha='center', fontsize=10, color='#555555')
        save_figure(fig, f'{model}_mu_worldclim_scatter')
    print(result.sort_values('spearman_q')[['model', 'bio', 'label', 'spearman_rho',
                                          'spearman_p', 'spearman_q']].to_string(index=False))


if __name__ == '__main__':
    main()
