"""Plot saved bulk and layer lognormal fits against site MAT and MAP.

Run with .venv/bin/python notebooks/experimental/plot_lognormal_parameters_climate.py.
Climate comes from the WorldClim v2.1 cache created by figS2_calcs.py.
Bulk points summarize fits at identical coordinates by their median and range.
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output

ROOT = Path(__file__).resolve().parents[2]
FITS = ROOT / 'results/03_calibrate_models'
FILENAME = '03b_lognormal_predictions_calcurve_python.csv'
COORDS = ['latitude', 'longitude']
OUTPUT = ROOT / 'figures/experimental'


def main():
    climate = read_output(ROOT / 'results/figS2_calcs.csv').rename(columns={
        'Latitude': 'latitude', 'Longitude': 'longitude',
        'mean_annual_temp': 'MAT_C', 'annual_precip': 'MAP_mm_yr',
    })[COORDS + ['MAT_C', 'MAP_mm_yr']].drop_duplicates()
    assert not climate.duplicated(COORDS).any(), 'Conflicting climate at one location.'
    tables, excluded = {}, {}
    for kind, path in [('bulk', FITS / FILENAME),
                       ('layered', FITS / 'depth_resolved' / FILENAME)]:
        table = read_output(path).rename(columns={
            'Latitude': 'latitude', 'Longitude': 'longitude',
        })
        valid = (np.isfinite(table[COORDS + ['mu', 'sigma']]).all(axis=1)
                 & table.sigma.gt(0)
                 & table.calibration_status.isin(['calibrated', 'approximate_fit']))
        if kind == 'layered':
            valid &= (np.isfinite(table[['z_top_cm', 'z_bottom_cm']]).all(axis=1)
                      & table.z_top_cm.ge(0)
                      & table.z_bottom_cm.gt(table.z_top_cm))
        excluded[kind] = len(table) - valid.sum()
        data = table.loc[valid].merge(climate, on=COORDS, how='left',
                                      validate='many_to_one')
        assert len(data) == valid.sum() > 0
        assert np.isfinite(data[['MAT_C', 'MAP_mm_yr']]).all().all(), 'Missing site climate.'
        if kind == 'bulk':
            # Preserve multiple fits at a location without arbitrarily choosing one.
            data = data.groupby(COORDS, as_index=False).agg(
                mu=('mu', 'median'), mu_min=('mu', 'min'), mu_max=('mu', 'max'),
                sigma=('sigma', 'median'), sigma_min=('sigma', 'min'), sigma_max=('sigma', 'max'),
                n_fits=('mu', 'size'), MAT_C=('MAT_C', 'first'), MAP_mm_yr=('MAP_mm_yr', 'first'))
            assert data.n_fits.sum() == valid.sum()
            for param in ['mu', 'sigma']:
                assert (data[f'{param}_min'].le(data[param])
                        & data[param].le(data[f'{param}_max'])).all()
        else:
            data['depth_cm'] = (data.z_top_cm + data.z_bottom_cm) / 2
            data = data[COORDS + ['profile_id', 'source_excel_row', 'stock_source',
                                 'z_top_cm', 'z_bottom_cm', 'depth_cm', 'mu', 'sigma',
                                 'MAT_C', 'MAP_mm_yr', 'calibration_status']]
        tables[kind] = data

    plt.style.use(ROOT / 'notebooks/style.mpl')
    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.labelpad': 7,
                         'axes.titlesize': 13, 'axes.titlepad': 10,
                         'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(tables.values(), ignore_index=True)
    limits = {}
    for param in ['mu', 'sigma']:
        low, high = combined[param].min(), combined[param].max()
        padding = max((high - low) * .08, .1)
        limits[param] = (low - padding, high + padding)
    norm = matplotlib.colors.Normalize(0, np.ceil(tables['layered'].z_bottom_cm.max() / 10) * 10)
    cmap = plt.get_cmap('viridis_r')
    groups = [('Balesdent Layers', 'o'), ('SoilGrids backfill', '^')]
    assert tables['layered'].stock_source.isin([source for source, _ in groups]).all()

    for kind, data in tables.items():
        layered = kind == 'layered'
        fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.7), sharex='col', sharey='row')
        for row, (param, symbol) in enumerate([('mu', r'$\mu$'), ('sigma', r'$\sigma$')]):
            for col, (covariate, label, short) in enumerate([
                ('MAT_C', 'Mean annual temperature, MAT (°C)', 'MAT'),
                ('MAP_mm_yr', 'Mean annual precipitation, MAP (mm yr⁻¹)', 'MAP'),
            ]):
                ax = axes[row, col]
                ax.set_axisbelow(True)
                ax.grid(alpha=.18, linewidth=.7)
                if layered:
                    plotted = 0
                    for source, marker in groups:
                        subset = data.loc[data.stock_source.eq(source)]
                        dots = ax.scatter(subset[covariate], subset[param], c=subset.depth_cm,
                                          cmap=cmap, norm=norm, marker=marker,
                                          s=26 if marker == 'o' else 40, alpha=.65,
                                          edgecolors='#333333', linewidths=.25)
                        plotted += len(dots.get_offsets())
                    assert plotted == len(data)
                else:
                    ax.errorbar(data[covariate], data[param],
                                yerr=np.vstack([data[param] - data[f'{param}_min'],
                                                data[f'{param}_max'] - data[param]]),
                                fmt='none', ecolor='#91b1bf', elinewidth=1.2, capsize=2, zorder=2)
                    dots = ax.scatter(data[covariate], data[param], s=38, color='#226b88',
                                      alpha=.8, edgecolors='white', linewidths=.5, zorder=3)
                    assert len(dots.get_offsets()) == len(data)
                ax.set(title=f'{chr(65 + 2 * row + col)}   {symbol} versus {short}',
                       ylim=limits[param])
                if row == 1:
                    ax.set_xlabel(label)
                if col == 0:
                    ax.set_ylabel(symbol)
                ax.spines[['top', 'right']].set_visible(False)

        title = 'Layer-specific' if layered else 'Bulk-soil'
        fig.suptitle(f'{title} lognormal parameters versus climate', fontsize=18, y=.98)
        locations = len(data[COORDS].drop_duplicates())
        subtitle = (f'{len(data)} layer fits · {data.profile_id.nunique()} profiles · {locations} locations'
                    if layered else f'{locations} locations · {data.n_fits.sum()} bulk fits · One point per location')
        fig.text(.5, .929, subtitle, ha='center', fontsize=11, color='#444444')
        fig.subplots_adjust(left=.085, right=.88, bottom=.22, top=.855, hspace=.24, wspace=.15)
        if layered:
            cax = fig.add_axes([.915, .22, .017, .635])
            fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                         label='Layer midpoint depth (cm)')
            handles = [Line2D([], [], linestyle='', marker=marker, markersize=6,
                              markerfacecolor='#84949e', markeredgecolor='#333333',
                              label=f'{source} (n = {data.stock_source.eq(source).sum()})')
                       for source, marker in groups]
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .105),
                       ncol=2, frameon=False)
            note = f'One point per fitted layer; {excluded[kind]} rows without valid fits excluded.'
        else:
            note = 'Points: median at each location. Bars: range of bulk fits at that location (not confidence intervals).'
        fig.text(.5, .078, note, ha='center', fontsize=9, color='#555555')
        fig.text(.5, .045, 'Climate: WorldClim v2.1, 10 arc-min. '
                 r'Parameters describe input $\ln(k)$, with $k$ in yr$^{-1}$.',
                 ha='center', fontsize=9, color='#555555')
        output = OUTPUT / f'{kind}_lognormal_parameters_climate'
        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(output.with_suffix('.' + extension), dpi=220, bbox_inches='tight')
        plt.close(fig)
        data.to_csv(output.with_suffix('.csv'), index=False)
        print(f'{kind}: plotted {len(data)} points across {locations} locations; '
              f'excluded {excluded[kind]} invalid fits. Saved {output}.*')


if __name__ == '__main__':
    main()
