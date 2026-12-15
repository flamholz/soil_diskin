"""Plot saved layer fits; use --binned or --correlation-only for focused views."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.stats import linregress, spearmanr

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'results/03_calibrate_models/depth_resolved/03b_lognormal_predictions_calcurve_python.csv'
OUTPUT = ROOT/'figures/experimental/layered_lognormal_parameters'


def plot_correlation(data, excluded):
    """Plot all valid layer log-rate moments, weighting each fitted layer equally."""
    fit = linregress(data.sigma, data.mu)
    rho = spearmanr(data.sigma, data.mu).statistic
    locations = len(data[['latitude', 'longitude']].drop_duplicates())
    output = OUTPUT.with_name('layered_lognormal_correlation')
    fig, ax = plt.subplots(figsize=(8.8, 8.2))
    norm = matplotlib.colors.Normalize(0, float(data.z_bottom_cm.max()))
    cmap = plt.get_cmap('viridis_r')
    groups = [('Balesdent Layers', 'o'), ('SoilGrids backfill', '^')]
    assert data.stock_source.isin([source for source, _ in groups]).all()
    ax.set_axisbelow(True)
    ax.grid(alpha=.17, linewidth=.6)
    for source, marker in groups:
        subset = data.loc[data.stock_source.eq(source)]
        ax.scatter(subset.sigma, subset.mu, c=subset.depth_cm, norm=norm, cmap=cmap,
                   marker=marker, s=27 if marker == 'o' else 44, alpha=.7,
                   edgecolors='#333333', linewidths=.25, zorder=3)
    assert sum(len(dots.get_offsets()) for dots in ax.collections) == len(data)
    endpoints = np.array([data.sigma.min(), data.sigma.max()])
    ax.plot(endpoints, fit.slope*endpoints+fit.intercept, '--', color='#555555',
            linewidth=1.5, zorder=2)
    ax.text(.04, .96, rf'OLS: $\mu={fit.slope:.3f}\,\sigma {fit.intercept:+.3f}$'
            f'\nPearson r = {fit.rvalue:.3f}\nSpearman ρ = {rho:.3f}',
            transform=ax.transAxes, va='top', fontsize=12,
            bbox={'facecolor': 'white', 'alpha': .9, 'edgecolor': 'none'})
    ax.set(xlabel=r'SD of $\ln(k)$, $\sigma$', ylabel=r'Mean of $\ln(k)$, $\mu$')
    ax.margins(x=.07, y=.09)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Depth-resolved lognormal model', fontsize=19, y=.98)
    fig.text(.5, .93, 'Mean versus standard deviation of log rate', ha='center', fontsize=14)
    fig.text(.5, .885, f'{len(data)} layer fits · {data.profile_id.nunique()} profiles · '
             f'{locations} locations', ha='center', fontsize=11, color='#444444')
    fig.subplots_adjust(left=.115, right=.83, bottom=.31, top=.825)
    cax = fig.add_axes([.86, .31, .024, .515])
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label='Layer midpoint depth (cm)')
    handles = [Line2D([], [], linestyle='', marker=marker, markersize=6,
                      markerfacecolor='#84949e', markeredgecolor='#333333',
                      markeredgewidth=.4,
                      label=f'{source} (n = {data.stock_source.eq(source).sum()})')
               for source, marker in groups]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .205),
               ncol=2, frameon=False, fontsize=10)
    fig.text(.5, .157, r'$\mu=\frac{1}{2}\ln(A/T)-\ln T$'
             r'       $\sigma=\sqrt{\ln(A/T)}$', ha='center', fontsize=14)
    fig.text(.5, .11, r'$T$: turnover time; $A$: mean carbon age. Natural logs; '
             r'$k$ in yr$^{-1}$.', ha='center', fontsize=10, color='#444444')
    fig.text(.5, .066, f'One point per fitted layer; {excluded} rows without valid fits excluded.',
             ha='center', fontsize=10, color='#444444')
    fig.text(.5, .03, 'Pooled correlations and dashed OLS line are descriptive; layers share profiles and locations.',
             ha='center', fontsize=9, color='#555555')
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(output.with_suffix('.'+extension), dpi=240, bbox_inches='tight')
    plt.close(fig)
    data[['profile_id', 'source_excel_row', 'latitude', 'longitude', 'stock_source',
          'z_top_cm', 'z_bottom_cm', 'depth_cm', 'mu', 'sigma', 'pred', 'turnover',
          'calibration_status']].to_csv(output.with_suffix('.csv'), index=False)
    summary = pd.DataFrame([{
        'n_layers': len(data), 'n_profiles': data.profile_id.nunique(),
        'n_locations': locations, 'excluded_rows': excluded,
        'pearson_r': fit.rvalue, 'spearman_rho': rho,
        'slope_mu_on_sigma': fit.slope, 'intercept': fit.intercept,
    }])
    summary.to_csv(output.with_name(output.name+'_statistics.csv'), index=False)
    print(summary.to_string(index=False))
    print(f'Saved {output}.[png,pdf,svg,csv] and correlation statistics.')


def plot_binned(data):
    """Pool stock sources and weight each fitted layer equally within x-axis bins."""
    panels = [('sigma', 'mu', .25, r'$\sigma$', r'$\mu$', r'A   $\mu$ versus $\sigma$'),
              ('depth_cm', 'mu', 10, 'Layer midpoint depth (cm)', r'$\mu$', r'B   $\mu$ versus depth'),
              ('depth_cm', 'sigma', 10, 'Layer midpoint depth (cm)', r'$\sigma$', r'C   $\sigma$ versus depth')]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.9))
    summaries = []
    for ax, (x, y, width, xlabel, ylabel, title) in zip(axes, panels):
        edges = np.arange(np.floor(data[x].min()/width),
                          np.floor(data[x].max()/width) + 2)*width
        bins = pd.cut(data[x], edges, right=False)
        grouped = data.groupby(bins, observed=True)[y]
        summary = grouped.agg(n='size', median='median')
        summary['q25'] = grouped.quantile(.25)
        summary['q75'] = grouped.quantile(.75)
        summary['bin_left'] = [interval.left for interval in summary.index]
        summary['bin_right'] = [interval.right for interval in summary.index]
        summary['bin_center'] = (summary.bin_left + summary.bin_right)/2
        assert summary.n.sum() == len(data), 'Every fitted layer must enter one bin.'
        assert (summary.q25.le(summary['median']) & summary['median'].le(summary.q75)).all()
        summary = summary.reset_index(drop=True)
        summaries.append(summary.assign(x_variable=x, y_variable=y))

        ax.set_axisbelow(True)
        ax.grid(alpha=.18, linewidth=.6)
        ax.errorbar(summary.bin_center, summary['median'],
                    yerr=np.vstack([summary['median']-summary.q25,
                                    summary.q75-summary['median']]),
                    fmt='o-', color='#226b88', ecolor='#5996ac',
                    linewidth=1.6, elinewidth=1.5, capsize=4, markersize=5)
        for row in summary.itertuples():
            ax.annotate(f'{row.n}', (row.bin_center, row.q75),
                        xytext=(0, 7), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8, color='#555555')
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title,
               xlim=(edges[0], edges[-1]))
        ax.margins(y=.2)
        ax.spines[['top', 'right']].set_visible(False)
    mu_limits = [ax.get_ylim() for ax in axes[:2]]
    for ax in axes[:2]:
        ax.set_ylim(min(limits[0] for limits in mu_limits),
                    max(limits[1] for limits in mu_limits))

    fig.suptitle('Binned fitted parameters of the layered lognormal model', fontsize=15, y=.98)
    fig.text(.5, .89, f'{len(data)} layers across {data.profile_id.nunique()} profiles'
             '  |  Median and interquartile range', ha='center', fontsize=10, color='#444444')
    fig.text(.5, .105, r'$\sigma$ bins: 0.25  |  Depth bins: 10 cm  |  Numbers above bars: layers per bin',
             ha='center', fontsize=10, color='#444444')
    fig.text(.5, .045, 'Both stock sources pooled; each layer has equal weight. '
             'Bars show the 25th–75th percentiles, not confidence intervals.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(left=.065, right=.985, bottom=.25, top=.79, wspace=.34)
    output = OUTPUT.with_name(OUTPUT.name+'_binned')
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(output.with_suffix('.'+extension), dpi=300, bbox_inches='tight')
    plt.close(fig)
    pd.concat(summaries, ignore_index=True).to_csv(output.with_suffix('.csv'), index=False)
    print(f'Binned {len(data)} layers in each panel. Saved {output}.*')


def main(binned=False, correlation_only=False):
    table = read_output(SOURCE)
    columns = ['mu', 'sigma', 'z_top_cm', 'z_bottom_cm']
    valid = (np.isfinite(table[columns]).all(axis=1)
             & table.calibration_status.isin(['calibrated', 'approximate_fit'])
             & table.sigma.gt(0)
             & table.z_top_cm.ge(0)
             & table.z_bottom_cm.gt(table.z_top_cm))
    data = table.loc[valid].copy()
    if data.empty:
        raise ValueError('No finite, successful layer fits with valid depth intervals.')
    # Workbook zmid can differ from the midpoint of the interval used for fitting.
    data['depth_cm'] = (data.z_top_cm + data.z_bottom_cm)/2
    assert data.depth_cm.between(data.z_top_cm, data.z_bottom_cm).all()

    plt.style.use(ROOT/'notebooks/style.mpl')
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 11,
                         'axes.titlesize': 12, 'axes.titlepad': 12,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'legend.fontsize': 9})
    if correlation_only:
        plot_correlation(data, excluded=len(table)-len(data))
        return
    if binned:
        plot_binned(data)
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.9))
    cmap = plt.get_cmap('viridis_r')
    depth_max = float(np.ceil(data.z_bottom_cm.max()/10)*10)
    norm = matplotlib.colors.Normalize(vmin=0, vmax=depth_max)
    groups = [('Balesdent Layers', 'o'), ('SoilGrids backfill', '^')]
    assert data.stock_source.isin([source for source, _ in groups]).all()
    panels = [('sigma', 'mu', r'$\sigma$', r'$\mu$', r'A   $\mu$ versus $\sigma$'),
              ('depth_cm', 'mu', 'Layer midpoint depth (cm)', r'$\mu$', r'B   $\mu$ versus depth'),
              ('depth_cm', 'sigma', 'Layer midpoint depth (cm)', r'$\sigma$', r'C   $\sigma$ versus depth')]
    for ax, (x, y, xlabel, ylabel, title) in zip(axes, panels):
        ax.set_axisbelow(True)
        ax.grid(alpha=.18, linewidth=.6)
        for source, marker in groups:
            subset = data.loc[data.stock_source.eq(source)]
            ax.scatter(subset[x], subset[y], c=subset.depth_cm, cmap=cmap, norm=norm,
                       marker=marker, s=24 if marker == 'o' else 38, alpha=.7,
                       edgecolors='#333333', linewidths=.25)
        assert sum(len(collection.get_offsets()) for collection in ax.collections) == len(data)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.spines[['top', 'right']].set_visible(False)
        if x == 'depth_cm':
            ax.set_xlim(-2, depth_max + 2)
    axes[1].set_ylim(axes[0].get_ylim())

    fig.suptitle('Fitted parameters of the layered lognormal model', fontsize=15, y=.98)
    fig.text(.5, .89, f'{len(data)} layers across {data.profile_id.nunique()} profiles',
             ha='center', fontsize=10, color='#444444')
    handles = [Line2D([], [], linestyle='', marker=marker, markersize=6,
                      markerfacecolor='#84949e', markeredgecolor='#333333',
                      markeredgewidth=.4,
                      label=f'{source} (n = {data.stock_source.eq(source).sum()})')
               for source, marker in groups]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .075),
               ncol=2, frameon=False)
    fig.text(.5, .04, f'Central fits; {len(table)-len(data)} rows without valid fits excluded. '
             'Depth = (interval top + bottom) / 2.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(left=.065, right=.92, bottom=.24, top=.79, wspace=.34)
    cax = fig.add_axes([.945, .24, .012, .55])
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    colorbar.set_label('Layer midpoint depth (cm)', fontsize=10)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUTPUT.with_suffix('.'+extension), dpi=300, bbox_inches='tight')
    plt.close(fig)
    data[['profile_id', 'source_excel_row', 'stock_source', 'z_top_cm', 'z_bottom_cm',
          'depth_cm', 'mu', 'sigma', 'calibration_status']].to_csv(
              OUTPUT.with_suffix('.csv'), index=False)
    print(f'Plotted {len(data)} layers; excluded {len(table)-len(data)} rows. Saved {OUTPUT}.*')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--binned', action='store_true',
                      help='Show median and interquartile range in 0.25-sigma / 10-cm depth bins.')
    mode.add_argument('--correlation-only', action='store_true',
                      help='Plot mu versus sigma with depth colors, OLS, and pooled correlations.')
    main(**vars(parser.parse_args()))
