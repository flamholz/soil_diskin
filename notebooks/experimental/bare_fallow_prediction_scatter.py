"""Scatter of bare-fallow model predictions against independent estimates.

Run: python notebooks/experimental/bare_fallow_prediction_scatter.py [--inert] [--prior grassland|arable]
With --prior only the series whose plot was under that land use before the
fallow (previous_lu of the site products) are drawn, with axis limits fitted to
them, in figures/experimental/bare_fallow_prediction_scatter_<prior>.{png,svg}.
With --inert the two models are the lognormal and the lognormal plus an inert
share (bare_fallow_lognormal_inert_fits.py), drawn in
figures/experimental/bare_fallow_prediction_scatter_inert.{png,svg}. That model gives only
a range for radiocarbon, from an inert share without radiocarbon to one with a
1,000-year turnover, drawn as a bar without a marker.
Reads results/experimental/bare_fallow_rate_fits.csv (bare_fallow_rate_fits.py),
bare_fallow_site_{products,inputs}.csv (bare_fallow_site_products.py),
bare_fallow_grassland_inputs.csv (bare_fallow_grassland_inputs.py) and
data/bare_fallow_literature/site_measurements.csv (rows with use_in_scatter);
writes figures/experimental/bare_fallow_prediction_scatter.{png,svg}.

Vertical axis: turnover time and steady-state fraction modern in 2000
predicted by the lognormal and power-law fits, with 95% intervals. Both
models are drawn at the same horizontal value: lognormal as a circle on a
wide bar, power law as a square on a thin bar. An arrowhead marks an
interval that continues past the search bound.

Horizontal axis: estimates that do not use the fallow series, for the same
sampled layer (0-20 to 0-30 cm).
Filled markers, gridded products:
  turnover     pre-fallow stock / (MODIS NPP x layer share)
  radiocarbon  Shi et al. (2020) product averaged over the layer's depths
Open markers, site data from vegetated plots (median, with the range where
there are several), joined to the series' filled marker by a dotted line:
  turnover     stock / crop carbon input of cropped, unamended plots: Ultuna
               and Colmar from Fujisaki et al. (2026), Bad Lauchstädt from
               Ludwig et al. (2007); for Rothamsted, the pre-fallow stock over
               the grassland input, from Highfield herbage yields under
               grazing and from the Park Grass fit of Jenkinson et al. (1992)
  radiocarbon  bulk-soil measurements of 1999-2005: cropped plots at Askov and
               Bad Lauchstädt, and Park Grass grassland 1 km from the
               Rothamsted fallow (the authors' coal-corrected value)
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_rate_fits import GRID, INK, MUTED, STYLES, save  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

RESULTS = ROOT / 'results/experimental'
LITERATURE = ROOT / 'data/bare_fallow_literature/site_measurements.csv'
MODELS = STYLES | {'lognormal + inert': dict(color='#f47230', linestyle='--', marker='s', label='lognormal + inert')}
BARS = {'lognormal': dict(elinewidth=5, alpha=.35, markersize=8),
        'powerlaw': dict(elinewidth=1.5, alpha=1, markersize=4.5),
        'lognormal + inert': dict(elinewidth=1.5, alpha=1, markersize=4.5)}
SHOWN = ['lognormal', 'powerlaw']  # models drawn; main() may change this


def draw(ax, estimate, fits, key, hollow=False):
    """Each shown model's predictions with intervals at each series' horizontal estimate."""
    floor = ax.get_ylim()[0]
    for model_name in SHOWN:
        style = MODELS[model_name]
        rows = fits[fits.model == model_name].set_index('name').loc[estimate.index]
        bars = BARS[model_name]
        if rows[key].isna().all():  # a range without a central value
            ax.vlines(estimate, rows[key + '_lo'], rows[key + '_hi'], color=style['color'],
                      linewidth=bars['elinewidth'], alpha=bars['alpha'], zorder=2)
            continue
        ax.errorbar(estimate, rows[key], yerr=[rows[key] - rows[key + '_lo'], rows[key + '_hi'] - rows[key]],
                    fmt='none', ecolor=style['color'], elinewidth=bars['elinewidth'], alpha=bars['alpha'], zorder=2)
        ax.plot(estimate, rows[key], style['marker'], color=style['color'], markersize=bars['markersize'],
                markerfacecolor='white' if hollow else style['color'], markeredgewidth=1.5, zorder=4)
        continues = rows['open_ends'].fillna('').map(lambda ends: f'{key}_lo' in ends.split('; '))
        if continues.any():  # an empty unclipped line would still claim layout space
            ax.plot(estimate[continues.to_numpy()], np.maximum(rows[key + '_lo'][continues], floor), 'v',
                    color=style['color'], markersize=9, clip_on=False, zorder=3)


def draw_site_data(ax, site_data, product, fits, key, far, label_left=()):
    """The same predictions at the site-based estimates (open markers), tied to the product-based ones."""
    draw(ax, site_data['median'], fits, key, hollow=True)
    heights = fits[fits.model == 'lognormal'].set_index('name')[key]
    for name, row in site_data.iterrows():
        ax.plot([row['min'], row['max']], [heights[name]] * 2, color=INK, linewidth=1.2, zorder=3)
        ax.plot([product[name], row['median']], [heights[name]] * 2, color=MUTED, linewidth=.9, linestyle=':', zorder=1)
        if far(row['median'], product[name]):  # too far from the filled marker to be read as the same series
            side = -1 if name in label_left else 1
            ax.annotate(f"{name}\n({row['note']})", (row['median'], heights[name]), xytext=(side * 9, 9),
                        textcoords='offset points', ha='right' if side < 0 else 'left', va='bottom',
                        fontsize=8.5, color=INK, zorder=5)


def label_sites(ax, estimate, prediction, column, align, beside=()):
    """Stack the series names at horizontal position `column`, ordered and spread by prediction.

    Series named in `beside` stand apart from the rest and are labelled next to their marker.
    """
    for name in beside:
        ax.annotate(name, (estimate[name], prediction[name]), xytext=(10, 0), textcoords='offset points',
                    va='center', fontsize=8.5, color=INK, zorder=5)
    order = prediction.drop(list(beside)).sort_values().index
    to_axes = ax.transData + ax.transAxes.inverted()
    heights = np.array([to_axes.transform((estimate[name], prediction[name]))[1] for name in order])
    for i in range(1, len(heights)):  # push labels apart, bottom up
        heights[i] = max(heights[i], heights[i - 1] + .052)
    heights -= max(0, heights[-1] - .97)
    for name, height in zip(order, heights):
        label_y = (ax.transAxes + ax.transData.inverted()).transform((0, height))[1]
        ax.annotate(name, (estimate[name], prediction[name]), xytext=(column, label_y),
                    ha=align, va='center', fontsize=8.5, color=INK, zorder=5,
                    arrowprops=dict(arrowstyle='-', color=MUTED, linewidth=.6, shrinkA=2, shrinkB=5))


def finish(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, color=INK, loc='left')
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)


def site_estimates(products, values):
    """Median, range and note of the site-based values, for every series of a site that has any."""
    by_site = values.groupby('site_name').agg(median=('value', 'median'), min=('value', 'min'),
                                              max=('value', 'max'), note=('figure_note', 'first'))
    series = products.site_name[products.site_name.isin(by_site.index)]
    return by_site.loc[series].set_index(series.index)


def interval_ends(fits, key):
    """The lower and upper interval ends of `key`, without lower ends that continue past the search bound."""
    continues = fits['open_ends'].fillna('').map(lambda ends: f'{key}_lo' in ends.split('; '))
    return pd.concat([fits[key + '_lo'].mask(continues), fits[key + '_hi']])


def fitted_limits(values, log):
    """Axis limits around the values, padded by a tenth of their span (on a log scale if log)."""
    values = np.log10(values) if log else np.asarray(values)
    low, high = np.nanmin(values), np.nanmax(values)
    pad = (high - low) / 10
    limits = np.array([low - pad, high + pad])
    return tuple(10 ** limits) if log else tuple(limits)


def main(argv=None):
    global SHOWN
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--inert', action='store_true', help='lognormal and lognormal + inert instead of the power law')
    parser.add_argument('--prior', choices=['grassland', 'arable'],
                        help='only the series with this land use before the fallow')
    args = parser.parse_args(argv)
    inert, prior = args.inert, args.prior
    SHOWN = ['lognormal', 'lognormal + inert'] if inert else ['lognormal', 'powerlaw']
    fits = read_output(RESULTS / 'bare_fallow_rate_fits.csv')
    if inert:
        fits = pd.concat([fits[fits.model == 'lognormal'],
                          read_output(RESULTS / 'bare_fallow_lognormal_inert_fits.csv')], ignore_index=True)
    products = read_output(RESULTS / 'bare_fallow_site_products.csv').set_index('name')
    if prior:
        products = products[products.previous_lu == prior]
        fits = fits[fits.name.isin(products.index)]
    inputs = read_output(RESULTS / 'bare_fallow_site_inputs.csv')
    literature = read_output(LITERATURE)
    literature = literature[literature.use_in_scatter]
    lognormal = fits[fits.model == 'lognormal'].set_index('name')

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 6), layout='constrained')

    # Turnover time.
    grassland = read_output(RESULTS / 'bare_fallow_grassland_inputs.csv')
    measured_inputs = pd.concat([
        inputs.assign(value=inputs.turnover_years, figure_note='cropped plots'),
        grassland.assign(value=grassland.turnover_prefallow_years, figure_note='grassland inputs'),
        literature[literature.quantity == 'turnover_years']])
    turnover_sites = site_estimates(products, measured_inputs)
    shown = fits[fits.model.isin(SHOWN)]
    if prior:  # limits fitted to the series shown; labels in a column left of the markers
        xlim = fitted_limits(pd.concat([products.layer_turnover_years, turnover_sites['min'], turnover_sites['max']]), True)
        xlim = (xlim[0] / 2, xlim[1])
        ylim = fitted_limits(interval_ends(shown, 'turnover_years'), True)
        one_to_one, column = min(xlim[1], ylim[1]) / 1.3, products.layer_turnover_years.min() / 1.3
    else:
        xlim, ylim, one_to_one, column = (3, 220), (.2, 300), 150, 5.6
    left.set(xscale='log', yscale='log', xlim=xlim, ylim=ylim)
    if prior:  # a narrow log axis labels some minor ticks: plain numbers, not 4×10⁰
        left.xaxis.set_major_formatter(LogFormatter())
        left.xaxis.set_minor_formatter(LogFormatter(labelOnlyBase=False))
    left.plot([min(xlim[0], ylim[0]), max(xlim[1], ylim[1])], [min(xlim[0], ylim[0]), max(xlim[1], ylim[1])],
              color=MUTED, linewidth=1, linestyle='--', zorder=1)
    left.annotate('1:1', (one_to_one, one_to_one), xytext=(-4, 6), textcoords='offset points', fontsize=8.5,
                  color=MUTED, ha='right')
    draw(left, products.layer_turnover_years, fits, 'turnover_years')
    draw_site_data(left, turnover_sites, products.layer_turnover_years, fits,
                   'turnover_years', far=lambda site, product: site > 2 * product)
    label_sites(left, products.layer_turnover_years, lognormal.turnover_years, column, 'right')
    finish(left, 'Turnover time of the sampled layer',
           'Independent estimate: stock / carbon input (years)',
           'Predicted from the bare-fallow fit (years)')

    # Radiocarbon.
    fm_sites = site_estimates(products, literature[literature.quantity == 'fraction_modern'])
    if prior:  # labels in a column right of the markers
        xlim = fitted_limits(pd.concat([products.layer_fm, fm_sites['min'], fm_sites['max']]), False)
        span = xlim[1] - xlim[0]
        column = xlim[1] + span / 8
        xlim = (xlim[0] - span / 3, xlim[1] + span / 2)  # room for the names on both sides
        ylim = fitted_limits(interval_ends(shown, 'fm'), False)
        one_to_one = max(xlim[0], ylim[0]) + (min(xlim[1], ylim[1]) - max(xlim[0], ylim[0])) / 4
    else:
        bottom = .12 if inert else .33  # the inert model's radiocarbon ranges reach far down
        xlim, ylim, one_to_one, column = (.79, 1.075), (bottom, 1.24), .87, 1.03
    right.set(xlim=xlim, ylim=ylim)
    right.plot([min(xlim[0], ylim[0]), max(xlim[1], ylim[1])], [min(xlim[0], ylim[0]), max(xlim[1], ylim[1])],
               color=MUTED, linewidth=1, linestyle='--', zorder=1)
    right.annotate('1:1', (one_to_one, one_to_one), xytext=(4, -12), textcoords='offset points', fontsize=8.5,
                   color=MUTED)
    draw(right, products.layer_fm, fits, 'fm')
    draw_site_data(right, fm_sites, products.layer_fm, fits, 'fm', far=lambda site, product: abs(site - product) > .02,
                   label_left=['Rothamsted'])
    label_sites(right, products.layer_fm, lognormal.fm, column, 'left',
                beside=[name for name in ['Ultuna'] if name in products.index])
    finish(right, 'Fraction modern in 2000 of the sampled layer',
           'Independent estimate: fraction modern of the same layer',
           'Predicted from the bare-fallow fit')

    def key(marker, color, hollow=False):
        return Line2D([], [], marker=marker, color=color, linestyle='none', markersize=6.5,
                      markerfacecolor='white' if hollow else color, markeredgewidth=1.5)

    second = SHOWN[1]
    second_label = (f"{MODELS[second]['label']} (thin bar: 95% interval"
                    + ('; radiocarbon: range only, from an inert part\nwithout radiocarbon '
                       'to one with a 1,000-year turnover)' if inert else ')'))
    fig.legend(
        [key('o', MODELS['lognormal']['color']), key(MODELS[second]['marker'], MODELS[second]['color']),
         key('o', MUTED), key('o', MUTED, hollow=True)],
        ['lognormal (wide bar: 95% interval)', second_label,
         'estimate from gridded products (MODIS NPP, Shi et al. 2020)',
         'estimate from site data on vegetated plots (bar: range)'],
        loc='outside lower center', ncols=2, fontsize=8.5, frameon=False)
    if prior:
        fig.suptitle(f'{prior.capitalize()}-prior bare fallows', fontsize=12, color=INK)
    save(fig, ROOT / ('figures/experimental/bare_fallow_prediction_scatter' + ('_inert' if inert else '')
                      + (f'_{prior}' if prior else '')))


if __name__ == '__main__':
    main()
