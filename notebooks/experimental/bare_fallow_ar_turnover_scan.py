"""Bare-fallow RMSE over scaled radiocarbon age and turnover: the Balesdent scan, on the fallows (item 62).

Run: python -m notebooks.experimental.bare_fallow_ar_turnover_scan [--n-jobs 12] [--only NAME] [--figures-only]
                                                                      [--bomb-reference soil]
Needs the imposed check's saved tables first (python -m notebooks.experimental.bare_fallow_imposed_check).
Decision note: docs/decisions/0004-bare-fallow-ar-turnover-scan.md.

Mirrors the Balesdent scan, notebooks/experimental/ar_turnover_scaling.py (its default convention): each series'
turnover T is multiplied by c_T and its radiocarbon age A_r = -ln(Fm) / lambda by c_Ar, so Fm becomes Fm**c_Ar
(soil_diskin.experimental.radiocarbon.scaled_fraction_modern, reference Fm 1). Both factors take that scan's
step, 0.025 decades (ar_turnover_scaling.FACTORS), over 10**-2 to 10**2 (GRID, 161 values): widened from its
10**-1 to 10**1, on whose edge most fallow minima sat; the maps outline its range. Each model is calibrated to
(c_T T, Fm**c_Ar), Fm in 2000, by the imposed check's calibrate(), and scored as the check scores it: the RMSE
of C(t)/C(0) = 1 - cdfA(t)
about the data at the sampling dates after year zero. So at c_T = c_Ar = 1 every RMSE is the check's. A cell is
blank (NaN) where the calibration finds no exact match to (c_T T, Fm**c_Ar) (status other than 'calibrated').
The calibration's caps on the age distribution's width are raised for the scan alone (CAPS: lognormal sigma <= 20,
power-law width past float range), so that every Fm a model can hold at its T is reached: a blank cell is one whose
Fm lies above the highest Fm any of the model's age distributions holds at that T. Every other analysis keeps the
packages' caps, under which the cells calibrated before calibrate the same.
Inputs: the check's two sources, indirect estimates of NPP and radiocarbon ('products') and site data (the site's
values where it has them, else products'; a series whose site data are all products' copies its products grid).

Writes results/experimental/bare_fallow_ar_turnover_scan_{grid,pooled,summary}.csv:
  grid     per series, model, source and (c_T, c_Ar): T, Fm, calibration status, n dates, RMSE, mean age A and
           log10 A: past a width of 700 the power law's A may pass the largest float (1.8e308), where A is inf
           and log10 A still gives it
  pooled   per group (grassland-prior, arable-prior, all nine), model, source and cell: the RMSE over every
           sampling date of the group weighted equally (rmse_points, the headline: the Balesdent scan weights
           every record equally), and with series weighted equally (rmse_series); blank where any series of the
           group is blank, as the Balesdent bulk map is grey where any record fails
  summary  per series (and per pooled group), model and source: the RMSE at (1, 1), the minimum and its
           (c_T, c_Ar), whether it sits on the grid's edge; the free fit's RMSE with its shape reset to 1 at the
           same dates (the check's free_rmse_anchored; pooled over dates like the map); the free fit's own
           (c_T, c_Ar) = (T_free / T, ln Fm_free / ln Fm), NaN when Fm_free and Fm lie on opposite sides of 1
           (no positive factor on A_r reaches it), and whether the minimum is within one grid step of it
and figures/experimental/bare_fallow_ar_turnover_scan_{pooled_products,pooled_site_data,series_lognormal,
series_powerlaw}.{png,svg}, one colour scale per figure (logarithmic where the RMSE spans more than tenfold).
The series maps are on the products factors and mark the free fit (with the check's 95% ellipse of its draws in
(log10 T, Fm)) and the site data; a point off the map sits on its edge as a triangle pointing outward, below the
map when its Fm lies on the other side of 1 (c_Ar -> 0 takes Fm to 1). --figures-only redraws them from the saved
tables.

--bomb-reference soil mirrors the Balesdent scan's variant of that name (its outputs in
figures/experimental/ar_turnover_scaling/bomb_peak_soil/): the factor scales the log-distance from a bomb peak B
instead of from Fm 1, so Fm becomes B (Fm / B)**c_Ar (scaled_fraction_modern with reference B), and the free fit's
c_Ar is ln(Fm_free / B) / ln(Fm / B). B is soil_diskin.experimental.lognormal.single_pool_radiocarbon_peak of the
check's atmosphere (Fm 1.2123 for a single pool of turnover 22 years in 2000): no steady mixture of pools holds more,
so every Fm below B is reachable from every Fm below B, across Fm = 1. Its tables and figures take the name
bare_fallow_ar_turnover_scan_bomb_peak_soil_*, with the summary's reference_fm, reference_apparent_age_years and
reference_pool_turnover_years as in the Balesdent scan; the default outputs are left as they are.
"""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib import colors, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.ar_turnover_scaling import FACTORS  # noqa: E402
from notebooks.experimental.bare_fallow_grassland_ensembles import PRIORS, draws_table, ellipse  # noqa: E402
from notebooks.experimental.bare_fallow_imposed_check import (  # noqa: E402
    GROUPS, MODEL_LABELS, MODELS, RESULTS, SHORT_SOURCE_LABELS, SOURCES, calibrate, input_bands,
    radiocarbon_tools, saved, series_data, survival)
from notebooks.experimental.bare_fallow_rate_fits import TABLE, save  # noqa: E402
from soil_diskin.constants import LAMBDA_14C  # noqa: E402
from soil_diskin.experimental.lognormal import single_pool_radiocarbon_peak  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output  # noqa: E402
from soil_diskin.experimental.radiocarbon import scaled_fraction_modern  # noqa: E402
from soil_diskin.powerlaw_calibration import WIDTH_GRID  # noqa: E402

STEP = np.log10(FACTORS[1] / FACTORS[0])  # one grid step of the Balesdent scan, in decades (0.025)
# Its grid widened to 10**-2 .. 10**2 at the same step, since most minima sat on its edge; 1 is exact.
GRID = 10**(STEP * np.arange(-80, 81))
KEYS = ['name', 'group', 'model', 'source']
FIGURES = ROOT / 'figures/experimental'
SCAN = 'bare_fallow_ar_turnover_scan'
KEY_SIZE = 10.5  # type size of labels and legends, readable at phone width
# The caps on the age distribution's width, raised from the packages' (lognormal sigma <= 5 with mu <= 10, power-law
# width ln(t_max / t_min) <= 600) so the top of the maps fills (Yinon, 2026-12-19). Lognormal sigma <= 20 with
# mu <= 210 reaches Fm 3.4e-21 at the shortest T on the maps (0.08 years) and less at longer T (1e-23 at 8928
# years), below their lowest Fm (4.5e-18); its cached radiocarbon stays
# within 1e-12 of adaptive quadrature there, and its sum over the 14 sigma about the stock's centre (lognormal_tails)
# within 1e-13 of the whole grid's. The power law's Fm falls only as ln(w)/w, so its widths continue geometrically
# (factor ~2) to 1e30 (Fm ~ 1e-29), past 700 as soil_diskin.powerlaw_calibration.WidePowerLaw.
CAPS = dict(lognormal_bounds=((-15., .01), (210., 20.)), lognormal_tails=14.,
            width_grid=np.r_[WIDTH_GRID, np.geomspace(WIDTH_GRID[-1], 1e30, 90)[1:]])


VARIANTS = {None: '', 'soil': '_bomb_peak_soil'}  # --bomb-reference, and the suffix of its outputs


def table_path(key, variant=None):
    return RESULTS / f'{SCAN}{VARIANTS[variant]}_{key}.csv'


def bomb_peak(variant):
    """The reference Fm B the age factor scales from, and the single pool's turnover there (None at B = 1)."""
    if variant is None:
        return 1., None
    return single_pool_radiocarbon_peak(radiocarbon_tools(2000.)[0])


# ---------------------------------------------------------------- the scan

def scan_column(series, model_name, turnover, fm, c_t, factors=GRID, peak=1.):
    """One column of the map: c_T fixed, every c_Ar, Fm -> peak (Fm / peak)**c_Ar. RMSE as the check's."""
    t, ratio = series['t'], series['ratio']
    rows = []
    for c_ar, target in zip(factors, scaled_fraction_modern([fm], factors, peak)[:, 0], strict=True):
        model, status = calibrate(model_name, turnover * c_t, target, **CAPS)
        row = dict(c_T=c_t, c_Ar=c_ar, turnover_years=turnover * c_t, fm=target, calibration_status=status,
                   n=len(t), mean_age_years=np.nan, log10_mean_age_years=np.nan, rmse=np.nan)
        if model is not None:
            residual = ratio - survival(model, t)
            row |= dict(mean_age_years=float(model.A), log10_mean_age_years=float(getattr(model, 'log10_A',
                                                                                          np.log10(model.A))),
                        rmse=np.sqrt(np.mean(residual**2)))
        rows.append(row)
    return rows


def run_job(job):
    rows = scan_column(job['series'], job['model'], job['turnover'], job['fm'], job['c_T'], peak=job['peak'])
    return [dict(name=job['series']['name'], group=job['series']['group'], model=job['model'],
                 source=job['source']) | row for row in rows]


def pooled(grid):
    """Per group, model, source and cell: RMSE over dates (headline) and over series; blank if any series is."""
    rows = []
    for group, label in GROUPS.items():
        part = grid if group == 'all' else grid[grid.group == group]
        for (model_name, source, c_t, c_ar), g in part.groupby(['model', 'source', 'c_T', 'c_Ar'], sort=False):
            blank = int(g.rmse.isna().sum())
            rows.append(dict(group=label, model=model_name, source=source, c_T=c_t, c_Ar=c_ar, n_series=len(g),
                             n_blank=blank, n_points=int(g.n.sum()),
                             rmse_points=np.nan if blank else np.sqrt(np.sum(g.rmse**2 * g.n) / g.n.sum()),
                             rmse_series=np.nan if blank else np.sqrt(np.mean(g.rmse**2))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the free fits, in scan coordinates

def free_fits():
    return read_output(TABLE).set_index(['model', 'name'], verify_integrity=True)


def ar_factor(fm, reference, peak=1.):
    """c_Ar taking `reference` to `fm`: ln(fm / peak) / ln(reference / peak); NaN where it is not positive."""
    with np.errstate(divide='ignore', invalid='ignore'):
        factor = np.log(np.asarray(fm, dtype=float) / peak) / np.log(reference / peak)
    return np.where(factor > 0, factor, np.nan)


def free_region(draws, turnover, fm, peak=1.):
    """The free fit's 95% region, the check's normal ellipse of the draws in (log10 T, Fm), in (c_T, c_Ar)."""
    log_t, fm_edge = ellipse(np.log10(draws.turnover_years.to_numpy()), draws.fm.to_numpy()).T
    return 10**log_t / turnover, ar_factor(fm_edge, fm, peak)


def inputs():
    """Per series and source, the (T, Fm) the scan scales; site data equal to products marked as copies."""
    bands = input_bands()
    out = {}
    for (source, name), band in bands.items():
        out[(name, source)] = dict(turnover=band['turnover_years'][0], fm=band['fm'][0],
                                   copy=source == 'site data' and band['used'] == 'products')
    return out


# ---------------------------------------------------------------- summary

def minimum(cells, value):
    best = cells.loc[cells[value].idxmin()]
    edge = bool(any(c in (GRID[0], GRID[-1]) for c in (best.c_T, best.c_Ar)))
    unit = cells[(cells.c_T == 1) & (cells.c_Ar == 1)][value]
    return dict(rmse_unscaled=float(unit.iloc[0]) if len(unit) else np.nan, c_T_best=best.c_T, c_Ar_best=best.c_Ar,
                rmse_best=best[value], best_on_edge=edge, n_cells=len(cells), n_blank=int(cells[value].isna().sum()))


def summary(grid, pooled_table, check_series, fits, scanned, peak=1.):
    anchored = check_series[check_series.source == 'products'].set_index(['name', 'model']).free_rmse_anchored
    rows = []
    for (name, group, model_name, source), cells in grid.groupby(KEYS, sort=False):
        free = fits.loc[(model_name, name)]
        point = scanned[(name, source)]
        c_t, c_ar = free.turnover_years / point['turnover'], float(ar_factor(free.fm, point['fm'], peak))
        row = dict(level='series', name=name, group=group, model=model_name, source=source,
                   turnover_years=point['turnover'], fm=point['fm']) | minimum(cells, 'rmse')
        row |= dict(free_rmse_anchored=anchored[(name, model_name)], free_turnover_years=free.turnover_years,
                    free_fm=free.fm, free_c_T=c_t, free_c_Ar=c_ar,
                    best_within_one_step_of_free=bool(np.isfinite(c_ar) and abs(np.log10(row['c_T_best'] / c_t)) <=
                                                      STEP * (1 + 1e-9) and abs(np.log10(row['c_Ar_best'] / c_ar))
                                                      <= STEP * (1 + 1e-9)))
        rows.append(row)
    series_rows = pd.DataFrame(rows)
    for (group, model_name, source), cells in pooled_table.groupby(['group', 'model', 'source'], sort=False):
        members = series_rows[(series_rows.model == model_name) & (series_rows.source == source)]
        if group != GROUPS['all']:
            members = members[members.group.map(GROUPS) == group]
        n = grid.drop_duplicates(['name']).set_index('name').n.loc[members.name]
        free = np.sqrt(np.sum(members.free_rmse_anchored.to_numpy()**2 * n.to_numpy()) / n.sum())
        rows.append(dict(level='pooled', name=group, group=group, model=model_name, source=source,
                         free_rmse_anchored=free) | minimum(cells, 'rmse_points'))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

FREE = '#111111'
SITE = '#d33836'
LEVEL_INK = '#38454e'
FREE_LEVEL = '#e7298a'
BALESDENT_INK = '#f4f4f4'
BLANK = '#e3e6e8'


def factor_axis(ax, left=True, bottom=True, sparse=False):
    """Log factor axes; `sparse` labels only ×0.01, ×1 and ×100, for the narrow phone layout."""
    ax.set(xscale='log', yscale='log', xlim=(GRID[0], GRID[-1]), ylim=(GRID[0], GRID[-1]), aspect='equal')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(ticker.FixedLocator([.01, .1, 1, 10, 100]))
        axis.set_major_formatter(ticker.FuncFormatter(
            lambda v, _: '' if sparse and v in (.1, 10) else f'×{v:g}'))
        axis.set_minor_locator(ticker.NullLocator())
    ax.tick_params(labelsize=KEY_SIZE - 1.5, labelleft=left, labelbottom=bottom, length=3)
    if sparse:  # the end labels inside their own map, clear of the neighbour's
        ticks = ax.xaxis.get_major_ticks()
        ticks[0].label1.set_horizontalalignment('left')
        ticks[-1].label1.set_horizontalalignment('right')


def draw_map(ax, cells, value, norm, free_level, ring=False):
    """The RMSE map: the measured point, the minimum, 5% above it, the free fit's RMSE and the Balesdent range.

    `ring` draws the measured point as an open ring over every other mark, so a site-data diamond on it shows.
    """
    matrix = cells.pivot(index='c_Ar', columns='c_T', values=value)
    x, y, z = matrix.columns.to_numpy(), matrix.index.to_numpy(), matrix.to_numpy()
    ax.set_facecolor(BLANK)
    image = ax.pcolormesh(x, y, z, shading='nearest', norm=norm, cmap='viridis_r', rasterized=True)
    filled = np.nan_to_num(z, nan=np.inf)
    best = cells.loc[cells[value].idxmin()]
    ax.contour(x, y, filled, levels=[best[value] * 1.05], colors=[LEVEL_INK], linewidths=1.1)
    if np.nanmin(z) < free_level:
        ax.contour(x, y, filled, levels=[free_level], colors=[FREE_LEVEL], linewidths=1.4, linestyles='--')
    low, high = FACTORS[0], FACTORS[-1]
    ax.plot([low, high, high, low, low], [low, low, high, high, low], color=BALESDENT_INK, lw=.9, ls=':', zorder=3)
    ax.plot(best.c_T, best.c_Ar, '*', color='#faac32', mec='#232a30', mew=.75, ms=11, zorder=9, clip_on=False)
    if ring:
        ax.plot(1, 1, 'o', mfc='none', mec=LEVEL_INK, ms=11, mew=1.4, zorder=10)
    else:
        ax.plot(1, 1, 'o', mfc='white', mec=LEVEL_INK, ms=6, mew=1, zorder=6)
    return image


def mark(ax, c_t, c_ar, **style):
    """A point in scan coordinates; one off the map sits on the nearest edge as a triangle pointing outward.

    A NaN c_Ar (Fm on the other side of the reference, 1 or B, from the scanned Fm) lies below the map: c_Ar -> 0
    takes Fm to the reference.
    """
    marker = style.pop('marker')
    x = float(np.clip(c_t, GRID[0], GRID[-1]))
    y = GRID[0] if not np.isfinite(c_ar) else float(np.clip(c_ar, GRID[0], GRID[-1]))
    if not np.isfinite(c_ar) or c_ar < GRID[0]:
        marker = 'v'
    elif c_ar > GRID[-1]:
        marker = '^'
    elif c_t < GRID[0]:
        marker = '<'
    elif c_t > GRID[-1]:
        marker = '>'
    if marker in 'v^<>':
        style |= dict(mfc=style.get('mfc', style.get('color')), mec='white', ms=8, mew=1)
    ax.plot(x, y, marker=marker, clip_on=False, zorder=8, **style)


def shared_norm(values):
    low, high = np.nanmin(values), np.nanmax(values)
    return colors.LogNorm(low, high) if high > 10 * low else colors.Normalize(low, high)


def legend_items(free=True, site=False, phone=False):
    """The maps' key; `phone` is the variant's wording. Grey is where the Fm lies above the model's ceiling, the highest
    Fm any of its steady states holds at that T (more radiocarbon than the model can hold), the only cells the scan's
    caps leave without a match."""
    blank = "Fm above the model's ceiling at that T" + ('' if free else ', at some series')
    if phone:
        blank = ("grey: Fm above the model's ceiling:\nmore radiocarbon than any of its\nsteady states holds at that T"
                 if free else "grey: Fm above the model's ceiling\nat that T, at a series of the group")
    measured = (dict(mfc='none', mec=LEVEL_INK, ms=10, mew=1.4) if phone else dict(mfc='white', mec=LEVEL_INK))
    reset = 'reset free fit: the free-fit curve\nset to C(0) = 1, not refitted'
    items = [Patch(facecolor=BLANK, label=blank),
             Line2D([], [], marker='o', ls='', label='measured (×1, ×1)', **measured),
             Line2D([], [], marker='*', ls='', color='#faac32', mec='#232a30', ms=11, label='minimum'),
             Line2D([], [], color=LEVEL_INK, label='5% above the minimum'),
             Line2D([], [], color=FREE_LEVEL, ls='--', lw=1.4,
                    label="reset free fit's RMSE" if phone else "free fit's RMSE (curve reset to 1)"),
             Line2D([], [], color='#9a9a9a', ls=':', label="Balesdent scan's range (×0.1 to ×10)")]
    if free:
        items += [Line2D([], [], marker='+', ls='', color=FREE, ms=12, mew=1.6,
                         label='free fit (95% region dotted)'),
                  Line2D([], [], marker='v', ls='', mfc=FREE, mec='white', ms=7,
                         label='on the edge: off the map that way')]
    if site:
        items += [Line2D([], [], marker='D', ls='', mfc=SITE, mec='white', ms=6, label='site data')]
    if phone:
        items += [Line2D([], [], ls='', label=reset)]
    return items


def colour_bar(fig, image, axes, horizontal=False):
    if horizontal:  # the phone layout: under the maps, the full width
        bar = fig.colorbar(image, ax=axes, location='bottom', shrink=.85, aspect=40, pad=.015)
        axis = bar.ax.xaxis
    else:
        bar = fig.colorbar(image, ax=axes, shrink=.7, aspect=30, pad=.02)
        axis = bar.ax.yaxis
    bar.set_label('RMSE of C(t)/C(0)', fontsize=KEY_SIZE)
    bar.ax.tick_params(labelsize=KEY_SIZE - 1.5)
    low, high = image.norm.vmin, image.norm.vmax
    bar.set_ticks([v for v in (.01, .02, .03, .05, .1, .2, .3, .5, 1) if low <= v <= high])
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    axis.set_minor_formatter(ticker.NullFormatter())


# The default figures' layout, and the variant's, made for a phone's width: two maps across, larger type, the colour
# bar under the maps and the series figure's legend in its spare cell.
LAYOUTS = {None: dict(series_grid=(3, 3), series_size=(7.4, 9.6), series_title=KEY_SIZE - 1.5,
                      pooled_size=(7.2, 10.6), phone=False),
           'soil': dict(series_grid=(5, 2), series_size=(5.6, 15.4), series_title=KEY_SIZE - .5,
                        pooled_size=(5.6, 12.4), phone=True)}


AGE_LABELS = {None: ('radiocarbon age A$_r$ factor', 'A$_r$ factor'),
              'soil': ('peak-relative age factor', 'peak-relative age factor')}


def heading(variant, peak, text):
    """A figure's title: the default's text, or the variant's with how its factor maps to Fm."""
    if variant is None:
        return text
    return f'{text}\nage factor c scales ln(B/Fm): Fm → B (Fm/B)$^c$,\nB = {peak:.3f}, the soil bomb peak'


def numbers(row):
    return f'×1 {row.rmse_unscaled:.3f} · min {row.rmse_best:.3f} · free {row.free_rmse_anchored:.3f}'


def pooled_figure(pooled_table, summary_table, source, variant=None, peak=1.):
    part = pooled_table[pooled_table.source == source]
    rows = summary_table[(summary_table.level == 'pooled') & (summary_table.source == source)].set_index(
        ['name', 'model'])
    norm = shared_norm(part.rmse_points)
    layout = LAYOUTS[variant]
    fig, axes = plt.subplots(len(GROUPS), len(MODELS), figsize=layout['pooled_size'], layout='constrained')
    for i, label in enumerate(GROUPS.values()):
        for j, model_name in enumerate(MODELS):
            ax = axes[i, j]
            row = rows.loc[(label, model_name)]
            image = draw_map(ax, part[(part.group == label) & (part.model == model_name)], 'rmse_points', norm,
                             row.free_rmse_anchored, ring=layout['phone'])
            factor_axis(ax, left=j == 0, bottom=i == len(GROUPS) - 1, sparse=layout['phone'])
            title = (f'{label}, {MODEL_LABELS[model_name]}\n×1 {row.rmse_unscaled:.3f} · min {row.rmse_best:.3f}\n'
                     f'reset free fit {row.free_rmse_anchored:.3f}' if layout['phone'] else
                     f'{label}, {MODEL_LABELS[model_name]}\n{numbers(row)}')
            ax.set_title(title, fontsize=KEY_SIZE - 1, loc='left')
    for ax in axes[-1]:
        ax.set_xlabel('turnover T factor', fontsize=KEY_SIZE)
    for ax in axes[:, 0]:
        ax.set_ylabel(AGE_LABELS[variant][0], fontsize=KEY_SIZE)
    colour_bar(fig, image, axes, horizontal=layout['phone'])
    fig.suptitle(heading(variant, peak, f'Bare fallows, every sampling date pooled\nfactors on the '
                                        f'{SHORT_SOURCE_LABELS[source]}'), fontsize=KEY_SIZE, x=.02, ha='left')
    fig.legend(handles=legend_items(free=False, phone=layout['phone']), loc='outside lower center', ncols=1 if layout['phone'] else 2,
               frameon=False, fontsize=KEY_SIZE - 1)
    save(fig, FIGURES / f"{SCAN}{VARIANTS[variant]}_pooled_{source.replace(' ', '_')}")
    plt.close(fig)


def series_figure(grid, summary_table, scanned, draws, model_name, variant=None, peak=1.):
    part = grid[(grid.model == model_name) & (grid.source == 'products')]
    rows = summary_table[(summary_table.level == 'series') & (summary_table.model == model_name) &
                         (summary_table.source == 'products')].set_index('name')
    norm = shared_norm(part.rmse)
    names = list(part.name.drop_duplicates())
    layout = LAYOUTS[variant]
    n_rows, n_columns = layout['series_grid']
    fig, axes = plt.subplots(n_rows, n_columns, figsize=layout['series_size'], layout='constrained')
    for k, (ax, name) in enumerate(zip(axes.flat[:len(names)], names, strict=True)):
        row = rows.loc[name]
        image = draw_map(ax, part[part.name == name], 'rmse', norm, row.free_rmse_anchored, ring=layout['phone'])
        x, y = free_region(draws[(draws.name == name) & (draws.model == model_name)], row.turnover_years, row.fm,
                           peak)
        ax.plot(x, y, color=FREE, lw=1.1, ls=':', zorder=4)
        mark(ax, row.free_c_T, row.free_c_Ar, marker='+', color=FREE, mec=FREE, ms=14, mew=1.6)
        site = scanned[(name, 'site data')]
        if not site['copy']:
            mark(ax, site['turnover'] / row.turnover_years, float(ar_factor(site['fm'], row.fm, peak)), marker='D',
                 mfc=SITE, mec='white', ms=6)
        factor_axis(ax, left=k % n_columns == 0, bottom=k >= len(names) - n_columns, sparse=layout['phone'])
        ax.set_title(f'{name}\n×1 {row.rmse_unscaled:.3f} · min {row.rmse_best:.3f}\n'
                     f"{'reset free fit' if layout['phone'] else 'free fit'} {row.free_rmse_anchored:.3f}",
                     fontsize=layout['series_title'], loc='left')
        if k >= len(names) - n_columns:
            ax.set_xlabel('T factor', fontsize=KEY_SIZE)
        if k % n_columns == 0:
            ax.set_ylabel(AGE_LABELS[variant][1], fontsize=KEY_SIZE)
    colour_bar(fig, image, axes, horizontal=layout['phone'])
    gap = '\n' if layout['phone'] else ' '
    fig.suptitle(heading(variant, peak, f'{MODEL_LABELS[model_name].capitalize()}, each series:{gap}factors on the '
                                        f'{SHORT_SOURCE_LABELS["products"]}'), fontsize=KEY_SIZE, x=.02, ha='left')
    if layout['phone']:
        for spare in axes.flat[len(names):]:
            spare.axis('off')
        # Its left edge in the spare cell's unused label margin, so the longest entry stays inside the figure.
        axes.flat[-1].legend(handles=legend_items(site=True, phone=True), loc='center left', bbox_to_anchor=(-.28, .5),
                             handlelength=1.5, frameon=False, fontsize=KEY_SIZE - 1.5)
    else:
        fig.legend(handles=legend_items(site=True), loc='outside lower center', ncols=2, frameon=False,
                   fontsize=KEY_SIZE - 1)
    save(fig, FIGURES / f'{SCAN}{VARIANTS[variant]}_series_{model_name}')
    plt.close(fig)


def figures(variant=None):
    grid, pooled_table, summary_table = (read_output(table_path(key, variant))
                                         for key in ('grid', 'pooled', 'summary'))
    draws = pd.concat([read_output(draws_table(prior)) for prior in PRIORS])
    scanned = inputs()
    peak = bomb_peak(variant)[0]
    for source in SOURCES:
        pooled_figure(pooled_table, summary_table, source, variant, peak)
    for model_name in MODELS:
        series_figure(grid, summary_table, scanned, draws, model_name, variant, peak)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--only', help='one series, to time the scan: its grid only, no pooled tables or figures')
    parser.add_argument('--figures-only', action='store_true', help='redraw the figures from the saved tables')
    parser.add_argument('--bomb-reference', choices=['soil'],
                        help="the Balesdent scan's variant: scale ln(B/Fm), B the single-pool bomb peak")
    args = parser.parse_args()
    variant = args.bomb_reference
    if args.figures_only:
        figures(variant)
        return
    peak, peak_turnover = bomb_peak(variant)

    data = series_data()
    if args.only:
        data = {args.only: data[args.only]}
    scanned = inputs()
    jobs = [dict(series=series, model=model_name, source=source, c_T=c_t, peak=peak, **scanned[(name, source)])
            for name, series in data.items() for model_name in MODELS for source in SOURCES
            if not scanned[(name, source)]['copy'] for c_t in GRID]
    # Workers import this module by name: run as __main__, its functions would not unpickle there.
    run = import_module('notebooks.experimental.bare_fallow_ar_turnover_scan').run_job
    grid = pd.DataFrame([row for rows in Parallel(n_jobs=args.n_jobs)(delayed(run)(job) for job in jobs)
                         for row in rows])
    copies = [grid[(grid.name == name) & (grid.source == 'products')].assign(source='site data')
              for name in data if scanned[(name, 'site data')]['copy']]
    grid = pd.concat([grid, *copies], ignore_index=True)
    order = {name: i for i, name in enumerate(data)}
    grid = grid.sort_values(['model', 'source', 'name', 'c_T', 'c_Ar'], key=lambda c: c.map(order) if
                            c.name == 'name' else c, kind='stable', ignore_index=True)
    if args.only:
        print(grid.groupby(KEYS).rmse.agg(['count', 'min']).to_string())
        return
    pooled_table = pooled(grid)
    summary_table = summary(grid, pooled_table, saved('series'), free_fits(), scanned, peak)
    if variant is not None:  # as the Balesdent scan's summary of this variant
        summary_table['reference_fm'] = peak
        summary_table['reference_apparent_age_years'] = -np.log(peak) / LAMBDA_14C
        summary_table['reference_pool_turnover_years'] = peak_turnover
    for key, frame in dict(grid=grid, pooled=pooled_table, summary=summary_table).items():
        frame.to_csv(table_path(key, variant), index=False)
    print(summary_table.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    figures(variant)


if __name__ == '__main__':
    main()
