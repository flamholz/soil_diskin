"""Compare mean SOC age / turnover and log-time slopes for bare fallows.

Run .venv/bin/python notebooks/experimental/bare_fallow_age_turnover.py.
Writes figures/experimental/bare_fallow_{age_turnover,age_turnover_intervals,log_slopes}.{png,svg} and
results/experimental/bare_fallow_age_turnover{,_summary}.csv.

This comparison excludes Bad Lauchstädt because the time series places
exceptionally weak constraints on A/T, with no resolved lognormal upper
limit. The original data and the fits in bare_fallow_rate_fits.csv are intact.

The horizontal ratio uses the model calibrated to turnover T and radiocarbon
Fm. The vertical ratio uses the pre-fallow steady state implied by fitting
the SOC decline (bare_fallow_rate_fits.py). Each estimate uses its own T.
A is mean resident age, inferred from the model on both axes.

Vertical bars are pointwise 95% profile confidence intervals for the
time-series estimates. They use the same residual-sum-of-squares cutoff
as bare_fallow_rate_fits.py, with continuous optimization between grid
points. A/T depends only on shape in each family, so profiling the shape
retains the dependence between A and T. A lower limit at the model boundary
is flagged in the table. If hi_open is true, the reported high value is
the search limit and the confidence interval extends beyond it.

The slope comparison uses the exact calibrated survival and measured stock
divided by initial stock at the same positive sampling times. For each, fit
an intercept and a slope against log10(years), as in bare_fallow_log_time.py.
These within-series slopes differ from the descriptive log-log regression
of the two A/T estimates across treatments in the summary table.
"""

from importlib import import_module
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import f as f_dist, linregress

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_fl_collapse import (  # noqa: E402
    RESULTS, SITE_PAIR, series_styles, site_marker_key, sources_of_t_and_fm)
from notebooks.experimental.bare_fallow_log_time import load_series  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import (  # noqa: E402
    ATMOSPHERE, GRID, INK, MUTED, POWERLAW_FM, SEARCH, TABLE, remaining, save, scaled_sse)
from soil_diskin.continuum_models import LognormalDisKin, PowerLawDisKin  # noqa: E402
from soil_diskin.experimental.lognormal import cached_radiocarbon  # noqa: E402
from soil_diskin.powerlaw_calibration import fit_observation as fit_fl  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

fit_lognormal = import_module('soil_diskin.experimental.lognormal').fit_observation
MODELS = {'powerlaw': 'FL', 'lognormal': 'Lognormal'}
SOURCES = {'products': 'gridded products', 'site data': 'site data where available'}


def calibrate(model, turnover, fm, evaluator):
    """Use the same radiocarbon history and root selection as the collapse plots."""
    if model == 'powerlaw':
        fit = fit_fl(POWERLAW_FM, turnover, fm)
    else:
        fit = fit_lognormal(ATMOSPHERE, evaluator, turnover, fm)
    if fit['calibration_status'] != 'calibrated':
        raise ArithmeticError(f'{model}, T={turnover}, Fm={fm}: {fit["calibration_status"]}')
    if model == 'powerlaw':
        return PowerLawDisKin(fit['t_min'], fit['t_max'])
    return LognormalDisKin(fit['mu'], fit['sigma'])


def predicted_interval(series, model, fallow):
    """Profile sigma (lognormal) or ln(t_max/t_min) (FL), both increasing in A/T."""
    spec = SEARCH[model]
    build = spec['build']
    scale_bounds, shape_bounds = zip(spec['lower'], spec['upper'])
    shape_hat = (fallow.sigma if model == 'lognormal'
                 else np.log(fallow.t_max_years / fallow.t_min_years))
    # The fit includes year zero and estimates the initial stock along with two rate parameters.
    years = series['years']
    ratio = series['stocks'] / series['stocks'][0]
    dof = len(years) - 3
    cutoff = fallow.rmse**2 * (dof + f_dist.ppf(.95, 1, dof))

    def excess_sse(shape):
        # For each trial timescale, scaled_sse solves for the least-squares initial stock.
        result = minimize_scalar(lambda scale: scaled_sse(build(scale, shape), years, ratio)[1],
                                 bounds=scale_bounds, method='bounded')
        if not result.success:
            raise ArithmeticError(f"Failed to profile {model} for {series['name']}")
        return result.fun - cutoff

    limits, at_bound = [], []
    for bound in shape_bounds:
        reached = excess_sse(bound) <= 0
        shape = bound if reached else brentq(excess_sse, *sorted((shape_hat, bound)), xtol=1e-8)
        # The first coordinate changes A and T by the same factor.
        unit = build(0., shape)
        limits.append(unit.A / unit.T)
        at_bound.append(reached)
    return dict(predicted_age_over_turnover_lo=limits[0], predicted_age_over_turnover_hi=limits[1],
                predicted_age_over_turnover_lo_at_bound=at_bound[0],
                predicted_age_over_turnover_hi_open=at_bound[1])


def compare(all_series):
    fits = read_output(TABLE).set_index(['model', 'name'], verify_integrity=True)
    inputs = sources_of_t_and_fm()
    evaluator = cached_radiocarbon(ATMOSPHERE)
    rows = []
    for series in all_series:
        if series['site_name'] == 'bad_lauchstadt_ltbf':
            continue
        name = series['name']
        years = series['years'][1:]
        log_time = np.log10(years)
        measured = series['stocks'][1:] / series['stocks'][0]
        observed_slope = linregress(log_time, measured).slope
        for model in MODELS:
            fallow = fits.loc[model, name]
            predicted = fallow.mean_age_years / fallow.turnover_years
            interval = predicted_interval(series, model, fallow)
            for source in SOURCES:
                row = inputs[source].loc[name]
                calibrated = calibrate(model, row.turnover_years, row.fm, evaluator)
                inferred = calibrated.A / calibrated.T
                survival = remaining(calibrated, 1., years)
                slope = linregress(log_time, survival).slope
                rows.append(dict(
                    model=model, source=source, name=name, site_name=series['site_name'],
                    treatment=series['treatment'], used=row.note, n=len(years),
                    first_year=years[0], last_year=years[-1],
                    input_fm=row.fm, input_turnover_years=row.turnover_years,
                    inferred_mean_age_years=calibrated.A, inferred_age_over_turnover=inferred,
                    fallow_turnover_years=fallow.turnover_years, fallow_mean_age_years=fallow.mean_age_years,
                    predicted_age_over_turnover=predicted, **interval, predicted_over_inferred=predicted / inferred,
                    calibrated_slope_per_log10_year=slope, measured_slope_per_log10_year=observed_slope))
    return pd.DataFrame(rows)


def summarize(data):
    """One point per treatment, including both Askov treatments."""
    rows = []
    for (model, source), group in data.groupby(['model', 'source'], sort=False):
        x, y = group.inferred_age_over_turnover, group.predicted_age_over_turnover
        relation = linregress(np.log10(x), np.log10(y))
        slope_gap = group.measured_slope_per_log10_year - group.calibrated_slope_per_log10_year
        rows.append(dict(
            model=model, source=source, n_series=len(group), n_sites=group.site_name.nunique(),
            n_below_equality=(y < x).sum(), median_inferred=x.median(), median_predicted=y.median(),
            median_predicted_over_inferred=(y / x).median(),
            log10_ratio_slope=relation.slope, log10_ratio_intercept=relation.intercept,
            log10_ratio_r_squared=relation.rvalue**2, n_steeper_in_data=(slope_gap < 0).sum(),
            slope_rmse=np.sqrt(np.mean(slope_gap**2))))
    return pd.DataFrame(rows)


# Offsets in points move only the labels, leaving nearby measurements at their true coordinates.
RATIO_OFFSETS = {
    'Rothamsted': (-12, 6), 'Fagnières': (32, 10),
    'Grignon': (-58, 6), 'Versailles': (-55, -2), 'Colmar': (-52, -17),
    'Askov B3': (18, -2), 'Askov B4': (10, 0), 'Ultuna': (10, 0),
}
SLOPE_OFFSETS = {
    'Rothamsted': (20, -2), 'Fagnières': (-26, 2),
    'Grignon': (22, -2), 'Versailles': (-14, 0), 'Colmar': (15, -1),
    'Askov B3': (14, 4), 'Askov B4': (21, 2), 'Ultuna': (15, 0),
}


def draw_interval(ax, row, color):
    """Plot the vertical profile interval at the independent estimate."""
    x = row.inferred_age_over_turnover
    lo, hi = row.predicted_age_over_turnover_lo, row.predicted_age_over_turnover_hi
    ax.vlines(x, lo, hi, color=color, linewidth=1.2, alpha=.85)
    ax.plot(x, lo, '_', color=color, markersize=4)
    ax.plot(x, hi, '^' if row.predicted_age_over_turnover_hi_open else '_', color=color, markersize=4)


def draw(data, styles, *, slopes=False):
    figsize = (10.6, 8.4) if slopes else (11.8, 10)
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.98, bottom=.105, top=.88, hspace=.24, wspace=.09)
    if slopes:
        title = 'Change in SOC remaining per tenfold increase in time'
        xlabel = 'Slope from the model calibrated to turnover and radiocarbon'
        ylabel = 'Slope from measured SOC fractions'
        xlim = ylim = (-.52, -.115)
    else:
        title = 'Mean SOC age relative to turnover time'
        xlabel = r'$A/T$ inferred from turnover and radiocarbon'
        ylabel = r'$A/T$ predicted from the bare-fallow time series'
        xlim, ylim = (10, 2200), (.45, 3e5)
        fig.subplots_adjust(bottom=.08, hspace=.19)
        fig.text(.5, .913, 'Vertical bars show 95% confidence intervals from the fallow fits. '
                 'Horizontal estimates are treated as fixed.', ha='center', fontsize=9, color=INK)
    fig.suptitle(title, y=.984, fontsize=15, fontweight='medium', color=INK)
    fig.text(.5, .932, 'Gridded inputs use MODIS NPP and Shi et al. (2020) radiocarbon. '
             'Site estimates replace either input where available.', ha='center', fontsize=9, color=MUTED)
    fig.supxlabel(xlabel, y=.027, fontsize=11)
    fig.supylabel(ylabel, x=.014, fontsize=11)
    for i, source in enumerate(SOURCES):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            group = data[(data.model == model) & (data.source == source)]
            letter = 'abcd'[i * 2 + j]
            ax.set_title(f'({letter}) {MODELS[model]}  ·  {SOURCES[source]}', loc='left',
                         fontsize=11, pad=8, color=INK)
            if not slopes:
                ax.set(xscale='log', yscale='log')
                ax.set_yticks(10.**np.arange(6))
                ax.minorticks_off()
            ax.set(xlim=xlim, ylim=ylim)
            ax.grid(color=GRID, linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['bottom', 'left']].set_color('#9ba1a6')
            ax.tick_params(labelsize=9, length=3, color='#9ba1a6')
            handles = ax.plot(xlim, xlim, color=MUTED, linewidth=1.1, linestyle='--',
                              label='Equal slopes' if slopes else 'Equal estimates')
            bottom_right = ax is axes[1, 1]
            if bottom_right:
                handles.append(site_marker_key())
            ax.legend(handles=handles, loc='upper left', frameon=False, fontsize=8.5, labelcolor=MUTED)
            for row in group.itertuples():
                if slopes:
                    x, y = row.calibrated_slope_per_log10_year, row.measured_slope_per_log10_year
                    dx, dy = SLOPE_OFFSETS[row.name]
                else:
                    x, y = row.inferred_age_over_turnover, row.predicted_age_over_turnover
                    draw_interval(ax, row, styles[row.name]['color'])
                    dx, dy = RATIO_OFFSETS[row.name]
                    if row.name == 'Ultuna' and source == 'site data':
                        dx = -10
                    if row.name == 'Grignon' and model == 'lognormal':
                        dx = -78
                    if row.name == 'Colmar' and source == 'products' and model == 'powerlaw':
                        dx, dy = 24, 6
                color = styles[row.name]['color']
                if bottom_right and row.used == SITE_PAIR:
                    marker = dict(markersize=6.5, markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.4)
                elif slopes and model == 'powerlaw' and row.name == 'Fagnières':
                    # Keep the nearly coincident Grignon triangle visible through the diamond.
                    marker = dict(markersize=9, markerfacecolor='none', markeredgecolor=color, markeredgewidth=1.1)
                else:
                    marker = dict(markersize=6.5, markerfacecolor=color, markeredgecolor='white', markeredgewidth=.75)
                ax.plot(x, y, **styles[row.name], **marker, zorder=4)
                ax.annotate(row.name, (x, y), xytext=(dx, dy), textcoords='offset points',
                            va='center', ha='left' if dx > 0 else 'right', color=INK, fontsize=8.5,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.92, pad=.7),
                            arrowprops=dict(arrowstyle='-', color=styles[row.name]['color'],
                                            lw=.7, shrinkA=2, shrinkB=4))
    return fig


def draw_site_intervals(data, styles):
    """Show each prediction once, with the full range of the confidence intervals."""
    def number(value):
        decimals = 3 if value < 1.2 else 2 if value < 10 else 1 if value < 100 else 0
        return f'{value:,.{decimals}f}'

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.8, 4.9))
    fig.subplots_adjust(left=.115, right=.798, wspace=.86, top=.80, bottom=.19)
    fig.suptitle('Mean SOC age relative to turnover time from bare-fallow fits', fontsize=15, y=.965)
    for ax, (model, title) in zip(axes, MODELS.items()):
        group = data[data.model == model].drop_duplicates('name')
        ax.set(xscale='log', xlim=(.65, 3e5), ylim=(len(group) - .5, -.5))
        ax.set_xticks(10.**np.arange(6))
        ax.set_yticks(range(len(group)), group.name)
        ax.tick_params(length=0, pad=7, labelsize=9.5)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color=GRID, linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc='left', pad=10, fontsize=11, fontweight='bold')
        ax.text(1.05, 1.05, 'Estimate  [95% CI]', transform=ax.transAxes,
                fontsize=9.5, color=MUTED)
        for i, row in enumerate(group.itertuples()):
            style = styles[row.name]
            lo, hi = row.predicted_age_over_turnover_lo, row.predicted_age_over_turnover_hi
            opened = row.predicted_age_over_turnover_hi_open
            ax.hlines(i, lo, hi, color=style['color'], linewidth=1.5)
            ax.plot(hi, i, '>' if opened else '|', color=style['color'], markersize=6)
            ax.plot(lo, i, '|', color=style['color'], markersize=6)
            ax.plot(row.predicted_age_over_turnover, i, **style, markeredgecolor='white', markersize=7.5)
            label = f"{number(row.predicted_age_over_turnover)}  [{number(lo)}, {'>' if opened else ''}{number(hi)}]"
            ax.text(1.05, i, label, transform=ax.get_yaxis_transform(), va='center', fontsize=9.5, color=INK)
    fig.supxlabel(r'Predicted $A/T$ (log scale)', fontsize=10.5, y=.072)
    fig.text(.5, .026, 'For Fagnières, both Askov treatments and Colmar, the lower limits reach the '
             'minimum allowed by each fit.', ha='center', color=MUTED, fontsize=9)
    return fig


def main():
    all_series = load_series()
    data = compare(all_series)
    summary = summarize(data)
    data.to_csv(RESULTS / 'bare_fallow_age_turnover.csv', index=False)
    summary.to_csv(RESULTS / 'bare_fallow_age_turnover_summary.csv', index=False)
    print(summary.to_string(index=False, float_format='%.4g'))
    styles = series_styles(all_series)
    save(draw(data, styles), ROOT / 'figures/experimental/bare_fallow_age_turnover')
    save(draw_site_intervals(data, styles), ROOT / 'figures/experimental/bare_fallow_age_turnover_intervals')
    save(draw(data, styles, slopes=True), ROOT / 'figures/experimental/bare_fallow_log_slopes')


if __name__ == '__main__':
    main()
