"""Bare-fallow SOC declines on the FL (alpha=1) normalized log time.

Run: python notebooks/experimental/bare_fallow_fl_collapse.py  (a few seconds)
Reads results/experimental/bare_fallow_rate_fits.csv (bare_fallow_rate_fits.py)
and the independent estimates of bare_fallow_prediction_tests.estimates().
Writes figures/experimental/bare_fallow_fl_collapse.{png,svg},
results/experimental/bare_fallow_fl_collapse_points.csv (every measurement
with its tau under each source) and
results/experimental/bare_fallow_fl_collapse_series.csv (per series and source:
T, Fm, t_min, t_max, RMSE about 1 - tau, slope and intercept of a line through
the series in tau (1 - tau has -1 and 1), and the largest gap between the
exact 1 - cdfA and 1 - tau at the measured years).

With no input after the fallow starts, the stock left after t years is the
steady-state carbon older than t: C(t)/C0 = 1 - cdfA(t). For the alpha=1
power law, while t << t_max (docs/notes/modeling/powerlaw_radiocarbon_derivation.md),
    1 - cdfA(t) ~= 1 - tau,   tau = ln(1 + t/t_min) / (ln(t_max/t_min) - EulerGamma),
the survival form of the normalization in notebooks/experimental/plot_powerlaw_kinetics.py.
Every series is plotted as measured stock / first measurement against its own
tau, so only the horizontal axis changes between panels.

(t_min, t_max) come from a turnover T and a fraction modern Fm in 2000
through soil_diskin.powerlaw_calibration.fit_observation, the calibration
used for the Balesdent sites. Three sources of (T, Fm):
  fallow fit  T and Fm of the power-law fit to the decline itself. Collapse
              here tests only whether the decay has the FL shape. Calibrating
              on these (T, Fm) returns the fit's own (t_min, t_max).
  products    MODIS NPP turnover and Shi et al. (2020) Fm of the layer.
              Collapse here tests whether T and Fm predict the decline.
  site data   site estimates where there are any (median), products
              otherwise. Open markers identify series with both site inputs.
tau needs ln(t_max/t_min) > EulerGamma. The fallow fit of Askov B3 is a
single pool (t_max/t_min = 1.001), so it has no tau and is left out of that
panel.

RMSE is about the line 1 - tau, over all measurements after year zero, with
each series weighted equally; the line has no free parameter. For the
unscaled panel the reference is the best single line a + b*log10(t) through
all series, also weighted per series, which flatters that panel.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import load_series  # noqa: E402
from notebooks.experimental.bare_fallow_prediction_tests import estimates  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import (  # noqa: E402
    GRID, INK, POWERLAW_FM, TABLE, save)
from soil_diskin.continuum_models import PowerLawDisKin  # noqa: E402
from soil_diskin.powerlaw_calibration import fit_observation  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

RESULTS = ROOT / 'results/experimental'
FIGURE = ROOT / 'figures/experimental/bare_fallow_fl_collapse'
SOURCES = {
    'fallow fit': 'T and Fm inferred from the FL fit to the decline',
    'products': 'T and Fm observed: MODIS NPP turnover, Shi et al. (2020) Fm',
    'site data': 'T and Fm observed: site data where available, products otherwise',
}
# Both figures use one color per site, with distinct markers for the Askov treatments.
SITE_COLORS = {
    'rothamsted_ltbf': '#2166c3',
    'versailles_ltbf': '#d33836',
    'grignon_ltbf': '#22884c',
    'fagnieres_ltbf': '#8350bf',
    'ultuna': '#ef8011',
    'askov_ltbf': '#009eb3',
    'bad_lauchstadt_ltbf': '#c43785',
    'colmar_prospective': '#89552c',
}
MARKERS = ['o', 's', '^', 'D', 'v']
SITE_PAIR = 'site T site Fm'


def site_marker_key():
    """Legend entry for a calibration using neither of the gridded inputs."""
    return Line2D([], [], marker='o', linestyle='none', markerfacecolor='white',
                  markeredgecolor=INK, markeredgewidth=1.3, markersize=6,
                  label='Both inputs from site data')


def tau(years, t_min, t_max):
    """FL normalized log time; NaN when ln(t_max/t_min) <= EulerGamma."""
    width = np.log(t_max / t_min) - np.euler_gamma
    return np.log1p(years / t_min) / width if width > 0 else np.full_like(years, np.nan)


def sources_of_t_and_fm(fit_model='powerlaw'):
    """Per source, a frame indexed by series name with turnover_years, fm and a note of what was used."""
    fits = read_output(TABLE).query("model == @fit_model").set_index('name')
    est = estimates()
    product = est[~est.estimate.str.startswith('site')].pivot(index='name', columns='quantity', values='value')
    site = est[est.estimate.str.startswith('site')].pivot(index='name', columns='quantity', values='value')
    site = site.reindex(product.index)
    combined = site.fillna(product)
    note = pd.Series('', index=product.index)
    for key, label in [('turnover_years', 'T'), ('fm', 'Fm')]:
        note[site[key].notna()] += f'site {label} '
    return {
        'fallow fit': fits[['turnover_years', 'fm', 'mu', 'sigma']].assign(note='fit'),
        'products': product[['turnover_years', 'fm']].assign(note='products'),
        'site data': combined[['turnover_years', 'fm']].assign(
            note=note.str.strip().replace('', 'products')),
    }


def weighted_rmse(residuals):
    """Root of the mean over series of each series' mean squared residual."""
    return float(np.sqrt(np.mean([np.mean(np.square(r)) for r in residuals])))


def main():
    all_series = load_series()
    sources = sources_of_t_and_fm()

    series_rows, point_rows = [], []
    for source, table in sources.items():
        for series in all_series:
            name = series['name']
            turnover, fm = table.loc[name, ['turnover_years', 'fm']]
            fitted = fit_observation(POWERLAW_FM, turnover, fm)
            if fitted['calibration_status'] != 'calibrated':
                raise ArithmeticError(f'{source}, {name}: {fitted["calibration_status"]}')
            t_min, t_max = fitted['t_min'], fitted['t_max']
            years = series['years'][1:]
            ratio = series['stocks'][1:] / series['stocks'][0]
            scaled = tau(years, t_min, t_max)
            residual = ratio - (1 - scaled)
            has_tau = np.isfinite(scaled).all()
            # Line through the series in tau; 1 - tau has slope -1 and intercept 1.
            slope, intercept = np.polyfit(scaled, ratio, 1) if has_tau else (np.nan, np.nan)
            exact = 1 - PowerLawDisKin(t_min, t_max).cdfA(years)
            series_rows.append(dict(
                source=source, name=name, previous_lu=series['previous_lu'], used=table.loc[name, 'note'],
                turnover_years=turnover, fm=fm, t_min_years=t_min, t_max_years=t_max,
                log_width=np.log(t_max / t_min), tau_max=scaled.max() if has_tau else np.nan,
                last_year_over_t_max=years[-1] / t_max, n=len(years),
                rmse_about_1_minus_tau=np.sqrt(np.mean(residual**2)),
                slope_in_tau=slope, intercept_in_tau=intercept,
                max_approximation_error=np.max(np.abs(exact - (1 - scaled))) if has_tau else np.nan))
            point_rows += [dict(source=source, name=name, years=y, ratio=r, tau=s)
                           for y, r, s in zip(years, ratio, scaled)]
    by_series = pd.DataFrame(series_rows)
    points = pd.DataFrame(point_rows)
    by_series.to_csv(RESULTS / 'bare_fallow_fl_collapse_series.csv', index=False)
    points.to_csv(RESULTS / 'bare_fallow_fl_collapse_points.csv', index=False)
    print(f"Saved {RESULTS / 'bare_fallow_fl_collapse_series.csv'} and _points.csv")

    fig, panels, unscaled_rmse = plot_observations(all_series, points, by_series, 'tau', SOURCES)
    rmse = {source: weighted_rmse([g.ratio - (1 - g.tau) for _, g in points[points.source == source]
                                   .dropna(subset=['tau']).groupby('name')]) for source in SOURCES}
    shown = by_series.assign(**{c: by_series[c].map('{:.3g}'.format) for c in
                                ['turnover_years', 'fm', 't_min_years', 't_max_years', 'log_width',
                                 'tau_max', 'last_year_over_t_max', 'rmse_about_1_minus_tau',
                                 'slope_in_tau', 'intercept_in_tau', 'max_approximation_error']})
    print(shown.drop(columns=['previous_lu', 'n']).to_string(index=False))
    print(f'unscaled, about the best common a + b log10 t: RMSE {unscaled_rmse:.3f}')
    for source, value in rmse.items():
        print(f'{source}, about 1 - tau: RMSE {value:.3f}')

    tau_limit = 1.05 * np.nanmax(points.tau)
    for panel, ax in panels.items():
        ax.plot([0, 1], [1, 0], color=INK, linewidth=1.2, linestyle='--', zorder=4)
        ax.set(xlim=(0, tau_limit), xlabel=r'$\tau=\ln(1+t/t_{\min})\,/\,[\ln(t_{\max}/t_{\min})-\gamma]$')
        missing = by_series[(by_series.source == panel) & by_series.tau_max.isna()].name.tolist()
        text = f'dashed: 1 − τ\nRMSE {rmse[panel]:.3f}'
        if missing:
            text += f"\n{', '.join(missing)}: single pool, no τ"
        ax.text(.97, .95, text, transform=ax.transAxes, fontsize=8.5, color=INK, ha='right', va='top')
    panels['site data'].legend(handles=[site_marker_key()], loc='lower left', frameon=False, fontsize=8.5)
    save(fig, FIGURE)


def series_styles(all_series):
    """Keep site colors and treatment markers consistent across bare-fallow figures."""
    style, counts = {}, {}
    for series in all_series:
        prior = series['previous_lu']
        color = SITE_COLORS[series['site_name']]
        style[series['name']] = dict(color=color, marker=MARKERS[counts.get(prior, 0)])
        counts[prior] = counts.get(prior, 0) + 1
    return style


def plot_observations(all_series, points, by_series, scaled_column, titles):
    """Draw the shared unscaled baseline and observations for the FL and lognormal figures."""
    raw = points[points.source == 'fallow fit']
    a_b = np.polyfit(np.log10(raw.years), raw.ratio, 1,
                     w=1 / np.sqrt(raw.groupby('name').years.transform('size')))
    unscaled_rmse = weighted_rmse([g.ratio - np.polyval(a_b, np.log10(g.years)) for _, g in raw.groupby('name')])
    names = [s['name'] for s in all_series]
    style = series_styles(all_series)
    paired = set(by_series.loc[by_series.used == SITE_PAIR, 'name'])

    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharey=True, layout='constrained')
    panels = dict(zip(['unscaled', *titles], axes.flat))
    for panel, ax in panels.items():
        for name in names:
            part = points[(points.source == ('fallow fit' if panel == 'unscaled' else panel)) & (points.name == name)]
            x = part.years if panel == 'unscaled' else part[scaled_column]
            color = style[name]['color']
            hollow = panel == 'site data' and name in paired
            ax.plot(x, part.ratio, color=color, linewidth=.8, alpha=.45, zorder=2)
            ax.plot(x, part.ratio, linestyle='none', **style[name], markersize=5.5,
                    markerfacecolor='white' if hollow else color, markeredgecolor=color if hollow else 'white',
                    markeredgewidth=1.3 if hollow else .8, zorder=5 if hollow else 3)
        ax.grid(color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_ylim(.25, 1.1)
        if panel == 'unscaled':
            span = np.geomspace(1, points.years.max(), 50)
            ax.plot(span, np.polyval(a_b, np.log10(span)), color=INK, linewidth=1.2, linestyle=':', zorder=4)
            ax.set(xscale='log', title='(a) Unscaled', xlabel='years since fallow start')
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.text(.03, .05, f'dotted: best common line in log t\nRMSE {unscaled_rmse:.3f}',
                    transform=ax.transAxes, fontsize=8.5, color=INK)
        else:
            letter = 'bcd'[list(titles).index(panel)]
            ax.set_title(f'({letter}) {titles[panel]}', fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel('SOC stock / first measurement')
    for ax in axes.flat:
        ax.title.set(fontsize=10, color=INK, ha='left', x=0)

    handles = [Line2D([], [], linestyle='none', markeredgecolor='white', markersize=7, **style[n]) for n in names]
    labels = [f"{s['name']} ({s['description']})" for s in all_series]
    legend_title = 'Colors identify sites. Askov B3 and B4 are two treatments at the same site.'
    fig.legend(handles, labels, loc='outside lower center', ncols=3, fontsize=8.5, frameon=False,
               title=legend_title, title_fontsize=8.5)
    panels.pop('unscaled')
    return fig, panels, unscaled_rmse


if __name__ == '__main__':
    main()
