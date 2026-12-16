"""Bare fallows that were grassland: each model's fit, and how turnover and radiocarbon age covary across its fits.

Run: python -m notebooks.experimental.bare_fallow_grassland_ensembles [--plot-only] [--n-jobs 4]
Reads results/experimental/bare_fallow_rate_fits{,_bands}.csv (bare_fallow_rate_fits.py) and the
series of bare_fallow_log_time.py; writes results/experimental/bare_fallow_grassland_ensemble.csv
(the draws) and figures/experimental/bare_fallow_grassland_{lognormal,powerlaw}.{png,svg}.
--plot-only redraws the figures from the saved draws.

Sites: every series whose site had grassland before the fallow (previous_lu in the site metadata
of Fujisaki et al. 2026): Rothamsted, Versailles, Grignon and Fagnieres.

Top row: the stock divided by the first measurement (bars: its standard error), with the best
fit and the 95% profile band of bare_fallow_rate_fits.py, read from its tables.

Bottom row: the fits the data allow, as draws from each fit's posterior. The model, data, search
coordinates and bounds are those of bare_fallow_rate_fits.py (SEARCH, scaled_sse): least squares on
stock / first measurement with C0 at its least-squares value for each parameter pair. With
Gaussian errors of unknown SD (prior 1/SD, integrated out) and flat priors on the two search
coordinates within their bounds, the posterior density is proportional to SSE^(-n/2). It is
evaluated on a grid that zooms twice onto the cells within exp(-ZOOM_LOG_DENSITY) of the peak,
padded by a cell, and DRAWS cells are drawn by their density, each at a uniform point in its cell.
Each draw gives the turnover time (model T) and the steady-state fraction modern in 2000 under
data/14C_atm_annot.csv (lognormal: LognormalQuadrature, which agrees with describe()'s
calc_radiocarbon_ratio_ss; power law: PowerLawAtmosphere.exact, as describe() does). The
radiocarbon age is the conventional (Libby) age, -8033 ln(fm); fm above 1 gives a negative age.
Ellipses are the 68% and 95% normal ellipses of the draws' covariance in the plotted coordinates
(log10 turnover, radiocarbon age). The share of draws inside each tests the shape: a Gaussian
cloud puts 68% and 95% inside; a dense core with a long tail puts more inside the 68% one.
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import fujisaki_table, load_series  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import (  # noqa: E402
    ATMOSPHERE, BANDS, GRID, INK, MUTED, POWERLAW_FM, SEARCH, STYLES, TABLE, save, scaled_sse)
from soil_diskin.continuum_models import PowerLawDisKin  # noqa: E402
from soil_diskin.experimental.lognormal_quadrature import LognormalQuadrature  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output  # noqa: E402

DRAWS_TABLE = ROOT / 'results/experimental/bare_fallow_grassland_ensemble.csv'
FIGURE = ROOT / 'figures/experimental/bare_fallow_grassland'
LITERATURE = ROOT / 'data/bare_fallow_literature/site_measurements.csv'
DRAWS, ZOOM_LOG_DENSITY, ROUNDS = 2000, 9., 3
LIBBY_MEAN_LIFE = 8033.  # years; defines the conventional radiocarbon age
LEVELS = (.68, .95)
# mu = (mu - sigma^2) + sigma^2 reaches 2 + 25 at the lognormal search bounds.
QUADRATURE = dict(mu_bounds=(-16., 27.), sigma_bounds=(.05, 5.))


def grassland_series():
    return [series for series in load_series() if series['previous_lu'] == 'grassland']


def posterior_cells(series, model_name):
    """Grid cell centres, cell widths and log densities (SSE^(-n/2)) over the posterior's bulk."""
    spec = SEARCH[model_name]
    years, ratio = series['years'], series['stocks'] / series['stocks'][0]
    outer = np.array([spec['lower'], spec['upper']])
    lower, upper = outer
    for round_ in range(ROUNDS):
        if round_:
            bulk = log_density >= log_density.max() - ZOOM_LOG_DENSITY
            cells = [np.flatnonzero(bulk.any(axis=1 - k)) for k in range(2)]
            lower = [axis[max(c[0] - 1, 0)] for axis, c in zip(axes, cells)]
            upper = [axis[min(c[-1] + 1, len(axis) - 1)] for axis, c in zip(axes, cells)]
        axes = [np.linspace(a, b, spec['points']) for a, b in zip(lower, upper)]
        sse = np.array([[scaled_sse(spec['build'](p, q), years, ratio)[1] for q in axes[1]]
                        for p in axes[0]])
        log_density = -len(years) / 2 * np.log(sse)
    return axes, log_density, outer


def ensemble(series, model_name, seed=0):
    """DRAWS posterior draws of one fit, each with its turnover time and fraction modern in 2000."""
    spec = SEARCH[model_name]
    axes, log_density, outer = posterior_cells(series, model_name)
    weights = np.exp(log_density - log_density.max()).ravel()
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    picked = np.unravel_index(rng.choice(weights.size, DRAWS, p=weights), log_density.shape)
    widths = [axis[1] - axis[0] for axis in axes]
    points = np.column_stack([axis[i] + width * (rng.random(DRAWS) - .5)
                              for axis, i, width in zip(axes, picked, widths)])
    points = np.clip(points, outer[0], outer[1])
    quadrature = LognormalQuadrature(ATMOSPHERE, **QUADRATURE) if model_name == 'lognormal' else None
    rows = []
    for first, second in points:
        model = spec['build'](first, second)
        if isinstance(model, PowerLawDisKin):
            fm = POWERLAW_FM.exact(model)
        else:
            fm = quadrature.predict(model.mu, model.sigma, 1.).fm
        rows.append(dict(first=first, second=second, turnover_years=float(model.T), fm=fm))
    draws = pd.DataFrame(rows).rename(columns=dict(zip(['first', 'second'], spec['axes'])))
    peak = np.unravel_index(log_density.argmax(), log_density.shape)
    print(f"{series['name']} {model_name}: grid peak at {spec['axes'][0]} = {axes[0][peak[0]]:.3f}, "
          f"{spec['axes'][1]} = {axes[1][peak[1]]:.3f}; effective cells {1 / np.sum(weights**2):.0f}",
          flush=True)
    return draws.assign(name=series['name'], site_name=series['site_name'], model=model_name)


def radiocarbon_age(fm):
    return -LIBBY_MEAN_LIFE * np.log(fm)


def ellipse(x, y, level, points=200):
    """Outline of the normal ellipse holding `level` of a 2-D Gaussian with the points' mean and covariance."""
    values, vectors = np.linalg.eigh(np.cov(x, y))
    angle = np.linspace(0, 2 * np.pi, points)
    circle = np.sqrt(chi2.ppf(level, 2) * values)[:, None] * np.stack([np.cos(angle), np.sin(angle)])
    return (vectors @ circle).T + [x.mean(), y.mean()]


def share_inside(x, y, level):
    centred = np.column_stack([x - x.mean(), y - y.mean()])
    distance = np.einsum('ij,jk,ik->i', centred, np.linalg.inv(np.cov(x, y)), centred)
    return np.mean(distance <= chi2.ppf(level, 2))


def site_radiocarbon(site_name):
    """Measured fraction modern for the site that its scatter figures use, as (label, fm) pairs."""
    rows = read_output(LITERATURE).query(
        "site_name == @site_name and quantity == 'fraction_modern' and use_in_scatter")
    return [(f"{row.figure_note} ({row.relation_to_fallow.split(' ')[0]})", row.value)
            for row in rows.itertuples()]


def plain_log_ticks(ax):
    """Log x axis with plain-number ticks: 1, 2, 5 per decade over a narrow range, 1 per decade otherwise."""
    low, high = ax.get_xlim()
    subs = (1., 2., 5.) if np.log10(high / low) < 2 else (1.,)
    ax.xaxis.set_major_locator(ticker.LogLocator(subs=subs))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f'{value:g}'))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())


def plot(model_name, all_series, draws, fits, bands):
    style = STYLES[model_name]
    starts = fujisaki_table('site_metadata.csv').set_index('site_name')['start_date']
    fig, axes = plt.subplots(2, len(all_series), figsize=(3.4 * len(all_series), 7.6),
                             layout='constrained', squeeze=False)
    for (top, bottom), series in zip(axes.T, all_series):
        name, first = series['name'], series['stocks'][0]
        start = int(starts[series['site_name']])
        top.set_title(f"{name}, {start}–{start + int(series['years'][-1])}\n{series['description']}",
                      fontsize=10, color=INK)
        top.errorbar(series['years'][1:], series['stocks'][1:] / first,
                     yerr=series['stock_errors'][1:] / first, fmt='o', color=INK, markersize=4,
                     elinewidth=1, label='measured (± SE)', zorder=3)
        curve = bands[(bands['name'] == name) & (bands['model'] == model_name)]
        curve = curve[curve['years'] <= series['years'][-1]]
        top.fill_between(curve['years'], curve['low'], curve['high'], color=style['color'], alpha=.18,
                         linewidth=0, label='95% profile band')
        top.plot(curve['years'], curve['best'], color=style['color'], linewidth=2, label='best fit')
        top.set(xscale='log', xlabel='years since fallow start')

        site = draws[(draws['name'] == name) & (draws['model'] == model_name)]
        x, y = np.log10(site['turnover_years'].to_numpy()), radiocarbon_age(site['fm'].to_numpy())
        bottom.scatter(10**x, y, s=3, color=style['color'], alpha=.25, linewidth=0,
                       label='posterior draws', rasterized=True)
        for level, linestyle in zip(LEVELS, ['-', '--']):
            outline = ellipse(x, y, level)  # in (log10 T, age), drawn on the log T axis
            bottom.plot(10**outline[:, 0], outline[:, 1], color=INK, linewidth=1.3, linestyle=linestyle,
                        label=f'{level:.0%} ellipse')
        best = fits.loc[(model_name, name)]
        bottom.plot(best['turnover_years'], radiocarbon_age(best['fm']), '*', color=INK,
                    markersize=11, markeredgecolor='white', label='best fit', zorder=4)
        for label, fm in site_radiocarbon(series['site_name']):
            bottom.axhline(radiocarbon_age(fm), color=MUTED, linewidth=1, linestyle=':',
                           label=f'measured ¹⁴C: {label}')
        inside = ' / '.join(f'{share_inside(x, y, level):.0%}' for level in LEVELS)
        bottom.text(.03, .97, f'draws inside the 68% / 95% ellipse: {inside}',
                    transform=bottom.transAxes, fontsize=8, color=MUTED, va='top')
        bottom.set(xscale='log', xlabel='turnover time (years)')
        for ax in (top, bottom):
            ax.grid(color=GRID, linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=8)
            plain_log_ticks(ax)
    axes[0, 0].set_ylabel('SOC stock / first measurement')
    axes[1, 0].set_ylabel('radiocarbon age in 2000 (years)')
    axes[0, 0].legend(loc='lower left', fontsize=7.5, frameon=False)
    shown = {}
    for ax in axes[1]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            shown.setdefault(label, handle)
    shown[f'posterior draws ({DRAWS} per site)'] = Line2D([], [], marker='o', linestyle='', markersize=4,
                                                          color=style['color'], alpha=.6)
    del shown['posterior draws']
    fig.legend(shown.values(), shown.keys(), loc='outside lower center', ncols=len(shown), fontsize=8,
               frameon=False)
    fig.suptitle(f"{style['label'].capitalize()} fits to the grassland-prior bare fallows: "
                 'fits (top), turnover and radiocarbon age across the fits the data allow (bottom)',
                 fontsize=11, color=INK)
    save(fig, FIGURE.with_name(f'{FIGURE.name}_{model_name}'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true', help='redraw from the saved draws')
    parser.add_argument('--n-jobs', type=int, default=4)
    args = parser.parse_args()
    all_series = grassland_series()
    if args.plot_only:
        draws = read_output(DRAWS_TABLE)
    else:
        jobs = [(series, model_name) for series in all_series for model_name in SEARCH]
        draws = pd.concat(Parallel(n_jobs=args.n_jobs)(delayed(ensemble)(*job) for job in jobs))
        draws.to_csv(DRAWS_TABLE, index=False)
        print(f'Saved {DRAWS_TABLE}')
    fits = read_output(TABLE).set_index(['model', 'name'], verify_integrity=True)
    bands = read_output(BANDS)
    summary = draws.assign(age=radiocarbon_age(draws['fm'])).groupby(['model', 'name'], sort=False)
    print(summary[['turnover_years', 'fm', 'age']].quantile([.025, .5, .975]).unstack()
          .to_string(float_format=lambda v: f'{v:.3g}'))
    for model_name in SEARCH:
        plot(model_name, all_series, draws, fits, bands)


if __name__ == '__main__':
    main()
