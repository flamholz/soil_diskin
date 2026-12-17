"""Bare fallows by prior land use: both models' fits, and how turnover and mean age covary across them.

Run: python -m notebooks.experimental.bare_fallow_grassland_ensembles [--prior grassland|arable] [--plot-only] [--n-jobs 4]
Reads results/experimental/bare_fallow_rate_fits{,_bands}.csv (bare_fallow_rate_fits.py) and the
series of bare_fallow_log_time.py; writes results/experimental/bare_fallow_<prior>_ensemble.csv
(the draws) and figures/experimental/bare_fallow_<prior>.{png,svg}.
--plot-only redraws the figure from the saved draws.

Sites: every series whose site had the --prior land use before the fallow (previous_lu in the site
metadata of Fujisaki et al. 2026). grassland (the default): Rothamsted, Versailles, Grignon and
Fagnieres; arable: Ultuna, Askov B3 and B4, Bad Lauchstaedt and Colmar.

Top row: the stock divided by the first measurement (bars: its standard error), with each model's
best fit and 95% profile band from bare_fallow_rate_fits.py, read from its tables.

Bottom row: the fits the data allow, as draws from each fit's posterior. The model, data, search
coordinates and bounds are those of bare_fallow_rate_fits.py (SEARCH, scaled_sse): least squares on
stock / first measurement with C0 at its least-squares value for each parameter pair. With
Gaussian errors of unknown SD (prior 1/SD, integrated out) and flat priors on the two search
coordinates within their bounds, the posterior density is proportional to SSE^(-n/2). It is
evaluated on a grid that zooms twice onto the cells within exp(-ZOOM_LOG_DENSITY) of the peak,
padded by a cell, and DRAWS cells are drawn by their density, each at a uniform point in its cell.
The draws table keeps each draw's turnover time (model T) and steady-state fraction modern in 2000
under data/14C_atm_annot.csv (lognormal: LognormalQuadrature, which agrees with describe()'s
calc_radiocarbon_ratio_ss; power law: PowerLawAtmosphere.exact, as describe() does). The figure
plots turnover time against the steady-state mean age (model A), computed from each draw's
parameters, as describe() reports it (mean_age_years).
Each model's shaded area is the 95% normal ellipse of its draws in the plotted coordinates
(log10 turnover, log10 mean age): centred on the draws' mean, shaped by their variances and
covariance, scaled by the chi-square(2) 95% quantile. The share of draws inside it (printed per site
and model) shows how well a Gaussian describes each cloud.
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import fujisaki_table, load_series  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import (  # noqa: E402
    ATMOSPHERE, BANDS, GRID, INK, POWERLAW_FM, SEARCH, STYLES, TABLE, save, scaled_sse)
from soil_diskin.continuum_models import PowerLawDisKin  # noqa: E402
from soil_diskin.experimental.lognormal_quadrature import LognormalQuadrature  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output  # noqa: E402

PRIORS = ('grassland', 'arable')
DRAWS, ZOOM_LOG_DENSITY, ROUNDS = 2000, 9., 3
LEVEL = .95  # probability content of each model's ellipse
# Bottom-row limits shared by every panel (Yinon, 2026-12-16), years; what falls outside is clipped.
TURNOVER_LIMITS, AGE_LIMITS = (1e-2, 300.), (30., 1e8)
# mu = (mu - sigma^2) + sigma^2 reaches 2 + 25 at the lognormal search bounds.
QUADRATURE = dict(mu_bounds=(-16., 27.), sigma_bounds=(.05, 5.))


def draws_table(prior):
    return ROOT / f'results/experimental/bare_fallow_{prior}_ensemble.csv'


def prior_series(prior):
    return [series for series in load_series() if series['previous_lu'] == prior]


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


def mean_age(site, model_name):
    """Steady-state mean age (years) of each draw, from its two search coordinates."""
    spec = SEARCH[model_name]
    return np.array([spec['build'](first, second).A for first, second in site[list(spec['axes'])].to_numpy()])


def ellipse(x, y, level=LEVEL, points=200):
    """Outline of the normal ellipse holding `level` of a 2-D Gaussian with the points' mean and covariance."""
    values, vectors = np.linalg.eigh(np.cov(x, y))
    angle = np.linspace(0, 2 * np.pi, points)
    circle = np.sqrt(chi2.ppf(level, 2) * values)[:, None] * np.stack([np.cos(angle), np.sin(angle)])
    return (vectors @ circle).T + [x.mean(), y.mean()]


def share_inside(x, y, level=LEVEL):
    """Share of the points inside their own normal ellipse of content `level`."""
    centred = np.column_stack([x - x.mean(), y - y.mean()])
    distance = np.einsum('ij,jk,ik->i', centred, np.linalg.inv(np.cov(x, y)), centred)
    return np.mean(distance <= chi2.ppf(level, 2))


def plain_log_ticks(axis):
    """A log axis with plain-number ticks, more per decade the fewer decades it spans."""
    low, high = axis.get_view_interval()
    decades = np.log10(high / low)
    subs = (1., 2., 3., 5.) if decades < 1 else (1., 2., 5.) if decades < 2 else (1.,)
    axis.set_major_locator(ticker.LogLocator(subs=subs))
    axis.set_major_formatter(ticker.FuncFormatter(
        lambda value, _: f'{value:g}' if 1e-3 <= value < 1e5 else f'$10^{{{np.log10(value):.0f}}}$'))
    axis.set_minor_formatter(ticker.NullFormatter())


def plot(all_series, draws, fits, bands, prior):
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
        for model_name, style in STYLES.items():
            curve = bands[(bands['name'] == name) & (bands['model'] == model_name)]
            curve = curve[curve['years'] <= series['years'][-1]]
            top.fill_between(curve['years'], curve['low'], curve['high'], color=style['color'], alpha=.2,
                             linewidth=0, label=f"{style['label']}: 95% band")
            top.plot(curve['years'], curve['best'], color=style['color'], linestyle=style['linestyle'],
                     linewidth=2, label=f"{style['label']}: best fit")

            site = draws[(draws['name'] == name) & (draws['model'] == model_name)]
            x, y = np.log10(site['turnover_years'].to_numpy()), np.log10(mean_age(site, model_name))
            outline = ellipse(x, y)  # in (log10 T, log10 A), drawn on log axes
            bottom.scatter(10**x, 10**y, s=2, color=style['color'], alpha=.12, linewidth=0, rasterized=True)
            bottom.fill(10**outline[:, 0], 10**outline[:, 1], color=style['color'], alpha=.3, linewidth=0,
                        label=f"{style['label']}: {LEVEL:.0%} ellipse")
            bottom.plot(10**outline[:, 0], 10**outline[:, 1], color=style['color'], linewidth=1.2,
                        linestyle=style['linestyle'])
            limits = np.log10([TURNOVER_LIMITS, AGE_LIMITS])
            outside = ((x < limits[0, 0]) | (x > limits[0, 1]) | (y < limits[1, 0]) | (y > limits[1, 1])).sum()
            cut = np.any((outline < limits[:, 0]) | (outline > limits[:, 1]))
            print(f"{name} {model_name}: {share_inside(x, y):.1%} of draws inside the {LEVEL:.0%} ellipse; "
                  f"{outside} draws outside the panel; ellipse {'cut' if cut else 'whole'}")
            best = fits.loc[(model_name, name)]
            bottom.plot(best['turnover_years'], best['mean_age_years'], style['marker'],
                        color=style['color'], markersize=8, markeredgecolor='white',
                        label=f"{style['label']}: best fit", zorder=4)
        bottom.set_xlim(*TURNOVER_LIMITS)
        bottom.set_ylim(*AGE_LIMITS)
        top.set(xscale='log', xlabel='years since fallow start')
        bottom.set(xscale='log', yscale='log', xlabel='turnover time (years)')
        for ax in (top, bottom):
            ax.grid(color=GRID, linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=8)
            plain_log_ticks(ax.xaxis)
        plain_log_ticks(bottom.yaxis)
        bottom.yaxis.set_major_formatter(ticker.LogFormatterMathtext())  # 10^2 ... 10^8 alike
    axes[0, 0].set_ylabel('SOC stock / first measurement')
    axes[1, 0].set_ylabel('mean age (years)')
    axes[0, 0].legend(loc='lower left', fontsize=7.5, frameon=False)
    shown = {}
    for ax in axes[1]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            shown.setdefault(label, handle)
    fig.legend(shown.values(), shown.keys(), loc='outside lower center', ncols=len(shown), fontsize=8,
               frameon=False)
    fig.suptitle(f'Lognormal and power-law fits to the {prior}-prior bare fallows\n'
                 'Top: best fits with 95% bands.  Bottom: turnover time against mean age, '
                 f'the {LEVEL:.0%} ellipse of {DRAWS} posterior draws per fit (mean and covariance)',
                 fontsize=11, color=INK)
    save(fig, ROOT / f'figures/experimental/bare_fallow_{prior}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true', help='redraw from the saved draws')
    parser.add_argument('--n-jobs', type=int, default=4)
    parser.add_argument('--prior', choices=PRIORS, default='grassland', help='land use before the fallow')
    args = parser.parse_args()
    all_series = prior_series(args.prior)
    table = draws_table(args.prior)
    if args.plot_only:
        draws = read_output(table)
    else:
        jobs = [(series, model_name) for series in all_series for model_name in SEARCH]
        draws = pd.concat(Parallel(n_jobs=args.n_jobs)(delayed(ensemble)(*job) for job in jobs))
        draws.to_csv(table, index=False)
        print(f'Saved {table}')
    fits = read_output(TABLE).set_index(['model', 'name'], verify_integrity=True)
    bands = read_output(BANDS)
    draws = pd.concat([group.assign(mean_age_years=mean_age(group, model_name))
                       for model_name, group in draws.groupby('model', sort=False)])
    summary = draws.groupby(['model', 'name'], sort=False)
    print(summary[['turnover_years', 'mean_age_years']].quantile([.025, .5, .975]).unstack()
          .to_string(float_format=lambda v: f'{v:.3g}'))
    plot(all_series, draws, fits, bands, args.prior)


if __name__ == '__main__':
    main()
