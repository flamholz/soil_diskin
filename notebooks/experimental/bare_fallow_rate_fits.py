"""Fit lognormal and power-law rate models to bare-fallow SOC stocks.

Run: python notebooks/experimental/bare_fallow_rate_fits.py  (about 2 min)
Writes results/experimental/bare_fallow_rate_fits.csv,
results/experimental/bare_fallow_rate_fits_bands.csv (best curve and 95% band
of every fit, out to 150 years) and three figures:
figures/experimental/bare_fallow_rate_fits.{png,svg} (fitted curves with 95% bands),
figures/experimental/bare_fallow_rate_fits_mu_sigma.{png,svg} and
figures/experimental/bare_fallow_rate_fits_turnover_fm.{png,svg} (estimates and intervals).
Series and data are those of bare_fallow_log_time.py.

With steady stocks before the fallow, no inputs once it starts, and
unchanged rates, the stock left after t years is the steady-state carbon
older than t:  C(t) = C0 * (1 - cdfA(t)).  cdfA is each model's own method
in soil_diskin.continuum_models. C0 is fitted along with the two rate
parameters, so the year-zero measurement counts like any other.

mu and sigma are the mean and SD of ln(k) of the *input* rate distribution
(k in yr^-1), the repository's convention. They are the lognormal's
parameters; for the power law they follow from t_min and t_max
(docs/notes/modeling/bulk_log_rate_moments.md).

Each fit is unweighted least squares on stock / first measurement.
Intervals are 95% profile-likelihood intervals: the range a quantity takes
over all parameter pairs whose SSE is at most
SSE_min * (1 + F_0.95(1, n-3) / (n-3)), found on a grid that is re-centred
on that region twice; the ends are resolved to one grid cell, a few percent
of the interval's width. The bounds_reached column names any search bound the
accepted region runs into. Only sigma's upper bound leaves an interval open:
sigma's lower bound is in effect zero (a single pool) and the power law's
lower bound on ln(t_max/t_min) is the edge of that model's domain.

The decline constrains the stock-weighted rate distribution, whose ln k has
mean mu - sigma^2 in the lognormal model (resident_mean_log_k). mu itself
is that mean plus sigma^2, so its interval widens with sigma's.

Each fit also gives the turnover time (stock / input, the model's T) and fm,
the steady-state fraction modern in 2000 under data/14C_atm_annot.csv,
computed as in the calibration scripts
(LognormalDisKinFast.calc_radiocarbon_ratio_ss, PowerLawAtmosphere.exact).
fm is what the pre-fallow steady state implies for 2000, not the radiocarbon
of the fallow soil. Intervals of these derived quantities are taken over the
same accepted region of parameter pairs, so they carry the covariance between
the two parameters; mu_sigma_correlation is the correlation of mu and sigma
across that region. open_ends lists the interval ends that lie on a search
bound which is not a real limit, e.g. turnover_years_lo.

The 95% band of a fit is the pointwise lowest and highest curve over the same
accepted parameter pairs, each with its own least-squares C0.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import f as f_dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import load_series  # noqa: E402
from notebooks.experimental.plot_bulk_log_rate_moments import powerlaw_log_moments  # noqa: E402
from soil_diskin.continuum_models import (  # noqa: E402
    LognormalDisKin, LognormalDisKinFast, PowerLawDisKin)
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402

TABLE = ROOT / 'results/experimental/bare_fallow_rate_fits.csv'
BANDS = ROOT / 'results/experimental/bare_fallow_rate_fits_bands.csv'
BAND_YEARS = np.geomspace(.7, 150, 60)
FIGURE = ROOT / 'figures/experimental/bare_fallow_rate_fits'
# The calibration scripts' atmospheric record; its ages are years before 2000.
ATMOSPHERE = load_atm14c(str(ROOT / 'data/14C_atm_annot.csv'))
POWERLAW_FM = PowerLawAtmosphere(ATMOSPHERE)


def lognormal(resident_mean, sigma):
    """Lognormal model from the stock-weighted mean of ln k (mu - sigma^2) and sigma."""
    return LognormalDisKin(resident_mean + sigma**2, sigma)


def powerlaw(log_t_min, log_span):
    """Power-law model from ln(t_min) and ln(t_max / t_min), times in years."""
    t_min = np.exp(log_t_min)
    return PowerLawDisKin(t_min, t_min * np.exp(log_span))


# Search coordinates, outer bounds, and grid points per axis. The decline
# sets each coordinate nearly separately, which keeps the accepted region
# compact on a rectangular grid. sigma <= 5 is the calibration scripts' bound.
# real_limits are the bounds beyond which there is nothing to search: sigma
# near zero is a single pool, and ln(t_max / t_min) > 0 is the power law's
# own domain. Any other bound the accepted region reaches leaves it open.
SEARCH = {
    'lognormal': dict(build=lognormal, axes=('mu - sigma^2', 'sigma'),
                      lower=(-16., .05), upper=(2., 5.), points=61,
                      real_limits={'sigma lower'}),
    'powerlaw': dict(build=powerlaw, axes=('ln t_min', 'ln(t_max/t_min)'),
                     lower=(np.log(1e-3), 1e-3), upper=(np.log(1e3), 30.), points=161,
                     real_limits={'ln(t_max/t_min) lower'}),
}


def scaled_sse(model, years, ratio):
    """Least-squares C0 for C0 * (1 - cdfA(years)) and its SSE; infinite outside the model's domain."""
    if not model.params_valid():
        return np.nan, np.inf
    left = 1 - np.array([model.cdfA(t) for t in years])
    with np.errstate(invalid='ignore', divide='ignore'):
        scale = left @ ratio / (left @ left)
        sse = np.sum((ratio - scale * left)**2)
    return (scale, sse) if np.isfinite(sse) else (np.nan, np.inf)


def describe(model):
    """Reported quantities for one parameter pair.

    mu and sigma of input ln k, turnover time, steady-state fraction modern
    in 2000, mean age, and model-specific quantities.
    """
    if isinstance(model, PowerLawDisKin):
        mu, sigma = powerlaw_log_moments(model.t_min, model.t_max)
        fm = POWERLAW_FM.exact(model)
        native = dict(t_min_years=model.t_min, t_max_years=model.t_max)
    else:
        mu, sigma = model.mu, model.sigma
        fm, _ = LognormalDisKinFast(mu, sigma, ATMOSPHERE).calc_radiocarbon_ratio_ss()
        native = dict(resident_mean_log_k=mu - sigma**2)
    return dict(mu=float(mu), sigma=float(sigma), turnover_years=float(model.T), fm=fm,
                mean_age_years=float(model.A), **native)


def remaining(model, scale, years):
    """Fitted stock ratio at each age: C0 * (1 - cdfA)."""
    if isinstance(model, PowerLawDisKin):
        return scale * (1 - model.cdfA(years))
    return scale * (1 - np.array([model.cdfA(t) for t in years]))


def fit(series, model_name, rounds=3):
    """Return the result row and the best curve with its 95% band (stock ratio over BAND_YEARS)."""
    spec = SEARCH[model_name]
    build = spec['build']
    years, ratio = series['years'], series['stocks'] / series['stocks'][0]
    dof = len(years) - 3  # two rate parameters and C0
    outer = np.array([spec['lower'], spec['upper']])
    lower, upper = outer

    def sse_at(first, second):
        return scaled_sse(build(first, second), years, ratio)[1]

    for round_ in range(rounds):
        if round_:  # zoom to the joint 95% region, padded by one cell
            joint = sse <= sse.min() * (1 + 2 * f_dist.ppf(.95, 2, dof) / dof)
            cells = [np.flatnonzero(joint.any(axis=1 - k)) for k in range(2)]
            lower = [axis[max(c[0] - 1, 0)] for axis, c in zip(axes, cells)]
            upper = [axis[min(c[-1] + 1, len(axis) - 1)] for axis, c in zip(axes, cells)]
        axes = [np.linspace(a, b, spec['points']) for a, b in zip(lower, upper)]
        sse = np.array([[sse_at(p, q) for q in axes[1]] for p in axes[0]])

    start = [axis[i] for axis, i in zip(axes, np.unravel_index(sse.argmin(), sse.shape))]
    best = minimize(lambda x: sse_at(*x), start, method='Nelder-Mead', bounds=outer.T,
                    options=dict(xatol=1e-6, fatol=1e-14))
    model = build(*best.x)
    scale, sse_min = scaled_sse(model, years, ratio)

    inside = sse <= sse_min * (1 + f_dist.ppf(.95, 1, dof) / dof)
    # Search bounds the accepted region runs into, and the grid edges among them that leave it open.
    reached, open_edge = [], np.zeros(inside.shape, dtype=bool)
    for k, name in enumerate(spec['axes']):
        for side, edge in [('lower', 0), ('upper', -1)]:
            if np.isclose(axes[k][edge], outer[edge][k]) and inside.take(edge, axis=k).any():
                reached.append(f'{name} {side}')
                if reached[-1] not in spec['real_limits']:
                    np.moveaxis(open_edge, k, 0)[edge] = True

    # Every reported quantity at the estimate (first row) and at each accepted grid point.
    estimate = describe(model)
    cells = np.argwhere(inside)
    accepted = pd.DataFrame([estimate] + [describe(build(axes[0][i], axes[1][j]))
                                          for i, j in cells])
    on_open_edge = np.r_[False, open_edge[tuple(cells.T)]]

    row = dict(name=series['name'], site_name=series['site_name'], treatment=series['treatment'],
               previous_lu=series['previous_lu'], model=model_name, n=len(years),
               rmse=np.sqrt(sse_min / dof), scale=scale)
    open_ends = []
    for key, value in estimate.items():
        row |= {key: value, key + '_lo': accepted[key].min(), key + '_hi': accepted[key].max()}
        open_ends += [f'{key}_{end}' for end, extreme in
                      [('lo', accepted[key].argmin()), ('hi', accepted[key].argmax())]
                      if on_open_edge[extreme]]
    row |= dict(mu_sigma_correlation=accepted['mu'].corr(accepted['sigma']),
                bounds_reached='; '.join(reached), open_ends='; '.join(open_ends))

    curves = []
    for i, j in cells:
        member = build(axes[0][i], axes[1][j])
        curves.append(remaining(member, scaled_sse(member, years, ratio)[0], BAND_YEARS))
    curves = np.array(curves)
    return row, dict(years=BAND_YEARS, best=remaining(model, scale, BAND_YEARS),
                     low=curves.min(axis=0), high=curves.max(axis=0))


INK, MUTED, GRID = '#191919', '#666666', '#e7e7e7'
STYLES = {
    'lognormal': dict(color='#257de0', linestyle='-', marker='o', label='lognormal'),
    'powerlaw': dict(color='#f47230', linestyle='--', marker='s', label='power law'),
}


def save(fig, stem):
    for extension in ['png', 'svg']:
        fig.savefig(stem.with_suffix('.' + extension), dpi=150)
    print(f'Saved {stem}.{{png,svg}}')


def plot_fits(all_series, results):
    """One panel per series: measured stock ratios and both fitted curves."""
    fitted = {(row['name'], row['model']): (row, curve) for row, curve in results}
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.6), sharex=True, sharey=True, layout='constrained')
    for ax, series in zip(axes.flat, all_series):
        ax.plot(series['years'][1:], series['stocks'][1:] / series['stocks'][0], 'o',
                color=INK, markersize=4, label='measured', zorder=3)
        notes = []
        for model_name, style in STYLES.items():
            row, curve = fitted[series['name'], model_name]
            shown = curve['years'] <= series['years'][-1]
            ax.fill_between(curve['years'][shown], curve['low'][shown], curve['high'][shown],
                            color=style['color'], alpha=.15, linewidth=0)
            ax.plot(curve['years'][shown], curve['best'][shown], color=style['color'],
                    linestyle=style['linestyle'], linewidth=2, label=f"{style['label']} (band: 95%)")
            notes.append(f"{style['label']}: μ = {row['mu']:.1f}, σ = {row['sigma']:.1f}"
                         .replace('-', '−'))
        ax.text(.04, .05, '\n'.join(notes), transform=ax.transAxes, fontsize=8, color=MUTED)
        ax.set_title(f"{series['name']} ({series['description']})", fontsize=10, color=INK)
        ax.set_xscale('log')
        ax.grid(color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(loc='upper right', fontsize=8, frameon=False)
    fig.supxlabel('years since fallow start', fontsize=10)
    fig.supylabel('SOC stock / first measurement', fontsize=10)
    save(fig, FIGURE)


def plot_intervals(table, panels, legend_loc):
    """Estimates with 95% intervals for both models: one row per series, one panel per quantity."""
    names = list(dict.fromkeys(table['name']))
    fig, axes = plt.subplots(1, len(panels), figsize=(9.5, 4.6), sharey=True, layout='constrained')
    for ax, (key, title) in zip(axes, panels):
        for offset, (model_name, style) in zip([-.17, .17], STYLES.items()):
            rows = table[table['model'] == model_name].set_index('name').loc[names]
            height = np.arange(len(names)) + offset
            ax.errorbar(rows[key], height,
                        xerr=[rows[key] - rows[key + '_lo'], rows[key + '_hi'] - rows[key]],
                        fmt=style['marker'], color=style['color'], markersize=5,
                        elinewidth=2, label=style['label'])
            for end, arrow in [('lo', '<'), ('hi', '>')]:
                is_open = rows['open_ends'].map(lambda ends: f'{key}_{end}' in ends.split('; '))
                ax.plot(rows[f'{key}_{end}'][is_open], height[is_open.to_numpy()], arrow,
                        color=style['color'], markersize=8)
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis='x', color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_ylim(len(names) - .1, -.6)
    handles, labels = axes[-1].get_legend_handles_labels()
    arrow, = axes[-1].plot([], [], '>', color=MUTED, markersize=8)
    axes[-1].legend(handles + [arrow], labels + ['continues past the search bound σ = 5'],
                    loc=legend_loc, fontsize=8, frameon=False)
    return fig, axes


def plot_mu_sigma(table):
    fig, axes = plot_intervals(
        table, [('mu', 'μ: mean of ln k (k in yr⁻¹)'), ('sigma', 'σ: SD of ln k')], 'center right')
    # The power law's input rates are a shifted exponential, whose ln k has SD <= pi/sqrt(6).
    ceiling = np.pi / np.sqrt(6)
    axes[1].axvline(ceiling, color=MUTED, linewidth=.8, linestyle=':')
    axes[1].annotate('power-law maximum, π/√6', (ceiling, table['name'].nunique() - .4),
                     xytext=(4, 0), textcoords='offset points', fontsize=7.5, color=MUTED,
                     va='center')
    save(fig, FIGURE.with_name(FIGURE.name + '_mu_sigma'))


def plot_turnover_fm(table):
    fig, axes = plot_intervals(
        table, [('turnover_years', 'Turnover time (years)'),
                ('fm', 'Steady-state fraction modern in 2000')], 'lower left')
    axes[0].set_xscale('log')
    save(fig, FIGURE.with_name(FIGURE.name + '_turnover_fm'))


def main():
    all_series = load_series()
    jobs = [(series, model_name) for series in all_series for model_name in SEARCH]
    results = Parallel(n_jobs=-1)(delayed(fit)(*job) for job in jobs)

    table = pd.DataFrame([row for row, _ in results])
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE, index=False)
    print(f'Saved {TABLE}')
    pd.concat([pd.DataFrame(curve).assign(name=row['name'], model=row['model'])
               for row, curve in results]).to_csv(BANDS, index=False)
    print(f'Saved {BANDS}')
    shown = table.assign(**{
        key: [f'{v:.3g} [{lo:.3g}, {hi:.3g}]' for v, lo, hi in
              zip(table[key], table[key + '_lo'], table[key + '_hi'])]
        for key in ['mu', 'sigma', 'turnover_years', 'fm']})
    print(shown[['name', 'model', 'n', 'rmse', 'mu', 'sigma', 'mu_sigma_correlation',
                 'turnover_years', 'fm', 'open_ends']]
          .to_string(index=False, float_format='%.3f'))

    plot_fits(all_series, results)
    plot_mu_sigma(table)
    plot_turnover_fm(table)


if __name__ == '__main__':
    main()
