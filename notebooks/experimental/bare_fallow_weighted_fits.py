"""Lognormal and lognormal-plus-inert fits weighted by the measured stock uncertainty.

Run: python notebooks/experimental/bare_fallow_weighted_fits.py  (a few minutes)
Writes results/experimental/bare_fallow_weighted_fits.csv and, for Rothamsted,
figures/experimental/bare_fallow_weighted_fits_rothamsted.{png,svg}.

Only series that report a spread for every sampling date are fitted:
Rothamsted, Versailles, Grignon, Askov B3 and B4. Stocks are fitted in
t C/ha, so the first measurement is a data point like the others, each
weighted by the standard error of its mean, SD / sqrt(n_replicates).
The equivalent-mass correction of the early Rothamsted and Versailles
stocks adds an unquantified error that is not included.

Models, for the carbon left after t years with C0 fitted:
  lognormal          C0 * (1 - cdfA(t))                  C0, mu, sigma
  lognormal + inert  C0 * (f * (1 - cdfA(t)) + 1 - f)    C0, f, mu, sigma
cdfA is LognormalDisKin's. The inert part receives no input at steady state,
so turnover = lognormal turnover / f. Ranges are over every parameter set
with chi-square within 3.84 of the minimum (95%, one quantity at a time),
found on a grid over (mu - sigma^2, sigma) that is re-centred twice, with f
on a fixed grid and C0 solved exactly.

For Rothamsted the fits are repeated with the site turnover (24 years,
x/÷ 1.25, one SD) and the Park Grass 1999 radiocarbon (0.977 ± 0.021) added
to the chi-square. In the inert model the inert part's radiocarbon is
unknown and is set to match the measurement, so only turnover constrains it;
the implied age of that part is reported.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import DATA, load_series  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import GRID, INK, MUTED, STYLES, save  # noqa: E402
from notebooks.experimental.bare_fallow_pool_plus_inert import POOL_TAUS, old_pool_age, pool_radiocarbon  # noqa: E402
from soil_diskin.continuum_models import LognormalDisKin, LognormalDisKinFast  # noqa: E402
from soil_diskin.lognormal import cached_radiocarbon  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402

RESULTS = ROOT / 'results/experimental'
FRACTIONS = np.r_[np.linspace(.02, .98, 49), 1.]   # decaying share; 1 is the plain lognormal
OUTER = dict(resident_mean=(-16., 2.), sigma=(.05, 5.))
POINTS = 41
DELTA = chi2.ppf(.95, 1)
SITE = dict(series='Rothamsted', turnover=23.9, turnover_log_sd=.22, fm=.977, fm_sd=.021, year=1999)
CURVE_YEARS = np.linspace(0, 100, 101)


def survival(resident_mean, sigma, years):
    model = LognormalDisKin(resident_mean + sigma**2, sigma)
    return np.array([1. if t == 0 else 1 - model.cdfA(t) for t in years])


def chi_square(curves, stocks, errors, fractions):
    """Chi-square for every curve and decaying share, C0 solved by weighted least squares."""
    shape = fractions[None, :, None] * curves[:, None, :] + 1 - fractions[None, :, None]
    weights = errors**-2
    c0 = (shape * weights * stocks).sum(-1) / (shape**2 * weights).sum(-1)
    return (((stocks - c0[..., None] * shape) / errors)**2).sum(-1), c0


def search(years, stocks, errors, fractions, extra=None, rounds=3):
    """Grid over (resident mean, sigma) and decaying share; returns points, chi-square and C0."""
    low, high = map(np.array, zip(*OUTER.values()))
    for round_ in range(rounds):
        if round_:
            keep = (chi2_grid.min(axis=1) <= chi2_grid.min() + 2 * chi2.ppf(.95, 3)).reshape(len(axes[0]), -1)
            for k, axis in enumerate(axes):
                cells = np.flatnonzero(keep.any(axis=1 - k))
                low[k], high[k] = axis[max(cells[0] - 1, 0)], axis[min(cells[-1] + 1, len(axis) - 1)]
        axes = [np.linspace(a, b, POINTS) for a, b in zip(low, high)]
        pairs = np.array([(m, s) for m in axes[0] for s in axes[1]])
        curves = np.array(Parallel(n_jobs=-1)(delayed(survival)(m, s, years) for m, s in pairs))
        chi2_grid, c0 = chi_square(curves, stocks, errors, fractions)
        if extra is not None:
            chi2_grid = chi2_grid + extra(pairs, fractions)
    return pairs, chi2_grid, c0, (low, high)


def derived(pairs, fractions):
    """mu, sigma, turnover and inert share for every (pair, share) on the grid."""
    m, s = pairs[:, 0, None], pairs[:, 1, None]
    mu = np.broadcast_to(m + s**2, (len(pairs), len(fractions)))
    sigma = np.broadcast_to(s, mu.shape)
    turnover = np.exp(-m - s**2 / 2) / fractions[None, :]
    return dict(mu=mu, sigma=sigma, turnover_years=turnover,
                inert_share=np.broadcast_to(1 - fractions[None, :], mu.shape))


def summarise(name, model, pairs, chi2_grid, c0, fractions, bounds, n, site=False):
    """Best fit and ranges. With site values there are two more data and, in the inert model,
    one more parameter (the inert part's radiocarbon)."""
    best = np.unravel_index(chi2_grid.argmin(), chi2_grid.shape)
    inside = chi2_grid <= chi2_grid.min() + DELTA
    parameters = 3 if model == 'lognormal' else 4 + site
    row = dict(name=name, model=model, n=n, chi2_min=chi2_grid.min(), dof=n + 2 * site - parameters,
               c0=c0[best])
    row['p_value'] = chi2.sf(row['chi2_min'], row['dof'])
    for key, values in derived(pairs, fractions).items():
        row |= {key: values[best], key + '_lo': values[inside].min(), key + '_hi': values[inside].max()}
    # A range that reaches the outer search bound (other than sigma's floor, a single pool) is open there.
    m, s = pairs[:, 0, None] + 0 * fractions, pairs[:, 1, None] + 0 * fractions
    edges = {'resident mean low': np.isclose(m, OUTER['resident_mean'][0]),
             'resident mean high': np.isclose(m, OUTER['resident_mean'][1]),
             'sigma high': np.isclose(s, OUTER['sigma'][1])}
    row['open_at'] = '; '.join(k for k, edge in edges.items() if (inside & edge).any())
    return row, inside


def band(pairs, c0, fractions, inside):
    """Pointwise envelope and best curve over the accepted parameter sets."""
    rows, cols = np.nonzero(inside)
    unique = np.unique(rows)
    curves = dict(zip(unique, Parallel(n_jobs=-1)(delayed(survival)(*pairs[i], CURVE_YEARS) for i in unique)))
    values = np.array([c0[i, j] * (fractions[j] * curves[i] + 1 - fractions[j]) for i, j in zip(rows, cols)])
    return values.min(axis=0), values.max(axis=0)


def fallow(series):
    soc = pd.read_csv(DATA / 'soc.csv')
    rows = soc[(soc.site_name == series['site_name']) & (soc.treatment == series['treatment'])].sort_values('sampling_date')
    assert np.array_equal(rows.soc_stock.to_numpy(), series['stocks']), 'rows out of step with load_series'
    return series['years'], rows.soc_stock.to_numpy(), (rows.soc_stock_sd / np.sqrt(rows.n_replicates)).to_numpy()


def site_terms(fm_evaluator):
    """Chi-square of the site turnover and radiocarbon for each (pair, share); radiocarbon only without inert."""
    def extra(pairs, fractions):
        quantities = derived(pairs, fractions)
        term = ((np.log(quantities['turnover_years']) - np.log(SITE['turnover'])) / SITE['turnover_log_sd'])**2
        fm = np.array([radiocarbon(fm_evaluator, mu, s) for mu, s in zip(quantities['mu'][:, 0], pairs[:, 1])])
        plain = fractions == 1
        term[:, plain] += ((fm[:, None] - SITE['fm']) / SITE['fm_sd'])**2
        return term
    return extra


def radiocarbon(fm_evaluator, mu, sigma):
    try:
        return fm_evaluator(mu, sigma)
    except ValueError:  # outside the cached grid; use the adaptive integral
        atmosphere = load_atm14c(str(ROOT / 'data/14C_atm_annot.csv'), reference_year=SITE['year'])
        return LognormalDisKinFast(mu, sigma, atmosphere).calc_radiocarbon_ratio_ss()[0]


def main():
    selected = [s for s in load_series() if s['name'] in
                ['Rothamsted', 'Versailles', 'Grignon', 'Askov B3', 'Askov B4']]
    atmosphere = load_atm14c(str(ROOT / 'data/14C_atm_annot.csv'), reference_year=SITE['year'])
    fm_evaluator = cached_radiocarbon(atmosphere)
    rows, rothamsted = [], {}
    for series in selected:
        years, stocks, errors = fallow(series)
        for model, fractions in [('lognormal', FRACTIONS[-1:]), ('lognormal + inert', FRACTIONS)]:
            fits = [('fallow', None)]
            if series['name'] == SITE['series']:
                fits.append(('fallow + site turnover and 14C', site_terms(fm_evaluator)))
            for data_used, extra in fits:
                pairs, chi2_grid, c0, bounds = search(years, stocks, errors, fractions, extra)
                row, inside = summarise(series['name'], model, pairs, chi2_grid, c0, fractions, bounds, len(years),
                                        site=extra is not None)
                row['data'] = data_used
                if extra is not None:  # how much worse the fallow fits once the site values are imposed
                    fallow_only, _ = chi_square(np.array([survival(*p, years) for p in pairs[[chi2_grid.argmin() // len(fractions)]]]),
                                                stocks, errors, fractions[[chi2_grid.argmin() % len(fractions)]])
                    row['chi2_fallow_part'] = float(fallow_only.ravel()[0])
                best = np.unravel_index(chi2_grid.argmin(), chi2_grid.shape)
                mu, sigma = row['mu'], row['sigma']
                row['fm_1999'] = radiocarbon(fm_evaluator, mu, sigma) if model == 'lognormal' else np.nan
                if model != 'lognormal':
                    f = 1 - row['inert_share']
                    lognormal_fm = radiocarbon(fm_evaluator, mu, sigma)
                    inert_fm = (SITE['fm'] - f * lognormal_fm) / (1 - f) if f < .999 else np.nan
                    row['inert_fm_implied'] = inert_fm
                    row['inert_age_implied_years'] = float(old_pool_age(np.array([inert_fm]), pool_radiocarbon(SITE['year']))[0]) \
                        if series['name'] == SITE['series'] else np.nan
                rows.append(row)
                if series['name'] == SITE['series']:
                    rothamsted[model, data_used] = dict(best=c0[best] * (fractions[best[1]] * survival(*pairs[best[0]], CURVE_YEARS)
                                                                          + 1 - fractions[best[1]]),
                                                        band=band(pairs, c0, fractions, inside), row=row)
                print(f"{series['name']:11s} {model:18s} {data_used:31s} chi2 {row['chi2_min']:6.1f}/{row['dof']} "
                      f"mu {row['mu']:.2f} [{row['mu_lo']:.2f}, {row['mu_hi']:.2f}] sigma {row['sigma']:.2f} "
                      f"[{row['sigma_lo']:.2f}, {row['sigma_hi']:.2f}] inert {row['inert_share']:.2f} "
                      f"[{row['inert_share_lo']:.2f}, {row['inert_share_hi']:.2f}] T {row['turnover_years']:.1f} "
                      f"[{row['turnover_years_lo']:.1f}, {row['turnover_years_hi']:.1f}] {row['open_at']}", flush=True)
            if series['name'] == SITE['series']:
                rothamsted['data'] = (years, stocks, errors)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'bare_fallow_weighted_fits.csv', index=False)
    print(f"Saved {RESULTS / 'bare_fallow_weighted_fits.csv'}")
    plot(rothamsted)


def plot(fits):
    years, stocks, errors = fits.pop('data')
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True, layout='constrained')
    colors = {'lognormal': STYLES['lognormal']['color'], 'lognormal + inert': '#f47230'}
    titles = {'fallow': 'Fitted to the fallow, weighted by its uncertainty',
              'fallow + site turnover and 14C': 'Fitted to the fallow plus site turnover and radiocarbon'}
    for ax, data_used in zip(axes, titles):
        for model, color in colors.items():
            fit = fits[model, data_used]
            row = fit['row']
            ax.fill_between(CURVE_YEARS, *fit['band'], color=color, alpha=.18, linewidth=0)
            label = (f"{model}: T {row['turnover_years']:.0f} yr, χ² {row['chi2_min']:.0f} for {row['dof']} dof"
                     if data_used == 'fallow' else
                     f"{model}: T {row['turnover_years']:.0f} yr, χ² {row['chi2_min']:.0f} for {row['dof']} dof "
                     f"(fallow part {row['chi2_fallow_part']:.0f})")
            ax.plot(CURVE_YEARS, fit['best'], color=color, linewidth=2,
                    linestyle='-' if model == 'lognormal' else '--', label=label)
        ax.errorbar(years, stocks, yerr=1.96 * errors, fmt='o', color=INK, markersize=4.5,
                    capsize=3, elinewidth=1.1, label='measured ± 1.96 SE', zorder=4)
        ax.set_title(titles[data_used], loc='left', fontsize=10.5, color=INK)
        ax.set_xlim(-2, 100)
        ax.set_xlabel('years since the fallow started (December 1959)', fontsize=9.5)
        ax.grid(color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='lower left', fontsize=8, frameon=False)
    axes[0].set_ylabel('SOC stock, t C/ha (0-23 cm, equivalent mass)', fontsize=9.5)
    save(fig, ROOT / 'figures/experimental/bare_fallow_weighted_fits_rothamsted')


if __name__ == '__main__':
    main()
