"""One decaying pool plus an inert pool, fitted to each bare-fallow series.

Run: python notebooks/experimental/bare_fallow_pool_plus_inert.py
Writes results/experimental/bare_fallow_pool_plus_inert.csv (fits),
bare_fallow_pool_plus_inert_radiocarbon.csv (old-pool ages implied by
radiocarbon measurements) and figures/experimental/bare_fallow_pool_plus_inert.{png,svg}
(the fits on the data, with the lognormal fits and 95% bands of
bare_fallow_rate_fits.py, read from bare_fallow_rate_fits_bands.csv).

Stock left after t years of fallow: C0 * (f * exp(-t / tau) + 1 - f), with
the same three parameters as the lognormal fits (C0 and two rate parameters).
At the pre-fallow steady state the inert part receives no input, so the
turnover time (stock / input) is tau / f, whatever the inert part's age.
Intervals are 95% profile-likelihood intervals on a grid over f and ln(tau),
with C0 profiled out, as in bare_fallow_rate_fits.py. These unweighted fits
take the noise level from the scatter of the points around the best curve.
Where every date reports a spread (Rothamsted, Versailles, Grignon, Askov B3
and B4), the fit is repeated weighted by the measured standard error of each
mean, SD / sqrt(n), with the 95% region chi-square <= minimum + 3.84; its
columns start with weighted_. The figure draws those data with +-1.96 SE.

Radiocarbon: the fallow says nothing about the age of the inert part, so it
cannot predict radiocarbon alone. A measured fraction modern Fm in year Y
sets that age: the inert part's fraction modern is
(Fm - f * H_Y(tau)) / (1 - f), with H_Y the steady-state fraction modern of
a pool with turnover tau (k * inner_integral(atmosphere, k + lambda)), and
the age is the turnover of a pool with that fraction modern. Two measurements
in different years at one place must give the same age if the model holds.
"""

from functools import cache
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2, f as f_dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import load_series  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import GRID, INK, MUTED, STYLES, save  # noqa: E402
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE, inner_integral  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

RESULTS = ROOT / 'results/experimental'
LITERATURE = ROOT / 'data/bare_fallow_literature/site_measurements.csv'
FRACTIONS = np.linspace(.01, 1, 199)
LOG_TAUS = np.linspace(np.log(.5), np.log(1e4), 600)
POOL_TAUS = np.geomspace(.1, 1e6, 3000)  # turnover grid for radiocarbon of a single pool

# Radiocarbon measurements used: (series, year, fraction modern, description).
RADIOCARBON = [
    ('Rothamsted', 1999, .977, 'Park Grass 0-23 cm, coal-corrected'),
    ('Rothamsted', 1999, .921, 'Park Grass 0-23 cm, as measured'),
    ('Rothamsted', 1888, .945, 'Park Grass 0-23 cm, 1870-1906 mean, coal-corrected'),
    ('Rothamsted', 1888, .799, 'Park Grass 0-23 cm, 1870-1906 mean, as measured'),
    ('Askov B3', 1957, .9178, 'B3 fallow plot at the start, 0-20 cm'),
    ('Askov B3', 2000, .989, 'B2 cropped plots, 0-20 cm (median of three)'),
    ('Askov B4', 1957, .9178, 'B3 fallow plot at the start, 0-20 cm'),
    ('Askov B4', 2000, .989, 'B2 cropped plots, 0-20 cm (median of three)'),
    ('Bad Lauchstädt', 1956, .7185, 'Static experiment NPK plot, 0-20 cm'),
    ('Bad Lauchstädt', 2005, .8115, 'Static experiment NPK plot, Ap horizon'),
]


def fit(series, errors=None):
    """Fit to stock / first stock. errors: standard errors of the same ratios, or None for unweighted."""
    years, ratio = series['years'], series['stocks'] / series['stocks'][0]
    dof = len(years) - 3
    sigma = np.ones_like(ratio) if errors is None else errors
    shape = (FRACTIONS[:, None, None] * np.exp(-years / np.exp(LOG_TAUS)[None, :, None])
             + 1 - FRACTIONS[:, None, None])
    with np.errstate(invalid='ignore', divide='ignore'):  # f = 1 with a very short tau leaves nothing
        scale = (shape @ (ratio / sigma**2)) / np.einsum('ijk,ijk->ij', shape, shape / sigma**2)
        sse = np.nan_to_num((((ratio - scale[..., None] * shape) / sigma)**2).sum(axis=-1), nan=np.inf)
    i, j = np.unravel_index(sse.argmin(), sse.shape)
    best = least_squares(lambda p: (ratio - p[0] * (p[1] * np.exp(-years / np.exp(p[2])) + 1 - p[1])) / sigma,
                         [scale[i, j], FRACTIONS[i], LOG_TAUS[j]],
                         bounds=([.5, FRACTIONS[0], LOG_TAUS[0]], [1.5, 1, LOG_TAUS[-1]]))
    c0, fraction, log_tau = best.x
    sse_min = min(2 * best.cost, sse.min())
    if errors is None:  # noise level from the scatter
        inside = sse <= sse_min * (1 + f_dist.ppf(.95, 1, dof) / dof)
    else:  # noise level as measured
        inside = sse <= sse_min + chi2.ppf(.95, 1)
    f_grid, tau_grid = np.meshgrid(FRACTIONS, np.exp(LOG_TAUS), indexing='ij')
    tau = np.exp(log_tau)
    row = dict(name=series['name'], n=len(years), rmse=np.sqrt(sse_min / dof), c0=c0)
    if errors is not None:
        row = dict(name=series['name'], n=len(years), chi2_min=sse_min, dof=dof, c0=c0)
    for key, value, grid in [('decaying_share', fraction, f_grid), ('decaying_tau_years', tau, tau_grid),
                             ('turnover_years', tau / fraction, tau_grid / f_grid)]:
        row |= {key: value, key + '_lo': grid[inside].min(), key + '_hi': grid[inside].max()}
    row['tau_open_above'] = bool(inside[:, -1].any())
    return row, f_grid[inside], tau_grid[inside], scale[inside]


@cache
def atmosphere_at(year):
    """The atmospheric record with ages counted back from year, built once per year per process."""
    return load_atm14c(str(ROOT / 'data/14C_atm_annot.csv'), reference_year=year)


@cache
def pool_radiocarbon(year):
    """Steady-state fraction modern in year of a single pool, for each turnover in POOL_TAUS.

    Computed once per year per process and returned read-only, since every caller shares it.
    """
    atmosphere = atmosphere_at(year)
    curve = np.array([inner_integral(atmosphere, 1 / tau + 1 / C14_MEAN_LIFE) / tau for tau in POOL_TAUS])
    curve.flags.writeable = False
    return curve


def old_pool_age(inert_fm, curve):
    """Turnover (years) of the old pool with this fraction modern; slow branch only (> 300 years)."""
    slow = POOL_TAUS > 300
    taus, values = POOL_TAUS[slow], curve[slow]  # decreasing with turnover on this branch
    out = np.interp(-inert_fm, -values, taus, left=np.nan, right=np.nan)
    return np.where(inert_fm >= values[0], np.nan, out)


def independent_turnover():
    """Site turnover estimates (years) from measured inputs: name -> (median, low, high)."""
    estimates = {}
    grass = read_output(RESULTS / 'bare_fallow_grassland_inputs.csv')
    literature = read_output(LITERATURE)
    values = np.r_[grass.turnover_prefallow_years,
                   literature.query("site_name == 'rothamsted_ltbf' and quantity == 'turnover_years'").value]
    estimates['Rothamsted'] = values
    crops = read_output(RESULTS / 'bare_fallow_site_inputs.csv')
    estimates['Ultuna'] = crops.query("site_name == 'ultuna'").turnover_years.to_numpy()
    estimates['Colmar'] = crops.query("site_name == 'colmar_prospective'").turnover_years.to_numpy()
    estimates['Bad Lauchstädt'] = literature.query(
        "site_name == 'bad_lauchstadt_ltbf' and quantity == 'turnover_years'").value.to_numpy()
    return {name: (np.median(v), v.min(), v.max()) for name, v in estimates.items()}


def ratio_errors(series):
    """Standard errors of stock / first stock from the reported spread, or None if any date lacks one."""
    errors = series['stock_errors'] / series['stocks'][0]
    return errors if np.isfinite(errors).all() else None


def implied_ages(table, regions):
    """Inert fraction modern and old-pool age implied by each RADIOCARBON measurement.

    table holds the central fit of each series (name, decaying_share, decaying_tau_years) and
    regions maps a series name to the (fractions, taus, scales) of its accepted region.
    """
    implied = []
    for name, year, fm, description in RADIOCARBON:
        curve = pool_radiocarbon(year)
        fractions, taus, _ = regions[name]
        central = table.set_index('name').loc[name]
        share = np.r_[central.decaying_share, fractions]
        tau = np.r_[central.decaying_tau_years, taus]
        decaying_fm = np.interp(np.log(tau), np.log(POOL_TAUS), curve)
        with np.errstate(divide='ignore', invalid='ignore'):  # no inert part when the share is 1
            inert_fm = np.where(share < .999, (fm - share * decaying_fm) / (1 - share), np.nan)
        age = old_pool_age(inert_fm, curve)
        # Report ranges over the parameter pairs that allow an old pool at all.
        valid = np.isfinite(age[1:])
        region_fm, region_age = inert_fm[1:][valid], age[1:][valid]
        implied.append(dict(name=name, year=year, fm=fm, measurement=description,
                            inert_fm=inert_fm[0], old_pool_years=age[0],
                            inert_fm_lo=region_fm.min(initial=np.inf), inert_fm_hi=region_fm.max(initial=-np.inf),
                            old_pool_years_lo=region_age.min(initial=np.inf),
                            old_pool_years_hi=region_age.max(initial=-np.inf),
                            share_of_region_with_an_old_pool=valid.mean()))
    return pd.DataFrame(implied)


def main():
    rows, regions, weighted, measured_errors = [], {}, [], {}
    for series in load_series():
        row, fractions, taus, scales = fit(series)
        rows.append(row)
        regions[series['name']] = (fractions, taus, scales)
        errors = ratio_errors(series)
        if errors is not None:
            measured_errors[series['name']] = errors
            weighted.append(fit(series, errors)[0])
    table = pd.DataFrame(rows)
    weighted = pd.DataFrame(weighted).drop(columns='n').add_prefix('weighted_').rename(columns={'weighted_name': 'name'})
    table = table.merge(weighted, on='name', how='left')
    rate_fits = read_output(RESULTS / 'bare_fallow_rate_fits.csv').pivot(index='name', columns='model')
    for model in ['lognormal', 'powerlaw']:
        table[f'{model}_rmse'] = rate_fits[('rmse', model)].loc[table.name].to_numpy()
        table[f'{model}_turnover_years'] = rate_fits[('turnover_years', model)].loc[table.name].to_numpy()
    for name, (median, low, high) in independent_turnover().items():
        table.loc[table.name == name, ['site_turnover_years', 'site_turnover_lo', 'site_turnover_hi']] = median, low, high
    table.to_csv(RESULTS / 'bare_fallow_pool_plus_inert.csv', index=False)

    shown = table.assign(**{key: [f'{v:.3g} [{lo:.3g}, {hi:.3g}]' for v, lo, hi in
                                  zip(table[key], table[key + '_lo'], table[key + '_hi'])]
                            for key in ['decaying_share', 'decaying_tau_years', 'turnover_years']})
    shown['site_turnover'] = [f'{m:.0f} ({lo:.0f}-{hi:.0f})' if np.isfinite(m) else '' for m, lo, hi in
                              zip(table.site_turnover_years, table.site_turnover_lo, table.site_turnover_hi)]
    print(shown[['name', 'rmse', 'lognormal_rmse', 'decaying_share', 'decaying_tau_years', 'turnover_years',
                 'tau_open_above', 'lognormal_turnover_years', 'powerlaw_turnover_years', 'site_turnover']]
          .to_string(index=False, float_format=lambda v: f'{v:.3g}'))

    implied = implied_ages(table, regions)
    implied.to_csv(RESULTS / 'bare_fallow_pool_plus_inert_radiocarbon.csv', index=False)
    print(implied.drop(columns='fm').to_string(index=False, float_format=lambda v: f'{v:.3g}'))
    compare = table.dropna(subset=['weighted_chi2_min'])
    for key in ['decaying_share', 'decaying_tau_years', 'turnover_years']:
        compare = compare.assign(**{key: [f'{lo:.3g}-{hi:.3g}' for lo, hi in zip(compare[key + '_lo'], compare[key + '_hi'])],
                                    'weighted_' + key: [f'{lo:.3g}-{hi:.3g}' for lo, hi in
                                                        zip(compare['weighted_' + key + '_lo'], compare['weighted_' + key + '_hi'])]})
    compare = compare.assign(scatter_vs_error=[np.sqrt(c / d) for c, d in zip(compare.weighted_chi2_min, compare.weighted_dof)])
    print(compare[['name', 'rmse', 'scatter_vs_error', 'weighted_chi2_min', 'weighted_dof', 'decaying_share', 'weighted_decaying_share',
                   'decaying_tau_years', 'weighted_decaying_tau_years', 'turnover_years', 'weighted_turnover_years']]
          .to_string(index=False, float_format=lambda v: f'{v:.3g}'))
    plot(table, regions, rate_fits, measured_errors)


TWO_POOLS = '#f47230'
CURVE_YEARS = np.geomspace(.7, 150, 120)


def plot(table, regions, rate_fits, measured_errors):
    """Each series with its two-pool fit (95% band over the accepted region) and its lognormal fit."""
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.8), sharex=True, sharey=True, layout='constrained')
    fits = table.set_index('name')
    bands = read_output(RESULTS / 'bare_fallow_rate_fits_bands.csv')
    for ax, series in zip(axes.flat, load_series()):
        name, row = series['name'], fits.loc[series['name']]
        fractions, taus, scales = regions[name]
        shapes = fractions[:, None] * np.exp(-CURVE_YEARS / taus[:, None]) + 1 - fractions[:, None]
        band = scales[:, None] * shapes
        ax.fill_between(CURVE_YEARS, band.min(axis=0), band.max(axis=0), color=TWO_POOLS, alpha=.2, linewidth=0)
        ax.plot(CURVE_YEARS, row.c0 * (row.decaying_share * np.exp(-CURVE_YEARS / row.decaying_tau_years)
                                       + 1 - row.decaying_share),
                color=TWO_POOLS, linewidth=2, label='decaying + inert pool (band: 95%)')
        lognormal = bands[(bands.name == name) & (bands.model == 'lognormal')]
        ax.fill_between(lognormal.years, lognormal.low, lognormal.high, color=STYLES['lognormal']['color'],
                        alpha=.15, linewidth=0)
        ax.plot(lognormal.years, lognormal.best, color=STYLES['lognormal']['color'], linewidth=1.2,
                linestyle='--', label='lognormal (band: 95%)')
        if name in measured_errors:
            ax.errorbar(series['years'][1:], series['stocks'][1:] / series['stocks'][0],
                        yerr=1.96 * measured_errors[name][1:], fmt='o', color=INK, markersize=4,
                        elinewidth=.9, capsize=2, label='measured ± 1.96 SE (where reported)', zorder=3)
        else:
            ax.plot(series['years'][1:], series['stocks'][1:] / series['stocks'][0], 'o', color=INK, markersize=4,
                    label='measured', zorder=3)
        ax.axvspan(series['years'][-1], CURVE_YEARS[-1], color=GRID, alpha=.5, linewidth=0)
        note = (f"decaying {row.decaying_share:.0%}, τ = {row.decaying_tau_years:.0f} yr\n"
                f"turnover τ/f = {row.turnover_years:.0f} yr [{row.turnover_years_lo:.0f}, {row.turnover_years_hi:.0f}]")
        if np.isfinite(row.weighted_chi2_min):
            note += (f"\nweighted by measured error: [{row.weighted_turnover_years_lo:.0f}, "
                     f"{row.weighted_turnover_years_hi:.0f}], χ² {row.weighted_chi2_min:.0f}/{row.weighted_dof:.0f}")
        ax.text(.04, .05, note, transform=ax.transAxes, fontsize=7.5, color=MUTED)
        ax.set_title(f"{name} ({series['description']})", fontsize=10, color=INK)
        ax.set_xscale('log')
        ax.set_ylim(.15, 1.08)
        ax.grid(color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncols=3, fontsize=8.5, frameon=False)
    fig.supxlabel('years since fallow start (shaded: beyond the last measurement)', fontsize=10)
    fig.supylabel('SOC stock / first measurement', fontsize=10)
    save(fig, ROOT / 'figures/experimental/bare_fallow_pool_plus_inert')


if __name__ == '__main__':
    main()
