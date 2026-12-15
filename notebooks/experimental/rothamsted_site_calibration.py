"""Predict the Rothamsted bare-fallow decline from site turnover and radiocarbon.

Run: python notebooks/experimental/rothamsted_site_calibration.py [--turnover YEARS]
Writes results/experimental/rothamsted_site_calibration_{draws,summary,times}.csv
and figures/experimental/rothamsted_site_calibration.{png,svg}; with --turnover, the central
turnover is replaced and every output name gets a _turnover<YEARS> suffix.

Both models are calibrated to the pre-fallow soil, as the bulk calibration
scripts do (03b_lognormal_calibration.fit_observation and
soil_diskin.powerlaw_calibration.fit_observation): a steady state whose
turnover time (stock / input) and fraction modern match the site values.
The calibrated age distribution then predicts the fallow, with no use of the
fallow data: carbon remaining after t years = 1 - cdfA(t), as in
bare_fallow_rate_fits.py.

Site values, both for the top 0-23 cm (0-30.7 cm of uncompacted soil):
  turnover  pre-fallow stock / grassland input. Three estimates
            (bare_fallow_grassland_inputs.csv: Highfield herbage yields
            1956-60 and 1964-66, grazed; site_measurements.csv: Park Grass
            input of Jenkinson et al. 1992). Drawn log-normally around their
            median, with the spread of the three taken as +-1 SD.
  14C       Park Grass, 0.8 km away, unmanured plots sampled in 1999 (Jenkinson,
            Poulton & Bryant 2008, Table 3): Delta14C -79 permil as measured,
            -23 after the authors' correction for coal, SE 21 permil (n = 6).
            Both are run as separate scenarios, drawn normally with that SE.
The atmosphere is data/14C_atm_annot.csv referenced to 1999, the sampling year.
Each draw is calibrated exactly; draws without an exact solution are dropped
and counted.

The data drawn with the predictions are the stocks divided by the 1959 stock,
with 95% confidence intervals from the four sub-plots that include the
uncertainty of the 1959 mean (see fallow_data).
"""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as t_dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_rate_fits import GRID, INK, MUTED, STYLES, save  # noqa: E402
from notebooks.experimental.plot_bulk_log_rate_moments import powerlaw_log_moments  # noqa: E402
from soil_diskin.continuum_models import LognormalDisKin, PowerLawDisKin  # noqa: E402
from soil_diskin.experimental.lognormal import cached_radiocarbon  # noqa: E402
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere  # noqa: E402
from soil_diskin.powerlaw_calibration import fit_observation as fit_powerlaw  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

fit_lognormal = import_module('soil_diskin.experimental.lognormal').fit_observation

RESULTS = ROOT / 'results/experimental'
DATA = ROOT / 'data/fujisaki2026'
LITERATURE = ROOT / 'data/bare_fallow_literature/site_measurements.csv'
SAMPLING_YEAR = 1999
DELTA14C_SE = 21.0  # permil, Jenkinson, Poulton & Bryant 2008, Table 3 (n = 6)
DRAWS = 500
TIMES = np.unique(np.r_[np.geomspace(.7, 70, 60), [4, 12, 19, 28, 41, 49, 55, 64]])


def atmosphere_at(year):
    """The repository's atmospheric record with ages counted back from `year`."""
    return load_atm14c(str(ROOT / 'data/14C_atm_annot.csv'), reference_year=year)


def site_observations():
    """Turnover estimates (years) and the two Park Grass radiocarbon values (fraction modern)."""
    grassland = read_output(RESULTS / 'bare_fallow_grassland_inputs.csv')
    literature = read_output(LITERATURE)
    rothamsted = literature[literature.site_name == 'rothamsted_ltbf']
    turnover = np.r_[grassland.loc[grassland.site_name == 'rothamsted_ltbf', 'turnover_prefallow_years'],
                     rothamsted.loc[rothamsted.quantity == 'turnover_years', 'value']]
    radiocarbon = rothamsted[(rothamsted.quantity == 'fraction_modern') & (rothamsted.year == str(SAMPLING_YEAR))]
    corrected = radiocarbon.derivation.str.contains('correction')
    assert len(turnover) == 3 and corrected.sum() == 1 and len(radiocarbon) == 2
    return turnover, {'coal-corrected': float(radiocarbon.value[corrected].iloc[0]),
                      'as measured': float(radiocarbon.value[~corrected].iloc[0])}


def calibrate(turnover, fm, atmosphere, lognormal_fm, powerlaw_fm):
    """Both models' parameters and fallow predictions for one (turnover, fm) draw."""
    out = dict(turnover_years=turnover, fm=fm)
    lognormal = fit_lognormal(atmosphere, lognormal_fm, turnover, fm)
    if lognormal['calibration_status'] == 'calibrated':
        model = LognormalDisKin(lognormal['mu'], lognormal['sigma'])
        out |= dict(lognormal_mu=model.mu, lognormal_sigma=model.sigma, lognormal_mean_age_years=model.A,
                    lognormal_remaining=1 - np.array([model.cdfA(t) for t in TIMES]))
    powerlaw = fit_powerlaw(powerlaw_fm, turnover, fm)
    if powerlaw['calibration_status'] == 'calibrated':
        model = PowerLawDisKin(powerlaw['t_min'], powerlaw['t_max'])
        mu, sigma = powerlaw_log_moments(model.t_min, model.t_max)
        out |= dict(powerlaw_t_min_years=model.t_min, powerlaw_t_max_years=model.t_max,
                    powerlaw_mu=float(mu), powerlaw_sigma=float(sigma), powerlaw_mean_age_years=model.A,
                    powerlaw_remaining=1 - model.cdfA(TIMES))
    return out


def fallow_data():
    """Stocks over the 1959 stock, with 95% intervals that include the 1959 stock's own uncertainty.

    The standard errors of the two means (four sub-plots each) are combined in
    relative terms. The 1959 error is shared by every ratio, so the points
    would all move together if it were known; the assumed carbon content of
    the subsoil added by the equivalent-mass correction is not included.
    """
    rows = read_output(DATA / 'soc.csv').query("site_name == 'rothamsted_ltbf'").sort_values('sampling_date')
    start = rows.soc_stock.iloc[0]
    remaining = rows.soc_stock / start
    standard_error = rows.soc_stock_sd / np.sqrt(rows.n_replicates)
    relative_error = np.hypot(standard_error / rows.soc_stock, standard_error.iloc[0] / start)
    half_width = t_dist.ppf(.975, rows.n_replicates - 1) * remaining * relative_error
    return pd.DataFrame(dict(years=rows.sampling_date - rows.sampling_date.iloc[0],
                             remaining=remaining, half_width=half_width,
                             half_width_without_1959=t_dist.ppf(.975, rows.n_replicates - 1) * standard_error / start))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--turnover', type=float,
                        help='central turnover in years, replacing the median of the site estimates; '
                             'the spread is kept; outputs get a _turnover<value> suffix')
    args = parser.parse_args(argv)
    turnover_estimates, radiocarbon = site_observations()
    centre = np.median(turnover_estimates) if args.turnover is None else args.turnover
    suffix = '' if args.turnover is None else f'_turnover{args.turnover:g}'
    log_sd = np.ptp(np.log(turnover_estimates)) / 2
    atmosphere = atmosphere_at(SAMPLING_YEAR)
    lognormal_fm, powerlaw_fm = cached_radiocarbon(atmosphere), PowerLawAtmosphere(atmosphere)
    rng = np.random.default_rng(1959)

    draws, curves = [], {}
    for scenario, fm in radiocarbon.items():
        turnover = np.r_[centre, centre * np.exp(log_sd * rng.standard_normal(DRAWS))]
        fms = np.r_[fm, fm + DELTA14C_SE / 1000 * rng.standard_normal(DRAWS)]
        results = Parallel(n_jobs=-1)(delayed(calibrate)(T, f, atmosphere, lognormal_fm, powerlaw_fm)
                                      for T, f in zip(turnover, fms))
        for model in STYLES:
            curves[scenario, model] = np.array([r[f'{model}_remaining'] for r in results
                                                if f'{model}_remaining' in r])
        draws.append(pd.DataFrame([{k: v for k, v in r.items() if not k.endswith('remaining')} for r in results])
                     .assign(scenario=scenario, draw=np.arange(len(results))))  # draw 0 is the central value
    draws = pd.concat(draws, ignore_index=True)
    draws.to_csv(RESULTS / f'rothamsted_site_calibration_draws{suffix}.csv', index=False)

    # Parameter summary: the central calibration and the 95% range over draws.
    parameters = ['mu', 'sigma', 'mean_age_years', 't_min_years', 't_max_years']
    summary = []
    for (scenario, model), group in [((s, m), draws[draws.scenario == s]) for s in radiocarbon for m in STYLES]:
        for parameter in parameters:
            column = f'{model}_{parameter}'
            if column not in group:
                continue
            values = group[column].dropna()
            summary.append(dict(scenario=scenario, model=model, parameter=parameter,
                                central=group.loc[group.draw == 0, column].iloc[0],
                                low=values.quantile(.025), high=values.quantile(.975),
                                calibrated_draws=len(values), draws=len(group)))
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / f'rothamsted_site_calibration_summary{suffix}.csv', index=False)

    data = fallow_data()
    at_samples = []
    for (scenario, model), curve in curves.items():
        for years, observed, half_width in zip(data.years[1:], data.remaining[1:], data.half_width[1:]):
            column = curve[:, np.flatnonzero(TIMES == years)[0]]
            at_samples.append(dict(scenario=scenario, model=model, years=years, observed=observed,
                                   observed_low=observed - half_width, observed_high=observed + half_width,
                                   central=column[0], low=np.quantile(column, .025), high=np.quantile(column, .975)))
    at_samples = pd.DataFrame(at_samples)
    at_samples.to_csv(RESULTS / f'rothamsted_site_calibration_times{suffix}.csv', index=False)

    print(f'turnover estimates {np.round(turnover_estimates, 1)}; centre used {centre:.1f} yr, log SD {log_sd:.2f}')
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.3g}'))
    print(at_samples.pivot_table(index=['scenario', 'years', 'observed'], columns='model',
                                 values=['central', 'low', 'high']).round(3).to_string())
    plot(data, curves, radiocarbon, centre, log_sd, suffix)


def plot(data, curves, radiocarbon, centre, log_sd, suffix=''):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True, layout='constrained')
    for ax, (scenario, fm) in zip(axes, radiocarbon.items()):
        for model, style in STYLES.items():
            curve = curves[scenario, model]
            low, high = np.quantile(curve, [.025, .975], axis=0)
            ax.fill_between(TIMES, low, high, color=style['color'], alpha=.18, linewidth=0)
            ax.plot(TIMES, curve[0], color=style['color'], linestyle=style['linestyle'], linewidth=2,
                    label=f"{style['label']} (band: 95% over site uncertainty)")
        ax.errorbar(data.years[1:], data.remaining[1:], yerr=data.half_width[1:], fmt='o', color=INK,
                    markersize=5, elinewidth=1.2, capsize=3,
                    label='bare fallow, mean of 4 sub-plots ± 95% CI (incl. 1959 stock)',
                    zorder=4)
        ax.set_title(f'Park Grass 1999 radiocarbon {scenario}: fraction modern {fm:.3f}',
                     fontsize=10.5, color=INK, loc='left')
        ax.set_xscale('log')
        ax.set_xlim(.7, 75)
        ax.set_xlabel('years since the fallow started (December 1959)', fontsize=9.5)
        ax.grid(color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylim(.3, 1.02)
    axes[0].set_ylabel('SOC stock / 1959 stock', fontsize=9.5)
    axes[0].legend(loc='lower left', fontsize=8.5, frameon=False)
    fig.suptitle(f'Rothamsted Highfield: fallow predicted from pre-fallow turnover '
                 f'({centre:.0f} years, ×/÷{np.exp(log_sd):.2f}) and radiocarbon',
                 fontsize=11.5, color=INK, x=.01, ha='left')
    save(fig, ROOT / f'figures/experimental/rothamsted_site_calibration{suffix}')


if __name__ == '__main__':
    main()
