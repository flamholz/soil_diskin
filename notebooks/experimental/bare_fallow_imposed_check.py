"""Bare-fallow decline predicted from imposed turnover and radiocarbon, against the data and the free fits (item 45).

Run: python -m notebooks.experimental.bare_fallow_imposed_check [--n-jobs 8] [--balesdent DIR] [--wave1 CSV]
     [--summary-only]
Decision note: docs/decisions/0003-bare-fallow-imposed-AT-check.md (wave 2).

Reads the series of bare_fallow_log_time.py; the turnover T and fraction modern Fm of each source from
bare_fallow_fl_collapse.sources_of_t_and_fm (with the site ranges of bare_fallow_prediction_tests.estimates);
the free fits of bare_fallow_rate_fits.py (TABLE, BANDS); the posterior draws of
bare_fallow_grassland_ensembles.py for both priors; the radiocarbon measured before 1958 in
data/bare_fallow_literature/site_measurements.csv; with --balesdent, the 101-site predictions in
DIR/04_model_predictions/{lognormal,power_law}_model_predictions.csv.
Writes results/experimental/bare_fallow_imposed_check_{series,pooled,factors,posterior,radiocarbon,balesdent,
regime}.csv (balesdent.csv only with --balesdent; without it an older one is left as it was, and nothing reads
it) and one figure per series, figures/experimental/bare_fallow_imposed_check_<series>.{png,svg}; then eight
summary figures from the saved tables, figures/experimental/bare_fallow_imposed_check_summary_{rmse,slopes,
level,inputs,regime,grassland,slope_range,slope_scatter}.{png,svg} (--summary-only redraws only these): the RMSE per series against
Balesdent's (read from DIR's predictions, and drawn only with --balesdent); the predicted against the observed
log-time slope; the pooled RMSE before and after the shift and the slope; the measured (T, A) against each free fit's
95% ellipse of posterior draws; and where the slopes are taken (the sampling window, the OLS lines over it,
and the imposed curves' local slope with their uniform regime); and the four grassland-prior series, data
against the predicted curves, with the residual, data minus prediction, at each date; and per series, the range
of the observed slope (± 2 SE) drawn on the data as a fan of lines through its centre, with the predicted slopes
shifted onto that centre; and the observed against the predicted slope, one point per series and source, a row
per prior use and a column per model. Figures call the source
'products' 'indirect estimates of NPP and radiocarbon' (SOURCE_LABELS); the tables keep 'products'.

A side test at Versailles and Grignon (RAINFALL): T from rainfall-based plant growth (item 47) with products
Fm, as rows of series.csv, posterior.csv and radiocarbon.csv and a curve on their figures, outside the pooled
tables.

Imposed model: each model calibrated to a (T, Fm) pair with the calibration of the Balesdent sites
(lognormal: soil_diskin.experimental.lognormal.fit_observation; power law with alpha = 1:
soil_diskin.powerlaw_calibration.fit_observation), Fm being the steady-state fraction modern in the
radiocarbon's sampling year (2000 for products and site data) under data/14C_atm_annot.csv. The
remaining stock is C(t)/C(0) = 1 - cdfA(t), with no free parameter. Sources: products (MODIS NPP turnover,
Shi et al. 2020 Fm), site data (site values where there are any, products otherwise) and early radiocarbon
(source label 'pre-bomb': products T, or the site T, with a radiocarbon measurement from before 1958 and the
atmosphere counted back from its year, rounded to a whole year since the record is annual; a span of years
by its middle). Figures call an early sample pre-bomb only before RISE_YEAR.

Per series, model and source (series.csv), over the sampling times after year zero:
  rmse                   about the imposed curve
  rmse_after_shift       after one additive shift (the mean residual) is removed
  rmse_after_scale       after one least-squares factor on the curve (a fitted starting stock)
  rmse_after_shift_and_slope  after the shift and the residual's projection on centred log10(years)
  free_rmse_anchored     a diagnostic, not a fit: the free-fit shape reset to 1 without refitting (its fitted C0
                         dropped, the rest of its parameters kept), at the same times
  obs_slope, _se         OLS slope of the data against log10(years), and its standard error
  obs_slope_wls, _se     the same weighted by 1/SE^2 of each mean (SD / sqrt(n) / first stock), where every
                         date reports a spread; the first stock's own error is left out
  imposed_slope          OLS slope of the imposed curve at the same times
  imposed_slope_lo, _hi  its range over a 3 x 3 grid of (T, Fm) spanning their uncertainty: site values,
                         their range (Fm: the 95% intervals of bare_fallow_prediction_tests); products,
                         T x/÷ PRODUCT_T_FACTOR and Fm ± PRODUCT_FM_HALF_WIDTH (my choice: no stated error);
                         grid points the calibration cannot reach are counted in n_uncalibrated
The free fit (rate_fits) is checked here: its saved parameters and C0 must give back its saved rmse, which
is sqrt(SSE / (n - 3)) over all n dates (the residual standard error); free_rmse is sqrt(SSE / n).

factors.csv: how far T or A must move, as a factor, for the imposed curve to fit the data best: the factor
on T with A held, and on A with T held (lognormal and power law alike: the shape fixes A/T, the time scale
both), each with the RMSE it reaches; and the free fit's T and A over the imposed ones.

posterior.csv: whether the imposed (T, A) and (T, Fm) lie inside each free fit's 95% region: the squared
Mahalanobis distance from the posterior draws' mean in (log10 T, log10 A) and in (log10 T, Fm), against the
chi-square(2) 95% quantile (the ellipse of bare_fallow_grassland_ensembles.py), and the percentile of the
imposed T, A and Fm among the draws.

radiocarbon.csv: for every Fm used, the positive conventional radiocarbon age BP, -8033 ln F14C with
F14C = Fm exp((year - 1950) / 8267) (Stuiver and Polach 1977), given only where F14C < 1 (the age is positive);
beside it the project's A_r = -8267 ln Fm (notebooks/04_export_calibration_results.py), which is not the same
quantity, and the imposed models' mean age A. Ages from samples of 1958 or later are marked post-bomb, since
bomb carbon makes them too young; 'pre-bomb' here means before the rise in this atmospheric series (it steps
up in 1958), which alone does not rule out a bomb contribution to a 1956 or 1957 sample.

pooled.csv: per group (grassland-prior, arable-prior, all nine series), model and source: RMSE with series
weighted equally (the headline) and with points weighted equally; after the shift and after the factor;
the share of the mean square left after the shift that the slope explains (1 - after slope / after shift,
mean squares averaged over series equally); counts of slopes shallower than observed and of gaps beyond 2 SE
of the observed slope, and beyond both the 2 SE and the imposed range, each by either sign and in the
direction 'observed steeper than imposed'. balesdent.csv sets the Balesdent RMSE (all 101 bulk sites, and those labelled
for at most the longest fallow) beside the fallow RMSE (all times, and times no shorter than the shortest
Balesdent labelling of the 5% quantile).

regime.csv, a side check that changes no headline number: the slopes of series.csv are OLS slopes over every
sampling time after year zero (the window). Per series, model and source (site data where it differs from
products), the imposed curve's local slope d(C/C0)/d log10(t) = -ln(10) t pA(t), its steepest value, and its
uniform regime: the run of years around the steepest value where the local slope stays within 10% of it
(REGIME_FRACTION, Lead's choice; 20% beside it), on a grid 0.005 decades apart; where the window lies against
it; and where at least three dates fall inside it, the observed and imposed OLS slopes over those dates only.
"""

import argparse
from functools import cache
from importlib import import_module
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib import patheffects, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, linregress

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_fl_collapse import sources_of_t_and_fm  # noqa: E402
from notebooks.experimental.bare_fallow_grassland_ensembles import (  # noqa: E402
    AGE_LIMITS, LEVEL, PRIORS, TURNOVER_LIMITS, draws_table, ellipse, mean_age, plain_log_ticks)
from notebooks.experimental.bare_fallow_log_time import load_series  # noqa: E402
from notebooks.experimental.bare_fallow_prediction_tests import estimates  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import (  # noqa: E402
    BANDS, GRID, INK, MUTED, SEARCH, STYLES, TABLE, save)
from soil_diskin.continuum_models import LognormalDisKin, PowerLawDisKin  # noqa: E402
from soil_diskin.experimental.lognormal import cached_radiocarbon, fit_observation as fit_lognormal  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output  # noqa: E402
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere, fit_observation as fit_powerlaw  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402

RESULTS = ROOT / 'results/experimental'
LITERATURE = ROOT / 'data/bare_fallow_literature/site_measurements.csv'
ATMOSPHERE_CSV = str(ROOT / 'data/14C_atm_annot.csv')
MODELS = ('lognormal', 'powerlaw')
SOURCES = ('products', 'site data')
GROUPS = {'grassland': 'grassland-prior', 'arable': 'arable-prior', 'all': 'all nine'}
PRODUCT_T_FACTOR, PRODUCT_FM_HALF_WIDTH = 2., .05
PRE_BOMB_BEFORE = 1958.
# The atmospheric radiocarbon rise began in 1955 (Hua et al. 2022, doi:10.1017/RDC.2021.95): an early sample
# from before then is pre-bomb; one from 1955 to 1957 is only before the rise in this atmospheric series.
RISE_YEAR = 1955.
# The early measurement each site's headline uses; the others are kept as variants.
PRE_BOMB_HEADLINE = {'rothamsted_ltbf': "authors' correction for coal",
                     'askov_ltbf': 'B3 bare fallow',
                     'bad_lauchstadt_ltbf': 'treatment 5'}
LIBBY_MEAN_LIFE, MEAN_LIFE = 8033., 8267.
# A third turnover at the two French grassland sites without a site input (item 47): rainfall-based plant
# growth, Mg C/ha/yr, from Farina et al. (2021, Global Change Biology, doi:10.1111/gcb.15441), Table 2,
# recomputed with Del Grosso's non-tree equation from the table's 608 and 584 mm/yr because the table's unit
# heading is off by a factor of 100. All growth is taken to enter the sampled layer: an upper bound on the
# input, so T = first fallow stock (the stock the products' T divides) / input is a lower bound. A side test,
# like the early radiocarbon: it is not in the pooled tables.
RAINFALL = 'rainfall T, products Fm'
RAINFALL_INPUT_T_HA_YR = {'Versailles': 2.21, 'Grignon': 2.12}
SCAN = np.log(1e3)  # factors are searched within 1000-fold either way


# ---------------------------------------------------------------- models

@cache
def radiocarbon_tools(year):
    """Atmosphere counted back from `year`, with each calibration's evaluator."""
    atmosphere = load_atm14c(ATMOSPHERE_CSV, reference_year=year)
    return atmosphere, cached_radiocarbon(atmosphere), PowerLawAtmosphere(atmosphere)


def calibrate(model_name, turnover, fm, year=2000.):
    """The model matching T and Fm in `year`, or the calibration status when there is no exact match."""
    atmosphere, lognormal_fm, powerlaw_fm = radiocarbon_tools(float(year))
    if model_name == 'powerlaw':
        fit = fit_powerlaw(powerlaw_fm, turnover, fm)
        model = PowerLawDisKin(fit['t_min'], fit['t_max']) if fit['calibration_status'] == 'calibrated' else None
    else:
        fit = fit_lognormal(atmosphere, lognormal_fm, turnover, fm)
        model = LognormalDisKin(fit['mu'], fit['sigma']) if fit['calibration_status'] == 'calibrated' else None
    return model, fit['calibration_status']


def free_model(model_name, row):
    """The free fit's best model from its saved parameters."""
    if model_name == 'powerlaw':
        return PowerLawDisKin(row.t_min_years, row.t_max_years)
    return LognormalDisKin(row.mu, row.sigma)


def survival(model, years):
    return 1 - np.asarray(model.cdfA(np.asarray(years, dtype=float)), dtype=float)


def with_t_and_a(model_name, turnover, age):
    """The model of this family with turnover T and mean age A, or None outside its domain."""
    spec = SEARCH[model_name]
    build, low, high = spec['build'], spec['lower'][1], spec['upper'][1]

    def log_ratio(shape):
        unit = build(0., shape)
        return np.log(unit.A / unit.T)

    target = np.log(age / turnover)
    ends = log_ratio(low), log_ratio(high)
    if not ends[0] <= target <= ends[1]:
        return None
    shape = brentq(lambda s: log_ratio(s) - target, low, high, xtol=1e-12)
    shift = np.log(turnover / build(0., shape).T)
    # Lognormal: the first coordinate is the mean ln k, so times scale by exp(-change);
    # power law: it is ln t_min, so times scale by exp(change).
    return build(-shift if model_name == 'lognormal' else shift, shape)


def slope(years, values):
    fit = linregress(np.log10(years), values)
    return fit.slope, fit.stderr


def weighted_slope(years, values, errors):
    if not (np.isfinite(errors).all() and (errors > 0).all()):
        return np.nan, np.nan
    design = np.column_stack([np.ones_like(years), np.log10(years)])
    weights = 1 / errors**2
    covariance = np.linalg.inv(design.T @ (design * weights[:, None]))
    coefficients = covariance @ design.T @ (weights * values)
    return coefficients[1], np.sqrt(covariance[1, 1])


# ---------------------------------------------------------------- the imposed curve's uniform-slope regime

REGIME_FRACTION = .1  # Lead's choice: the span where the local slope stays within 10% of its steepest value
REGIME_FRACTION_WIDE = .2  # reported beside it, to show how much the span moves
REGIME_GRID = np.geomspace(1e-2, 1e7, 1801)  # 0.005 decades apart
MIN_REGIME_DATES = 3


def local_slope(model, years):
    """The imposed curve's local slope, d(C/C0)/d log10(t) = -ln(10) t pA(t), from the model's age density."""
    years = np.asarray(years, dtype=float)
    return -np.log(10) * years * np.asarray(model.pA(years), dtype=float)


def uniform_regime(years, local, fraction=REGIME_FRACTION):
    """First and last of `years` in the run around the steepest local slope that stays within `fraction` of it.

    local: the local slope at each of `years` (negative for a decline), on a grid fine enough to resolve the run.
    """
    steepest = int(np.argmin(local))
    inside = local <= (1 - fraction) * local[steepest]
    low = high = steepest
    while low > 0 and inside[low - 1]:
        low -= 1
    while high < len(local) - 1 and inside[high + 1]:
        high += 1
    return years[low], years[high]


def regime_slopes(t, observed, imposed, span, minimum=MIN_REGIME_DATES):
    """OLS slopes against log10(t) of the observed and imposed values over the dates inside `span`.

    Returns the dates kept (a mask), the observed slope and its SE, and the imposed slope; the slopes are nan when
    fewer than `minimum` dates fall inside.
    """
    keep = (t >= span[0]) & (t <= span[1])
    if keep.sum() < minimum:
        return keep, np.nan, np.nan, np.nan
    observed_slope, observed_se = slope(t[keep], observed[keep])
    return keep, observed_slope, observed_se, slope(t[keep], imposed[keep])[0]


def window_position(window, span):
    """Where the sampling window (first, last date) lies against the uniform regime (first, last year)."""
    (first, last), (low, high) = window, span
    if last < low:
        return 'before'
    if first > high:
        return 'after'
    if first >= low and last <= high:
        return 'inside'
    if first < low and last > high:
        return 'across both bends'
    return 'across the early bend' if first < low else 'across the late bend'


def model_parameters(model):
    """The imposed model's parameters, under the free-fit table's names, so free_model() rebuilds it."""
    if isinstance(model, PowerLawDisKin):
        return dict(mu=np.nan, sigma=np.nan, t_min_years=float(model.t_min), t_max_years=float(model.t_max))
    return dict(mu=float(model.mu), sigma=float(model.sigma), t_min_years=np.nan, t_max_years=np.nan)


def regime_table(table, data):
    """Side check: per series, model and source (site data where it differs), the imposed curve's uniform regime
    at 10% and 20%, where the sampling window lies against it, and both slopes over the dates inside it."""
    rows = []
    for row in table[table.calibration_status.eq('calibrated')].itertuples():
        if row.source == 'site data' and row.used == 'products':
            continue
        series = data[row.name]
        t, ratio = series['t'], series['ratio']
        local = local_slope(row.imposed, REGIME_GRID)
        out = dict(name=row.name, group=row.group, model=row.model, source=row.source, n=len(t),
                   window_first=t.min(), window_last=t.max(), steepest_years=REGIME_GRID[np.argmin(local)],
                   steepest_local_slope=local.min(),
                   local_slope_window_first=local_slope(row.imposed, t.min()),
                   local_slope_window_last=local_slope(row.imposed, t.max()),
                   obs_slope=row.obs_slope, obs_slope_se=row.obs_slope_se, imposed_slope=row.imposed_slope)
        for fraction, tag in [(REGIME_FRACTION, '10'), (REGIME_FRACTION_WIDE, '20')]:
            span = uniform_regime(REGIME_GRID, local, fraction)
            keep, observed, observed_se, imposed = regime_slopes(t, ratio, survival(row.imposed, t), span)
            out |= {f'regime_first_{tag}': span[0], f'regime_last_{tag}': span[1],
                    f'regime_at_grid_edge_{tag}': bool(span[0] <= REGIME_GRID[0] or span[1] >= REGIME_GRID[-1]),
                    f'window_position_{tag}': window_position((t.min(), t.max()), span),
                    f'n_in_regime_{tag}': int(keep.sum()), f'dates_in_regime_{tag}': ' '.join(f'{v:g}' for v in t[keep]),
                    f'obs_slope_regime_{tag}': observed, f'obs_slope_regime_se_{tag}': observed_se,
                    f'imposed_slope_regime_{tag}': imposed, f'slope_gap_regime_{tag}': observed - imposed}
        rows.append(out | model_parameters(row.imposed))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- inputs

def series_data():
    """Per series: positive times, stock / first stock, its SE, year zero included separately."""
    out = {}
    for series in load_series():
        first = series['stocks'][0]
        out[series['name']] = dict(
            series, group=series['previous_lu'], all_years=series['years'], all_ratio=series['stocks'] / first,
            t=series['years'][1:], ratio=series['stocks'][1:] / first, se=series['stock_errors'][1:] / first)
    return out


def input_bands():
    """Per source, per series: T and Fm with their (low, high) uncertainty."""
    sources = sources_of_t_and_fm()
    est = estimates()
    site = est[est.estimate.str.startswith('site')].set_index(['name', 'quantity'])
    bands = {}
    for source in SOURCES:
        table = sources[source]
        for name, row in table.iterrows():
            band = {}
            for key, value in [('turnover_years', row.turnover_years), ('fm', row.fm)]:
                if source == 'site data' and (name, key) in site.index:
                    low, high = site.loc[(name, key), ['low', 'high']]
                elif key == 'turnover_years':
                    low, high = value / PRODUCT_T_FACTOR, value * PRODUCT_T_FACTOR
                else:
                    low, high = value - PRODUCT_FM_HALF_WIDTH, value + PRODUCT_FM_HALF_WIDTH
                band[key] = (value, low, high)
            bands[(source, name)] = dict(band, used=row.note, year=2000.)
    return bands


def pre_bomb_inputs(data, bands):
    """Radiocarbon measured before 1958 (source 'pre-bomb'), each with the products T and the site T of its series."""
    literature = read_output(LITERATURE)
    rows = literature[literature.quantity == 'fraction_modern'].copy()
    rows['year_mid'] = rows.year.astype(str).map(lambda y: np.mean([float(v) for v in y.split('-')]))
    rows = rows[rows.year_mid < PRE_BOMB_BEFORE]
    out = []
    for name, series in data.items():
        for measurement in rows[rows.site_name == series['site_name']].itertuples():
            headline = PRE_BOMB_HEADLINE[series['site_name']] in f'{measurement.plot} {measurement.derivation}'
            for t_source in SOURCES:
                turnover = bands[(t_source, name)]['turnover_years'][0]
                out.append(dict(name=name, source=f'pre-bomb, {t_source} T', headline=headline,
                                turnover_years=turnover, fm=measurement.value, year=float(round(measurement.year_mid)),
                                used=f'{measurement.plot}; {measurement.derivation}'))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- per series

def series_metrics(series, model_name, source, turnover, fm, year, band, free_row):
    t, ratio, se = series['t'], series['ratio'], series['se']
    model, status = calibrate(model_name, turnover, fm, year)
    row = dict(name=series['name'], group=series['group'], model=model_name, source=source,
               turnover_years=turnover, fm=fm, fm_year=year, calibration_status=status, n=len(t))
    observed, observed_se = slope(t, ratio)
    weighted, weighted_se = weighted_slope(t, ratio, se)
    row |= dict(obs_slope=observed, obs_slope_se=observed_se, obs_slope_wls=weighted, obs_slope_wls_se=weighted_se)
    free_curve = survival(free_model(model_name, free_row), t)
    free_residual = ratio - free_curve
    row |= dict(free_rmse_anchored=np.sqrt(np.mean(free_residual**2)), free_mean_residual=free_residual.mean(),
                free_rmse_anchored_after_shift=free_residual.std(), free_slope_anchored=slope(t, free_curve)[0],
                free_slope=slope(t, free_row.scale * free_curve)[0])
    if model is None:
        return row
    curve = survival(model, t)
    residual = ratio - curve
    factor = curve @ ratio / (curve @ curve)
    log_t = np.log10(t) - np.log10(t).mean()
    centred = residual - residual.mean()
    after_slope = centred - (log_t @ centred) / (log_t @ log_t) * log_t
    row |= dict(mean_age_years=float(model.A), rmse=np.sqrt(np.mean(residual**2)), mean_residual=residual.mean(),
                rmse_after_shift=residual.std(), rmse_after_shift_and_slope=np.sqrt(np.mean(after_slope**2)),
                level_factor=factor,
                rmse_after_scale=np.sqrt(np.mean((ratio - factor * curve)**2)),
                imposed_slope=slope(t, curve)[0])
    if band is not None:
        slopes, failed = [], 0
        for turnover_k in np.geomspace(band['turnover_years'][1], band['turnover_years'][2], 3):
            for fm_k in np.linspace(band['fm'][1], band['fm'][2], 3):
                corner, _ = calibrate(model_name, turnover_k, fm_k, year)
                if corner is None:
                    failed += 1
                else:
                    slopes.append(slope(t, survival(corner, t))[0])
        row |= dict(imposed_slope_lo=min(slopes, default=np.nan), imposed_slope_hi=max(slopes, default=np.nan),
                    n_uncalibrated=failed)
    row['imposed'] = model
    return row


def factor_scan(series, model_name, turnover, age, which):
    """Best factor on T (A held) or on A (T held), by RMSE about the data; returns factor, RMSE, at bound."""
    t, ratio = series['t'], series['ratio']

    def rmse(log_factor):
        f = np.exp(log_factor)
        model = with_t_and_a(model_name, turnover * f, age) if which == 'T' else \
            with_t_and_a(model_name, turnover, age * f)
        return np.inf if model is None else np.sqrt(np.mean((ratio - survival(model, t))**2))

    grid = np.linspace(-SCAN, SCAN, 81)
    values = np.array([rmse(g) for g in grid])
    i = int(np.argmin(values))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best = minimize_scalar(rmse, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-4))
    log_factor, value = (best.x, best.fun) if best.fun <= values[i] else (grid[i], values[i])
    return np.exp(log_factor), value, bool(abs(log_factor) > SCAN - 2 * (grid[1] - grid[0]))


def factors(series, row, free_row):
    if row.get('imposed') is None:
        return None
    model = row['imposed']
    out = dict(name=row['name'], group=row['group'], model=row['model'], source=row['source'],
               imposed_turnover_years=float(model.T), imposed_mean_age_years=float(model.A), rmse=row['rmse'],
               free_turnover_over_imposed=free_row.turnover_years / float(model.T),
               free_mean_age_over_imposed=free_row.mean_age_years / float(model.A),
               free_rmse_anchored=row['free_rmse_anchored'])
    for which in ['T', 'A']:
        factor, value, at_bound = factor_scan(series, row['model'], float(model.T), float(model.A), which)
        out |= {f'{which}_factor': factor, f'rmse_best_{which}': value, f'{which}_factor_at_bound': at_bound}
    return out


# ---------------------------------------------------------------- pooled tables

def pooled(table):
    rows = []
    for group, label in GROUPS.items():
        part = table if group == 'all' else table[table.group == group]
        for (model_name, source), g in part.groupby(['model', 'source'], sort=False):
            g = g.dropna(subset=['rmse'])
            gap = g.obs_slope - g.imposed_slope
            beyond = gap.abs() > 2 * g.obs_slope_se
            steeper_outside = g.obs_slope + 2 * g.obs_slope_se < g.imposed_slope_lo
            outside = steeper_outside | (g.obs_slope - 2 * g.obs_slope_se > g.imposed_slope_hi)
            after_shift, after_slope = np.mean(g.rmse_after_shift**2), np.mean(g.rmse_after_shift_and_slope**2)
            rows.append(dict(
                group=label, model=model_name, source=source, n_series=len(g), n_points=g.n.sum(),
                rmse_series=np.sqrt(np.mean(g.rmse**2)), rmse_points=np.sqrt(np.sum(g.rmse**2 * g.n) / g.n.sum()),
                rmse_after_shift=np.sqrt(after_shift), rmse_after_shift_and_slope=np.sqrt(after_slope),
                slope_share_after_shift=1 - after_slope / after_shift,
                rmse_after_scale=np.sqrt(np.mean(g.rmse_after_scale**2)),
                free_rmse_anchored=np.sqrt(np.mean(g.free_rmse_anchored**2)),
                n_shallower=int((gap < 0).sum()), n_gap_beyond_2se=int(beyond.sum()),
                n_gap_beyond_2se_and_range=int(outside.sum()),
                n_steeper_beyond_2se=int((gap < -2 * g.obs_slope_se).sum()),
                n_steeper_beyond_2se_and_range=int(steeper_outside.sum()), median_gap=gap.median(),
                median_obs_slope=g.obs_slope.median(), median_imposed_slope=g.imposed_slope.median(),
                n_mean_residual_positive=int((g.mean_residual > 0).sum())))
    return pd.DataFrame(rows)


BALESDENT_FILES = {'lognormal': 'lognormal', 'powerlaw': 'power_law'}


def balesdent_sites(directory, model_name):
    """The 101-site predictions of a pipeline results folder, and their error in F_new."""
    sites = read_output(Path(directory) / f'04_model_predictions/{BALESDENT_FILES[model_name]}_model_predictions.csv')
    return sites, sites.total_fnew - sites.predicted_fnew


def balesdent_reference(directory):
    """Balesdent's all-site RMSE per model, from the folder given; None without one.

    Read from the predictions, never from a saved balesdent.csv, which a run without --balesdent leaves as it was.
    """
    if directory is None:
        return None
    return {model_name: float(np.sqrt(np.mean(balesdent_sites(directory, model_name)[1]**2)))
            for model_name in BALESDENT_FILES}


def balesdent(table, data, directory):
    if directory is None:
        return None
    longest = max(s['t'].max() for s in data.values())
    rows = []
    for model_name in BALESDENT_FILES:
        sites, error = balesdent_sites(directory, model_name)
        short = sites.Duration_labeling <= longest
        shortest = sites.Duration_labeling.quantile(.05)
        rows.append(dict(model=model_name, source='Balesdent, all sites', n=len(sites),
                         rmse=np.sqrt(np.mean(error**2)), mean_error=error.mean()))
        rows.append(dict(model=model_name, source=f'Balesdent, labelled <= {longest:g} years', n=int(short.sum()),
                         rmse=np.sqrt(np.mean(error[short]**2)), mean_error=error[short].mean()))
        for source in SOURCES:
            for group, label in GROUPS.items():
                part = table[(table.model == model_name) & (table.source == source)]
                if group != 'all':
                    part = part[part.group == group]
                errors = []
                for row in part.itertuples():
                    series = data[row.name]
                    keep = series['t'] >= shortest
                    errors.append((series['ratio'] - survival(row.imposed, series['t']))[keep])
                rows.append(dict(model=model_name, source=f'fallow {label}, {source}, t >= {shortest:g} years',
                                 n=sum(len(e) for e in errors),
                                 rmse=np.sqrt(np.mean([np.mean(e**2) for e in errors if len(e)])),
                                 mean_error=np.mean([e.mean() for e in errors if len(e)])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- posterior and radiocarbon

def posterior(table, draws):
    rows = []
    for row in table.itertuples():
        if row.calibration_status != 'calibrated':
            continue
        site = draws[(draws.name == row.name) & (draws.model == row.model)]
        if site.empty:
            continue
        log_t, log_a = np.log10(site.turnover_years), np.log10(site.mean_age_years)
        point_t, point_a = np.log10(row.turnover_years), np.log10(row.mean_age_years)
        out = dict(name=row.name, group=row.group, model=row.model, source=row.source, n_draws=len(site),
                   turnover_years=row.turnover_years, mean_age_years=row.mean_age_years, fm=row.fm)
        for label, (x, y, px, py) in {'TA': (log_t, log_a, point_t, point_a),
                                      'TFm': (log_t, site.fm, point_t, row.fm)}.items():
            centred = np.array([px - x.mean(), py - y.mean()])
            distance = centred @ np.linalg.inv(np.cov(x, y)) @ centred
            out |= {f'mahalanobis2_{label}': distance, f'inside_95_{label}': distance <= chi2.ppf(.95, 2)}
        out |= dict(turnover_percentile=100 * np.mean(site.turnover_years < row.turnover_years),
                    mean_age_percentile=100 * np.mean(site.mean_age_years < row.mean_age_years),
                    fm_percentile=100 * np.mean(site.fm < row.fm),
                    draws_turnover_q025=site.turnover_years.quantile(.025),
                    draws_turnover_q975=site.turnover_years.quantile(.975),
                    draws_mean_age_q025=site.mean_age_years.quantile(.025),
                    draws_mean_age_q975=site.mean_age_years.quantile(.975))
        rows.append(out)
    return pd.DataFrame(rows)


def radiocarbon_ages(table, fits):
    rows = []
    for (name, source), g in table.groupby(['name', 'source'], sort=False):
        first = g.iloc[0]
        f14c = first.fm * np.exp((first.fm_year - 1950) / MEAN_LIFE)
        age = -LIBBY_MEAN_LIFE * np.log(f14c) if f14c < 1 else np.nan  # positive conventional ages BP only
        by_model = g.set_index('model')
        rows.append(dict(name=name, group=first.group, source=source, fm=first.fm, fm_year=first.fm_year,
                         f14c=f14c, radiocarbon_age_years=age, a_r_years=-MEAN_LIFE * np.log(first.fm), post_bomb=first.fm_year >= PRE_BOMB_BEFORE,
                         **{f'mean_age_{m}': by_model.mean_age_years.get(m, np.nan) for m in MODELS},
                         **{f'free_mean_age_{m}': fits.loc[(m, name), 'mean_age_years'] for m in MODELS}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def early_label(year):
    return 'pre-bomb' if year < RISE_YEAR else 'before the rise in this atmospheric series'


COLORS = {'products': '#257de0', 'site data': '#d33836', 'pre-bomb': '#22884c', 'free fit': '#4d4d4d',
          RAINFALL: '#8e44ad'}
DASHES = {'lognormal': '-', 'powerlaw': '--'}
# What figures call each input source. 'products' takes T and Fm from indirect estimates of NPP (MODIS) and
# radiocarbon (a global map): Yinon, 2026-12-18. The saved tables keep the source values. SHORT_SOURCE_LABELS is
# the same name for the legends with the least room.
SOURCE_LABELS = {'products': 'indirect estimates of NPP and radiocarbon', 'site data': 'site data',
                 RAINFALL: 'rainfall T, Fm from the indirect radiocarbon estimate'}
SHORT_SOURCE_LABELS = SOURCE_LABELS | {'products': 'indirect NPP and radiocarbon estimates'}


def figure(series, table, bands_table):
    name = series['name']
    fig, ax = plt.subplots(figsize=(6.4, 5.8), layout='constrained')
    last = series['t'].max()
    span = np.geomspace(min(1., series['t'].min()), last * 1.15, 80)
    ax.errorbar(series['t'], series['ratio'], yerr=np.nan_to_num(1.96 * series['se']), fmt='o', color=INK,
                markersize=4, elinewidth=1, capsize=0, zorder=5, label='measured (± 1.96 SE)')
    rows = table[(table.name == name) & table.calibration_status.eq('calibrated')]
    for model_name in MODELS:
        for source, color in [('products', COLORS['products']), ('site data', COLORS['site data'])]:
            row = rows[(rows.model == model_name) & (rows.source == source)]
            if row.empty or (source == 'site data' and row.iloc[0].used == 'products'):
                continue
            row = row.iloc[0]
            ax.plot(span, survival(row.imposed, span), color=color, linestyle=DASHES[model_name], linewidth=1.6,
                    label=f'{model_name}, {SOURCE_LABELS[source]} (T {row.turnover_years:.3g} y, Fm {row.fm:.3f}): '
                          f'RMSE {row.rmse:.3f}')
        pre = rows[(rows.model == model_name) & rows.source.str.startswith('pre-bomb, products') & rows.headline]
        if not pre.empty:
            row = pre.iloc[0]
            ax.plot(span, survival(row.imposed, span), color=COLORS['pre-bomb'], linestyle=DASHES[model_name],
                    linewidth=1.4, label=f'{model_name}, {row.fm_year:.0f} radiocarbon, {early_label(row.fm_year)} '
                                         f'(T from the indirect NPP estimate, Fm {row.fm:.3f}): RMSE {row.rmse:.3f}')
        rain = rows[(rows.model == model_name) & (rows.source == RAINFALL)]
        if not rain.empty:
            row = rain.iloc[0]
            ax.plot(span, survival(row.imposed, span), color=COLORS[RAINFALL], linestyle=DASHES[model_name],
                    linewidth=1.4, label=f'{model_name}, rainfall T {row.turnover_years:.3g} y, '
                                         f'indirect radiocarbon Fm {row.fm:.3f}: RMSE {row.rmse:.3f}')
        curve = bands_table[(bands_table.name == name) & (bands_table.model == model_name)]
        curve = curve[curve.years <= last * 1.15]
        free = rows[rows.model == model_name].iloc[0] if len(rows[rows.model == model_name]) else None
        ax.plot(curve.years, curve.best, color=COLORS['free fit'], linestyle=DASHES[model_name], linewidth=1.2,
                label=f'{model_name}, free fit' + (f': RMSE {free.free_rmse:.3f}' if free is not None else ''))
    ax.set(xscale='log', xlabel='years since fallow start', ylabel='SOC stock / first measurement',
           xlim=(span[0], span[-1]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_title(f"{name} ({series['description']}), {len(series['t'])} dates after the start", fontsize=10,
                 color=INK, loc='left')
    ax.grid(color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    # Below the axes: the early-radiocarbon labels are long enough to cover the data inside them.
    ax.legend(fontsize=6.6, frameon=False, loc='upper left', bbox_to_anchor=(0, -0.14))
    save(fig, ROOT / f"figures/experimental/bare_fallow_imposed_check_{name.lower().replace(' ', '_')}")
    plt.close(fig)


# ---------------------------------------------------------------- summary figures

MARKERS = {'lognormal': 'o', 'powerlaw': '^'}
MODEL_LABELS = {'lognormal': 'lognormal', 'powerlaw': 'power law'}


def saved(key):
    return read_output(RESULTS / f'bare_fallow_imposed_check_{key}.csv')


def tidy(ax):
    ax.grid(color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8)


def own_site_data(rows):
    """Site-data rows that differ from products (a site value for T or Fm)."""
    return rows[(rows.source == 'site data') & (rows.used != 'products')]


KEY_SIZE = 10.5  # legend and label type of the three main summary figures, readable at phone width


def key_handles():
    """Legend entries shared by the RMSE and slopes figures: marker shape = model (shapes), filled = indirect
    estimates and open = site data (sources)."""
    shapes = [Line2D([], [], linestyle='none', marker=MARKERS[m], markersize=8, color=MUTED, label=MODEL_LABELS[m])
              for m in MODELS]
    sources = [Patch(facecolor=COLORS['products'], edgecolor=COLORS['products'],
                     label=f"filled: {SHORT_SOURCE_LABELS['products']}"),
               Patch(facecolor='white', edgecolor=COLORS['site data'], linewidth=1.5,
                     label=f"open: {SOURCE_LABELS['site data']}")]
    return shapes, sources


def draw_source_marks(ax, x, y, model_name, source, size=52, zorder=3):
    filled = source == 'products'
    ax.scatter(x, y, marker=MARKERS[model_name], s=size, color=COLORS[source] if filled else 'white',
               edgecolor=COLORS[source], linewidth=1.4, zorder=zorder)


def summary_rmse(series_table, reference, names):
    """(a) RMSE per series, grouped by prior use, with Balesdent's RMSE as reference lines.

    reference: Balesdent's all-site RMSE per model (balesdent_reference), or None to draw no reference lines.
    """
    fig, ax = plt.subplots(figsize=(7, 4.8), layout='constrained')
    position = {name: i + (i >= 4) * .8 for i, name in enumerate(names)}
    offsets = {('lognormal', 'products'): -.24, ('lognormal', 'site data'): -.08,
               ('powerlaw', 'products'): .08, ('powerlaw', 'site data'): .24}
    for (model_name, source), offset in offsets.items():
        rows = series_table[(series_table.model == model_name) & (series_table.source == source)]
        if source == 'site data':
            rows = own_site_data(rows)
        draw_source_marks(ax, [position[n] + offset for n in rows.name], rows.rmse, model_name, source)
    shapes, sources = key_handles()
    if reference is None:
        lines = [Line2D([], [], linestyle='none', label='no Balesdent reference (run without --balesdent)')]
    else:
        lines = [ax.axhline(reference[m], color=MUTED, linestyle=DASHES[m], linewidth=1.4,
                            label=f'Balesdent 101 sites, {MODEL_LABELS[m]}: {reference[m]:.3f}') for m in MODELS]
    # Two columns, read by rows: the shapes, then filled and open, then the reference lines; the second line's
    # legend text is shortened so the row fits the figure's width.
    handles = [shapes[0], sources[0], lines[0], shapes[1], sources[1]] + lines[1:]
    labels = [handle.get_label() for handle in handles]
    if reference is not None:
        labels[-1] = f"Balesdent, {MODEL_LABELS['powerlaw']}: {reference['powerlaw']:.3f}"
    ax.axvline(3.9, color=GRID, linewidth=1.5)
    for text, x in [('grassland-prior', 1.5), ('arable-prior', 6.8)]:
        ax.text(x, 1.02, text, transform=ax.get_xaxis_transform(), ha='center', fontsize=KEY_SIZE, color=INK)
    ax.set_xticks(list(position.values()), names, rotation=30, ha='right', rotation_mode='anchor')
    ax.set_ylabel('RMSE of C(t)/C(0),\npredicted from T and Fm', fontsize=KEY_SIZE)
    ax.set_ylim(0, None)
    tidy(ax)
    ax.tick_params(labelsize=9.5)
    fig.legend(handles, labels, loc='outside lower center', ncols=2, fontsize=KEY_SIZE, frameon=False,
               handlelength=2.4, columnspacing=1.6)
    save(fig, ROOT / 'figures/experimental/bare_fallow_imposed_check_summary_rmse')
    plt.close(fig)


def summary_slopes(series_table, names):
    """(b) Predicted against observed log-time slope per series, over the sampling window."""
    fig, ax = plt.subplots(figsize=(7, 6.4), layout='constrained')
    rows = series_table[series_table.source.isin(SOURCES)]
    level = {name: -(i + (i >= 4) * .6) for i, name in enumerate(names)}
    observed = rows.drop_duplicates('name').set_index('name')
    observed_marks = ax.errorbar(observed.obs_slope, [level[n] for n in observed.index],
                                 xerr=2 * observed.obs_slope_se, fmt='s', color=INK, markersize=5, elinewidth=2.4,
                                 capsize=0, zorder=4, label='observed (± 2 SE)')
    offsets = {('lognormal', 'products'): .27, ('lognormal', 'site data'): .09,
               ('powerlaw', 'products'): -.09, ('powerlaw', 'site data'): -.27}
    for (model_name, source), offset in offsets.items():
        part = rows[(rows.model == model_name) & (rows.source == source)]
        if source == 'site data':
            part = own_site_data(part)
        draw_source_marks(ax, part.imposed_slope, [level[n] + offset for n in part.name], model_name, source,
                          size=46)
    ax.axhline(-3.8, color=MUTED, linewidth=.8)
    for text, y in [('grassland-prior', -1.5), ('arable-prior', -6.6)]:
        ax.text(1.01, y, text, transform=ax.get_yaxis_transform(), rotation=270, va='center', fontsize=KEY_SIZE,
                color=INK)
    ax.set_yticks(list(level.values()), names, fontsize=9.5)
    ax.set_ylim(min(level.values()) - .6, .6)
    ax.set_xlabel('slope of C(t)/C(0) per tenfold time\n(fraction of the starting stock per log10 years)\n'
                  'a prediction right of the observed one is too shallow', fontsize=KEY_SIZE)
    tidy(ax)
    ax.tick_params(axis='x', labelsize=9.5)
    shapes, sources = key_handles()
    # Two columns, read down: the shapes and the observed slope, then filled and open.
    fig.legend(handles=shapes + [observed_marks] + sources, loc='outside upper center', ncols=2,
               fontsize=KEY_SIZE, frameon=False, columnspacing=1.6)
    save(fig, ROOT / 'figures/experimental/bare_fallow_imposed_check_summary_slopes')
    plt.close(fig)


def summary_level(pooled_table):
    """(c) Pooled RMSE imposed, after one level shift, after the slope also matches, and of the reset free fit."""
    fig, ax = plt.subplots(figsize=(8.6, 4.4), layout='constrained')
    rows = pooled_table[pooled_table.source == 'products']
    stages = [('rmse_series', 'imposed', '#c0392b'), ('rmse_after_shift', 'after one level shift', '#e59866'),
              ('rmse_after_shift_and_slope', 'after the slope also matches', '#f5cba7'),
              ('free_rmse_anchored', 'reset free-fit shape', '#7f8c8d')]
    clusters = [(g, m) for g in GROUPS.values() for m in MODELS]
    width = .2
    for k, (column, label, color) in enumerate(stages):
        values = [rows[(rows.group == g) & (rows.model == m)][column].iloc[0] for g, m in clusters]
        ax.bar(np.arange(len(clusters)) + (k - 1.5) * width, values, width, color=color, label=label)
    ax.set_xticks(np.arange(len(clusters)), [f'{g}\n{MODEL_LABELS[m]}' for g, m in clusters], fontsize=8)
    ax.set(ylabel='RMSE, series equally\n(indirect NPP and radiocarbon estimates)')
    tidy(ax)
    ax.legend(fontsize=7.5, frameon=False, ncols=4, loc='lower center', bbox_to_anchor=(.5, 1.))
    save(fig, ROOT / 'figures/experimental/bare_fallow_imposed_check_summary_level')
    plt.close(fig)


def summary_inputs(series_table, names):
    """(c) Measured (T, A) per series against each free fit's 95% ellipse of posterior draws (item 36's axes)."""
    draws = pd.concat([read_output(draws_table(prior)) for prior in PRIORS])
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 9.6), layout='constrained', sharex=True, sharey=True)
    marks = {'products': ('o', f"measured, {SOURCE_LABELS['products']}"), 'site data': ('s', 'measured, site data'),
             RAINFALL: ('D', SOURCE_LABELS[RAINFALL])}
    for ax, name in zip(axes.flat, names):
        for model_name, style in STYLES.items():
            site = draws[(draws.name == name) & (draws.model == model_name)]
            x, y = np.log10(site.turnover_years.to_numpy()), np.log10(mean_age(site, model_name))
            outline = ellipse(x, y)
            ax.scatter(10**x, 10**y, s=1.5, color=style['color'], alpha=.1, linewidth=0, rasterized=True)
            ax.fill(10**outline[:, 0], 10**outline[:, 1], color=style['color'], alpha=.25, linewidth=0,
                    label=f"{style['label']} fit: {LEVEL:.0%} ellipse")
            ax.plot(10**outline[:, 0], 10**outline[:, 1], color=style['color'], linewidth=1,
                    linestyle=style['linestyle'])
            rows = series_table[(series_table.name == name) & (series_table.model == model_name)]
            for source, (marker, label) in marks.items():
                part = rows[rows.source == source]
                if source == 'site data':
                    part = own_site_data(part)
                hollow = source == 'site data'  # drawn behind products, which it can coincide with
                ax.scatter(part.turnover_years, part.mean_age_years, marker=marker, s=90 if hollow else 44,
                           zorder=3 if hollow else 4, color='white' if hollow else style['color'],
                           edgecolor=style['color'] if hollow else INK, linewidth=1.6 if hollow else .9,
                           label=f"{label} ({style['label']})")
        ax.set(xscale='log', yscale='log', xlim=TURNOVER_LIMITS, ylim=AGE_LIMITS)
        ax.set_title(name, fontsize=9, color=INK)
        tidy(ax)
        plain_log_ticks(ax.xaxis)
        plain_log_ticks(ax.yaxis)
        ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    for ax in axes[-1]:
        ax.set_xlabel('turnover time (years)', fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel('mean age (years)', fontsize=8)
    shown = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            shown.setdefault(label, handle)
    fig.legend(shown.values(), shown.keys(), loc='outside lower center', ncols=2, fontsize=7.5, frameon=False)
    save(fig, ROOT / 'figures/experimental/bare_fallow_imposed_check_summary_inputs')
    plt.close(fig)


def summary_regime(data, names):
    """(e) Where the slopes are taken: per series the data, the imposed curves, the sampling window (shaded), the
    OLS lines over it, and below, the imposed curves' local slope with their uniform regime (10%) in bold."""
    regime = saved('regime')
    fig = plt.figure(figsize=(10.5, 12.2), layout='constrained')
    grid = fig.add_gridspec(6, 3, height_ratios=[3, 1.25] * 3)
    for k, name in enumerate(names):
        series, rows = data[name], regime[regime.name == name]
        t, ratio = series['t'], series['ratio']
        top = fig.add_subplot(grid[2 * (k // 3), k % 3])
        strip = fig.add_subplot(grid[2 * (k // 3) + 1, k % 3], sharex=top)
        right = min(max(rows.regime_last_20.max() * 3, t.max() * 3), 1e6)
        span = np.geomspace(min(.5, t.min() / 2), right, 300)
        for ax in (top, strip):
            ax.axvspan(t.min(), t.max(), color=GRID, alpha=.7, linewidth=0, zorder=0,
                       label='sampling window (where the slopes are taken)')
        top.errorbar(t, ratio, yerr=np.nan_to_num(1.96 * series['se']), fmt='o', color=INK, markersize=3,
                     elinewidth=.8, capsize=0, zorder=5, label='measured (± 1.96 SE)')
        window = np.geomspace(t.min(), t.max(), 50)
        fit = linregress(np.log10(t), ratio)
        top.plot(window, fit.intercept + fit.slope * np.log10(window), color=INK, linewidth=2.2, zorder=6,
                 label='OLS line of the data over the window')
        for row in rows.itertuples():
            model = free_model(row.model, row)
            style = dict(color=COLORS[row.source], linestyle=DASHES[row.model])
            curve = survival(model, t)
            imposed = linregress(np.log10(t), curve)
            top.plot(span, survival(model, span), linewidth=1.3, **style,
                     label=f'imposed: {MODEL_LABELS[row.model]}, {SHORT_SOURCE_LABELS[row.source]}')
            top.plot(window, imposed.intercept + imposed.slope * np.log10(window), linewidth=4, alpha=.35,
                     solid_capstyle='butt', **style,
                     label=f'its OLS line over the window ({SHORT_SOURCE_LABELS[row.source]})')
            local = local_slope(model, span)
            strip.plot(span, local, linewidth=1, **style)
            inside = (span >= row.regime_first_10) & (span <= row.regime_last_10)
            strip.plot(np.where(inside, span, np.nan), np.where(inside, local, np.nan), linewidth=3.2,
                       solid_capstyle='butt', dash_capstyle='butt', **style,
                       label=f'uniform regime ({MODEL_LABELS[row.model]}): local slope within '
                             f'{REGIME_FRACTION:.0%} of its steepest')
        top.set(xscale='log', ylim=(0, 1.2), xlim=(span[0], span[-1]))
        top.set_title(name, fontsize=9, color=INK)
        top.tick_params(labelbottom=False)
        strip.set(ylim=(None, 0))
        strip.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        for ax in (top, strip):
            tidy(ax)
        if k % 3 == 0:
            top.set_ylabel('C(t)/C(0)', fontsize=8)
            strip.set_ylabel('local slope (fraction\nof starting stock\nper tenfold time)', fontsize=7)
        if k // 3 == 2:
            strip.set_xlabel('years since fallow start', fontsize=8)
    shown = {}
    for ax in fig.axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            shown.setdefault(label, handle)
    fig.legend(shown.values(), shown.keys(), loc='outside lower center', ncols=2, fontsize=7.3, frameon=False)
    save(fig, ROOT / 'figures/experimental/bare_fallow_imposed_check_summary_regime')
    plt.close(fig)


def through_centre(t, ratio, slope_value, years):
    """The line of slope `slope_value` against log10(years) through the data's centre (mean log10 t, mean ratio),
    at `years`. The OLS line passes through that centre, and with centred x its slope and intercept are
    uncorrelated, so the lines of the slope's range all pivot there."""
    return np.mean(ratio) + slope_value * (np.log10(years) - np.mean(np.log10(t)))


def slope_fan(t, ratio, years, width=2.):
    """The edges of the observed slope's range, the lines through the data's centre with the OLS slope
    ± `width` SE, at `years`; returns the lower and upper envelope of the fan they span."""
    observed, se = slope(t, ratio)
    edges = np.array([through_centre(t, ratio, observed + k * width * se, years) for k in (-1, 1)])
    return edges.min(axis=0), edges.max(axis=0)


def summary_slope_range(data, names):
    """(g) The range of each series' observed slope, drawn on its data: the OLS line, the fan of lines through the
    data's centre with slopes within ± 2 SE (the bar of the slopes figure), and the predicted slopes shifted onto
    that centre so only their angle is compared."""
    series_table = saved('series')
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 10.4), layout='constrained')
    for ax, name in zip(axes.flat, names):
        series = data[name]
        t, ratio, se = series['t'], series['ratio'], np.nan_to_num(1.96 * series['se'])
        rows = series_table[(series_table.name == name) & series_table.source.isin(SOURCES)]
        observed, observed_se = slope(t, ratio)
        saved_row = rows.iloc[0]
        if len(t) != saved_row.n or not np.allclose([observed, observed_se],
                                                     [saved_row.obs_slope, saved_row.obs_slope_se], rtol=0, atol=1e-9):
            raise ValueError(f'{name}: observed slope {observed} ± {observed_se} over {len(t)} dates, saved '
                             f'{saved_row.obs_slope} ± {saved_row.obs_slope_se} over {saved_row.n}')
        window = np.geomspace(t.min(), t.max(), 100)
        low, high = slope_fan(t, ratio, window)
        ax.fill_between(window, low, high, color=MUTED, alpha=.3, linewidth=0, zorder=1,
                        label='slope range: observed ± 2 SE, through the data’s centre')
        ax.errorbar(t, ratio, yerr=se, fmt='o', color=INK, markersize=3.5, elinewidth=.9, capsize=0, zorder=5,
                    label='measured (± 1.96 SE)')
        ax.plot(window, through_centre(t, ratio, observed, window), color=INK, linewidth=2, zorder=4,
                label='observed OLS line')
        notes = [f'observed {observed:.2f} ± {2 * observed_se:.2f} (2 SE)'.replace('-', '−'),
                 f'n = {len(t)}, {t.min():g}–{t.max():g} y']
        for model_name in MODELS:
            part = rows[rows.model == model_name]
            shown = pd.concat([part[part.source == 'products'], own_site_data(part)])
            for row in shown.itertuples():
                ax.plot(window, through_centre(t, ratio, row.imposed_slope, window), color=COLORS[row.source],
                        linestyle=DASHES[model_name], linewidth=1.6, zorder=3)
            values = ', site '.join(f'{v:.2f}' for v in shown.imposed_slope)
            notes.append(f'{MODEL_LABELS[model_name]} {values}'.replace('-', '−'))
        ax.text(.98, .97, '\n'.join(notes), transform=ax.transAxes, ha='right', va='top', fontsize=8.3, color=INK,
                linespacing=1.3, bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1.5), zorder=6)
        ax.set_xscale('log')
        ax.set_xlim(t.min() / 1.3, t.max() * 1.3)
        bottom, top = min((ratio - se).min(), low.min()), max((ratio + se).max(), high.max())
        pad = .12 * (top - bottom)
        ax.set_ylim(bottom - pad, top + 3.2 * pad)  # room above for the corner label
        ax.xaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))  # a narrow window still shows two ticks
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_title(f"{name}, {series['group']}-prior", fontsize=KEY_SIZE - .5, color=INK)
        tidy(ax)
        ax.tick_params(labelsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel('C(t)/C(0)', fontsize=KEY_SIZE)
    for ax in axes[-1]:
        ax.set_xlabel('years since fallow start', fontsize=KEY_SIZE)
    shown = {}
    for handle, label in zip(*axes.flat[0].get_legend_handles_labels()):
        shown.setdefault(label, handle)
    predicted = [Line2D([], [], color=MUTED, linestyle=DASHES[m], linewidth=1.6,
                        label=f'predicted slope ({MODEL_LABELS[m]}), shifted onto the data’s centre')
                 for m in MODELS]
    sources = [Line2D([], [], color=COLORS[s], linewidth=3, label=f'colour: {SHORT_SOURCE_LABELS[s]}')
               for s in SOURCES]
    order = ['measured (± 1.96 SE)', 'observed OLS line', 'slope range: observed ± 2 SE, through the data’s centre']
    handles = [shown[label] for label in order] + predicted + sources
    fig.legend(handles=handles, loc='outside lower center', ncols=1, fontsize=KEY_SIZE, frameon=False)
    save(fig, ROOT / 'figures/experimental/bare_fallow_imposed_check_summary_slope_range')
    plt.close(fig)


def residual_sign(residual):
    """The sign of most residuals (data minus prediction) and how many dates share it."""
    below = int((residual < 0).sum())
    return ('below', below) if below >= len(residual) - below else ('above', len(residual) - below)


def summary_grassland(data):
    """(f) The grassland-prior series: the data against the curves predicted from the imposed T and Fm (indirect
    estimates, and site data where it differs), and below each, the residual, data minus prediction, at each date.
    Prints, per series and curve, the RMSE and the sign most residuals share."""
    regime, series_table = saved('regime'), saved('series')
    names = [name for name in data if data[name]['group'] == 'grassland']
    every_t = np.concatenate([data[name]['t'] for name in names])
    span = np.geomspace(every_t.min() / 1.6, every_t.max() * 1.6, 200)
    fig = plt.figure(figsize=(7, 8), layout='constrained')
    grid = fig.add_gridspec(4, 2, height_ratios=[3, 1.15] * 2)
    tops, strips, largest = [], [], 0.
    for k, name in enumerate(names):
        series, rows = data[name], regime[regime.name == name]
        t, ratio = series['t'], series['ratio']
        top = fig.add_subplot(grid[2 * (k // 2), k % 2], sharex=tops[0] if tops else None,
                              sharey=tops[0] if tops else None)
        strip = fig.add_subplot(grid[2 * (k // 2) + 1, k % 2], sharex=top, sharey=strips[0] if strips else None)
        tops.append(top)
        strips.append(strip)
        top.errorbar(t, ratio, yerr=np.nan_to_num(1.96 * series['se']), fmt='o', color=INK, markersize=4,
                     elinewidth=1, capsize=0, zorder=5, label='measured (± 1.96 SE)')
        notes = []
        for row in rows.itertuples():
            model = free_model(row.model, row)
            style = dict(color=COLORS[row.source], linestyle=DASHES[row.model])
            top.plot(span, survival(model, span), linewidth=1.6, **style,
                     label=f'{MODEL_LABELS[row.model]}, {SHORT_SOURCE_LABELS[row.source]}')
            residual = ratio - survival(model, t)
            rmse = np.sqrt(np.mean(residual**2))
            saved_rmse = series_table[(series_table.name == name) & (series_table.model == row.model)
                                      & (series_table.source == row.source)].rmse.iloc[0]
            if not np.isclose(rmse, saved_rmse, rtol=1e-6):
                raise ValueError(f'{name} {row.model} {row.source}: RMSE {rmse} from the saved parameters, '
                                 f'{saved_rmse} saved')
            filled = row.source == 'products'
            strip.plot(t, residual, marker=MARKERS[row.model], markersize=5, linewidth=.9, **style,
                       markerfacecolor=COLORS[row.source] if filled else 'white', markeredgewidth=1.2)
            largest = max(largest, np.abs(residual).max())
            sign, count = residual_sign(residual)
            curve = MODEL_LABELS[row.model] + ('' if filled else ', site data')
            notes.append(f'{curve}: RMSE {rmse:.3f}, {count}/{len(t)} {sign}')
            print(f'{name}\t{row.model}\t{row.source}\trmse {rmse:.4f}\tdata {sign} the prediction at '
                  f'{count} of {len(t)} dates\tmean residual {residual.mean():+.4f}')
        top.text(.98, .97, '\n'.join(notes), transform=top.transAxes, ha='right', va='top', fontsize=8.3,
                 color=INK, linespacing=1.35, bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1.5))
        strip.axhline(0, color=INK, linewidth=.9, zorder=1)
        top.set_title(name, fontsize=KEY_SIZE, color=INK)
        top.tick_params(labelbottom=False)
        for ax in (top, strip):
            tidy(ax)
            ax.tick_params(labelsize=9)
        if k % 2 == 0:
            top.set_ylabel('C(t)/C(0)', fontsize=KEY_SIZE)
            strip.set_ylabel('data −\nprediction', fontsize=9)
        else:
            top.tick_params(labelleft=False)
            strip.tick_params(labelleft=False)
        if k // 2 == 1:
            strip.set_xlabel('years since fallow start', fontsize=KEY_SIZE)
    tops[0].set(xscale='log', xlim=(span[0], span[-1]), ylim=(.25, 1.3))
    tops[0].xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    strips[0].set_ylim(-1.2 * largest, 1.2 * largest)
    shown = {}
    for ax in tops:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            shown.setdefault(label, handle)
    fig.legend(shown.values(), shown.keys(), loc='outside lower center', ncols=2, fontsize=KEY_SIZE - .5,
               frameon=False, title='lines: predicted from T and Fm', title_fontsize=KEY_SIZE - .5)
    save(fig, ROOT / 'figures/experimental/bare_fallow_imposed_check_summary_grassland')
    plt.close(fig)


# Where each series' name sits beside its filled point, in points from it, per model: hand-placed so that no two
# collide (Grignon and Fagnières lie almost on one another, Askov B3 and B4 one above the other).
SCATTER_LABELS = {
    'Rothamsted': {'lognormal': ((-9, -9), 'right'), 'powerlaw': ((-9, -9), 'right')},
    'Versailles': {'lognormal': ((7, -8), 'left'), 'powerlaw': ((7, -8), 'left')},
    'Grignon': {'lognormal': ((7, 6), 'left'), 'powerlaw': ((7, 6), 'left')},
    'Fagnières': {'lognormal': ((-9, 8), 'right'), 'powerlaw': ((-9, 8), 'right')},
    'Ultuna': {'lognormal': ((-7, -8), 'right'), 'powerlaw': ((7, -8), 'left')},
    'Askov B3': {'lognormal': ((7, 6), 'left'), 'powerlaw': ((-7, 6), 'right')},
    'Askov B4': {'lognormal': ((7, -7), 'left'), 'powerlaw': ((-7, -7), 'right')},
    'Bad Lauchstädt': {'lognormal': ((-7, 10), 'right'), 'powerlaw': ((-7, 10), 'right')},
    'Colmar': {'lognormal': ((7, -8), 'left'), 'powerlaw': ((-7, 8), 'right')}}
SCATTER_NAMES = {'Bad Lauchstädt': 'Bad\nLauchstädt'}  # in two lines, clear of the corner note
SCATTER_GROUPS = ('grassland', 'arable')  # the rows of the scatter, top to bottom


def scatter_rows(series_table, model_name):
    """The points of the observed-against-predicted slope scatter for one model: one row per series for the
    indirect estimates, and one per series with its own site data; never the pre-bomb or rainfall side rows."""
    rows = series_table[series_table.model == model_name]
    return rows[rows.source == 'products'], own_site_data(rows)


def shallower_and_r(rows):
    """How many predictions are too shallow (observed slope more negative than predicted) and Pearson's r of
    observed against predicted."""
    return int((rows.obs_slope < rows.imposed_slope).sum()), np.corrcoef(rows.imposed_slope, rows.obs_slope)[0, 1]


def summary_slope_scatter(series_table):
    """(h) Observed against predicted slope, one point per series and source, a row per prior use (grassland
    above, arable below) and a column per model, all on one range: the vertical bar is the observed ± 2 SE, the
    horizontal one the predicted slope over the inputs' uncertainty; below the 1:1 line the prediction is too
    shallow. Prints, per group and model, the count too shallow and r, for the indirect estimates and with site
    data where it exists."""
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 8.6), layout='constrained', sharex=True, sharey=True)
    headline = series_table[series_table.source.isin(SOURCES)]
    values = headline[['obs_slope', 'imposed_slope', 'imposed_slope_lo', 'imposed_slope_hi']].to_numpy()
    low = min(values.min(), (headline.obs_slope - 2 * headline.obs_slope_se).min())
    high = max(values.max(), (headline.obs_slope + 2 * headline.obs_slope_se).max())
    limits = (low - .03, high + .03)
    diagonal = np.array(limits)
    halo = [patheffects.withStroke(linewidth=2.5, foreground='white')]
    for i, j in np.ndindex(axes.shape):
        ax, group, model_name = axes[i, j], SCATTER_GROUPS[i], MODELS[j]
        products, site = scatter_rows(series_table[series_table.group == group], model_name)
        ax.fill_between(diagonal, limits[0], diagonal, color=MUTED, alpha=.13, linewidth=0, zorder=0)
        ax.plot(diagonal, diagonal, color=INK, linewidth=1, zorder=1)
        ax.text(limits[0] + .06, limits[0] + .045, '1:1', rotation=45, ha='center', va='center', fontsize=KEY_SIZE - 1,
                color=INK)
        ax.text(.97, .04, 'prediction too shallow', transform=ax.transAxes, ha='right', va='bottom',
                fontsize=KEY_SIZE - 1, color=MUTED, style='italic')
        ax.text(.03, .96, 'prediction too steep', transform=ax.transAxes, ha='left', va='top',
                fontsize=KEY_SIZE - 1, color=MUTED, style='italic')
        for rows, source in [(site, 'site data'), (products, 'products')]:
            filled, color = source == 'products', COLORS[source]
            for row in rows.itertuples():
                ax.errorbar(row.imposed_slope, row.obs_slope, yerr=2 * row.obs_slope_se,
                            xerr=[[row.imposed_slope - row.imposed_slope_lo], [row.imposed_slope_hi - row.imposed_slope]],
                            fmt='none', ecolor=color, elinewidth=1.4 if filled else .9, alpha=1 if filled else .6,
                            capsize=0, zorder=2)
                ax.scatter(row.imposed_slope, row.obs_slope, marker=MARKERS[model_name], s=46 if filled else 52,
                           color=color if filled else 'white', edgecolor=color, linewidth=1.4, zorder=4 if filled else 3)
        for row in products.itertuples():
            offset, align = SCATTER_LABELS[row.name][model_name]
            ax.annotate(SCATTER_NAMES.get(row.name, row.name), (row.imposed_slope, row.obs_slope), xytext=offset, textcoords='offset points',
                        ha=align, va='center', fontsize=KEY_SIZE - 1.5, color=INK, path_effects=halo, zorder=5)
        count, r = shallower_and_r(products)
        merged = pd.concat([products[~products.name.isin(site.name)], site])
        site_count, site_r = shallower_and_r(merged)
        print(f'{group}\t{model_name}\tindirect estimates: {count} of {len(products)} too shallow, r = {r:.3f}\t'
              f'site data where it exists: {site_count} of {len(merged)} too shallow, r = {site_r:.3f}')
        ax.text(.03, .88, f'indirect estimates:\n{count} of {len(products)} too shallow', transform=ax.transAxes,
                ha='left', va='top', fontsize=KEY_SIZE - 1, color=INK, linespacing=1.3,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1.5), zorder=6)
        ax.set_title(f'{GROUPS[group]}, {MODEL_LABELS[model_name]}', fontsize=KEY_SIZE, color=INK)
        ax.set(xlim=limits, ylim=limits, aspect='equal')
        tidy(ax)
        ax.tick_params(labelsize=9)
        if i == len(SCATTER_GROUPS) - 1:
            ax.set_xlabel('predicted slope', fontsize=KEY_SIZE)
        if j == 0:
            ax.set_ylabel('observed slope', fontsize=KEY_SIZE)
    fig.suptitle('slope of C(t)/C(0) per tenfold time\n(fraction of the starting stock per log10 years)',
                 fontsize=KEY_SIZE, color=INK)
    # Two columns, read by rows: filled and open beside the two bars; the long labels take two lines so the
    # legend fits the figure's width.
    filled_label = 'filled: ' + SHORT_SOURCE_LABELS['products'].replace(' and ', ' and\n')
    sources = [Line2D([], [], linestyle='none', marker='o', markersize=8, color=COLORS['products'],
                      label=filled_label),
               Line2D([], [], linestyle='none', marker='o', markersize=8, color=COLORS['site data'],
                      markerfacecolor='white', markeredgewidth=1.4, label=f"open: {SOURCE_LABELS['site data']}")]
    bars = [Line2D([], [], linestyle='none', marker='|', markersize=14, markeredgewidth=1.4, color=MUTED,
                   label='vertical bar: observed ± 2 SE'),
            Line2D([], [], linestyle='none', marker='_', markersize=14, markeredgewidth=1.4, color=MUTED,
                   label='horizontal bar: predicted, over\nthe inputs’ uncertainty')]
    fig.legend(handles=[sources[0], bars[0], sources[1], bars[1]], loc='outside lower center', ncols=2,
               fontsize=KEY_SIZE, frameon=False, columnspacing=1.4)
    save(fig, ROOT / 'figures/experimental/bare_fallow_imposed_check_summary_slope_scatter')
    plt.close(fig)


def summary_figures(reference, data):
    """The eight summary figures, from the saved tables (and, for the inputs figure, the posterior draws).

    reference: Balesdent's all-site RMSE per model, or None (no --balesdent): no reference lines.
    data: every series (series_data()); the saved tables must cover them all (a run with --only leaves one series).
    """
    series_table, pooled_table = saved('series'), saved('pooled')
    names = list(series_table.name.drop_duplicates())
    if sorted(names) != sorted(data):
        raise ValueError(f'the saved tables cover {names}, not every series {list(data)}: '
                         'run the full check (without --only) first')
    summary_rmse(series_table[series_table.source.isin(SOURCES)], reference, names)
    summary_slopes(series_table, names)
    summary_level(pooled_table)
    summary_inputs(series_table, names)
    summary_regime(data, names)
    summary_grassland(data)
    summary_slope_range(data, names)
    summary_slope_scatter(series_table)


# ---------------------------------------------------------------- checks

def check_free_fits(fits, data):
    """The free fits' saved parameters and C0 give back their saved rmse, sqrt(SSE / (n - 3))."""
    out = {}
    for (model_name, name), row in fits.iterrows():
        series = data[name]
        curve = row.scale * survival(free_model(model_name, row), series['all_years'])
        sse = np.sum((series['all_ratio'] - curve)**2)
        n = len(series['all_years'])
        if not np.isclose(np.sqrt(sse / (n - 3)), row.rmse, rtol=1e-6, atol=0):
            raise ArithmeticError(f'{model_name}, {name}: free fit gives {np.sqrt(sse / (n - 3))}, saved {row.rmse}')
        out[(model_name, name)] = np.sqrt(sse / n)
    print(f'Free fits: all {len(out)} reproduce their saved rmse (residual SE) to 1e-6')
    return out


def check_wave1(table, path):
    """Every wave 1 number of note 0003 comes back."""
    wave1 = read_output(path)
    columns = ['turnover_years', 'fm', 'n', 'rmse', 'mean_residual', 'rmse_after_level', 'obs_slope',
               'obs_slope_se', 'imposed_slope', 'free_rmse']
    ours = table.drop(columns='free_rmse').rename(
        columns={'rmse_after_shift': 'rmse_after_level', 'free_rmse_saved': 'free_rmse'})
    # Wave 1's 'fallow fit' rows are the free fits' curves without C0.
    free = ours.drop_duplicates(['model', 'name']).drop(columns=['turnover_years', 'fm'])
    free = free.assign(source='fallow fit', rmse=free.free_rmse_anchored, mean_residual=free.free_mean_residual,
                       rmse_after_level=free.free_rmse_anchored_after_shift, imposed_slope=free.free_slope_anchored)
    merged = wave1.merge(pd.concat([ours, free]), on=['model', 'source', 'name'], suffixes=('_1', '_2'))
    worst = {}
    for column in columns:
        part = merged[merged.source != 'fallow fit'] if column in ('turnover_years', 'fm') else merged
        worst[column] = float(np.max(np.abs(part[f'{column}_1'] - part[f'{column}_2'])))
    main = merged[merged.source != 'fallow fit']
    worst['mean_age_years (relative)'] = float(np.max(np.abs(main.mean_age_years_2 / main.mean_age_years_1 - 1)))
    if len(merged) != len(wave1) or max(worst.values()) > 1e-6:
        raise ArithmeticError(f'wave 1 not reproduced: {len(merged)} of {len(wave1)} rows; {worst}')
    print(f'Wave 1: all {len(wave1)} rows reproduced; largest differences {worst}')


# ---------------------------------------------------------------- main

def run_job(job):
    """One series, model and source: its metrics row, and its factors when it has an uncertainty band."""
    row = series_metrics(job['series'], job['model_name'], job['source'], job['turnover'], job['fm'],
                         job['year'], job['band'], job['free_row'])
    row |= job['extra']
    found = factors(job['series'], row, job['free_row']) if job['band'] is not None else None
    return row, found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--balesdent', help="a pipeline run's results folder, for the Balesdent RMSE")
    parser.add_argument('--wave1', help="note 0003's wave 1 table, to check every number comes back")
    parser.add_argument('--only', help='one series, for a test run: no pooled tables, checks or figures of others')
    parser.add_argument('--summary-only', action='store_true', help='redraw the eight summary figures from the '
                        'saved tables and posterior draws (with --balesdent DIR for the reference lines)')
    args = parser.parse_args()
    if args.summary_only:
        summary_figures(balesdent_reference(args.balesdent), series_data())
        return

    data = series_data()
    if args.only:
        data = {args.only: data[args.only]}
    fits = read_output(TABLE).set_index(['model', 'name'], verify_integrity=True)
    free_rmse = check_free_fits(fits[fits.index.get_level_values('name').isin(list(data))], data)
    bands = input_bands()
    pre_bomb = pre_bomb_inputs(data, bands)

    jobs = []
    for name, series in data.items():
        for model_name in MODELS:
            free_row = fits.loc[(model_name, name)]
            for source in SOURCES:
                band = bands[(source, name)]
                jobs.append(dict(series=series, model_name=model_name, source=source,
                                 turnover=band['turnover_years'][0], fm=band['fm'][0], year=2000.,
                                 band=band, free_row=free_row, extra=dict(used=band['used'], headline=True)))
            for measurement in pre_bomb[pre_bomb.name == name].itertuples():
                jobs.append(dict(series=series, model_name=model_name, source=measurement.source,
                                 turnover=measurement.turnover_years, fm=measurement.fm, year=measurement.year,
                                 band=None, free_row=free_row,
                                 extra=dict(used=measurement.used, headline=measurement.headline)))

    for name, series in data.items():
        if name not in RAINFALL_INPUT_T_HA_YR:
            continue
        turnover = series['stocks'][0] / RAINFALL_INPUT_T_HA_YR[name]
        for model_name in MODELS:
            jobs.append(dict(series=series, model_name=model_name, source=RAINFALL, turnover=turnover,
                             fm=bands[('products', name)]['fm'][0], year=2000., band=None,
                             free_row=fits.loc[(model_name, name)],
                             extra=dict(used=f'rainfall input {RAINFALL_INPUT_T_HA_YR[name]} Mg C/ha/yr '
                                             f'into a first stock of {series["stocks"][0]:.4g} Mg C/ha',
                                        headline=True)))

    # Workers import this module by name: run as __main__, its functions would not unpickle there.
    run = import_module('notebooks.experimental.bare_fallow_imposed_check').run_job
    results = Parallel(n_jobs=args.n_jobs)(delayed(run)(job) for job in jobs)
    table = pd.DataFrame([row for row, _ in results])
    table['free_rmse'] = [free_rmse[(m, n)] for m, n in zip(table.model, table.name)]
    table['free_rmse_saved'] = [fits.loc[(m, n), 'rmse'] for m, n in zip(table.model, table.name)]
    factor_table = pd.DataFrame([f for _, f in results if f is not None])

    if args.wave1 and not args.only:
        check_wave1(table, args.wave1)

    main_rows = table[table.source.isin(SOURCES)]
    tables = dict(
        series=table.drop(columns='imposed'),
        pooled=pooled(main_rows),
        factors=factor_table,
        posterior=posterior(table[table.source.isin(SOURCES + (RAINFALL,))], pd.concat([
            read_output(draws_table(prior)).pipe(lambda d: pd.concat(
                [g.assign(mean_age_years=mean_age(g, m)) for m, g in d.groupby('model', sort=False)]))
            for prior in PRIORS])),
        radiocarbon=radiocarbon_ages(table[table.headline], fits),
        balesdent=balesdent(main_rows, data, args.balesdent),
        regime=regime_table(main_rows, data))
    for key, frame in tables.items():
        if frame is not None:
            frame.to_csv(RESULTS / f'bare_fallow_imposed_check_{key}.csv', index=False)
            print(f'\n== {key}\n' + frame.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    bands_table = read_output(BANDS)
    for series in data.values():
        figure(series, table, bands_table)
    if not args.only:
        summary_figures(balesdent_reference(args.balesdent), data)


if __name__ == '__main__':
    main()
