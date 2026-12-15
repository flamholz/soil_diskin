"""Which lognormal- or power-law-based model fits all the Rothamsted data?

Run: python notebooks/experimental/rothamsted_model_selection.py  (about 15 min)
Writes results/experimental/rothamsted_model_selection_{fits,posteriors}.csv
and figures/experimental/rothamsted_model_selection.{png,svg}.

Data, all for the Highfield sward before the fallow or the nearest analogue:
  fallow      9 stocks 1959-2023, t C/ha (0-23 cm, equivalent mass), each with
              its sub-plot standard error; a common extra error s is fitted
              because the points scatter more than those errors allow
  turnover    stock / input = 23.9 years, log SD 0.22 (three local estimates,
              rothamsted_site_calibration.py)
  14C 1999    Park Grass 0-23 cm, Delta14C SE 21 permil (n = 6)
  14C 1884    Park Grass 0-23 cm, mean of 1870, 1876 and 1906, SE 12.9 permil
              (Jenkinson, Poulton & Bryant 2008, Table 3)
Radiocarbon is run twice: coal-corrected (fraction modern 0.977 and 0.945)
and as measured (0.921 and 0.799). The two years test the bomb response: a
steady state must match both with the same parameters.

Models, each with C0 and s besides the listed parameters; fallow stock
C0 * S(t), with S = 1 - cdfA of the model's own class:
  one pool                    tau                     single exponential
  lognormal                   mu, sigma               LognormalQuadrature
  power law                   t_min, t_max            PowerLawDisKin
  generalized power law       t_min, t_max, beta<1    GeneralPowerLawDisKin
  generalized lognormal       mu, scale, beta>1       GeneralizedLognormalDisKin
  ... + inert                 share f decays, 1 - f is carbon with no
                              radiocarbon that never decays (coal, char)
  ... + old pool              1 - f is one pool with turnover tau_old
Two-part steady state: turnover = 1 / (f / T + (1 - f) / tau_old) and
fraction modern = f * Fm + (1 - f) * Fm(single pool); the inert part has
tau_old = infinity and no radiocarbon. Fraction modern of a model is the
stock average over rate classes of k * inner_integral(atmosphere, k + lambda),
from each class's own routine where one exists (LognormalQuadrature,
PowerLawAtmosphere) and otherwise from the same rate-class responses.

Inference: -2 log likelihood with Gaussian errors (log scale for turnover),
C0 solved exactly. Maximum likelihood by differential evolution; AIC and BIC
over the 12 data. Each data type is then held out in turn (turnover, 14C
1884, 14C 1999, and both 14C with turnover) and predicted from the rest; the
predictive 95% interval comes from an affine-invariant ensemble sampler with
flat priors on the transformed parameters within the stated bounds.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution
from scipy.special import expit, gammaincc, gammaln

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_rate_fits import GRID, INK, MUTED, save  # noqa: E402
from notebooks.experimental.rothamsted_site_calibration import DATA, site_observations  # noqa: E402
from soil_diskin.continuum_models import GeneralPowerLawDisKin, PowerLawDisKin  # noqa: E402
from soil_diskin.experimental.generalized_lognormal import GeneralizedLognormalDisKin  # noqa: E402
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE  # noqa: E402
from soil_diskin.experimental.lognormal_quadrature import LognormalQuadrature  # noqa: E402
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

RESULTS = ROOT / 'results/experimental'
YEARS_14C = (1999, 1884)
RADIOCARBON = {'coal-corrected': {1999: (.977, .021), 1884: (.945, .0129)},
               'as measured': {1999: (.921, .021), 1884: (.799, .0129)}}
LAMBDA = 1 / C14_MEAN_LIFE


# ---------------------------------------------------------------- data

def fallow():
    soc = read_output(DATA / 'soc.csv').query("site_name == 'rothamsted_ltbf'").sort_values('sampling_date')
    years = (soc.sampling_date - soc.sampling_date.iloc[0]).to_numpy(float)
    return years, soc.soc_stock.to_numpy(), (soc.soc_stock_sd / np.sqrt(soc.n_replicates)).to_numpy()


FALLOW_YEARS, FALLOW_STOCKS, FALLOW_SE = fallow()
_turnover_estimates, _ = site_observations()
TURNOVER = (float(np.median(_turnover_estimates)), float(np.ptp(np.log(_turnover_estimates)) / 2))


# ---------------------------------------------------------------- radiocarbon machinery (one per process)

class Radiocarbon:
    """Rate-class radiocarbon responses for each sampling year."""

    def __init__(self):
        path = str(ROOT / 'data/14C_atm_annot.csv')
        self.quadrature, self.powerlaw = {}, {}
        for year in YEARS_14C:
            atmosphere = load_atm14c(path, reference_year=year)
            self.quadrature[year] = LognormalQuadrature(atmosphere)
            self.powerlaw[year] = PowerLawAtmosphere(atmosphere)

    def single_pool(self, year, log_rate):
        q = self.quadrature[year]
        return np.interp(log_rate, q.log_rates, q.radio_response)

    def general_powerlaw(self, year, model):
        """Fm of GeneralPowerLawDisKin: atmosphere jumps times decay-weighted age tails (beta < 1)."""
        atmosphere = self.powerlaw[year]
        rate = 1 / model.t_max + LAMBDA
        a = 1 - model.alpha
        log_tail = (model.alpha * np.log(model.t_min) + rate * model.t_min + (model.alpha - 1) * np.log(rate)
                    + gammaln(a) + np.log(gammaincc(a, rate * (model.t_min + atmosphere.fit_ages))) - np.log(model.T))
        return float(np.sum(atmosphere.fit_jumps * np.exp(log_tail)))


RC = None


def radiocarbon():
    global RC
    if RC is None:
        RC = Radiocarbon()
    return RC


# ---------------------------------------------------------------- models

# Each model maps transformed parameters p and ages (years) to the share of the
# steady-state stock left after each age, the turnover and the fraction modern by year.

def lognormal(p, times):
    mu, sigma = p[0], np.exp(p[1])
    rc = radiocarbon()
    first = rc.quadrature[1999].predict(mu, sigma, 1., times)
    fm = {1999: first.fm, 1884: rc.quadrature[1884].predict(mu, sigma, 1.).fm}
    return 1 - first.fnew, first.stock, fm


def powerlaw(p, times):
    t_min = np.exp(p[0])
    model = PowerLawDisKin(t_min, t_min * np.exp(p[1]))
    fm = {year: radiocarbon().powerlaw[year](model) for year in YEARS_14C}
    return 1 - model.cdfA(times), model.T, fm


def general_powerlaw(p, times):
    t_min = np.exp(p[0])
    model = GeneralPowerLawDisKin(t_min, t_min * np.exp(p[1]), alpha=p[2])
    fm = {year: radiocarbon().general_powerlaw(year, model) for year in YEARS_14C}
    return 1 - model.cdfA(times), model.T, fm


def general_lognormal(p, times):
    model = GeneralizedLognormalDisKin(p[0], np.exp(p[1]), beta=p[2])
    fm = {year: float(model.resident_weights @ radiocarbon().single_pool(year, model.log_rates)) for year in YEARS_14C}
    with np.errstate(over='ignore'):
        return 1 - model.cdfA(times), model.T, fm


def one_pool(p, times):
    """A single first-order pool with turnover exp(p[0]) years."""
    log_tau = p[0]
    fm = {year: float(radiocarbon().single_pool(year, -log_tau)) for year in YEARS_14C}
    return np.exp(-times / np.exp(log_tau)), float(np.exp(log_tau)), fm


def with_second_part(base, old):
    """base model plus a non-decaying radiocarbon-free part (old=False) or one old pool (old=True)."""
    def model(p, times):
        remaining, turnover, fm = base(p[:-2] if old else p[:-1], times)
        share = p[-2] if old else p[-1]
        if old:
            log_tau = p[-1]
            old_remaining = np.exp(-times / np.exp(log_tau))
            old_fm = {year: radiocarbon().single_pool(year, -log_tau) for year in YEARS_14C}
            total_turnover = 1 / (share / turnover + (1 - share) / np.exp(log_tau))
        else:
            old_remaining, old_fm, total_turnover = 1., dict.fromkeys(YEARS_14C, 0.), turnover / share
        return (share * remaining + (1 - share) * old_remaining, total_turnover,
                {year: share * fm[year] + (1 - share) * old_fm[year] for year in YEARS_14C})
    return model


# name -> (function, parameter names, bounds of the transformed parameters)
SHARE, TAU = ('decaying share', (.01, 1.)), ('ln tau_old', (np.log(200.), np.log(1e6)))
BASES = {
    'one pool': (one_pool, ['ln tau'], [(np.log(.5), np.log(1e4))]),
    'lognormal': (lognormal, ['mu', 'ln sigma'], [(-15., 10.), (np.log(.05), np.log(5.))]),
    'power law': (powerlaw, ['ln t_min', 'ln t_max/t_min'], [(np.log(1e-3), np.log(1e3)), (1e-3, 30.)]),
    'generalized power law': (general_powerlaw, ['ln t_min', 'ln t_max/t_min', 'beta'],
                              [(np.log(1e-3), np.log(1e3)), (1e-3, 30.), (.02, .98)]),
    'generalized lognormal': (general_lognormal, ['mu', 'ln scale', 'beta'],
                              [(-15., 10.), (np.log(.05), np.log(7.)), (1.05, 8.)]),
}
MODELS = {}
for name, (function, names, bounds) in BASES.items():
    MODELS[name] = (function, names, bounds)
    if name == 'one pool':  # only the two-pool version is of interest
        MODELS.pop(name)
        MODELS['two pools (one pool + old pool)'] = (with_second_part(function, True), names + [SHARE[0], TAU[0]],
                                                     bounds + [SHARE[1], TAU[1]])
    if name in ('lognormal', 'power law'):
        MODELS[name + ' + inert'] = (with_second_part(function, False), names + [SHARE[0]], bounds + [SHARE[1]])
        MODELS[name + ' + old pool'] = (with_second_part(function, True), names + [SHARE[0], TAU[0]],
                                        bounds + [SHARE[1], TAU[1]])
LN_S = ('ln s', (np.log(.05), np.log(20.)))


# ---------------------------------------------------------------- likelihood

def predictions(model_name, p, times=FALLOW_YEARS):
    function = MODELS[model_name][0]
    remaining, turnover, fm = function(p, np.asarray(times, float))
    return np.asarray(remaining, float), float(turnover), fm


def neg2_log_likelihood(theta, model_name, scenario, use):
    """theta = model parameters + ln s. use: data types included."""
    try:
        remaining, turnover, fm = predictions(model_name, theta[:-1])
    except (ValueError, FloatingPointError, ZeroDivisionError):
        return np.inf
    if not (np.isfinite(remaining).all() and np.isfinite(turnover) and turnover > 0
            and all(np.isfinite(v) for v in fm.values())):
        return np.inf
    total = 0.
    if 'fallow' in use:
        weights = 1 / (FALLOW_SE**2 + np.exp(2 * theta[-1]))
        c0 = np.sum(weights * FALLOW_STOCKS * remaining) / np.sum(weights * remaining**2)
        total += np.sum(weights * (FALLOW_STOCKS - c0 * remaining)**2) - np.sum(np.log(weights))
    if 'turnover' in use:
        total += ((np.log(turnover) - np.log(TURNOVER[0])) / TURNOVER[1])**2
    for year in YEARS_14C:
        if f'14C {year}' in use:
            value, se = RADIOCARBON[scenario][year]
            total += ((fm[year] - value) / se)**2
    return total


def components(theta, model_name, scenario):
    """Fallow chi-square part and z of each single datum, at theta."""
    remaining, turnover, fm = predictions(model_name, theta[:-1])
    weights = 1 / (FALLOW_SE**2 + np.exp(2 * theta[-1]))
    c0 = np.sum(weights * FALLOW_STOCKS * remaining) / np.sum(weights * remaining**2)
    out = dict(c0=c0, s=np.exp(theta[-1]), turnover=turnover,
               fallow_chi2=float(np.sum(weights * (FALLOW_STOCKS - c0 * remaining)**2)),
               z_turnover=(np.log(turnover) - np.log(TURNOVER[0])) / TURNOVER[1])
    for year in YEARS_14C:
        value, se = RADIOCARBON[scenario][year]
        out |= {f'fm_{year}': fm[year], f'z_14C_{year}': (fm[year] - value) / se}
    return out


ALL = ('fallow', 'turnover', '14C 1999', '14C 1884')
CONFIGS = {'all data': ALL,
           'without turnover': ('fallow', '14C 1999', '14C 1884'),
           'without 14C 1884': ('fallow', 'turnover', '14C 1999'),
           'without 14C 1999': ('fallow', 'turnover', '14C 1884'),
           'fallow only': ('fallow',)}


def maximum_likelihood(model_name, scenario, config, seed=0):
    bounds = MODELS[model_name][2] + [LN_S[1]]
    use = CONFIGS[config]
    result = differential_evolution(neg2_log_likelihood, bounds, args=(model_name, scenario, use),
                                    seed=seed, popsize=20, maxiter=300, tol=1e-8, polish=True)
    theta = result.x
    k = len(bounds) + 1  # parameters, s and C0
    n = len(FALLOW_STOCKS) * ('fallow' in use) + sum(u != 'fallow' for u in use)
    row = dict(model=model_name, scenario=scenario, config=config, neg2_log_likelihood=result.fun,
               parameters=k, data=n, aic=result.fun + 2 * k, bic=result.fun + k * np.log(n))
    row |= dict(zip(MODELS[model_name][1] + [LN_S[0]], theta))
    row |= components(theta, model_name, scenario)
    return row, theta


# ---------------------------------------------------------------- ensemble sampler (Goodman & Weare stretch move)

def sample(model_name, scenario, config, start, walkers=32, steps=900, burn=300, seed=1):
    bounds = np.array(MODELS[model_name][2] + [LN_S[1]])
    use = CONFIGS[config]
    rng = np.random.default_rng(seed)
    dim = len(bounds)

    def log_post(x):
        if np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]):
            return -np.inf
        return -.5 * neg2_log_likelihood(x, model_name, scenario, use)

    width = .02 * (bounds[:, 1] - bounds[:, 0])
    walkers_x = np.clip(start + width * rng.standard_normal((walkers, dim)), bounds[:, 0], bounds[:, 1])
    log_p = np.array([log_post(x) for x in walkers_x])
    kept = []
    for step in range(steps):
        for half in (0, 1):
            active = np.arange(half, walkers, 2)
            others = np.arange(1 - half, walkers, 2)
            z = ((2 - 1) * rng.random(len(active)) + 1)**2 / 2  # g(z) ~ 1/sqrt(z) on [1/2, 2]
            partners = walkers_x[rng.choice(others, len(active))]
            proposals = partners + z[:, None] * (walkers_x[active] - partners)
            for i, (j, y) in enumerate(zip(active, proposals)):
                new = log_post(y)
                if np.log(rng.random()) < (dim - 1) * np.log(z[i]) + new - log_p[j]:
                    walkers_x[j], log_p[j] = y, new
        if step >= burn:
            kept.append(walkers_x.copy())
    return np.concatenate(kept)


def posterior_summary(model_name, scenario, config, theta, thin=4):
    chain = sample(model_name, scenario, config, theta)[::thin]
    rows = []
    for x in chain:
        if not np.isfinite(neg2_log_likelihood(x, model_name, scenario, CONFIGS[config])):
            continue
        rows.append(components(x, model_name, scenario) | dict(zip(MODELS[model_name][1], x[:-1])))
    draws = pd.DataFrame(rows)
    summary = dict(model=model_name, scenario=scenario, config=config, draws=len(draws))
    for key in ['turnover', 'fm_1999', 'fm_1884'] + MODELS[model_name][1]:
        summary |= {key + '_median': draws[key].median(), key + '_lo': draws[key].quantile(.025),
                    key + '_hi': draws[key].quantile(.975)}
    curves = draws  # keep for the figure
    return summary, curves


def run(model_name, scenario, config, with_posterior):
    row, theta = maximum_likelihood(model_name, scenario, config)
    if not with_posterior:
        return row, None, None
    summary, draws = posterior_summary(model_name, scenario, config, theta)
    return row, summary, draws


def main(models=None):
    """Fit every model, or only `models`, replacing their rows in the saved tables."""
    models = list(MODELS) if models is None else models
    jobs = [(model, scenario, config, True) for model in models for scenario in RADIOCARBON for config in CONFIGS]
    results = Parallel(n_jobs=-1, verbose=5)(delayed(run)(*job) for job in jobs)
    for name, new in [('fits', pd.DataFrame([row for row, _, _ in results])),
                      ('posteriors', pd.DataFrame([summary for _, summary, _ in results if summary is not None]))]:
        path = RESULTS / f'rothamsted_model_selection_{name}.csv'
        if path.exists() and len(models) < len(MODELS):
            old = read_output(path)
            new = pd.concat([old[~old.model.isin(models)], new], ignore_index=True)
        new.to_csv(path, index=False)
    print(f"Saved {RESULTS / 'rothamsted_model_selection_fits.csv'} and _posteriors.csv")


if __name__ == '__main__':
    # Run through the importable module so the worker processes can unpickle its functions.
    from notebooks.experimental.rothamsted_model_selection import main as module_main
    module_main(sys.argv[1:] or None)  # optional model names to (re)fit
