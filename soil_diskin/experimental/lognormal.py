"""Lognormal model-related utility functions, used only by experiments.

Avi removed soil_diskin/lognormal.py from main: the pipeline uses
LognormalDisKin.calc_radiocarbon_ratio_ss, stock_younger_than and AtmC14.laplace.
Yinon's experiments keep this module, with his additions (single_pool_radiocarbon_peak
and the decay_rate option of diskin_C_of_t). See
docs/decisions/0001-organize-experimental-and-merge-main.md.

Provides `inner_integral`, `lognormal_radiocarbon`, `scan_ages`, and
closed-form fixed-input concentration helpers.
These are used by the calibration and recovery scripts.
"""
from __future__ import annotations

import os

import numpy as np
from math import sqrt, log, exp
from scipy.integrate import quad
from scipy.optimize import least_squares, minimize_scalar

from soil_diskin.exact_width import SIGMA_GRID, exact_roots, pick, within
from soil_diskin.radiocarbon_utils import AtmC14, load_atm14c
from soil_diskin.experimental.pipeline_tables import read_output

__all__ = [
    "BOUNDS",
    "inner_integral",
    "single_pool_radiocarbon_peak",
    "lognormal_radiocarbon",
    "cached_radiocarbon",
    "scan_ages",
    "diskin_C_of_t",
    "run_diskin_fast",
    "fit_observation",
    "calibrate_table",
]


C14_MEAN_LIFE = 8267.0  # years
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def inner_integral(atm: AtmC14, alpha: float) -> float:
    """Closed-form for I(alpha) = ∫_0^∞ atm14C(a) exp(-alpha a) da.

    Vectorized in NumPy; returns a scalar.
    """
    ages = atm.ages
    fm = atm.fm
    e = np.exp(-alpha * ages)
    body = fm[:-1] * (e[:-1] - e[1:])
    return (body.sum() + atm.tail_fm * e[-1]) / alpha


def single_pool_radiocarbon_peak(atmosphere: AtmC14) -> tuple[float, float]:
    """Highest steady single-pool Fm and its turnover (years), for this forcing.

    A resident exponential age distribution of rate k has Fm =
    k * I(k + lambda). Both the FL and lognormal models mix such distributions
    with positive stock weights, so their mixtures are bounded by this peak.
    A turnover of zero denotes the instantaneous-pool, present-atmosphere limit.
    """
    ages = atmosphere.ages
    if len(ages) == 1:
        return atmosphere.tail_fm, 0.

    decay = 1 / C14_MEAN_LIFE

    def fm_at(log_rate):
        rate = np.exp(log_rate)
        return rate * inner_integral(atmosphere, rate + decay)

    # At low rates Fm <= max(F_atm) * k/(k+lambda). At high rates only
    # exp(-k*ages[1]) of carbon predates the first atmospheric interval.
    # Beyond the scan, either tail can exceed its limit by at most this
    # fraction of the largest forcing value. The two limits are 0 and F_atm(0).
    tol = 1e-14
    lo = np.log(decay * tol)
    hi = np.log(max(decay, -np.log(tol) / ages[1]))
    log_rates = np.linspace(lo, hi, int(np.ceil((hi - lo) / .05)) + 1)
    values = np.array([fm_at(x) for x in log_rates])
    peaks = np.flatnonzero((values[1:-1] >= values[:-2]) &
                           (values[1:-1] > values[2:])) + 1
    best_fm, turnover = float(atmosphere.fm[0]), 0.
    for j in peaks:
        optimum = minimize_scalar(lambda x: -fm_at(x), method="bounded",
                                  bounds=log_rates[[j - 1, j + 1]], options={"xatol": 1e-12})
        if not optimum.success:
            raise ArithmeticError("Unable to refine the single-pool radiocarbon peak")
        if -optimum.fun > best_fm:
            best_fm, turnover = -float(optimum.fun), float(np.exp(-optimum.x))
    return best_fm, turnover


# (mu, sigma) lower and upper bounds of 03b's fit, which the cached evaluator covers.
BOUNDS = ((-15., .01), (10., 5.))


def cached_radiocarbon(atm: AtmC14, bounds=BOUNDS, tails=None):
    """Build an Fm(mu, sigma) evaluator once per atmosphere for 03b's bounds, or wider ones.

    `bounds` is ((mu_lo, sigma_lo), (mu_hi, sigma_hi)); the evaluator carries it as .bounds, and
    fit_observation fits within it. With `tails`, each evaluation sums only the nodes within that
    many sigma of the stock's ln k centre, mu - sigma**2 (the Gaussian mass outside 14 sigma is
    below 1e-44), which wide bounds' long grid needs for speed; None sums every node, as 03b did.
    """
    ages, fm = atm.ages, atm.fm
    if (ages.ndim != 1 or not len(ages) or fm.shape != ages.shape
            or not np.isfinite(ages).all() or not np.isfinite(fm).all()
            or ages[0] != 0 or np.any(np.diff(ages) <= 0) or np.any(fm < 0)
            or not np.isfinite(atm.tail_fm) or atm.tail_fm < 0):
        raise ValueError('atmosphere needs increasing ages from zero and finite nonnegative fm')
    # Step 0.005; covers the bounds' mu and sigma plus 12-sigma tails of the stock's ln k, centred on
    # mu - sigma**2: for the default bounds -100 to 70, 34001 nodes.
    (mu_lo, sigma_lo), (mu_hi, sigma_hi) = bounds
    u_lo, u_hi = mu_lo - sigma_hi**2 - 12*sigma_hi, mu_hi + 12*sigma_hi
    u = np.linspace(u_lo, u_hi, round((u_hi-u_lo)/.005) + 1)
    response = np.array([k*inner_integral(atm, k+1/C14_MEAN_LIFE) for k in np.exp(u)])

    def predict_fm(mu, sigma):
        if not (mu_lo <= mu <= mu_hi and sigma_lo <= sigma <= sigma_hi):
            raise ValueError('parameters outside the cached fitting bounds')
        if tails is None:
            nodes, values = u, response
        else:
            lo, hi = np.searchsorted(u, [mu-sigma**2-tails*sigma, mu-sigma**2+tails*sigma])
            nodes, values = u[lo:hi+1], response[lo:hi+1]
        z = (nodes-(mu-sigma**2))/sigma
        weights = np.exp(-.5*z*z)*(u[1]-u[0])/(sigma*np.sqrt(2*np.pi))
        weights[[0, -1]] *= .5
        return float(np.sum(weights*values))

    predict_fm.bounds = bounds
    predict_fm.tails = tails  # the fit log records it, for the census to rebuild the evaluator
    return predict_fm


def lognormal_radiocarbon(
    atm: AtmC14,
    tau: float,
    age: float,
    rtol: float = 1e-4,
) -> float:
    """Predicted bulk-pool 14C activity ratio for the lognormal Diskin model.

    Computed as a normalized double integral:
    fm = exp(mu - 0.5*sigma^2) * integral_u[ phi(u; mu, sigma) * I(lambda + exp(u)) du ],
    with inner term I(alpha) = integral_a[ atm14C(a) * exp(-alpha*a) da ].
    Here u = ln(k), k = exp(u), and lambda = 1 / C14_MEAN_LIFE.

    Parameters
    ----------
    atm: AtmC14
        Atmospheric lookup
    tau: float
        Turnover time (mean residence time) of the bulk pool
    age: float
        Mass-weighted mean age at steady state
    rtol: float
        Relative tolerance passed to the outer quadrature
    """
    sigma = sqrt(log(age / tau))
    mu = -log(sqrt(tau ** 3 / age))
    u_lo = mu - 10.0 * sigma
    u_hi = mu + 10.0 * sigma

    inv_sigma = 1.0 / sigma

    def integrand(u):
        z = (u - mu) * inv_sigma
        phi = _INV_SQRT_2PI * np.exp(-0.5 * z * z) * inv_sigma
        return phi * inner_integral(atm, 1.0 / C14_MEAN_LIFE + np.exp(u))

    val, _ = quad(integrand, u_lo, u_hi, epsrel=rtol, limit=200)
    # Normalize by bulk C_ss via 1 / E[1/k] for lognormal k, i.e. exp(mu - 0.5*sigma^2).
    # This computes the activity ratio under the standard trace-isotope assumption (14C << 12C).
    return val * exp(mu - 0.5 * sigma * sigma)


def scan_ages(atm: AtmC14, tau: float, agelist, rtol: float = 1e-4) -> np.ndarray:
    """Compute predicted fm for each age in `agelist` at fixed `tau`.

    Returns a NumPy 1-D array with the same length as `agelist`.
    """
    return np.array([lognormal_radiocarbon(atm, tau, float(a), rtol=rtol) for a in agelist])


def diskin_C_of_t(
    ts: np.ndarray,
    mu: float,
    sigma: float,
    input_: float = 1.0,
    rtol: float = 1e-10,
    *,
    decay_rate: float = 0.0,
) -> np.ndarray:
    """Accumulate a constant input into an initially empty lognormal system.

    Parameters
    ----------
    ts: np.ndarray
        Time points at which to evaluate concentration.
    mu: float
        Mean of log(k).
    sigma: float
        Standard deviation of log(k).
    input_: float
        Constant input rate.
    rtol: float
        Relative tolerance passed to quadrature.
    decay_rate: float
        Additional first-order loss in every rate class (yr⁻¹). For radiocarbon
        use 1/C14_MEAN_LIFE and supply the input in modern-equivalent C units.
    """
    if not np.isfinite(decay_rate) or decay_rate < 0:
        raise ValueError("decay_rate must be nonnegative and finite")
    u_lo = mu - sigma * sigma - 10.0 * sigma
    u_hi = mu + 10.0 * sigma
    out = np.empty(len(ts), dtype=np.float64)
    inv_sigma = 1.0 / sigma

    for i, t in enumerate(ts):
        def integrand(u, t=t):
            z = (u - mu) * inv_sigma
            phi = _INV_SQRT_2PI * np.exp(-0.5 * z * z) * inv_sigma
            loss = np.exp(u) + decay_rate
            return phi * (-np.expm1(-loss * t)) / loss

        val, _ = quad(integrand, u_lo, u_hi, epsrel=rtol, limit=200)
        out[i] = input_ * val

    return out


def run_diskin_fast(
    tau: float,
    age: float,
    input_: float = 1.0,
    tmax: float = 100.0,
    ts_size: int = 1000,
    rtol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ts, C)` on a log-spaced time grid from 0.1 to `tmax`."""
    sigma = sqrt(log(age / tau))
    mu = -log(sqrt(tau ** 3 / age))
    ts = np.logspace(-1.0, np.log10(tmax), ts_size)
    return ts, diskin_C_of_t(ts, mu, sigma, input_=input_, rtol=rtol)


def fit_observation(atm, fm_evaluator, turnover, fm):
    """Fit lognormal (mu, sigma) to one turnover and Fm, as script 03b did before Avi's refactor.

    Minimizes squared relative turnover/Fm errors from three starts, within the evaluator's bounds (BOUNDS for
    one without them). A target can be met at two sigmas; the fit takes the broadest (soil_diskin.exact_width).
    fm_evaluator is cached_radiocarbon(atm). The pipeline now fits with
    soil_diskin.calibration.fit_observation(lognormal_spec(), ...), the same
    algorithm with other result names; the experiments keep this one.
    """
    logged_atm = atm  # the evaluator was built for it; the fit log saves it
    if not np.isfinite([turnover, fm]).all() or min(turnover, fm) <= 0:
        raise ValueError('positive finite turnover and fm required')
    lower, upper = (list(bound) for bound in getattr(fm_evaluator, 'bounds', BOUNDS))

    def moments(mu, sigma):
        T = np.exp(-mu + sigma**2/2)
        return T, T*np.exp(sigma**2), float(fm_evaluator(mu, sigma))

    def residual(parameters):
        T, _, fm_pred = moments(*parameters)
        # Relative turnover error equals relative stock error at the observed input.
        return (np.array([T, fm_pred])-[turnover, fm])/np.array([turnover, fm])

    def record(mu, sigma, success, objective=None):
        T, A, fm_pred = moments(mu, sigma)
        relative_error, fm_error = T/turnover-1, fm_pred-fm
        exact = success and abs(relative_error) < 1e-10 and abs(fm_error) < 1e-10
        objective = relative_error**2 + (fm_error/fm)**2 if objective is None else objective
        return {'mu': mu if success else np.nan,
                'sigma': sigma if success else np.nan,
                'pred': A if success else np.nan,
                'model_turnover_years': T, 'fm_pred': fm_pred,
                'turnover_relative_residual': relative_error, 'fm_residual': fm_error,
                'objective': objective,
                'calibration_status': ('calibrated' if exact else 'approximate_fit') if success else 'fit_failed'}

    results, candidates = [], []
    for sigma0 in [2.5, 1., 4.]:
        sigma0 = np.clip(sigma0, lower[1], upper[1])
        start = np.clip([sigma0**2/2-np.log(turnover), sigma0], lower, upper)
        try:
            fit = least_squares(residual, start, bounds=(lower, upper), x_scale='jac',
                                max_nfev=2000, ftol=1e-13, xtol=1e-13, gtol=1e-13)
            result = record(*fit.x, fit.success, float(fit.fun@fit.fun))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        results.append(result)
        # Ranked as before item 67: an exact start by its sigma, highest first, then the rest by objective. Starts
        # at the broadest root differ only by round-off, and the one of record is kept.
        exact = result['calibration_status'] == 'calibrated'
        candidates.append((fit.x[1], exact, (0, -fit.x[1]) if exact else (1, result['objective'])))

    def mu_at(sigma):
        return sigma**2/2 - np.log(turnover)

    grid = within(SIGMA_GRID, lambda sigma: lower[0] <= mu_at(sigma) <= upper[0] and lower[1] <= sigma <= upper[1])
    roots = (exact_roots(lambda sigma: float(fm_evaluator(mu_at(sigma), sigma)) - fm, grid, tol=1e-10)
             if len(grid) > 1 else [])  # tol: this fitter's test of an exact fit, above
    keep = pick(roots, candidates)
    if keep is not None:
        best = results[keep]
    elif roots:
        best = record(mu_at(roots[-1].x), roots[-1].x, True)
    else:
        best = dict.fromkeys(['mu', 'sigma', 'pred', 'model_turnover_years', 'fm_pred',
                              'turnover_relative_residual', 'fm_residual'], np.nan)
        best.update(objective=np.inf, calibration_status='fit_failed')
    if os.environ.get('EXACT_WIDTH_LOG') and logged_atm is not None:
        from soil_diskin.powerlaw_calibration import log_fit
        (mu_lo, sigma_lo), (mu_hi, sigma_hi) = lower, upper
        log_fit('lognormal', logged_atm, dict(mu_lo=mu_lo, sigma_lo=sigma_lo, mu_hi=mu_hi, sigma_hi=sigma_hi,
                                              tails=getattr(fm_evaluator, 'tails', None), turnover=turnover, fm=fm,
                                              status=best['calibration_status'], mu=best['mu'], sigma=best['sigma']))
    return best


ATM_PATH = 'data/14C_atm_annot.csv'


def calibrate_table(n_jobs=-1, sites_path='results/all_sites_14C_turnover.csv', out_dir='results/03_calibrate_models'):
    """Fit every row and stock scenario of a turnover table, as script 03b's main did before Avi's refactor.

    Writes out_dir/03b_lognormal_predictions_calcurve_python.csv: the input rows
    plus mu, sigma, pred, model_turnover_years, fm_pred, turnover_relative_residual,
    fm_residual, objective and calibration_status, with suffixes _05 and _95 for
    the turnover_q05 and turnover_q95 scenarios. Rows without positive finite
    inputs are kept with calibration_status 'invalid_input'.
    """
    from pathlib import Path

    import pandas as pd
    from joblib import Parallel, delayed

    sites = read_output(sites_path, dtype={'profile_id': str})
    sites = sites.rename(columns={'fm_obs': 'fm', 'implied_turnover_years': 'turnover'})
    missing = [c for c in ('turnover', 'fm') if c not in sites]
    if missing:  # The stock scenarios (turnover_q05/_q95) may be absent; these may not.
        raise KeyError(f'{sites_path} lacks {missing}')
    numeric = sites.columns.intersection(['turnover', 'fm', 'turnover_q05', 'turnover_q95'])
    sites[numeric] = sites[numeric].apply(pd.to_numeric, errors='coerce').astype(float)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'Preparing atmospheric quadrature; {len(sites)} observations', flush=True)
    atm = load_atm14c(str(ATM_PATH))
    fm_evaluator = cached_radiocarbon(atm)
    out = sites.copy()
    for column, suffix in [('turnover', ''), ('turnover_q05', '_05'), ('turnover_q95', '_95')]:
        for name in ['mu', 'sigma', 'pred', 'model_turnover_years', 'fm_pred',
                     'turnover_relative_residual', 'fm_residual', 'objective']:
            out[name+suffix] = np.nan
        out['calibration_status'+suffix] = 'invalid_input'
        if column not in sites:
            continue
        valid = np.isfinite(sites[[column, 'fm']]).all(axis=1) & sites[column].gt(0) & sites.fm.gt(0)
        observations = sites.loc[valid, [column, 'fm']]
        print(f'Fitting {column}: {len(observations)} rows', flush=True)
        if observations.empty:
            continue
        fits = Parallel(n_jobs=n_jobs)(delayed(fit_observation)(atm, fm_evaluator, tau, fm)
                                      for tau, fm in observations.itertuples(index=False, name=None))
        fitted = pd.DataFrame(fits, index=observations.index).add_suffix(suffix)
        out.loc[valid, fitted.columns] = fitted
        print(fitted['calibration_status'+suffix].value_counts().to_dict(), flush=True)
    out_path = out_dir/'03b_lognormal_predictions_calcurve_python.csv'
    out.to_csv(out_path, index=False)
    print(f'Wrote {out_path} ({len(out)} rows)')


def main(argv=None):
    """Command line for calibrate_table, the frozen fitter (pre-merge script 03b)."""
    import argparse
    parser = argparse.ArgumentParser(description=calibrate_table.__doc__.splitlines()[0])
    parser.add_argument('--sites', default='results/all_sites_14C_turnover.csv', help='turnover table from step 02 or 02c')
    parser.add_argument('--out-dir', default='results/03_calibrate_models')
    parser.add_argument('--n-jobs', type=int, default=-1)
    args = parser.parse_args(argv)
    calibrate_table(n_jobs=args.n_jobs, sites_path=args.sites, out_dir=args.out_dir)


if __name__ == '__main__':
    main()
