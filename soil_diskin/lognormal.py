"""Lognormal model-related utility functions.

Provides `inner_integral`, `lognormal_radiocarbon`, `scan_ages`, and
closed-form fixed-input concentration helpers.
These are used by the calibration and recovery scripts.
"""
from __future__ import annotations

import numpy as np
from math import sqrt, log, exp
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from .radiocarbon_utils import AtmC14

__all__ = [
    "inner_integral",
    "single_pool_radiocarbon_peak",
    "lognormal_radiocarbon",
    "cached_radiocarbon",
    "scan_ages",
    "diskin_C_of_t",
    "run_diskin_fast",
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
    return (body.sum() + atm.mean_R * e[-1]) / alpha


def single_pool_radiocarbon_peak(atmosphere: AtmC14) -> tuple[float, float]:
    """Highest steady single-pool Fm and its turnover (years), for this forcing.

    A resident exponential age distribution of rate k has Fm =
    k * I(k + lambda). Both the FL and lognormal models mix such distributions
    with positive stock weights, so their mixtures are bounded by this peak.
    A turnover of zero denotes the instantaneous-pool, present-atmosphere limit.
    """
    ages = atmosphere.ages
    if len(ages) == 1:
        return atmosphere.mean_R, 0.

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


def cached_radiocarbon(atm: AtmC14):
    """Build an Fm(mu, sigma) evaluator once per atmosphere for 03b's bounds."""
    ages, fm = atm.ages, atm.fm
    if (ages.ndim != 1 or not len(ages) or fm.shape != ages.shape
            or not np.isfinite(ages).all() or not np.isfinite(fm).all()
            or ages[0] != 0 or np.any(np.diff(ages) <= 0) or np.any(fm < 0)
            or not np.isfinite(atm.mean_R) or atm.mean_R < 0):
        raise ValueError('atmosphere needs increasing ages from zero and finite nonnegative fm')
    # Step 0.005; covers mu [-15, 10], sigma [0.01, 5], plus 12-sigma tails.
    u = np.linspace(-100., 70., 34001)
    response = np.array([k*inner_integral(atm, k+1/C14_MEAN_LIFE) for k in np.exp(u)])

    def predict_fm(mu, sigma):
        if not (-15 <= mu <= 10 and .01 <= sigma <= 5):
            raise ValueError('parameters outside the cached fitting bounds')
        z = (u-(mu-sigma**2))/sigma
        weights = np.exp(-.5*z*z)*(u[1]-u[0])/(sigma*np.sqrt(2*np.pi))
        weights[[0, -1]] *= .5
        return float(np.sum(weights*response))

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
