"""Cached log-rate quadrature for repeated bulk or layer parameter fits.

Atmospheric responses are computed once. Each prediction integrates the
stock-weighted rate distribution for stock, fraction modern, and f_new.
The atmospheric integral comes from the original lognormal utility module.
"""
from dataclasses import dataclass

import numpy as np

from .lognormal import C14_MEAN_LIFE, inner_integral


@dataclass
class LognormalPrediction:
    stock: float
    fm: float
    times: np.ndarray
    fnew: np.ndarray


class LognormalQuadrature:
    """Prepare one integration grid, then reuse it for successive mu/sigma pairs."""

    def __init__(self, atmosphere, *, log_rate_step=.005,
                 mu_bounds=(-15., 10.), sigma_bounds=(.01, 5.)):
        self.mu_bounds, self.sigma_bounds = mu_bounds, sigma_bounds
        bounds = np.asarray([mu_bounds, sigma_bounds])
        if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] >= bounds[:, 1]) or sigma_bounds[0] <= 0):
            raise ValueError('ordered finite bounds and positive sigma required')
        if not np.isfinite(log_rate_step) or not 0 < log_rate_step <= sigma_bounds[0]:
            raise ValueError('log_rate_step must be positive and <= minimum sigma')
        ages, fm = atmosphere.ages, atmosphere.fm
        if (ages.ndim != 1 or not len(ages) or fm.shape != ages.shape
                or not np.isfinite(ages).all() or not np.isfinite(fm).all()
                or ages[0] != 0 or np.any(np.diff(ages) <= 0) or np.any(fm < 0)
                or not np.isfinite(atmosphere.tail_fm) or atmosphere.tail_fm < 0):
            raise ValueError('atmosphere needs increasing ages from zero and finite nonnegative fm')
        lo = mu_bounds[0]-sigma_bounds[1]**2-12*sigma_bounds[1]
        hi = mu_bounds[1]+12*sigma_bounds[1]
        if lo < -600 or hi > 600 or (hi-lo)/log_rate_step > 100_000:
            raise ValueError('quadrature range or size exceeds numerical limits')
        self.log_rates = np.linspace(lo, hi, int(np.ceil((hi-lo)/log_rate_step))+1)
        self.step = float(self.log_rates[1]-self.log_rates[0])
        self.rates = np.exp(self.log_rates)
        # Each rate class's fraction modern: k ∫ F_atm(a) exp(-(k+lambda)a) da.
        self.radio_response = np.array([k*inner_integral(atmosphere, k+1/C14_MEAN_LIFE)
                                        for k in self.rates])

    def predict(self, mu, sigma, input_rate, times=()) -> LognormalPrediction:
        """Return stock (input × turnover), fraction modern, and f_new at each time.

        Times are in years. Stock and input must use matching carbon/area units.
        T and A retain the last prediction's turnover and mean age for diagnostics.
        """
        times = np.asarray(times, dtype=float)
        if (not np.isfinite([mu, sigma, input_rate]).all() or input_rate <= 0
                or not self.mu_bounds[0] <= mu <= self.mu_bounds[1]
                or not self.sigma_bounds[0] <= sigma <= self.sigma_bounds[1]):
            raise ValueError('mu/sigma must be within bounds and input_rate positive')
        if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0):
            raise ValueError('times must be a finite nonnegative one-dimensional array')
        self.mu, self.sigma = mu, sigma
        self.T = float(np.exp(-mu+sigma**2/2))
        self.A = self.T*np.exp(sigma**2)
        # Stock-weighted log rates are Normal(mu-sigma², sigma).
        z = (self.log_rates-(mu-sigma**2))/sigma
        weights = np.exp(-.5*z*z)*self.step/(sigma*np.sqrt(2*np.pi))
        weights[[0, -1]] *= .5
        stock = input_rate*self.T
        fm = float(np.sum(weights*self.radio_response))
        with np.errstate(over='ignore'):
            fnew = np.sum(weights*(-np.expm1(-times[:, None]*self.rates)), axis=1)
        if (not np.isfinite(stock) or stock <= 0 or not np.isfinite(fm) or fm < 0
                or not np.isfinite(fnew).all() or np.any(fnew < 0) or np.any(fnew > 1+1e-8)):
            raise FloatingPointError('nonfinite or unphysical prediction')
        return LognormalPrediction(float(stock), fm, times, fnew)
