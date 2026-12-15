"""Symmetric generalized normal log rates, with finite steady-state moments.

p(k) = beta / (2*scale*Gamma(1/beta)*k)
       * exp(-abs((ln(k)-mu)/scale)**beta).

beta=2 is lognormal with sigma=scale/sqrt(2). This implementation requires
beta>1, so all rate moments exist for every scale. For beta<1 turnover diverges;
the beta=1 Laplace endpoint has finite turnover only when scale<1.
Definition: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gennorm.html
"""

from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln, roots_legendre


@lru_cache(maxsize=4)
def _legendre(n):
    return roots_legendre(n)


@lru_cache(maxsize=512)
def tilted_quadrature(scale, beta, order=1, n=192):
    """Integrate exp(order*scale*u - |u|**beta) around its mode.

    u=(mu-ln(k))/scale. order=0 gives input weights; order=1 gives resident
    carbon weights. Bounds cut off density 50 log units below its maximum,
    not at a fixed rate or an input-distribution quantile.
    """
    if not np.isfinite([scale, beta, order]).all() or scale <= 0 or beta <= 1 or order < 0:
        raise ValueError("scale>0, beta>1 and order>=0 must be finite")
    tilt = order * scale
    mode = (tilt / beta)**(1 / (beta - 1)) if tilt else 0.
    peak = (beta - 1) * mode**beta

    def centered(u):
        return tilt * (u - mode) - (np.abs(u)**beta - mode**beta)

    width = 1. if not mode else (beta * (beta - 1) * mode**(beta - 2))**-.5
    left, right = mode - width, mode + width
    while centered(left) > -50:
        left = mode - 2 * (mode - left)
    while centered(right) > -50:
        right = mode + 2 * (right - mode)
    lo = brentq(lambda u: centered(u) + 50, left, mode)
    hi = brentq(lambda u: centered(u) + 50, mode, right)
    edges = np.unique([lo, np.clip(0., lo, hi), mode, hi])
    nodes, weights = _legendre(n)
    u = np.concatenate([(a + b) / 2 + (b - a) / 2 * nodes for a, b in zip(edges[:-1], edges[1:])])
    w = np.concatenate([(b - a) / 2 * weights for a, b in zip(edges[:-1], edges[1:])])
    w *= np.exp(centered(u))
    integral = w.sum()
    log_moment = np.log(beta / 2) - gammaln(1 / beta) + peak + np.log(integral)
    return u, w / integral, float(log_moment), edges, float(peak), float(integral)


class GeneralizedLognormalDisKin:
    """Input log rates are GeneralizedNormal(mu, scale, beta), in year units."""

    def __init__(self, mu, scale, beta=2., n=192):
        self.mu, self.scale, self.beta = float(mu), float(scale), float(beta)
        if not self.params_valid():
            raise ValueError("finite mu, scale>0 and beta>1 required")
        self.n = n
        self.u, self.resident_weights, log_moment, self.edges, self.peak, self.integral = tilted_quadrature(
            self.scale, self.beta, n=n)
        self.log_T = log_moment - self.mu
        self.T = float(np.exp(self.log_T))
        self.log_rates = self.mu - self.scale * self.u

    @classmethod
    def from_turnover(cls, turnover, scale, beta, n=192):
        """Solve mu exactly from T=exp(-mu)*E[exp(-scale*Z)]."""
        if not np.isfinite(turnover) or turnover <= 0:
            raise ValueError("turnover must be positive and finite")
        log_moment = tilted_quadrature(float(scale), float(beta), n=n)[2]
        return cls(log_moment - np.log(turnover), scale, beta, n=n)

    def params_valid(self):
        return bool(np.isfinite([self.mu, self.scale, self.beta]).all()
                    and self.scale > 0 and self.beta > 1)

    @property
    def sigma_log_k(self):
        return self.scale * np.exp((gammaln(3 / self.beta) - gammaln(1 / self.beta)) / 2)

    @property
    def log_A(self):
        return tilted_quadrature(self.scale, self.beta, order=2, n=self.n)[2] - 2*self.mu - self.log_T

    @property
    def A(self):
        return np.inf if self.log_A > np.log(np.finfo(float).max) else float(np.exp(self.log_A))

    def rate_pdf(self, k):
        k = np.asarray(k, dtype=float)
        valid = (k > 0) & np.isfinite(k)
        safe = np.where(valid, k, 1.)
        log_density = (np.log(self.beta / (2*self.scale)) - gammaln(1 / self.beta)
                       - np.log(safe) - np.abs((np.log(safe) - self.mu) / self.scale)**self.beta)
        return np.where(np.isnan(k), np.nan, np.where(valid, np.exp(log_density), 0.))

    @staticmethod
    def _rate_response(t, log_rates, new=False):
        t = np.asarray(t, dtype=float)
        if np.any(np.isnan(t)) or np.any(t < 0):
            raise ValueError("nonnegative ages required")
        with np.errstate(divide="ignore"):
            kt = np.exp(np.clip(np.log(t)[..., None] + log_rates, -745, 709))
        response = -np.expm1(-kt) if new else np.exp(-kt)
        return np.where(t[..., None] == 0, 0. if new else 1., response)

    def s(self, t):
        u, w = tilted_quadrature(self.scale, self.beta, order=0, n=self.n)[:2]
        return self._rate_response(t, self.mu - self.scale*u) @ w

    def pA(self, t):
        return self.s(t) / self.T

    def cdfA(self, t):
        return self._rate_response(t, self.log_rates, new=True) @ self.resident_weights

    def adaptive_resident_expectation(self, response):
        """Independent adaptive integration; response takes natural log rates."""
        mode = (self.scale / self.beta)**(1 / (self.beta - 1))

        def integrand(u):
            centered = self.scale*(u-mode) - (abs(u)**self.beta-mode**self.beta)
            return np.exp(centered) / self.integral * response(self.mu-self.scale*u)

        return sum(quad(integrand, a, b, epsabs=2e-10, epsrel=2e-9, limit=200)[0]
                   for a, b in zip(self.edges[:-1], self.edges[1:]))
