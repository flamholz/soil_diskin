"""Yinon's soft-cutoff power law, parameterized by (beta, epsilon); used only by experiments.

This is the same generalized inverse Gaussian rate density as
soil_diskin.continuum_models.SoftCutoffPowerLawDisKin, which the pipeline uses:
beta here is t_min there, and epsilon is 1/t_max. This version allows any real
alpha and either order of the two timescales, adds the rate density and the
hazard, and works in log space. See docs/decisions/0001-organize-experimental-and-merge-main.md.
"""
import numpy as np
from scipy.special import kve

from soil_diskin.constants import GAMMA
from soil_diskin.continuum_models import AbstractDiskinModel


class GIGPowerLawDisKin(AbstractDiskinModel):
    """Power-law input rates with smooth fast/slow cutoffs (a GIG density).

    p(k) ∝ k**(alpha-1) exp(-beta*k - epsilon/k), k > 0.
    beta is in years; epsilon is in year⁻¹ and is NOT a minimum rate.
    alpha is the exponent (called beta in GeneralPowerLawDisKin).
    All real alpha are allowed when beta and epsilon are strictly positive.

    SciPy equivalent: geninvgauss(alpha, 2*sqrt(epsilon*beta),
                                 scale=sqrt(epsilon/beta)).
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.geninvgauss.html
    """

    def __init__(self, beta, epsilon, alpha=np.exp(-GAMMA), atm=None):
        super().__init__(atm=atm)
        self.beta, self.epsilon, self.alpha = float(beta), float(epsilon), float(alpha)
        if not self.params_valid():
            raise ValueError("beta and epsilon must be positive and finite; alpha must be finite")
        self.z0 = 2 * np.sqrt(self.epsilon) * np.sqrt(self.beta)
        scale = np.sqrt(self.beta) / np.sqrt(self.epsilon)
        self.T = scale * kve(alpha - 1, self.z0) / kve(alpha, self.z0)
        self.A = scale * kve(alpha - 2, self.z0) / kve(alpha - 1, self.z0)

    def params_valid(self):
        return (np.isfinite([self.beta, self.epsilon, self.alpha]).all()
                and self.beta > 0 and self.epsilon > 0)

    def log_rate_pdf(self, k):
        """Log input-rate density with respect to dk; -inf outside k > 0."""
        k = np.asarray(k, dtype=float)
        safe = np.where((k > 0) & np.isfinite(k), k, 1.)
        # Complete the square to cancel the large exp(z0) in scaled K_alpha.
        value = ((self.alpha - 1) * np.log(safe)
                 - (np.sqrt(self.beta * safe) - np.sqrt(self.epsilon / safe))**2
                 - np.log(2.) - self.alpha / 2 * (np.log(self.epsilon) - np.log(self.beta))
                 - np.log(kve(self.alpha, self.z0)))
        value = np.where((k > 0) & np.isfinite(k), value, -np.inf)
        return np.where(np.isnan(k), np.nan, value)

    def rate_pdf(self, k):
        """Normalized input-rate density p(k), tending to zero at both ends."""
        return np.exp(self.log_rate_pdf(k))

    def _log_laplace(self, t, order):
        """Log Laplace transform of GIG(order, beta, epsilon)."""
        t = np.asarray(t, dtype=float)
        if np.any(np.isnan(t)) or np.any(t < 0):
            raise ValueError("ages must be nonnegative and not NaN")
        finite_t = np.where(np.isinf(t), 0., t)
        ratio = finite_t / self.beta
        root = np.sqrt(1 + ratio)
        z = self.z0 * root
        # Rationalize z-z0 and use log1p for ages much smaller than beta.
        value = (-order / 2 * np.log1p(ratio)
                 + np.log(kve(order, z)) - np.log(kve(order, self.z0))
                 - self.z0 * ratio / (root + 1))
        return np.where(np.isinf(t), -np.inf, np.minimum(value, 0.))

    def s(self, t):
        return np.exp(self._log_laplace(t, self.alpha))

    def hazard(self, t):
        """-d log(s)/dt; equivalent to alpha/(beta+t) plus the K_(alpha-1) term."""
        t = np.asarray(t, dtype=float)
        if np.any(np.isnan(t)) or np.any(t < 0):
            raise ValueError("ages must be nonnegative and not NaN")
        b = self.beta + np.where(np.isinf(t), 0., t)
        z = 2 * np.sqrt(self.epsilon * b)
        value = np.sqrt(self.epsilon / b) * kve(self.alpha + 1, z) / kve(self.alpha, z)
        return np.where(np.isinf(t), 0., value)

    def cdfA(self, t):
        """Steady-state new-carbon fraction ∫_0^t s(a) da / T.

        Resident rates p(k)/(k*T) are GIG with exponent alpha-1.
        Their Laplace transform is the fraction of old carbon remaining.
        """
        return -np.expm1(self._log_laplace(t, self.alpha - 1))
