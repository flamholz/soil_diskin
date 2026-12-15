"""Check the analytical log moments against independent density integrals."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gamma

from notebooks.experimental.plot_bulk_log_rate_moments import (
    hockey_stick_log_moments,
    powerlaw_log_moments,
)


def test_log_rate_moments_against_density_integrals_and_limits():
    for z in [1e-8, 1e-5, .0015, .2, .99]:
        t_min, t_max = 2.7, 2.7 / z
        mean, sd = powerlaw_log_moments(t_min, t_max)
        # Independently integrate K=(z+X)/t_min, X~Exp(1).
        def moment(order):
            return quad(lambda x: np.exp(-x) * np.log((z + x) / t_min)**order,
                        0, np.inf, epsabs=1e-10, epsrel=1e-10)[0]
        np.testing.assert_allclose([mean, sd**2], [moment(1), moment(2)-moment(1)**2],
                                   rtol=1e-9, atol=1e-10)
        for time in [.01, 1., 100.]:
            survival = quad(lambda x: np.exp(-x-(z+x)*time/t_min), 0, np.inf)[0]
            np.testing.assert_allclose(survival, np.exp(-time/t_max)/(1+time/t_min), rtol=1e-9)
    mean, sd = powerlaw_log_moments(2.7, 2.7e12)
    np.testing.assert_allclose([mean, sd], [-np.log(2.7)-np.euler_gamma, np.pi/np.sqrt(6)],
                               atol=1e-8, rtol=0)
    scaled = powerlaw_log_moments(27., 27000.)
    original = powerlaw_log_moments(2.7, 2700.)
    np.testing.assert_allclose(scaled, [original[0]-np.log(10), original[1]])

    # At alpha=1/2 the inverse Laplace density is Levy: K=k0/(4G), G~Gamma(1/2,1).
    k0 = 2.3
    mean, sd = hockey_stick_log_moments(k0, .5)
    def levy_moment(order):
        # Substitute G=u^2 to remove the density's square-root singularity.
        return quad(lambda u: 2*np.exp(-u*u)/gamma(.5) * np.log(k0/(4*u*u))**order,
                    0, np.inf, epsabs=1e-10, epsrel=1e-10)[0]
    np.testing.assert_allclose([mean, sd**2],
                               [levy_moment(1), levy_moment(2)-levy_moment(1)**2], rtol=1e-9)
    np.testing.assert_allclose(hockey_stick_log_moments(k0, 1), [np.log(k0), 0])
    for args in [(0, 10), (10, 1), (np.nan, 10)]:
        with pytest.raises(ValueError):
            powerlaw_log_moments(*args)
    for alpha in [0, -1, 1.1, np.nan]:
        with pytest.raises(ValueError):
            hockey_stick_log_moments(k0, alpha)
