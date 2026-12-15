"""Normalization, ordinary-lognormal parity, and generalized parameter recovery."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import gennorm, norm

from soil_diskin.experimental.generalized_lognormal import GeneralizedLognormalDisKin, tilted_quadrature


@pytest.mark.parametrize("beta,scale", [(1.2, 1.4), (2., 3.6), (5., 8.)])
def test_density_and_rate_moments(beta, scale):
    model = GeneralizedLognormalDisKin.from_turnover(15., scale, beta)
    grid = np.exp(np.linspace(-20, 20, 100))
    np.testing.assert_allclose(model.rate_pdf(grid), gennorm.pdf(np.log(grid), beta, loc=model.mu, scale=scale)/grid,
                               rtol=2e-12, atol=1e-14)
    assert model.adaptive_resident_expectation(lambda x: 1.) == pytest.approx(1, abs=1e-8)
    u, w, moment = tilted_quadrature(scale, beta, order=0)[:3]
    assert moment == pytest.approx(0, abs=1e-8)
    assert w.sum() == pytest.approx(1)
    # Direct log-rate integration independently recovers turnover and f_new.
    lo, hi = model.mu-scale*model.edges[-1], model.mu-scale*model.edges[0]
    norm_const = beta/(2*scale*np.exp(gammaln(1/beta)))
    t = quad(lambda x: norm_const*np.exp(-abs((x-model.mu)/scale)**beta-x), lo, hi,
             points=[model.mu] if lo < model.mu < hi else None, epsabs=1e-9, limit=300)[0]
    assert t == pytest.approx(15, rel=2e-8)
    for time in [1., 35., 4000.]:
        exact = model.adaptive_resident_expectation(lambda x: -np.expm1(-np.exp(np.clip(np.log(time)+x, -745, 709))))
        assert model.cdfA(time) == pytest.approx(exact, abs=2e-8)
    np.testing.assert_allclose(model.s([0, np.inf]), [1, 0], atol=1e-14)
    np.testing.assert_allclose(model.cdfA([0, np.inf]), [0, 1], atol=1e-14)


def test_beta_two_is_ordinary_lognormal():
    mu, sigma = .68, 2.56
    model = GeneralizedLognormalDisKin(mu, np.sqrt(2)*sigma, 2)
    assert model.T == pytest.approx(np.exp(-mu+sigma**2/2), rel=1e-12)
    assert model.A == pytest.approx(np.exp(-mu+1.5*sigma**2), rel=1e-12)
    assert model.sigma_log_k == pytest.approx(sigma)
    for time in [1., 35., 4000.]:
        survival = quad(lambda z: norm.pdf(z)*np.exp(-time*np.exp(mu+sigma*z)), -12, 12, epsabs=1e-11)[0]
        fnew = quad(lambda z: norm.pdf(z)*(-np.expm1(-time*np.exp(mu-sigma**2+sigma*z))), -12, 12, epsabs=1e-11)[0]
        assert model.s(time) == pytest.approx(survival, abs=2e-10)
        assert model.cdfA(time) == pytest.approx(fnew, abs=2e-10)


def test_generalized_parameter_recovery():
    from notebooks.experimental.generalized_lognormal_scan import AtmosphericResponse, fit_site
    from soil_diskin.radiocarbon_utils import AtmC14

    response = AtmosphericResponse(AtmC14(np.array([0.]), np.array([1.]), 1.))
    for beta, scale in [(1.2, 1.4), (2., 3.6), (5., 8.)]:
        model = GeneralizedLognormalDisKin.from_turnover(15., scale, beta)
        fit = fit_site(15., response.fm(model), beta, response)
        assert fit['calibrated']
        assert fit['scale'] == pytest.approx(scale, rel=2e-7)
        assert fit['mu'] == pytest.approx(model.mu, abs=2e-7)


def test_invalid_steady_state_parameters():
    for mu, scale, beta in [(np.nan, 1, 2), (0, 0, 2), (0, 1, 1), (0, 1, .8)]:
        with pytest.raises(ValueError):
            GeneralizedLognormalDisKin(mu, scale, beta)
