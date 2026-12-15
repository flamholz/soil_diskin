"""Independent rate-mixture checks for the GIG model and its calibration."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import geninvgauss

from soil_diskin.experimental.soft_cutoff import GIGPowerLawDisKin
from soil_diskin.radiocarbon_utils import AtmC14


@pytest.mark.parametrize("alpha,beta,epsilon", [
    (np.exp(-np.euler_gamma), .06, 1e-3),
    (np.exp(-np.euler_gamma) / 2, 3e-5, 1e-3),
    (0., .01, 1e-3),
    (-.5, 2., .3), (1., 1., 1.), (2., .5, 1e-5),
    (.281, 1e4, 1.),  # unscaled Bessel K underflows for larger products
])
def test_rate_mixture_identities(alpha, beta, epsilon):
    model = GIGPowerLawDisKin(beta, epsilon, alpha, atm=AtmC14(np.array([0.]), np.array([1.])))
    distribution = geninvgauss(alpha, model.z0, scale=np.sqrt(epsilon / beta))
    rates = np.geomspace(epsilon / 100, 100 / beta, 1001)
    np.testing.assert_allclose(model.rate_pdf(rates), distribution.pdf(rates), rtol=2e-10, atol=1e-12)
    # Integrate in ln(k), with the appropriate Jacobian for each moment.
    lo, hi = np.log(min(epsilon / 100, 1 / beta / 100)), np.log(max(100 / beta, 100 * epsilon))
    def integrate(response):
        return quad(lambda u: np.exp(u) * model.rate_pdf(np.exp(u)) * response(np.exp(u)),
                    lo, hi, epsabs=1e-10, epsrel=2e-10, limit=300)[0]
    assert integrate(lambda k: 1) == pytest.approx(1., abs=2e-10)
    assert integrate(lambda k: 1 / k) == pytest.approx(model.T, rel=2e-9)
    assert integrate(lambda k: 1 / k**2) / model.T == pytest.approx(model.A, rel=2e-9)
    for t in (.01, 1., 100., 10000.):
        assert integrate(lambda k: np.exp(-k * t)) == pytest.approx(model.s(t), abs=2e-10)
        assert integrate(lambda k: -np.expm1(-k * t) / k) / model.T == pytest.approx(model.cdfA(t), abs=2e-10)
    t = model.T
    h = t * 1e-4
    assert (np.log(model.s(t - h)) - np.log(model.s(t + h))) / (2*h) == pytest.approx(model.hazard(t), rel=2e-7)
    assert (model.cdfA(t + h) - model.cdfA(t - h)) / (2*h) == pytest.approx(model.pA(t), rel=2e-7)
    np.testing.assert_array_equal(model.s([0, np.inf]), [1, 0])
    np.testing.assert_array_equal(model.cdfA([0, np.inf]), [0, 1])
    np.testing.assert_array_equal(model.rate_pdf([-1, 0, np.inf]), [0, 0, 0])


def test_extreme_scaled_bessel_and_invalid_parameters():
    model = GIGPowerLawDisKin(1e5, 1e5, .281, atm=AtmC14(np.array([0.]), np.array([1.])))
    assert model.T == pytest.approx(1., rel=1e-5)
    assert model.s(1.) == pytest.approx(np.exp(-1), rel=1e-5)
    assert model.cdfA(1.) == pytest.approx(1-np.exp(-1), rel=1e-5)
    for beta, epsilon, alpha in [(0, 1, .5), (1, -1, .5), (np.inf, 1, .5), (1, 1, np.nan)]:
        with pytest.raises(ValueError):
            GIGPowerLawDisKin(beta, epsilon, alpha, atm=AtmC14(np.array([0.]), np.array([1.])))
    with pytest.raises(ValueError):
        model.s(-1)


def test_fit_recovers_parameters_and_resident_radiocarbon():
    from notebooks.experimental.soft_cutoff_powerlaw import ALPHAS, RateQuadrature, fit_site
    from soil_diskin.radiocarbon_utils import AtmC14

    # A constant atmosphere gives an independent age-domain Fm integral.
    quadrature = RateQuadrature(AtmC14(np.array([0.]), np.array([1.]), 1.))
    for alpha in [0., *ALPHAS, 1.]:
        model = GIGPowerLawDisKin(.025, .0008, alpha, atm=AtmC14(np.array([0.]), np.array([1.])))
        fm = quad(model.radiocarbon_age_integrand, 0, np.inf, epsabs=1e-10, limit=300)[0]
        assert quadrature.fm(model) == pytest.approx(fm, abs=2e-9)
        fit = fit_site(model.T, fm, alpha, quadrature)
        assert fit["calibrated"]
        np.testing.assert_allclose([fit["beta"], fit["epsilon"]], [.025, .0008], rtol=1e-7)


def test_zero_alpha_can_fit_beyond_original_beta_bound():
    from notebooks.experimental.soft_cutoff_alpha_sweep import fit_sweep_site
    from notebooks.experimental.soft_cutoff_powerlaw import RateQuadrature
    from soil_diskin.radiocarbon_utils import AtmC14

    quadrature = RateQuadrature(AtmC14(np.array([0.]), np.array([1.]), 1.))
    model = GIGPowerLawDisKin(1e-270, .0008, 0., atm=AtmC14(np.array([0.]), np.array([1.])))
    fit = fit_sweep_site(model.T, quadrature.fm(model), 0., quadrature)
    assert fit["calibrated"] and fit["log10_beta_lower_bound"] < -270
    np.testing.assert_allclose(np.log10(fit["beta"]), -270., atol=1e-6)
    assert fit["epsilon"] == pytest.approx(.0008, rel=1e-7)


@pytest.mark.parametrize("alpha,beta,epsilon", [
    (np.exp(-np.euler_gamma), .06, 1e-3),
    (np.exp(-np.euler_gamma) / 2, 3e-5, 1e-3),
    (1., 1., 1.), (2., .5, 1e-5), (.3, 10., 1e-2),
])
def test_matches_pipeline_soft_cutoff_at_mapped_parameters(alpha, beta, epsilon):
    """GIGPowerLawDisKin(beta, epsilon, alpha) is the pipeline's SoftCutoffPowerLawDisKin(t_min=beta, t_max=1/epsilon, alpha)."""
    from soil_diskin.continuum_models import SoftCutoffPowerLawDisKin
    atm = AtmC14(np.array([0.]), np.array([1.]))
    ours = GIGPowerLawDisKin(beta, epsilon, alpha, atm=atm)
    pipeline = SoftCutoffPowerLawDisKin(beta, 1 / epsilon, alpha, atm=atm)
    assert ours.T == pytest.approx(pipeline.T, rel=1e-12)
    assert ours.A == pytest.approx(pipeline.A, rel=1e-12)
    t = np.geomspace(1e-3, 1e4, 41) * beta
    np.testing.assert_allclose(ours.s(t), pipeline.s(t), rtol=1e-10, atol=1e-300)
    np.testing.assert_allclose(ours.cdfA(t), pipeline.cdfA(t), rtol=1e-10, atol=1e-14)
