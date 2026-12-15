"""The fitting cache agrees with the original adaptive model and stock scaling."""
import numpy as np

from soil_diskin.continuum_models import LognormalDisKin
from soil_diskin.experimental.lognormal import diskin_C_of_t
from soil_diskin.experimental.lognormal_quadrature import LognormalQuadrature
from soil_diskin.radiocarbon_utils import AtmC14


def test_cached_predictions_match_original_model_and_reuse_atmosphere():
    atm = AtmC14(np.array([0., 10., 30., 50.]), np.array([1.08, 1.15, 1.8, 1.]), 1.)
    model = LognormalQuadrature(atm)
    cached_response = model.radio_response
    for mu, sigma in [(-1., .8), (.1, 2.3)]:
        reference = LognormalDisKin(mu, sigma, atm)
        prediction = model.predict(mu, sigma, .2, (0., 20., 100.))
        assert model.radio_response is cached_response
        assert (model.mu, model.sigma) == (mu, sigma)
        np.testing.assert_allclose([model.T, model.A], [reference.T, reference.A], rtol=1e-14)
        np.testing.assert_allclose(prediction.stock, .2*reference.T, rtol=1e-14)
        np.testing.assert_allclose(prediction.fm, reference.calc_radiocarbon_ratio_ss()[0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(prediction.fnew,
            diskin_C_of_t(np.array([0., 20., 100.]), mu, sigma)/reference.T, rtol=1e-10, atol=1e-10)
        normalized = model.predict(mu, sigma, 1., prediction.times)
        np.testing.assert_allclose(normalized.stock, prediction.stock/.2, rtol=1e-14)
        assert normalized.fm == prediction.fm
        np.testing.assert_array_equal(normalized.fnew, prediction.fnew)
