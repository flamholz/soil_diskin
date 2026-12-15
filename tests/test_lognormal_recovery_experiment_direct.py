"""Noiseless synthetic recovery under a constant atmosphere has a unique solution."""
import numpy as np

from notebooks.experimental.lognormal_recovery_experiment_direct import recover_one
from soil_diskin.experimental.lognormal import cached_radiocarbon
from soil_diskin.radiocarbon_utils import AtmC14


def test_recovers_known_parameters_from_synthetic_observations():
    atm = AtmC14(np.array([0.]), np.array([1.]), 1.)
    evaluator = cached_radiocarbon(atm)
    for mu, sigma in [(-1., 2.5), (.5, 1.8)]:
        result = recover_one(atm, evaluator, mu, sigma)
        assert result['calibration_status'] == 'calibrated'
        np.testing.assert_allclose([result['mu_fit'], result['sigma_fit']], [mu, sigma], atol=1e-7)
        np.testing.assert_allclose(result['model_turnover_years'], np.exp(sigma**2/2-mu), rtol=1e-10)
        np.testing.assert_allclose(result['fm_pred'], result['fm_true'], atol=1e-10)
