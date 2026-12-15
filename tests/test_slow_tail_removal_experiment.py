"""Independent quadrature and grouped-scoring checks for truncated rate fits."""
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm

from notebooks.experimental.slow_tail_removal_experiment import (
    TruncatedEvaluator, cluster_scores, fit_truncated, pin_mu, truncated_log_turnover,
)
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE
from soil_diskin.radiocarbon_utils import AtmC14


def test_truncated_prediction_fit_and_location_weighting():
    atm = AtmC14(np.array([0.]), np.array([1.]), 1.)
    evaluate = TruncatedEvaluator(atm)
    tau, sigma, cutoff = 15., 3., 10000.
    mu = pin_mu(tau, sigma, cutoff)
    np.testing.assert_allclose(np.exp(truncated_log_turnover(mu, sigma, cutoff)), tau, rtol=1e-10)
    lc, m = -np.log(cutoff), mu-sigma*sigma
    normalization = norm.sf((lc-m)/sigma)
    def density(u):
        return norm.pdf((u-m)/sigma)/sigma/normalization
    fm = quad(lambda u: density(u)*np.exp(u)/(np.exp(u)+1/C14_MEAN_LIFE), lc, m+12*sigma,
              epsabs=1e-11)[0]
    fnew = quad(lambda u: density(u)*(-np.expm1(-30*np.exp(u))), lc, m+12*sigma, epsabs=1e-11)[0]
    pred = evaluate.predict(tau, sigma, cutoff, [30.])
    np.testing.assert_allclose([pred['fm'], pred['fnew'][0]], [fm, fnew], atol=1e-7, rtol=0)
    fit = fit_truncated(evaluate, tau, fm, cutoff)
    assert fit['calibration_status'] == 'calibrated'
    np.testing.assert_allclose(fit['sigma'], sigma, atol=1e-5)
    assert evaluate.support_fm_floor(1000) > .8
    assert fit_truncated(evaluate, tau, .5, 1000)['calibration_status'] == 'fm_compromise'
    limit = evaluate.predict(tau, np.inf, cutoff, [30.])
    alpha = cutoff/(cutoff-tau)
    reference = quad(lambda y: alpha*np.exp(-alpha*y)*(-np.expm1(-30*np.exp(y)/cutoff)),
                     0., 50., epsabs=1e-11)[0]
    np.testing.assert_allclose(limit['fnew'][0], reference, atol=1e-7, rtol=0)
    data = pd.DataFrame(dict(Latitude=[0., 0., 1.], Longitude=[0., 0., 0.],
        predicted_fnew=[.1, .3, .4], baseline_fnew=[.2, .2, .2], observed_fnew=[0., 0., 0.]))
    scores = cluster_scores(data, draws=100)
    np.testing.assert_allclose(scores['rmse'], np.sqrt(((.01+.09)/2+.16)/2))
    np.testing.assert_allclose(scores['record_rmse'], np.sqrt((.01+.09+.16)/3))
    assert scores['n_locations'] == 2 and scores['n_records'] == 3
