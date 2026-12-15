"""Independent checks for the shuffle statistics and resolved radiocarbon fit."""

import numpy as np
from scipy.special import gammaln
from scipy.stats import linregress, spearmanr

from notebooks.experimental.bulk_log_rate_shuffle import (
    fit_hockey_row,
    hockey_evaluator,
    statistics,
)
from soil_diskin.constants import LAMBDA_14C


def test_statistics_and_hockey_fit():
    x = np.array([[1., 2., 2., 4.], [-2., 0., 1., 3.]])
    y = np.array([[3., 2., 4., 7.], [4., 3., 0., -1.]])
    result = statistics(x, y)
    for i in range(len(x)):
        fit = linregress(x[i], y[i])
        np.testing.assert_allclose(result["pearson_r"][i], fit.rvalue)
        np.testing.assert_allclose(result["slope_sd_on_mean"][i], fit.slope)
        np.testing.assert_allclose(result["intercept"][i], fit.intercept)
        np.testing.assert_allclose(result["spearman_rho"][i], spearmanr(x[i], y[i]).statistic)

    def constant_atmosphere(age):
        return np.ones_like(age)
    evaluate = hockey_evaluator(interpolator=constant_atmosphere)
    for turnover in [3., 20., 80.]:
        # A single-rate model in a constant atmosphere has a known exact Fm.
        np.testing.assert_allclose(evaluate(1/turnover, 1., turnover),
                                   1/(1+LAMBDA_14C*turnover), rtol=1e-9)
    fine = hockey_evaluator(order=8, interpolator=constant_atmosphere)
    turnover, alpha = 15., .2
    k0 = np.exp(gammaln(1+1/alpha))/turnover
    target = fine(k0, alpha, turnover)
    fit = fit_hockey_row(turnover, [target], evaluate)[0]
    np.testing.assert_allclose(fit["alpha"], alpha, rtol=1e-7)
    np.testing.assert_allclose(fit["k0"], k0, rtol=1e-6)
    assert fit["root_count"] == 1
    assert abs(fit["fm_residual"]) < 1e-9
