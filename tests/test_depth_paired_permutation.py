import numpy as np
import pandas as pd
from scipy.special import exp1, ndtr
from scipy.stats import spearmanr

from notebooks.experimental.depth_paired_permutation import (
    assignments, draw_donors, prediction_grid, scores, summarize,
)
from soil_diskin.experimental.lognormal import diskin_C_of_t


def test_crossed_parameters_at_recipient_times():
    data = pd.DataFrame({
        "Duration_labeling": [4., 17., 4., 30.], "observed": [.1, .5, .5, .8],
        # The exact predictions and scaling approximations have different rank orders.
        "t_min": [.2, 1., 3., 5.], "t_max": [3., 60., 40., 20.],
        "mu": [-1., .4, -1.5, .8], "sigma": [.6, 2., 2., 1.],
    })
    grid = prediction_grid(data)
    donors = np.array([[2, 3, 1, 0], [1, 0, 3, 2]])
    batched = scores(grid, donors)
    for draw, order in enumerate(donors):
        expected = []
        tau = []
        for recipient, donor in zip(data.itertuples(), data.iloc[order].itertuples(), strict=True):
            t = recipient.Duration_labeling
            scale = exp1(donor.t_min / donor.t_max)
            scaled_t = (t + donor.t_min) / donor.t_max
            z = ((np.log(t) + donor.mu - donor.sigma**2 + np.euler_gamma)
                 / np.sqrt(donor.sigma**2 + np.pi**2 / 6))
            turnover = np.exp(-donor.mu + donor.sigma**2 / 2)
            exact = diskin_C_of_t([t], donor.mu, donor.sigma)[0] / turnover
            tau.append(np.log1p(t / donor.t_min) / (np.log(donor.t_max / donor.t_min) - np.euler_gamma))
            expected.append([np.log(scaled_t), (1 - recipient.observed) * scale,
                             1 - exp1(scaled_t) / scale, z, ndtr(z), exact])
        x, y, fl, z, phi, exact = np.transpose(expected)
        np.testing.assert_allclose(assignments(grid, order), np.transpose(expected), atol=1e-10)
        for metric, prediction in [("fl_rmse", fl), ("ln_scaling_rmse", phi), ("ln_exact_rmse", exact)]:
            rmse = np.sqrt(np.mean((prediction - data.observed)**2))
            np.testing.assert_allclose(batched[metric][draw], rmse)
        np.testing.assert_allclose(batched["fl_rho"][draw], spearmanr(x, y).statistic)
        for metric, predictor in [("ln_rho", z), ("fl_x_fnew_rho", x), ("fl_prediction_rho", fl),
                                  ("fl_tau_rho", tau), ("ln_prediction_rho", exact)]:
            np.testing.assert_allclose(batched[metric][draw], spearmanr(predictor, data.observed).statistic)


def test_within_profile_draws_preserve_each_donor_once():
    groups = [np.array([0, 3]), np.array([1, 2, 5]), np.array([4])]
    donors = draw_donors(np.random.default_rng(45), 6, 20, groups)
    for group in groups:
        expected = np.broadcast_to(group, (20, len(group)))
        np.testing.assert_array_equal(np.sort(donors[:, group], axis=1), expected)
    assert len(np.unique(donors, axis=0)) > 1


def test_permutation_tails_include_ties_and_add_one():
    matched = {"fl_rmse": .1, "fl_rho": -.5, "ln_scaling_rmse": .3,
               "ln_rho": .5, "ln_exact_rmse": .2}
    null = pd.DataFrame({
        "fl_rmse": [.2, .3, .4], "fl_rho": [-.8, -.5, -.2],
        "ln_scaling_rmse": [.2, .3, .4], "ln_rho": [.1, .2, .5],
        "ln_exact_rmse": [.2, .2, .2],
    })
    result = summarize(matched, null).set_index("metric").loc[list(matched)]
    hits = np.array([0, 2, 2, 1, 3])
    np.testing.assert_array_equal(result.tail_count, hits)
    np.testing.assert_allclose(result.permutation_p, (hits + 1) / 4)
