"""Independent moment and concavity checks for the tail-only experiment."""

import numpy as np

from notebooks.experimental.slow_tail_shape_experiment import solve_tail, tail_targets
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE
from soil_diskin.radiocarbon_utils import AtmC14


def test_tail_extrema_preserve_moments_and_enclose_known_distribution():
    rates = np.array([1e-12, 1e-6, 3e-5, 1e-4, 1e-3])
    fm = rates/(rates+1/C14_MEAN_LIFE)
    weights = np.array([.05, .15, .3, .35, .15])
    mean, mean_fm = weights@rates, weights@fm
    rates = np.sort(np.r_[rates, mean])
    fm = rates/(rates+1/C14_MEAN_LIFE)
    for time in [10., 30., 100.]:
        original = weights@(-np.expm1(-time*np.array([1e-12, 1e-6, 3e-5, 1e-4, 1e-3])))
        free = solve_tail(rates, fm, mean, mean_fm, time, False)
        matched = solve_tail(rates, fm, mean, mean_fm, time, True)
        lo, hi = rates[0], rates[-1]
        analytical_lower = ((hi-mean)*(-np.expm1(-time*lo))+(mean-lo)*(-np.expm1(-time*hi)))/(hi-lo)
        np.testing.assert_allclose([x['value'] for x in free],
                                   [analytical_lower, -np.expm1(-time*mean)], atol=1e-11, rtol=0)
        assert free[0]['value']-1e-11 <= matched[0]['value'] <= original+1e-11
        assert original-1e-11 <= matched[1]['value'] <= free[1]['value']+1e-11
        for result in matched:
            np.testing.assert_allclose([result['weights'].sum(), result['weights']@rates, result['weights']@fm],
                                       [1., mean, mean_fm], atol=1e-11, rtol=1e-9)

    # Constant-atmosphere radiocarbon has the independent kernel k/(k+lambda).
    atm = AtmC14(np.array([0.]), np.array([1.]), 1.)
    target = tail_targets(.7, 2.6, 1000., atm)
    assert 0 < target['stock_mass'] < 1
    np.testing.assert_allclose(target['mean_rate']*target['stock_mass']*target['tau'],
                               target['input_mass'], rtol=1e-14)
    assert target['quadrature_error'] < 1e-10
