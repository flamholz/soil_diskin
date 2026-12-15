"""Check mixture bounds against exhaustive small-grid vertex enumeration."""

from itertools import combinations

import numpy as np

from notebooks.experimental.slow_tail_identifiability_experiment import RateMixture
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE


def test_bounds_match_vertices_and_preserve_physical_moments():
    rates = np.array([1e-12, 1e-5, .001, .1, 1., 1e5])
    h = rates/(rates+1/C14_MEAN_LIFE)
    q = np.array([.1, .15, .3, .25, .2-1e-8, 1e-8])
    turnover, fm = 1/np.sum(q*rates), np.sum(q*h)
    response = -np.expm1(-30*rates)
    model = RateMixture(rates, h, turnover, fm)
    result = model.extrema(response)
    # Enumerate vertices in the original resident-weight coordinates.
    values = []
    matrix, target = np.array([np.ones(len(rates)), rates, h]), np.array([1., 1/turnover, fm])
    for support in combinations(range(len(rates)), 3):
        weights = np.linalg.solve(matrix[:, support], target)
        if weights.min() >= 0:
            values.append(np.sum(weights*response[list(support)]))
    np.testing.assert_allclose([s['value'] for s in result], [min(values), max(values)], atol=1e-10, rtol=0)
    for solution in result:
        weights = solution['weights']
        assert weights.min() >= 0
        np.testing.assert_allclose([weights.sum(), np.sum(weights*rates), np.sum(weights*h)],
                                   target, atol=1e-10, rtol=1e-10)
    fixed = RateMixture(rates, h, turnover, fm, cutoff=1000., tail_mass=.25).extrema(response)
    original = np.sum(q*response)
    assert result[0]['value'] <= fixed[0]['value']+1e-10 <= original+2e-10
    assert original-2e-10 <= fixed[1]['value']-1e-10 <= result[1]['value']
    for solution in fixed:
        np.testing.assert_allclose(solution['weights'][rates < .001].sum(), .25, atol=1e-10)


def test_infeasible_support_is_reported_without_compromise():
    rates = np.array([.01, .1, 1.])
    h = rates/(rates+1/C14_MEAN_LIFE)
    model = RateMixture(rates, h, turnover=10., fm=.8)
    assert model.extrema(-np.expm1(-10*rates)) is None
