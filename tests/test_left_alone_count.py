"""The counter of note 0008 (item 83): it finds every exact width, including a pair inside one step of a fit's grid,
and its smooth Fm agrees with closed forms."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from notebooks.experimental import left_alone_count as count
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.continuum_models import LogUniformDisKin, WeibullDisKin
from soil_diskin.powerlaw_calibration import WIDTH_GRID

COARSE = WIDTH_GRID[WIDTH_GRID <= 40]  # the pipeline's own width grid, steps of 0.25


def powerlaw_fm(width, turnover=1.):
    return count.powerlaw_sum().exact(count.powerlaw_at(turnover, width))


def sign_changes(widths, target):
    errors = np.array([powerlaw_fm(w) for w in widths]) - target
    return np.flatnonzero(errors[:-1] * errors[1:] < 0)


def test_the_counter_finds_both_widths_of_item_67s_pipeline_twin():
    """Note 0006: at turnover 1 year and Fm 1.12 the pipeline's power law took width 4.44; the broadest is 7.46."""
    (roots,), _ = count.roots_on(powerlaw_fm, COARSE, [1.12])
    np.testing.assert_allclose(roots, [4.43818283666545, 7.455076154833874], rtol=1e-9)
    for root in roots:
        assert abs(powerlaw_fm(root) - 1.12) < 1e-12


def test_the_counter_finds_a_pair_inside_one_step_of_the_grid():
    """Just under Fm's peak the two exact widths lie 0.008 apart, inside one 0.25 step, where the grid's values show
    no change of sign: a search for sign changes on this grid finds neither."""
    peak = minimize_scalar(lambda w: -powerlaw_fm(w), bounds=(4.4, 7.5), method='bounded', options=dict(xatol=1e-12))
    target = -peak.fun - 1e-7
    (roots,), _ = count.roots_on(powerlaw_fm, COARSE, [target])
    assert len(roots) == 2
    assert roots[0] < peak.x < roots[1] and roots[1] - roots[0] < .02
    step = np.searchsorted(COARSE, roots, side='right') - 1
    assert step[0] == step[1]
    assert len(sign_changes(COARSE, target)) == 0
    for root in roots:
        assert abs(powerlaw_fm(root) - target) < 1e-12


def test_the_counter_finds_one_width_in_a_nearby_single_root_case():
    """Fm 1.08 at the same turnover lies below Fm at the narrowest width (1.087), so only the falling side meets it."""
    (roots,), _ = count.roots_on(powerlaw_fm, COARSE, [1.08])
    np.testing.assert_allclose(roots, [9.686411827381125], rtol=1e-9)
    assert len(sign_changes(COARSE, 1.08)) == 1


def test_the_log_uniform_counter_finds_both_widths_and_one():
    """The log-uniform model at turnover 1 year: Fm rises from 1.0865 to 1.1807 (log_width 43) and falls to 0.80."""
    two = count.loguniform_roots(1., 1.12, 1e-3, 5000., (1e-10, 1e4))['roots']
    assert len(two) == 2 and two[0] < 43 < two[1]
    one = count.loguniform_roots(1., 1.07, 1e-3, 5000., (1e-10, 1e4))['roots']
    assert len(one) == 1 and one[0] > 43
    for width in two + one:
        model = LogUniformDisKin(count.loguniform_k_min(1., width), width)
        assert abs(model.T - 1) < 1e-12
        assert abs(count.rule_fm(model) - (1.12 if width in two else 1.07)) < 1e-9


@pytest.mark.parametrize('k', [1e-3, .05, 2.])
def test_the_fixed_node_fm_of_an_exponential_is_its_closed_form(k):
    """Weibull at shape 1 is first-order decay: Fm = k times the atmosphere's Laplace transform at k + lambda."""
    atm = count.atmosphere()
    assert abs(count.rule_fm(WeibullDisKin(k, 1., atm=atm)) - k * atm.laplace(k + LAMBDA_14C)) < 1e-12


@pytest.mark.parametrize('turnover, width', [(1., .5), (1., 11.), (300., 4.4), (300., 25.)])
def test_the_fixed_node_fm_of_the_power_law_is_its_exact_sum(turnover, width):
    model = count.powerlaw_at(turnover, width)
    assert abs(count.rule_fm(model) - count.powerlaw_sum().exact(model)) < 1e-12


@pytest.mark.parametrize('turnover, width', [(1., .01), (10., 3.), (50., 30.), (500., 300.)])
def test_the_log_uniform_fm_is_its_rate_integral(turnover, width):
    """Both smooth log-uniform Fm against a tight quadrature of the atmosphere's Laplace transform over log rates."""
    atm = count.atmosphere()
    k_min = count.loguniform_k_min(turnover, width)
    a = np.log(k_min)
    integral = quad(lambda u: atm.laplace(np.exp(u) + LAMBDA_14C), a, min(a + width, 70.),
                    epsabs=0, epsrel=1e-13, limit=500)[0]
    expected = k_min * integral / -np.expm1(-width)
    assert abs(count.loguniform_fm(k_min, width) - expected) < 1e-9
    assert abs(count.rule_fm(LogUniformDisKin(k_min, width, atm=atm)) - expected) < 1e-12


def test_a_saved_fit_on_the_narrower_width_is_counted_and_one_on_the_broadest_is_not():
    roots = [4.43818283666545, 7.455076154833874]
    assert count.match(roots, 4.4381828, exact=True)['took_narrower']
    assert not count.match(roots, 7.4550762, exact=True)['took_narrower']
    assert not count.match(roots[1:], 7.4550762, exact=True)['took_narrower']
    assert not count.match(roots, 4.4381828, exact=False)['took_narrower']  # an approximate fit took no width
    # For a shape whose smallest value is the broadest (the hockey stick's alpha, Weibull's alpha).
    assert count.match([.2, .5], .5, exact=True, broadest_is_lowest=True)['took_narrower']
