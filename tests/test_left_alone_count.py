"""The counter of note 0008 (item 83): it finds every exact width, including a pair inside one step of a fit's grid,
and its smooth Fm agrees with closed forms."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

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


# ---------------------------------------------------------------- roots where the allowed widths end between samples
# Class (note 0008, review of item 83): a root is lost whenever the allowed widths end between two mesh samples, or
# an allowed run holds one sample, since the search ran only between allowed samples. Expected roots are written
# from each case's formula, or solved apart from roots_on.

MESH = np.linspace(0., 1., 11)  # samples 0.1 apart


def on(f, lo=-np.inf, hi=np.inf):
    """f where lo <= x <= hi, NaN elsewhere: a fit's bounds."""
    return lambda x: f(x) if lo <= x <= hi else np.nan


def test_a_root_between_the_last_allowed_sample_and_the_upper_end_is_found():
    (roots,), _ = count.roots_on(on(lambda x: x - .95, hi=.97), MESH, [0.])
    np.testing.assert_allclose(roots, [.95], rtol=1e-12)


def test_a_crossing_between_the_lower_end_and_the_first_allowed_sample_is_found():
    (roots,), _ = count.roots_on(on(lambda x: x - .35, lo=.303), MESH, [0.])
    np.testing.assert_allclose(roots, [.35], rtol=1e-12)


def test_a_second_root_near_the_upper_end_is_found():
    (roots,), _ = count.roots_on(on(lambda x: (x - .45) * (x - .96), hi=.97), MESH, [0.])
    np.testing.assert_allclose(roots, [.45, .96], rtol=1e-12)


def test_an_allowed_run_of_one_sample_is_searched():
    (roots,), _ = count.roots_on(on(lambda x: x - .41, lo=.38, hi=.42), MESH, [0.])
    np.testing.assert_allclose(roots, [.41], rtol=1e-12)


def test_a_root_past_the_upper_end_does_not_count():
    """The control: (x - 0.45)(x - 0.99) has a second zero at 0.99, outside the bound 0.97."""
    (roots,), _ = count.roots_on(on(lambda x: (x - .45) * (x - .99), hi=.97), MESH, [0.])
    np.testing.assert_allclose(roots, [.45], rtol=1e-12)


def test_the_fixed_shortest_age_root_just_below_its_feasible_end_is_found():
    """The review's case: record 99 at t_min 1.2915; its exact width 10.570925866746075 (alpha 0.99999911) lies past
    the last allowed sample 10.57, and the exponent stops being allowed near 10.57097."""
    found = count.fixed_tmin_roots(12.9077955683723, 0.8791602508255012, 1.291549665014884)
    np.testing.assert_allclose(found['roots'], [10.570925866746075], rtol=1e-12)


LOGUNIFORM_MESH = np.exp(np.r_[np.arange(np.log(1e-3), np.log(5000.), .002), np.log(5000.)])  # loguniform_roots'


def loguniform_exact_widths(fm, turnover=1.):
    """The two exact log_widths at turnover 1 year and Fm 1.12, solved by Brent on either side of Fm's peak (43)."""
    def error(width):
        return count.loguniform_fm(count.loguniform_k_min(turnover, width), width) - fm
    return brentq(error, 1., 43.), brentq(error, 43., 5000.)


def samples_around(width):
    i = np.searchsorted(LOGUNIFORM_MESH, width) - 1
    return LOGUNIFORM_MESH[i], LOGUNIFORM_MESH[i + 1]


def test_the_log_uniform_count_finds_a_second_width_just_inside_its_k_min_bound():
    """k_min falls with log_width, so a lower bound on k_min ends the widths: here between the broader root and the
    next sample."""
    narrow, broad = loguniform_exact_widths(1.12)
    end = (broad + samples_around(broad)[1]) / 2
    roots = count.loguniform_roots(1., 1.12, 1e-3, 5000., (count.loguniform_k_min(1., end), 1e4))['roots']
    np.testing.assert_allclose(roots, [narrow, broad], rtol=1e-9)


def test_the_log_uniform_count_finds_a_width_just_above_its_lower_end():
    narrow, broad = loguniform_exact_widths(1.12)
    end = (samples_around(narrow)[0] + narrow) / 2
    roots = count.loguniform_roots(1., 1.12, 1e-3, 5000., (1e-10, count.loguniform_k_min(1., end)))['roots']
    np.testing.assert_allclose(roots, [narrow, broad], rtol=1e-9)


def test_the_log_uniform_count_leaves_out_a_width_just_past_its_bound():
    """The control at a real fit: the bound ends the widths between the last sample and the broader root."""
    narrow, broad = loguniform_exact_widths(1.12)
    end = (samples_around(broad)[0] + broad) / 2
    roots = count.loguniform_roots(1., 1.12, 1e-3, 5000., (count.loguniform_k_min(1., end), 1e4))['roots']
    np.testing.assert_allclose(roots, [narrow], rtol=1e-9)


def test_the_jump_scan_tells_an_exact_crossing_from_a_jump_over_the_target(monkeypatch):
    """Along a family whose pipeline Fm error is x - 0.3 (continuous) below 0.5, then 3e-5, stepping to -2e-5 at 0.7:
    the first crossing reaches the target, the second jumps over it, leaving a residual of 2e-5."""
    def stepped(x):
        return x - .3 if x < .5 else (3e-5 if x < .7 else -2e-5)
    monkeypatch.setattr(count, 'pipeline_exact_fm', stepped)
    scan = count.jump_scan(lambda x: x, .5, 0., 1e-6, .45, smooth_roots=[.3])
    assert scan['scan_crossings'] == 2 and scan['scan_exact_crossings'] == 1 and scan['scan_jump_crossings'] == 1
    widths = [float(x) for x in scan['scan_crossing_widths'].split()]
    np.testing.assert_allclose(widths, [.3, .7], atol=1e-12)
    residuals = [float(x) for x in scan['scan_crossing_residuals'].split()]
    assert residuals[0] < 1e-12 and residuals[1] == pytest.approx(2e-5)
    assert scan['scan_smooth_roots'] == 1


def test_a_root_near_the_end_of_a_piece_solved_in_log_width_is_found():
    """all_roots solves a piece spanning a decade in log x, and exp(log(47.4)) rounds a double above 47.4: a search
    to the last allowed double would step outside the bound 47.4 and meet a NaN."""
    assert np.exp(np.log(47.4)) > 47.4
    (roots,), _ = count.roots_on(on(lambda x: x - 47.39, hi=47.4), np.array([1., 10., 20., 30., 40., 47., 48.]), [0.])
    np.testing.assert_allclose(roots, [47.39], rtol=1e-12)
