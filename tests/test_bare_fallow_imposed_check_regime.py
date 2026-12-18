"""The imposed check's uniform-slope regime finder and its side-check slopes.

notebooks/experimental/bare_fallow_imposed_check.py takes the imposed curve's local slope d(C/C0)/d log10(t),
finds the run around its steepest value where it stays within 10% of it, and recomputes both slopes over the
dates inside that run when there are at least three.
"""
import numpy as np
import pytest
from scipy.stats import norm

import notebooks.experimental.bare_fallow_imposed_check as check
from soil_diskin.continuum_models import PowerLawDisKin

CENTRE, WIDTH = 1., .5  # C/C0 = 1 - Phi((log10 t - 1) / 0.5): the inflection, the steepest slope, at t = 10


def curve(years):
    return 1 - norm.cdf((np.log10(years) - CENTRE) / WIDTH)


def local(years):
    return -norm.pdf((np.log10(years) - CENTRE) / WIDTH) / WIDTH


@pytest.mark.parametrize('fraction', [.1, .2])
def test_span_around_a_known_inflection(fraction):
    """The run within `fraction` of the steepest slope is log10 t = 1 +/- 0.5 sqrt(-2 ln(1 - fraction))."""
    first, last = check.uniform_regime(check.REGIME_GRID, local(check.REGIME_GRID), fraction)
    half = WIDTH * np.sqrt(-2 * np.log(1 - fraction))
    step = np.diff(np.log10(check.REGIME_GRID))[0]
    assert np.log10(first) == pytest.approx(CENTRE - half, abs=step)
    assert np.log10(last) == pytest.approx(CENTRE + half, abs=step)


def test_the_run_stops_at_the_first_dip():
    """A second steep stretch, separated from the steepest one by a flatter gap, is not joined to it."""
    years = check.REGIME_GRID
    slopes = local(years) - .9 * norm.pdf((np.log10(years) - 4) / .2) / WIDTH
    first, last = check.uniform_regime(years, slopes, .1)
    assert last < 1e3


def test_fewer_than_three_dates_inside_give_no_slope():
    t = np.array([1., 2., 9.5, 10.5, 80., 200.])
    keep, observed, observed_se, imposed = check.regime_slopes(t, curve(t), curve(t), (9., 11.))
    assert keep.sum() == 2
    assert np.isnan(observed) and np.isnan(observed_se) and np.isnan(imposed)


def test_slopes_over_the_dates_inside_only():
    """With three or more dates inside, the slopes are the OLS slopes over those dates; outside dates are ignored."""
    t = np.array([1., 7., 9., 10., 12., 14., 300.])
    observed = .5 - .3 * np.log10(t)
    observed[[0, -1]] = [5., -5.]  # far off the line: they would change any slope that used them
    keep, slope_obs, _, slope_imposed = check.regime_slopes(t, observed, curve(t), (7., 14.))
    assert keep.tolist() == [False, True, True, True, True, True, False]
    assert slope_obs == pytest.approx(-.3)
    assert slope_imposed == pytest.approx(check.slope(t[keep], curve(t[keep]))[0])


@pytest.mark.parametrize('window, position', [((1, 5), 'before'), ((20, 80), 'inside'), ((1, 80), 'across the early bend'),
                                              ((50, 500), 'across the late bend'), ((1, 500), 'across both bends'),
                                              ((200, 300), 'after')])
def test_window_position(window, position):
    assert check.window_position(window, (10., 100.)) == position


def test_local_slope_is_the_derivative_of_the_imposed_curve():
    """-ln(10) t pA(t) matches the numerical derivative of 1 - cdfA against log10(t) (power law, closed form)."""
    model = PowerLawDisKin(2., 3000.)
    years = np.geomspace(.1, 1e4, 4001)
    numerical = np.gradient(check.survival(model, years), np.log10(years))
    assert check.local_slope(model, years)[1:-1] == pytest.approx(numerical[1:-1], rel=1e-3, abs=1e-6)


def test_slope_fan_pivots_on_the_data_centre():
    """The fan's edges are the lines through (mean log10 t, mean C/C0) with the OLS slope ± 2 SE; a predicted slope
    drawn through that centre keeps its slope; the OLS line itself is the centre line of the fan."""
    t = np.array([2., 5., 9., 20., 33., 70.])
    ratio = np.array([.97, .80, .78, .55, .60, .41])  # scattered, so the SE is not zero
    years = np.geomspace(1., 100., 7)  # wider than the dates, so the fan opens on both sides of the centre
    observed, se = check.slope(t, ratio)
    x = np.log10(years) - np.log10(t).mean()
    low, high = check.slope_fan(t, ratio, years)
    edges = ratio.mean() + np.outer([observed - 2 * se, observed + 2 * se], x)
    assert low == pytest.approx(edges.min(axis=0), abs=1e-12)
    assert high == pytest.approx(edges.max(axis=0), abs=1e-12)
    assert np.polyfit(np.log10(years), edges[1], 1)[0] == pytest.approx(observed + 2 * se, abs=1e-12)
    centre = 10**np.log10(t).mean()
    for value in (observed - 2 * se, observed + 2 * se, -.27, .1):
        line = check.through_centre(t, ratio, value, years)
        assert np.polyfit(np.log10(years), line, 1)[0] == pytest.approx(value, abs=1e-12)
        assert check.through_centre(t, ratio, value, np.array([centre]))[0] == pytest.approx(ratio.mean(), abs=1e-12)
    fit = np.polyfit(np.log10(t), ratio, 1)
    assert check.through_centre(t, ratio, observed, years) == pytest.approx(np.polyval(fit, np.log10(years)), abs=1e-12)
