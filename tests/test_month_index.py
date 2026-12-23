"""Every monthly-forced model takes the forcing of the calendar month its time falls in (item 84, note 0007 part 5).

The class: a monthly-forced right-hand side must use month m = floor(12 * (t mod 1)) at time t in years, so its
forcing switches 12 times a year. Until item 84 every one of them took int((t % (1/12)) * 144), which runs through
all twelve months inside each month (144 switches a year). The expected months below are written from the calendar:
the times are placed inside known months, never computed by the code under test.

The cases: JSBACH's _dX (the example), its _impulse, pA and run (siblings), CLM5's _dX (a fresh sibling, which needs
the CLM4.5 global input and skips without it), and a control at the start of each year, where both indexes give
January. CLM5_jax._dX uses the same month index but cannot run: it is a jax.jit method that reads an xarray.
"""
from collections import namedtuple

import numpy as np
import pytest

from soil_diskin.compartmental_models import JSBACH
from tests.conftest import require_inputs

# A time inside each month of several years: (year + (month + 0.5) / 12, month), and a few inside the month's edges.
YEARS = [0, 1, 7, 123, 3999]
TIMES = [(y + (m + f) / 12, m) for y in YEARS for m in range(12) for f in (0.02, 0.5, 0.98)]
# The control: the start of a year is January under the old index too.
YEAR_STARTS = [(y + 0.001, 0) for y in YEARS]

Config = namedtuple('Config', ['a_i'])
Env = namedtuple('EnvParams', ['I', 'T', 'P', 'd', 'X0'])


def jsbach(inputs=None, T=None):
    """JSBACH with month-numbered inputs I[m] = m + 1, so a step's input names the month it used."""
    inputs = np.arange(1.0, 13.0) if inputs is None else inputs
    T = np.full(12, 20.0) if T is None else T
    return JSBACH(Config(np.array([0.72, 5.9, 0.28, 0.031])), Env(inputs, T, np.full(12, 1.0), 4, np.zeros(18)))


def month_from_input(dX, model):
    """The month whose input a step from X = 0 used: dX = I[m] u, and I[m] = m + 1."""
    k = int(np.argmax(model.u))
    return int(round(dX[k] / model.u[k])) - 1


@pytest.mark.parametrize('t, month', TIMES + YEAR_STARTS)
def test_jsbach_dX_takes_the_calendar_month(t, month):
    model = jsbach()
    assert month_from_input(model._dX(t, np.zeros(18)), model) == month


@pytest.mark.parametrize('t, month', TIMES + YEAR_STARTS)
def test_jsbach_impulse_takes_the_calendar_month(t, month):
    # A temperature for each month makes each month's decay matrix its own.
    model = jsbach(T=np.linspace(0.0, 27.5, 12))
    X = np.ones(18)
    expected = model.A @ model.K[month] @ X
    assert np.allclose(model._impulse(t, X), expected, rtol=1e-12, atol=0)
    others = [m for m in range(12) if m != month]
    assert not any(np.allclose(model.A @ model.K[m] @ X, expected, rtol=1e-12, atol=0) for m in others)


def test_jsbach_pA_weights_each_age_by_its_calendar_month():
    # pA's impulse response does not depend on the month here (one climate all year), so the ratio of pA with
    # month-numbered inputs to pA with unit inputs is I[m] = m + 1 at each age pA samples: logspace(-2, log10 tmax).
    tmax = 5.0
    ages = np.logspace(-2, np.log10(tmax), 1000)
    ratio = jsbach().pA(tmax) / jsbach(inputs=np.ones(12)).pA(tmax)
    expected = np.floor(12 * np.modf(ages)[0]) + 1
    inside = np.abs(12 * np.modf(ages)[0] - np.round(12 * np.modf(ages)[0])) > 1e-9  # away from a month's edge
    np.testing.assert_allclose(ratio[inside], expected[inside], rtol=1e-12)


@pytest.mark.parametrize('t, month', TIMES[:36] + YEAR_STARTS)
def test_jsbach_run_steps_with_the_calendar_month(t, month):
    # One Euler step from X0 = 0 adds dt I[m] u.
    model, dt = jsbach(), 0.01
    states = model.run([t], dt)
    assert states.shape == (2, 18)
    np.testing.assert_allclose(states[1], dt * (month + 1) * model.u, rtol=1e-12)


@pytest.mark.parametrize('t, month', TIMES + YEAR_STARTS)
def test_clm5_dX_takes_the_calendar_month(t, month, clm5_monthly):
    # From X = 0 a step is the month's input row, and each month's row here is its own.
    np.testing.assert_array_equal(clm5_monthly._dX(t, np.zeros(clm5_monthly.X_size)),
                                  np.asarray(clm5_monthly.I)[month])


@pytest.fixture(scope='module')
def clm5_monthly():
    from soil_diskin.compartmental_models import CLM5
    from tests.test_CLM_models import GLOBAL_INPUT, TestCLM45FnewAccuracy, make_CLM_config_years
    require_inputs(GLOBAL_INPUT)
    config, global_data = make_CLM_config_years()
    model = CLM5(config, global_data.make_ldd(TestCLM45FnewAccuracy.LAT, TestCLM45FnewAccuracy.LON))
    base = np.asarray(model.I).mean(axis=0) + 1.0
    model.I = np.stack([base * (m + 1) for m in range(12)])
    return model
