"""Every monthly-forced model takes the forcing of the calendar month its time falls in (item 84, note 0007 part 5).

The class: a monthly-forced right-hand side must use month m = floor(12 * (t mod 1)) at time t in years, so its
forcing switches 12 times a year. Until item 84 every one of them took int((t % (1/12)) * 144), which runs through
all twelve months inside each month (144 switches a year). The expected months below are written from the calendar:
the times are placed inside known months, never computed by the code under test.

The cases: JSBACH's _dX (the example), its _impulse, pA and run (siblings), CLM5's _dX (a fresh sibling, which needs
the CLM4.5 global input and skips without it), and a control at the start of each year, where both indexes give
January. CLM5_jax._dX uses the same month index but cannot run: it is a jax.jit method that reads an xarray.

The edges (item 84 review, finding 1): month n since year 0 starts at the double n / 12, and the double just below
it belongs to the month before. Both neighbours of every edge are checked, as scalars and as arrays, and on a real
monthly Euler grid. pA (finding 2) is checked against the age distribution worked by hand from its definition, and
run (finding 3) from an ordinary four-field environment and from a nonzero start. The second review found pA's
adaptive solve stepping over whole dry-year months and its oldest age moved across a month edge by np.logspace: pA
is checked on those years, at the oldest age asked for, next to month edges, and at a single repeated age.
"""
from collections import namedtuple

import numpy as np
import pytest
from scipy.linalg import expm

from soil_diskin.compartmental_models import JSBACH, month_index
from tests.conftest import require_inputs

# A time inside each month of several years: (year + (month + 0.5) / 12, month), and a few inside the month's edges.
YEARS = [0, 1, 7, 123, 3999]
TIMES = [(y + (m + f) / 12, m) for y in YEARS for m in range(12) for f in (0.02, 0.5, 0.98)]
# The control: the start of a year is January under the old index too.
YEAR_STARTS = [(y + 0.001, 0) for y in YEARS]

Config = namedtuple('Config', ['a_i'])
Env = namedtuple('EnvParams', ['I', 'T', 'P', 'd'])  # as notebooks/04_JSBACH_model_predictions.py builds it

# Every month edge of the years above, n / 12 with n months since year 0, and the month each edge starts.
EDGES = np.array([12 * y + m for y in YEARS for m in range(12)])
EDGE_MONTHS = EDGES % 12


def jsbach(inputs=None, T=None, P=None):
    """JSBACH with month-numbered inputs I[m] = m + 1, so a step's input names the month it used."""
    inputs = np.arange(1.0, 13.0) if inputs is None else inputs
    T = np.full(12, 20.0) if T is None else T
    P = np.full(12, 1.0) if P is None else P
    return JSBACH(Config(np.array([0.72, 5.9, 0.28, 0.031])), Env(inputs, T, P, 4))


def test_month_index_is_exact_at_month_edges_scalars():
    for n, m in zip(EDGES, EDGE_MONTHS):
        edge = n / 12
        assert month_index(edge) == m, (n, edge)
        assert month_index(np.nextafter(edge, -np.inf)) == (m - 1) % 12, (n, edge)
        assert month_index(float(np.nextafter(edge, np.inf))) == m, (n, edge)


def test_month_index_is_exact_at_month_edges_arrays():
    edges = EDGES / 12
    np.testing.assert_array_equal(month_index(edges), EDGE_MONTHS)
    np.testing.assert_array_equal(month_index(np.nextafter(edges, -np.inf)), (EDGE_MONTHS - 1) % 12)


@pytest.mark.parametrize('t, month', [(13 / 12, 1), (np.nextafter(5 / 12, 0), 4), (np.nextafter(0.0, -1), 11),
                                      (-0.25, 9), (1, 0), (-1 / 12, 11), (np.nextafter(-1 / 12, -1), 10)])
def test_month_index_at_the_reviewed_cases(t, month):
    # 13/12 fell in month 0, just below 5/12 in month 5, just below 0 in a month 12.
    assert month_index(t) == month
    assert month_index(np.array([t]))[0] == month


@pytest.mark.parametrize('year', [0, 1, 7, 123, 3999])
def test_jsbach_run_on_a_monthly_grid_takes_each_month_once(year):
    # Euler steps at the month edges of one year: step k uses month k, written here from the calendar.
    model = jsbach(T=np.linspace(0.0, 27.5, 12))
    dt = 1 / 12
    states = model.run(np.arange(12 * year, 12 * year + 12) / 12, dt, X0=np.ones(18))
    X = np.ones(18)
    for k in range(12):
        X = X + dt * (model.I[k] * model.u + model.A @ model.K[k] @ X)
        np.testing.assert_allclose(states[k + 1], X, rtol=1e-12)


def test_jsbach_run_from_an_ordinary_environment_and_a_nonzero_start():
    model = jsbach(T=np.linspace(0.0, 27.5, 12))
    states = model.run([0.5], 0.01)  # no X0: bare soil
    np.testing.assert_allclose(states[0], np.zeros(18))
    np.testing.assert_allclose(states[1], 0.01 * 7 * model.u, rtol=1e-12)  # July, I = 7
    X0 = np.linspace(1.0, 2.0, 18)
    states = model.run([0.5], 0.01, X0=X0)
    np.testing.assert_allclose(states[0], X0)
    np.testing.assert_allclose(states[1], X0 + 0.01 * (7 * model.u + model.A @ model.K[6] @ X0), rtol=1e-12)


def pA_by_hand(model, age, t_obs):
    """The input that entered at t_obs - age, decayed month by month to t_obs with each month's own matrix."""
    AK = model.A @ model.K
    entry = t_obs - age
    phi, t = np.eye(18), entry
    while t < t_obs:
        n = np.floor(t * 12)  # month t falls in, counted from year 0 (t is inside a month or on its edge n / 12)
        end = min((n + 1) / 12, t_obs)
        phi = expm(AK[int(n % 12)] * (end - t)) @ phi
        t = end
    return model.I[int(np.floor(entry * 12) % 12)] * np.ones(18) @ phi @ model.u


def month_from_input(dX, model):
    """The month whose input a step from X = 0 used: dX = I[m] u, and I[m] = m + 1."""
    k = int(np.argmax(model.u))
    return int(round(dX[k] / model.u[k])) - 1


@pytest.mark.parametrize('t, month', TIMES + YEAR_STARTS
                         + [(n / 12, m) for n, m in zip(EDGES, EDGE_MONTHS)]
                         + [(np.nextafter(n / 12, -np.inf), (m - 1) % 12) for n, m in zip(EDGES, EDGE_MONTHS)])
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


@pytest.mark.parametrize('t_obs', [0.0, 0.5])
def test_jsbach_pA_weights_each_age_by_its_entry_month(t_obs):
    # One climate all year, so survival does not depend on the month, and the ratio of pA with month-numbered
    # inputs to pA with unit inputs is the input of the month the carbon entered in, t_obs - age. Observed on
    # 1 January, carbon 0.01 yr old entered in December (12) and 0.11 yr old in November (11); observed on 1 July,
    # in June (6) and May (5). An impulse run forward from January gave 1 and 2.
    tmax = 5.0
    ages = np.logspace(-2, np.log10(tmax), 1000)
    ages[-1] = tmax  # pA's grid ends on the age asked for
    ratio = jsbach().pA(tmax, t_obs=t_obs) / jsbach(inputs=np.ones(12)).pA(tmax, t_obs=t_obs)
    entry = 12 * ((t_obs - ages) % 1)
    inside = np.abs(entry - np.round(entry)) > 1e-9  # away from a month's edge
    np.testing.assert_allclose(ratio[inside], (np.floor(entry) + 1)[inside], rtol=1e-12)
    first = {0.0: (12, 11), 0.5: (6, 5)}[t_obs]
    near = int(np.argmin(np.abs(ages - 0.11)))
    assert ages[0] == 0.01 and 0.105 < ages[near] < 0.115
    np.testing.assert_allclose(ratio[[0, near]], first, rtol=1e-12)


@pytest.mark.parametrize('t_obs', [0.0, 0.5, 0.3])
def test_jsbach_pA_against_the_age_distribution_worked_by_hand(t_obs):
    # Seasonal input and seasonal climate: each age's survival runs month by month from its own entry date to the
    # observation, which an impulse advanced forward from January gets right only for carbon that entered then.
    model = jsbach(T=np.linspace(0.0, 27.5, 12))
    tmax = 5.0
    ages = np.logspace(-2, np.log10(tmax), 1000)
    ages[-1] = tmax  # pA's grid ends on the age asked for
    pA = model.pA(tmax, t_obs=t_obs)
    for i in range(0, 1000, 37):
        np.testing.assert_allclose(pA[i], pA_by_hand(model, ages[i], t_obs), rtol=1e-7, err_msg=f'age {ages[i]}')


# Rain in these months and none in the others, so K is zero in the dry months (item 84, review 2). The adaptive
# solve pA used stepped over whole wet months it never sampled: February to August (the example) and May alone gave
# survival 1. January to July and December alone happened to be sampled (controls).
@pytest.mark.parametrize('wet', [range(1, 8), [4], [7], range(0, 7), [11]],
                         ids=['Feb-Aug', 'May', 'Aug', 'Jan-Jul', 'Dec'])
def test_jsbach_pA_sees_every_month_of_a_dry_year(wet):
    P = np.zeros(12)
    P[list(wet)] = 0.5
    model = jsbach(inputs=np.ones(12), T=np.linspace(5.0, 25.0, 12), P=P)
    # Observed on 1 January, carbon one year old entered on 1 January a year before and went through each month
    # in order: the input forward through each month's exact map, January first.
    y = model.u
    for m in range(12):
        y = expm(model.A @ model.K[m] / 12) @ y
    pA = model.pA(1.0)
    np.testing.assert_allclose(pA[-1], y.sum(), rtol=1e-9)
    ages = np.logspace(-2, 0, 1000)
    for i in range(0, 1000, 37):
        np.testing.assert_allclose(pA[i], pA_by_hand(model, ages[i], 0.0), rtol=1e-9, err_msg=f'age {ages[i]}')


# The oldest age is the one asked for. Observed on 1 January (1 July), carbon a whole number of years old entered
# on 1 January (1 July), whose input is 1 (7). np.logspace's round trip through log10 made 5 into 5.000000000000001,
# which entered in the December (June) before, at 5, 11, 12, 15, 20 and 25 years; 1, 3, 7 and 10 came back exact.
@pytest.mark.parametrize('t_obs, month', [(0.0, 1), (0.5, 7)])
@pytest.mark.parametrize('tmax', [5, 11, 12, 15, 20, 25, 1, 3, 7, 10])
def test_jsbach_pA_takes_the_oldest_input_from_the_age_asked_for(tmax, t_obs, month):
    ratio = jsbach().pA(tmax, t_obs=t_obs)[-1] / jsbach(inputs=np.ones(12)).pA(tmax, t_obs=t_obs)[-1]
    assert ratio == pytest.approx(month, rel=1e-12)


# A real neighbour of a month edge keeps the month month_index gives it: the double just above 5 years entered just
# before 1 January (December, 12), the one just below just after (January, 1). Observed at 0.1, carbon 1.1 years old
# entered on 1 January, as meant (the rounded difference is -1.0; the exact difference of the doubles 0.1 and 1.1 is a
# hair before it); a millionth of a year older, in December, a millionth younger, in January.
@pytest.mark.parametrize('tmax, t_obs, month', [(np.nextafter(5.0, np.inf), 0.0, 12),
                                                (np.nextafter(5.0, -np.inf), 0.0, 1),
                                                (1.1, 0.1, 1), (1.1 + 1e-6, 0.1, 12), (1.1 - 1e-6, 0.1, 1)])
def test_jsbach_pA_entry_month_of_ages_next_to_a_month_edge(tmax, t_obs, month):
    ratio = jsbach().pA(tmax, t_obs=t_obs)[-1] / jsbach(inputs=np.ones(12)).pA(tmax, t_obs=t_obs)[-1]
    assert ratio == pytest.approx(month, rel=1e-12)


def test_jsbach_pA_at_a_single_age():
    # tmax = 0.01, the youngest age: every one of the 1000 ages is 0.01 (an adaptive solve refused the repeats).
    model = jsbach(T=np.linspace(0.0, 27.5, 12))
    pA = model.pA(0.01)
    assert pA.shape == (1000,)
    np.testing.assert_allclose(pA, pA_by_hand(model, 0.01, 0.0), rtol=1e-12)


@pytest.mark.parametrize('t, month', TIMES[:36] + YEAR_STARTS)
def test_jsbach_run_steps_with_the_calendar_month(t, month):
    # One Euler step from bare soil adds dt I[m] u.
    model, dt = jsbach(), 0.01
    states = model.run([t], dt)
    assert states.shape == (2, 18)
    np.testing.assert_allclose(states[1], dt * (month + 1) * model.u, rtol=1e-12)


@pytest.mark.parametrize('t, month', TIMES + YEAR_STARTS
                         + [(n / 12, m) for n, m in zip(EDGES, EDGE_MONTHS)]
                         + [(np.nextafter(n / 12, -np.inf), (m - 1) % 12) for n, m in zip(EDGES, EDGE_MONTHS)])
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
