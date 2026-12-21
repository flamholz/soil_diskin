"""The bare-fallow scan over scaled A_r and T: its unscaled cell is the imposed check, and its pooling.

notebooks/experimental/bare_fallow_ar_turnover_scan.py scales T by c_T and A_r by c_Ar and scores each cell as
the imposed check scores its one imposed curve. At c_T = c_Ar = 1 it must give back the check's RMSE exactly; the
first test reads both saved tables, so it runs where the scan has run (it skips without them), for the default
scaling and for the Balesdent scan's bomb-peak variant. The pooled map weights every sampling date equally and is
blank where any series is. The variant maps a factor c to Fm = B (Fm / B)**c, and the free fit's coordinate inverts it.
The scan raises the caps on the age distribution's width and every other analysis keeps the packages' own; the
lognormal's wider evaluator agrees with the narrow one inside its bounds, and the power law past width 700, which keeps
its width instead of t_max, is the power law up to 700 and its definition beyond, with t_max and the mean age the
floats they are wherever a float holds them. The caps check's ceiling and its table are checked on known cases.
"""
import inspect

import mpmath
import numpy as np
import pandas as pd
import pytest
from scipy.special import exp1

import notebooks.experimental.bare_fallow_ar_turnover_scan as scan
import notebooks.experimental.bare_fallow_ar_turnover_scan_caps_check as caps_check
from notebooks.experimental.bare_fallow_imposed_check import (ATMOSPHERE_CSV, GROUPS, MODELS, SOURCES, calibrate,
                                                              radiocarbon_tools)
from soil_diskin import powerlaw_calibration
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.experimental import lognormal
from soil_diskin.experimental.lognormal import BOUNDS, cached_radiocarbon, fit_observation as fit_lognormal
from soil_diskin.experimental.radiocarbon import scaled_fraction_modern
from soil_diskin.powerlaw_calibration import (WIDE, WIDTH_GRID, PowerLawAtmosphere, WidePowerLaw, fit_model,
                                              fit_observation)
from soil_diskin.radiocarbon_utils import AtmC14, load_atm14c


@pytest.mark.parametrize('variant', list(scan.VARIANTS))
def test_unit_cell_is_the_imposed_check(variant):
    grid_path, check_path = scan.table_path('grid', variant), scan.RESULTS / 'bare_fallow_imposed_check_series.csv'
    if not (grid_path.exists() and check_path.exists()):
        pytest.skip('needs the saved scan and check tables (run both scripts first)')
    grid = pd.read_csv(grid_path)
    check = pd.read_csv(check_path)
    check = check[check.source.isin(SOURCES)].set_index(['name', 'model', 'source'])
    unit = grid[(grid.c_T == 1) & (grid.c_Ar == 1)].set_index(['name', 'model', 'source'])
    assert len(unit) == len(check) == 9 * len(MODELS) * len(SOURCES)
    joined = unit.join(check, rsuffix='_check', how='inner')
    assert len(joined) == len(check)
    np.testing.assert_array_equal(joined.turnover_years, joined.turnover_years_check)
    np.testing.assert_array_equal(joined.fm, joined.fm_check)
    np.testing.assert_allclose(joined.rmse, joined.rmse_check, rtol=0, atol=1e-12)


def test_pooled_weights_every_date_and_blanks_a_failed_cell():
    # Two grassland series with 2 and 6 dates, one arable with 3; the second cell fails at the 6-date series.
    cells = [(1., 1.), (1., 2.)]
    rows = []
    for name, group, n, rmse in [('a', 'grassland', 2, [.1, .3]), ('b', 'grassland', 6, [.2, np.nan]),
                                 ('c', 'arable', 3, [.4, .5])]:
        for (c_t, c_ar), value in zip(cells, rmse):
            rows.append(dict(name=name, group=group, model='lognormal', source='products', c_T=c_t, c_Ar=c_ar,
                             n=n, rmse=value))
    pooled = scan.pooled(pd.DataFrame(rows)).set_index(['group', 'c_Ar'])

    grass = pooled.loc[(GROUPS['grassland'], 1.)]
    assert grass.n_points == 8 and grass.n_blank == 0
    np.testing.assert_allclose(grass.rmse_points, np.sqrt((2 * .1**2 + 6 * .2**2) / 8), rtol=1e-15)
    np.testing.assert_allclose(grass.rmse_series, np.sqrt((.1**2 + .2**2) / 2), rtol=1e-15)
    every = pooled.loc[(GROUPS['all'], 1.)]
    np.testing.assert_allclose(every.rmse_points, np.sqrt((2 * .1**2 + 6 * .2**2 + 3 * .4**2) / 11), rtol=1e-15)

    assert np.isnan(pooled.loc[(GROUPS['grassland'], 2.)].rmse_points)
    assert np.isnan(pooled.loc[(GROUPS['all'], 2.)].rmse_series)
    assert pooled.loc[(GROUPS['all'], 2.)].n_blank == 1
    np.testing.assert_allclose(pooled.loc[(GROUPS['arable'], 2.)].rmse_points, .5, rtol=1e-15)


def test_bomb_peak_factor_maps_fm_across_one_and_back():
    peak, fm = 1.2123, np.array([.924, .988, 1.011])
    factors = np.array([.01, .5, 1., 3.])
    targets = scaled_fraction_modern(fm, factors, peak)
    np.testing.assert_allclose(targets, peak * (fm / peak)**factors[:, None], rtol=1e-14)
    assert targets[0].min() > 1.2 and targets[-1].max() < fm.min()  # c -> 0 nears B, above 1; c > 1 goes older
    for i, factor in enumerate(factors):
        np.testing.assert_allclose(scan.ar_factor(targets[i], fm, peak), factor, rtol=1e-12)
    # Fm 1.07, a free fit's, sits at a positive factor from 0.924 under the variant, at none under the default.
    assert scan.ar_factor(1.07, .924, peak) > 0 and np.isnan(scan.ar_factor(1.07, .924))
    assert np.isnan(scan.ar_factor(1.3, .924, peak))  # beyond B: on the other side of the reference


# The packages' caps, written out: every other analysis calibrates with them.
PACKAGE_LOGNORMAL_BOUNDS = ((-15., .01), (10., 5.))  # (mu, sigma) lower, upper
PACKAGE_WIDTH_GRID = np.r_[1e-8, np.arange(.25, 32., .25), np.geomspace(32., 600., 24)]


def test_package_caps_are_unchanged_and_the_scan_raises_them(monkeypatch):
    # By value, at every default that carries a cap, and at the bounds each fit hands its least squares.
    assert BOUNDS == PACKAGE_LOGNORMAL_BOUNDS
    np.testing.assert_array_equal(WIDTH_GRID, PACKAGE_WIDTH_GRID)
    for function, bounds, tails in [(cached_radiocarbon, 'bounds', 'tails'),
                                    (radiocarbon_tools, 'lognormal_bounds', 'lognormal_tails'),
                                    (calibrate, 'lognormal_bounds', 'lognormal_tails')]:
        parameters = inspect.signature(function).parameters
        assert parameters[bounds].default == PACKAGE_LOGNORMAL_BOUNDS, function.__name__
        assert parameters[tails].default is None, function.__name__  # every node summed, as 03b did
    for function in [fit_observation, fit_model, calibrate]:
        np.testing.assert_array_equal(inspect.signature(function).parameters['width_grid'].default,
                                      PACKAGE_WIDTH_GRID, err_msg=function.__name__)
    assert cached_radiocarbon(ATMOSPHERE).bounds == PACKAGE_LOGNORMAL_BOUNDS
    handed = []

    def spy(least_squares):
        def recorded(*args, bounds, **kwargs):
            handed.append(np.array(bounds))
            return least_squares(*args, bounds=bounds, **kwargs)
        return recorded
    monkeypatch.setattr(lognormal, 'least_squares', spy(lognormal.least_squares))
    monkeypatch.setattr(powerlaw_calibration, 'least_squares', spy(powerlaw_calibration.least_squares))
    evaluator = cached_radiocarbon(ATMOSPHERE)
    fit_lognormal(ATMOSPHERE, evaluator, 10., .5)
    fit_lognormal(ATMOSPHERE, lambda mu, sigma: evaluator(mu, sigma), 10., .5)  # an evaluator without .bounds
    assert len(handed) == 6 and all(np.array_equal(bounds, PACKAGE_LOGNORMAL_BOUNDS) for bounds in handed)
    handed.clear()
    fit_observation(PowerLawAtmosphere(ATMOSPHERE), 10., 1e-32)  # no root: the least-squares fallback
    assert len(handed) == 5 and all(np.array_equal(bounds, [[-20., 1e-8], [20., 600.]]) for bounds in handed)
    # The scan raises them: the lognormal's upper bounds, the widths past 600.
    (mu_lo, sigma_lo), (mu_hi, sigma_hi) = scan.CAPS['lognormal_bounds']
    assert (mu_lo, sigma_lo) == BOUNDS[0] and mu_hi > BOUNDS[1][0] and sigma_hi > BOUNDS[1][1]
    np.testing.assert_array_equal(scan.CAPS['width_grid'][:len(WIDTH_GRID)], WIDTH_GRID)


ATMOSPHERE = AtmC14(np.array([0., 10., 30., 40., 50.]), np.array([1.08, 1.15, 1.8, 1.15, 1.]), 1.)


def test_wider_lognormal_bounds_reach_old_carbon_and_agree_inside_the_old_ones():
    narrow = cached_radiocarbon(ATMOSPHERE)
    wide = cached_radiocarbon(ATMOSPHERE, scan.CAPS['lognormal_bounds'], scan.CAPS['lognormal_tails'])
    for mu, sigma in [(-15., 5.), (10., .01), (-1., 2.5), (3., 4.)]:  # the grids' nodes differ by rounding
        np.testing.assert_allclose(wide(mu, sigma), narrow(mu, sigma), rtol=1e-11)
    mu, sigma = 12**2 / 2 - np.log(10.), 12.  # T = 10 years, past the old caps; Fm ~ 1e-8
    fm = wide(mu, sigma)
    assert fm < 1e-6
    assert fit_lognormal(ATMOSPHERE, narrow, 10., fm)['calibration_status'] != 'calibrated'
    fit = fit_lognormal(ATMOSPHERE, wide, 10., fm)
    assert fit['calibration_status'] == 'calibrated'
    np.testing.assert_allclose([fit['mu'], fit['sigma']], [mu, sigma], rtol=1e-8)


def test_wide_power_law_is_the_power_law_up_to_700_and_its_limit_past_it():
    evaluator, ages = PowerLawAtmosphere(ATMOSPHERE), np.array([1., 10., 80.])
    for width in [1e-8, 5., 600., WIDE]:
        old, new = PowerLawDisKin(.1, .1 / np.exp(-width)), WidePowerLaw(.1, width)
        np.testing.assert_array_equal(np.r_[new.T, new.A, new.cdfA(ages), evaluator(new), evaluator.exact(new)],
                                      np.r_[old.T, old.A, old.cdfA(ages), evaluator(old), evaluator.exact(old)])
    # Past 700, against the definitions with t_max = t_min e^w in 60-digit arithmetic.
    mpmath.mp.dps = 60
    width, t_min = 1e20, 1e-19
    model = WidePowerLaw(t_min, width)
    w, tmin, lam = mpmath.mpf(width), mpmath.mpf(t_min), mpmath.mpf(LAMBDA_14C)
    ratio = mpmath.exp(-w)
    e1 = mpmath.e1(ratio)
    np.testing.assert_allclose(model.T, float(tmin * mpmath.exp(ratio) * e1), rtol=1e-14)
    cdf = [float((e1 - mpmath.e1((tmin + age) * ratio / tmin)) / e1) for age in ages]
    np.testing.assert_allclose(model.cdfA(ages), cdf, rtol=1e-14)
    rate = ratio / tmin + lam
    fm = sum(mpmath.mpf(jump) * mpmath.exp(lam * tmin) * mpmath.e1(rate * (tmin + mpmath.mpf(age)))
             for jump, age in zip(evaluator.jumps, evaluator.jump_ages)) / e1
    np.testing.assert_allclose(evaluator.exact(model), float(fm), rtol=1e-14)
    # The fit reaches that old carbon only with the scan's widths.
    target = float(fm)
    assert fit_observation(evaluator, model.T, target)['calibration_status'] != 'calibrated'
    fit, fitted = fit_model(evaluator, model.T, target, scan.CAPS['width_grid'])
    assert fit['calibration_status'] == 'calibrated'
    np.testing.assert_allclose(fitted.width, width, rtol=1e-10)


@pytest.mark.parametrize('t_min, width', [
    (0.003211758800472591, 709.9583465885339),  # Rothamsted, bomb-peak map, T x10^(-33/40), A_r x10^(53/40): A ~1e303
    (1., 712.),  # t_max = e^712 overflows a float, A = t_max / (w - gamma) does not
    (0.002906198591868761, 1231.0517015004452),  # A ~ 1e529: no float holds it; its log10 is kept
])
def test_wide_power_law_mean_age_and_t_max_are_finite_wherever_a_float_holds_them(t_min, width):
    mpmath.mp.dps = 60
    tmin, w = mpmath.mpf(t_min), mpmath.mpf(width)
    t_max = tmin * mpmath.exp(w)
    age = t_max * mpmath.exp(-mpmath.exp(-w)) / mpmath.e1(mpmath.exp(-w)) - tmin
    model = WidePowerLaw(t_min, width)
    for value, log10_value, exact in [(model.t_max, model.log10_t_max, t_max), (model.A, model.log10_A, age)]:
        np.testing.assert_allclose(log10_value, float(mpmath.log10(exact)), rtol=1e-14)
        if exact < np.finfo(float).max:
            np.testing.assert_allclose(value, float(exact), rtol=1e-12)
        else:
            assert value == np.inf
    # Its radiocarbon and survival are those of t_max = inf, bit for bit: 1/t_max is below 1e-305.
    evaluator, ages = PowerLawAtmosphere(ATMOSPHERE), np.array([1., 10., 80.])
    limit = WidePowerLaw(t_min, width)
    limit.t_max = np.inf
    np.testing.assert_array_equal(np.r_[model.T, model.cdfA(ages), evaluator(model), evaluator.exact(model)],
                                  np.r_[limit.T, limit.cdfA(ages), evaluator(limit), evaluator.exact(limit)])


def test_scan_exports_the_finite_mean_age_and_its_log10():
    # Both power-law cells of Rothamsted at T x10^(-33/40), A_r x10^(53/40) on the bomb-peak map.
    series = dict(t=np.array([1., 10.]), ratio=np.array([.9, .6]))
    rows = [scan.scan_column(series, 'powerlaw', turnover, fm, 1., factors=np.array([1.]))[0]
            for turnover, fm in [(2.2783610901331754, 0.02181770799749847),  # products: width 709.96
                                 (3.576003218065695, 0.01266615947337948)]]  # site data: width 1231
    assert [row['calibration_status'] for row in rows] == ['calibrated'] * 2
    np.testing.assert_allclose([row['log10_mean_age_years'] for row in rows], [302.98686, 529.01221], atol=1e-5)
    np.testing.assert_allclose(rows[0]['mean_age_years'], 10**rows[0]['log10_mean_age_years'], rtol=1e-12)
    assert rows[1]['mean_age_years'] == np.inf
    lognormal = scan.scan_column(series, 'lognormal', 10., .5, 1., factors=np.array([1.]))[0]
    np.testing.assert_allclose(lognormal['log10_mean_age_years'], np.log10(lognormal['mean_age_years']), rtol=1e-15)


# Widths each found by the census (notebooks/experimental/powerlaw_twin_roots.py, its own fine mesh of widths) in
# the logs of job j_836xt4, item 67's measurement: (turnover, Fm, narrower width, broadest width).
FALLBACK_TWINS = [(0.1708529788259249, 1.118951408124295, 8.11884925989801, 8.168495200034686),  # Rothamsted
                  (5.852638124670987, 1.1612763819818537, 2.8611833898156176, 2.877721888137826)]  # Askov B4 site
NARROWER_TWINS = [  # the fits that took the narrower width before item 67: 4 cells of the maps
    (0.3610958981720352, 1.1234810124595624, 7.163467141765097, 7.239856588132291),  # Rothamsted products, Fm^c
    (1.6129561290646304, 1.1375524031420097, 5.048893374046508, 5.22915284546225),  # Rothamsted products, bomb peak
    (0.5912479528438723, 1.1272151817628024, 6.529252744838369, 6.581024752761873),  # Colmar products, bomb peak
    (5.216169219170342, 1.158319009428008, 3.020053465658782, 3.209404972896478)]  # Askov B4 site data, bomb peak


@pytest.mark.parametrize('turnover, fm, narrower, broadest', FALLBACK_TWINS)
def test_wider_widths_keep_a_fallback_fit_the_default_calibrates(turnover, fm, narrower, broadest):
    # Cells of the bomb-peak map with no grid root but two exact widths inside one grid step near the peak of Fm.
    # The least squares reach the broadest, and keep it: the same fit with the default widths and the scan's.
    evaluator = PowerLawAtmosphere(load_atm14c(ATMOSPHERE_CSV, reference_year=2000.))
    old, model = fit_model(evaluator, turnover, fm)
    new, _ = fit_model(evaluator, turnover, fm, scan.CAPS['width_grid'])
    assert old['calibration_status'] == new['calibration_status'] == 'calibrated'
    assert old['n_roots'] == new['n_roots'] == 2
    assert (new['t_min'], new['t_max']) == (old['t_min'], old['t_max'])
    np.testing.assert_allclose(model.width, broadest, rtol=1e-9)


@pytest.mark.parametrize('turnover, fm, narrower, broadest', NARROWER_TWINS)
def test_a_target_met_at_two_widths_in_one_grid_step_takes_the_broadest(turnover, fm, narrower, broadest):
    evaluator = PowerLawAtmosphere(load_atm14c(ATMOSPHERE_CSV, reference_year=2000.))
    fit, model = fit_model(evaluator, turnover, fm, scan.CAPS['width_grid'])
    assert fit['calibration_status'] == 'calibrated'
    np.testing.assert_allclose(model.width, broadest, rtol=1e-9)
    assert fit['n_roots'] == 2


def test_a_target_met_at_one_width_keeps_its_fit_of_record():
    # A cell of the Fm^c map with one exact width: the fit of record, bit for bit, is brentq on the grid step whose
    # ends differ in sign (the search before item 67). Its last digit differs between the Mac and oort.
    from scipy.optimize import brentq
    evaluator = PowerLawAtmosphere(load_atm14c(ATMOSPHERE_CSV, reference_year=2000.))
    turnover, fm, grid = 2.2783610901331754, 1.050324254433412, scan.CAPS['width_grid']
    fit, model = fit_model(evaluator, turnover, fm, grid)
    assert fit['calibration_status'] == 'calibrated' and fit['n_roots'] == 1

    def fm_error(width):  # fit_model's own model at a width (below WIDE)
        t_min = turnover / (np.exp(np.exp(-width)) * exp1(np.exp(-width)))
        return evaluator(WidePowerLaw(t_min, width, atm=evaluator.atmosphere)) - fm

    errors = np.array([fm_error(width) for width in grid])
    [i] = np.flatnonzero(errors[1:] * errors[:-1] < 0)
    assert model.width == pytest.approx(9.69745829948094, rel=1e-14)  # item 67's measurement, on oort
    assert model.width == brentq(fm_error, grid[i], grid[i + 1], xtol=1e-12)


def test_fallback_starts_inside_its_bounds_when_the_target_is_out_of_reach():
    # Fm 1e-32 at T = 10 is below every width's: the grid's nearest is its widest, 1e30, past the fallback's bound.
    evaluator = PowerLawAtmosphere(load_atm14c(ATMOSPHERE_CSV, reference_year=2000.))
    fit, _ = fit_model(evaluator, 10., 1e-32, scan.CAPS['width_grid'])
    assert fit['calibration_status'] != 'calibrated' and fit['n_roots'] == 0


def test_caps_check_ceiling_is_the_single_pools_peak_and_its_table_flags_a_broken_claim():
    peak, peak_turnover = scan.bomb_peak('soil')
    lognormal_top, powerlaw_top = (caps_check.ceiling(model, peak_turnover) for model in ('lognormal', 'powerlaw'))
    assert peak - 1e-4 < lognormal_top <= peak * (1 + 1e-9)  # the narrowest lognormal is nearly the single pool
    assert 1.19 < powerlaw_top < peak
    cells = pd.DataFrame(dict(name='a', model=['lognormal'] * 3 + ['powerlaw'] * 3, source='products', c_T=1.,
                              c_Ar=[1., 2., 3.] * 2, turnover_years=10., fm=[.5, .9, 1.5] * 2,
                              mean_age_years=[50., np.nan, np.nan] * 2, rmse=[.1, np.nan, np.nan] * 2))
    after = cells.assign(mean_age_years=[50., 70., np.nan] * 2, rmse=[.1, .2, np.nan] * 2)
    ceiling_at = {model: {10.: 1.} for model in MODELS}
    table = caps_check.compare(cells, after, ceiling_at)
    assert table[['calibrated_before', 'still_calibrated', 'moved', 'calibrated_now', 'grey_above_ceiling',
                  'grey_at_or_below_ceiling']].values.tolist() == [[1, 1, 0, 2, 1, 0]] * 2
    assert caps_check.failures(table).empty
    moved = after.assign(rmse=[.1 + 1e-6, .2, np.nan, .1, .2, np.nan])
    reachable = after.assign(rmse=[.1, np.nan, np.nan] * 2, mean_age_years=[50., np.nan, np.nan] * 2)
    assert caps_check.failures(caps_check.compare(cells, moved, ceiling_at)).model.tolist() == ['lognormal']
    assert caps_check.failures(caps_check.compare(cells, reachable, ceiling_at)).model.tolist() == list(MODELS)


def _at_a_grid_width(turnover, width):
    """fit_model's evaluator and model at a width, and the target Fm met exactly at that width (2000 air): a
    simulate-and-recover target. With an exact zero on the grid there is no sign to compare at that point."""
    evaluator = PowerLawAtmosphere(load_atm14c(ATMOSPHERE_CSV, reference_year=2000.))

    def model(x):
        return WidePowerLaw(turnover / (np.exp(np.exp(-x)) * exp1(np.exp(-x))), x, atm=evaluator.atmosphere)

    return evaluator, model, evaluator(model(width))


# Item 67 review round 1: (turnover, grid width met exactly, the twin's bracket). The broadest width is found
# independently, by Brent's method on the exact Fm (PowerLawAtmosphere.exact) in that bracket.
GRID_HIT_NARROW = [(0.5912479528438723, 6.5, (6.51, 7.5)),  # Colmar: the twin is broader, inside the next step
                   (5.216169219170342, 3., (3.01, 4.))]  # Askov


@pytest.mark.parametrize('turnover, width, bracket', GRID_HIT_NARROW)
def test_a_target_met_exactly_at_a_grid_width_finds_its_broader_twin_in_the_next_step(turnover, width, bracket):
    from scipy.optimize import brentq
    evaluator, model, fm = _at_a_grid_width(turnover, width)
    broadest = brentq(lambda x: evaluator.exact(model(x)) - fm, *bracket, xtol=1e-14)
    assert broadest - width < WIDTH_GRID[1] - WIDTH_GRID[0]  # both in one step of the default grid
    fit, found = fit_model(evaluator, turnover, fm)
    assert fit['calibration_status'] == 'calibrated' and fit['n_roots'] == 2
    np.testing.assert_allclose(found.width, broadest, rtol=1e-9)


def test_a_target_met_exactly_at_the_broad_grid_width_does_not_keep_its_narrow_twin():
    """The mirror case: the grid width is the broad root, the narrow twin lies inside the step before it. The
    search finds the twin, and the grid root's interval starts past the turn between them, so pick refuses a
    fitter's own result at the twin."""
    from scipy.optimize import brentq
    from soil_diskin.exact_width import exact_roots, pick
    turnover, width = 7.027234016812223, 2.5
    evaluator, model, fm = _at_a_grid_width(turnover, width)
    narrow = brentq(lambda x: evaluator.exact(model(x)) - fm, 2.25, 2.49, xtol=1e-14)
    roots = exact_roots(lambda x: evaluator(model(x)) - fm, WIDTH_GRID, tol=1e-10)
    assert [r.x for r in roots] == pytest.approx([narrow, width], rel=1e-9)
    assert narrow < roots[-1].lo < width
    assert pick(roots, [(narrow, True, 0.)]) is None
    fit, found = fit_model(evaluator, turnover, fm)
    assert found.width == width and fit['n_roots'] == 2


@pytest.mark.parametrize('turnover, width, broadest', [
    (0.3610958981720352, 7., 7.408913261711251),  # Rothamsted: the twins lie more than a step apart
    (2.2783610901331754, 9.75, 9.75)])  # one exact width, on the grid
def test_grid_hit_controls_keep_the_broadest(turnover, width, broadest):
    evaluator, model, fm = _at_a_grid_width(turnover, width)
    fit, found = fit_model(evaluator, turnover, fm)
    assert fit['calibration_status'] == 'calibrated'
    np.testing.assert_allclose(found.width, broadest, rtol=1e-9)
