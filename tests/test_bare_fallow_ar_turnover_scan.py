"""The bare-fallow scan over scaled A_r and T: its unscaled cell is the imposed check, and its pooling.

notebooks/experimental/bare_fallow_ar_turnover_scan.py scales T by c_T and A_r by c_Ar and scores each cell as
the imposed check scores its one imposed curve. At c_T = c_Ar = 1 it must give back the check's RMSE exactly; the
first test reads both saved tables, so it runs where the scan has run (it skips without them), for the default
scaling and for the Balesdent scan's bomb-peak variant. The pooled map weights every sampling date equally and is
blank where any series is. The variant maps a factor c to Fm = B (Fm / B)**c, and the free fit's coordinate inverts it.
The scan raises the caps on the age distribution's width and every other analysis keeps the packages' own; the
lognormal's wider evaluator agrees with the narrow one inside its bounds, and the power law past width 700, which keeps
its width instead of t_max, is the power law up to 700 and its definition beyond.
"""
import inspect

import mpmath
import numpy as np
import pandas as pd
import pytest

import notebooks.experimental.bare_fallow_ar_turnover_scan as scan
from notebooks.experimental.bare_fallow_imposed_check import ATMOSPHERE_CSV, GROUPS, MODELS, SOURCES, calibrate
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.continuum_models import PowerLawDisKin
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


def test_package_caps_are_unchanged_and_the_scan_raises_them():
    # Every other analysis calibrates with the packages' caps: lognormal (mu, sigma) <= (10, 5), width <= 600.
    assert BOUNDS == ((-15., .01), (10., 5.))
    np.testing.assert_array_equal(WIDTH_GRID, np.r_[1e-8, np.arange(.25, 32., .25), np.geomspace(32., 600., 24)])
    defaults = inspect.signature(calibrate).parameters
    assert defaults['lognormal_bounds'].default is BOUNDS and defaults['width_grid'].default is WIDTH_GRID
    assert defaults['lognormal_tails'].default is None  # every node summed, as 03b did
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


@pytest.mark.parametrize('turnover, fm', [(0.1708529788259249, 1.118951408124295),  # Rothamsted (x0.011, x0.42)
                                          (5.852638124670987, 1.1612763819818537)])  # Askov B4 site (x0.63, x0.21)
def test_wider_widths_keep_a_fallback_fit_the_default_calibrates(turnover, fm):
    # Cells of the bomb-peak map with no grid root but two exact widths inside one grid step near the peak of Fm.
    # Only the least squares reach them, and which one they reach must not depend on how far the grid extends.
    evaluator = PowerLawAtmosphere(load_atm14c(ATMOSPHERE_CSV, reference_year=2000.))
    old = fit_observation(evaluator, turnover, fm)
    new, _ = fit_model(evaluator, turnover, fm, scan.CAPS['width_grid'])
    assert old['calibration_status'] == new['calibration_status'] == 'calibrated' and old['n_roots'] == 0
    assert (new['t_min'], new['t_max']) == (old['t_min'], old['t_max'])
