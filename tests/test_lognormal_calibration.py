"""The experiments' frozen lognormal calibration (the old script 03b) accepts bulk and layered tables.

Avi's refactor replaced script 03b and the old script 02; the experiments keep
the old fitter in soil_diskin.experimental.lognormal (fit_observation,
calibrate_table), which these tests now cover.
"""
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

from soil_diskin.continuum_models import LognormalDisKin
from soil_diskin.experimental import lognormal
from soil_diskin.experimental.lognormal import cached_radiocarbon, lognormal_radiocarbon
from soil_diskin.radiocarbon_utils import AtmC14
from soil_diskin.site_inputs import InputAllocation

calibration = lognormal
OUTPUT = '03b_lognormal_predictions_calcurve_python.csv'


@pytest.fixture
def atmosphere(monkeypatch):
    atm = AtmC14(np.array([0.]), np.array([1.]), 1.)
    monkeypatch.setattr(calibration, 'load_atm14c', lambda path: atm)
    return atm


@pytest.mark.parametrize('uncertainty', [False, True])
def test_calibrates_depth_output_and_preserves_missing_layers(tmp_path, monkeypatch, atmosphere, uncertainty):
    # A layered turnover table as the old script 02 wrote it (that script is gone).
    table = pd.DataFrame({'profile_id': ['001']*3, 'layer': [0, 1, 2],
        'latitude': 0., 'longitude': 0., 'z_top_cm': [0., 10., 20.], 'z_bottom_cm': [10., 20., 30.],
        'fnew_obs': [.1, .2, np.nan], 'Duration_labeling': 20.})
    taus = np.array([10., 2000., np.nan])
    table['input_kg_m2_yr'] = InputAllocation().layer_input(.5, table.z_top_cm, table.z_bottom_cm)
    table['stock_kg_m2'] = table.input_kg_m2_yr*taus
    table['turnover'] = taus
    if uncertainty:
        table['turnover_q05'] = table.turnover.where(table.layer.eq(1))*.8
        table['turnover_q95'] = table.turnover.where(table.layer.eq(1))*1.2
    table['fm'] = [lognormal_radiocarbon(atmosphere, tau, age, rtol=1e-11) for tau, age in zip(taus[:2], [400., 9000.])] + [np.nan]
    source = tmp_path/'layered.csv'
    table.to_csv(source, index=False)
    destination = tmp_path/'calibration/depth_resolved'
    calibration.calibrate_table(n_jobs=1, sites_path=source, out_dir=destination)
    result = pd.read_csv(destination/OUTPUT, dtype={'profile_id': str})
    pd.testing.assert_frame_equal(result[table.columns], table)
    assert result.profile_id.tolist() == ['001']*3
    assert result.calibration_status.tolist() == ['calibrated', 'calibrated', 'invalid_input']
    assert result.pred.iloc[:2].gt(result.turnover.iloc[:2]).all()
    assert np.isnan(result.pred.iloc[2])
    np.testing.assert_allclose(result.pred.iloc[:2], [400., 9000.], rtol=1e-8)
    assert not list(destination.glob('*age_scan*'))
    if uncertainty:
        assert result.loc[1, ['pred_05', 'pred_95']].notna().all()
        assert result.loc[[0, 2], ['pred_05', 'pred_95']].isna().all().all()
        for suffix in ['_05', '_95']:
            assert result.loc[1, 'calibration_status'+suffix] == 'calibrated'
            assert abs(result.loc[1, 'turnover_relative_residual'+suffix]) < 1e-10
            assert abs(result.loc[1, 'fm_residual'+suffix]) < 1e-10
    else:
        assert result[['pred_05', 'pred_95']].isna().all().all()



@pytest.mark.parametrize('n_jobs', [1, 2])
def test_bulk_recovers_parameters_and_stock_scenarios(tmp_path, atmosphere, n_jobs):
    table = pd.DataFrame({'Latitude': [0., 1., 0.], 'Longitude': 0.,
        'turnover': [10., 20., 30.], 'turnover_q05': [8., np.nan, 24.],
        'turnover_q95': [12., np.nan, 36.]})
    table['fm'] = [lognormal_radiocarbon(atmosphere, tau, 9000., rtol=1e-11) for tau in table.turnover]
    source, destination = tmp_path/'bulk.csv', tmp_path/'fit'
    table.to_csv(source, index=False)
    calibration.calibrate_table(n_jobs=n_jobs, sites_path=source, out_dir=destination)
    result = pd.read_csv(destination/OUTPUT)
    pd.testing.assert_frame_equal(result[table.columns], table)
    np.testing.assert_allclose(result.pred, 9000., rtol=1e-8)
    sigma = np.sqrt(np.log(9000./table.turnover))
    np.testing.assert_allclose(result.sigma, sigma, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.mu, sigma**2/2-np.log(table.turnover), atol=1e-8, rtol=0)
    for column, suffix, rows in [('turnover', '', [0, 1, 2]), ('turnover_q05', '_05', [0, 2]),
                                 ('turnover_q95', '_95', [0, 2])]:
        for row in rows:
            tau, fm = table.loc[row, [column, 'fm']]
            assert result.loc[row, 'model_turnover_years'+suffix] == pytest.approx(tau, rel=1e-10)
            age = result.loc[row, 'pred'+suffix]
            assert lognormal_radiocarbon(atmosphere, tau, age, rtol=1e-11) == pytest.approx(fm, abs=1e-10)
    assert result.loc[1, ['pred_05', 'pred_95']].isna().all()


@pytest.mark.parametrize('taus', [[], [np.nan, -1., np.inf]])
def test_unusable_rows_are_retained(tmp_path, atmosphere, taus):
    source = tmp_path/'input.csv'
    pd.DataFrame({'turnover': taus, 'fm': .9}).to_csv(source, index=False)
    calibration.calibrate_table(n_jobs=1, sites_path=source, out_dir=tmp_path/'out')
    result = pd.read_csv(tmp_path/'out'/OUTPUT)
    assert len(result) == len(taus) and result.pred.isna().all()
    assert result.calibration_status.eq('invalid_input').all()


def test_high_sigma_selection_compromise_and_failure(monkeypatch):
    atm = AtmC14(np.array([0., 10., 30., 40., 50.]), np.array([1.08, 1.15, 1.8, 1.15, 1.]), 1.)
    predict_fm = cached_radiocarbon(atm)
    fm = predict_fm(.3**2/2-np.log(2.5), .3)
    result = calibration.fit_observation(atm, predict_fm, 2.5, fm)
    assert result['calibration_status'] == 'calibrated'
    assert result['sigma'] > 2.  # Two exact solutions: reject the lower-sigma branch.
    result = calibration.fit_observation(atm, predict_fm, 2.5, 2.)
    assert result['calibration_status'] == 'approximate_fit'
    assert np.isfinite(result['pred'])
    assert abs(result['fm_residual']) > 1e-3
    assert result['model_turnover_years'] != pytest.approx(2.5, rel=1e-3)
    expected = (result['model_turnover_years']/2.5-1)**2 + (result['fm_pred']/2.-1)**2
    assert result['objective'] == pytest.approx(expected, rel=1e-12)
    for invalid_fm in [0., -1., np.nan, np.inf]:
        with pytest.raises(ValueError, match='positive finite'):
            calibration.fit_observation(atm, predict_fm, 2.5, invalid_fm)
    def failed_start(*args, **kwargs):
        raise ValueError('unusable starting point')

    monkeypatch.setattr(calibration, 'least_squares', failed_start)
    result = calibration.fit_observation(atm, predict_fm, 2.5, fm)  # the width search alone finds the broadest
    assert result['calibration_status'] == 'calibrated' and result['sigma'] > 2.
    result = calibration.fit_observation(atm, predict_fm, 2.5, 2.)  # no exact sigma, and no start
    assert result['calibration_status'] == 'fit_failed'
    assert all(np.isnan(result[c]) for c in ['mu', 'sigma', 'pred'])


def test_a_target_met_at_two_sigmas_takes_the_broadest():
    """T = 3 years, Fm = 1.13 lies under the bomb peak of Fm over sigma: two exact sigmas, the broadest kept."""
    from scipy.optimize import brentq
    atm = lognormal.load_atm14c(lognormal.ATM_PATH)
    predict_fm = cached_radiocarbon(atm)
    sigmas = np.arange(.05, 3.5, .005)
    errors = np.array([predict_fm(s**2/2 - np.log(3.), s) for s in sigmas]) - 1.13
    changes = np.flatnonzero(errors[1:] * errors[:-1] < 0)
    assert len(changes) == 2
    broadest = brentq(lambda s: predict_fm(s**2/2 - np.log(3.), s) - 1.13, *sigmas[changes[-1]:changes[-1] + 2],
                      xtol=1e-13)
    result = calibration.fit_observation(atm, predict_fm, 3., 1.13)
    assert result['calibration_status'] == 'calibrated'
    assert result['sigma'] == pytest.approx(broadest, rel=1e-9)


def test_starts_at_the_broadest_root_keep_the_one_of_record(monkeypatch):
    """Several starts end at the broadest sigma, apart by round-off. As before item 67, the highest sigma among the
    exact starts is kept, not the lowest objective (at 9ccd56d, 255 of 520 probe fits moved in their last digits)."""
    from soil_diskin.calibration import fit_observation as fit_pipeline, lognormal_spec
    from soil_diskin.radiocarbon_utils import default_atmosphere
    seen = []
    original = calibration.least_squares
    atm = lognormal.load_atm14c(lognormal.ATM_PATH)
    turnover, fm = 35.26034025219583, 1.1223524092077108  # its starts end exact at one root, by round-off apart
    monkeypatch.setattr(calibration, 'least_squares', lambda *a, **k: seen.append(original(*a, **k)) or seen[-1])
    result = calibration.fit_observation(atm, cached_radiocarbon(atm), turnover, fm)
    exact = [fit.x[1] for fit in seen if fit.success and np.max(np.abs(fit.fun)) < 1e-10]
    assert len(set(exact)) > 1 and result['sigma'] == max(exact)

    import soil_diskin.calibration as pipeline
    seen.clear()
    original = pipeline.least_squares
    monkeypatch.setattr(pipeline, 'least_squares', lambda *a, **k: seen.append(original(*a, **k)) or seen[-1])
    record = fit_pipeline(lognormal_spec(), turnover, fm, default_atmosphere())
    exact = [fit.x[1] for fit in seen if fit.success and np.max(np.abs(fit.fun)) < 1e-10]
    assert len(set(exact)) > 1 and record['sigma'] == max(exact)


def test_fitting_does_not_require_layer_modules(monkeypatch, atmosphere):
    monkeypatch.setitem(sys.modules, 'soil_diskin.layered_lognormal', None)
    monkeypatch.setitem(sys.modules, 'soil_diskin.experimental.lognormal_quadrature', None)
    namespace = runpy.run_path(calibration.__file__)
    predict_fm = cached_radiocarbon(atmosphere)
    truth = LognormalDisKin(-1., 2.5, atm=atmosphere)
    result = namespace['fit_observation'](atmosphere, predict_fm, truth.T, predict_fm(-1., 2.5))
    assert result['calibration_status'] == 'calibrated'
    np.testing.assert_allclose([result['mu'], result['sigma']], [-1., 2.5], atol=1e-8)


def test_cached_model_matches_adaptive_method_without_repeating_atmospheric_integrals(monkeypatch):
    atm = AtmC14(np.array([0., 10., 30., 50.]), np.array([1.08, 1.15, 1.8, 1.]), 1.)
    parameters = [(-2., .4), (1., 2.5)]
    expected = [LognormalDisKin(mu, sigma, atm=atm).calc_radiocarbon_ratio_ss()[0]
                for mu, sigma in parameters]
    predict_fm = cached_radiocarbon(atm)

    def repeated_integral(*args):
        raise AssertionError('cached predictions must reuse the atmospheric integrals')

    monkeypatch.setattr(lognormal, 'inner_integral', repeated_integral)
    for (mu, sigma), fm in zip(parameters, expected):
        np.testing.assert_allclose(predict_fm(mu, sigma), fm, rtol=0, atol=1e-10)


def test_cache_checks_its_supported_bounds_and_atmosphere(atmosphere):
    predict_fm = cached_radiocarbon(atmosphere)
    assert all(np.isfinite(predict_fm(mu, sigma)) for mu, sigma in [(-15., 5.), (10., .01)])
    for mu, sigma in [(-16., 1.), (0., .001), (0., 6.), (np.nan, 1.)]:
        with pytest.raises(ValueError, match='fitting bounds'):
            predict_fm(mu, sigma)
    bad_atm = AtmC14(np.array([1.]), np.array([1.]), 1.)
    with pytest.raises(ValueError, match='atmosphere'):
        cached_radiocarbon(bad_atm)
