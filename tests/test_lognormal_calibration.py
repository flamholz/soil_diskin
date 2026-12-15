"""Direct calibration accepts bulk and script 02's layered output."""
from importlib import import_module
import runpy
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from soil_diskin.continuum_models import LognormalDisKinFast
from soil_diskin import lognormal
from soil_diskin.lognormal import cached_radiocarbon, lognormal_radiocarbon
from soil_diskin.radiocarbon_utils import AtmC14

calibration = import_module('notebooks.03b_lognormal_calibration')
turnover = import_module('notebooks.02_get_turnover_14C')
OUTPUT = '03b_lognormal_predictions_calcurve_python.csv'


@pytest.fixture
def atmosphere(monkeypatch):
    atm = AtmC14(np.array([0.]), np.array([1.]), 1.)
    monkeypatch.setattr(calibration, 'load_atm14c', lambda path: atm)
    return atm


@pytest.mark.parametrize('uncertainty', [False, True])
def test_calibrates_depth_output_and_preserves_missing_layers(tmp_path, monkeypatch, atmosphere, uncertainty):
    allocation = turnover.InputAllocation()
    layers = pd.DataFrame({'profile_id': ['001']*3, 'layer': [0, 1, 2],
        'latitude': 0., 'longitude': 0., 'z_top_cm': [0., 10., 20.], 'z_bottom_cm': [10., 20., 30.],
        'fnew_obs': [.1, .2, np.nan], 'Duration_labeling': 20.})
    taus = np.array([10., 2000., np.nan])
    layers['stock_kg_m2'] = allocation.layer_input(.5, layers.z_top_cm, layers.z_bottom_cm)*taus
    if uncertainty:
        layers['stock_kg_m2_q05'] = layers.stock_kg_m2.where(layers.layer.eq(1))*.8
        layers['stock_kg_m2_q95'] = layers.stock_kg_m2.where(layers.layer.eq(1))*1.2
    values = np.ones(100)
    for i, tau in enumerate(taus[:2]):
        values[i*10:(i+1)*10] = lognormal_radiocarbon(atmosphere, tau, [400., 9000.][i], rtol=1e-11)
    shi = xr.Dataset({'temp': (('level', 'lat', 'lon'), (values[:, None, None]-1)*1000)},
                     coords={'level': np.arange(100), 'lat': [0.], 'lon': [0.]})
    monkeypatch.setattr(turnover, 'fetch_npp', lambda sites: np.array([500.]))
    table = turnover.prepare_turnover(layers, shi)
    if uncertainty:
        np.testing.assert_allclose(table.turnover_q05, [np.nan, 1600., np.nan])
        np.testing.assert_allclose(table.turnover_q95, [np.nan, 2400., np.nan])
    source = tmp_path/'layered.csv'
    table.to_csv(source, index=False)
    monkeypatch.setattr(calibration, 'OUT_DIR', tmp_path/'calibration')
    calibration.main(n_jobs=1, sites_path=source)
    destination = tmp_path/'calibration/depth_resolved'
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
    calibration.main(n_jobs=n_jobs, sites_path=source, out_dir=destination)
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
    calibration.main(n_jobs=1, sites_path=source, out_dir=tmp_path/'out')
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
    result = calibration.fit_observation(atm, predict_fm, 2.5, fm)
    assert result['calibration_status'] == 'fit_failed'
    assert all(np.isnan(result[c]) for c in ['mu', 'sigma', 'pred'])


def test_fitting_does_not_require_layer_modules(monkeypatch, atmosphere):
    monkeypatch.setitem(sys.modules, 'soil_diskin.layered_lognormal', None)
    monkeypatch.setitem(sys.modules, 'soil_diskin.lognormal_quadrature', None)
    namespace = runpy.run_path(calibration.__file__)
    predict_fm = cached_radiocarbon(atmosphere)
    truth = LognormalDisKinFast(-1., 2.5, atmosphere, fm_evaluator=predict_fm)
    result = namespace['fit_observation'](atmosphere, predict_fm, truth.T,
                                        truth.calc_radiocarbon_ratio_ss_fast()[0])
    assert result['calibration_status'] == 'calibrated'
    np.testing.assert_allclose([result['mu'], result['sigma']], [-1., 2.5], atol=1e-8)


def test_cached_model_matches_adaptive_method_without_repeating_atmospheric_integrals(monkeypatch):
    atm = AtmC14(np.array([0., 10., 30., 50.]), np.array([1.08, 1.15, 1.8, 1.]), 1.)
    parameters = [(-2., .4), (1., 2.5)]
    expected = [LognormalDisKinFast(mu, sigma, atm, fast_rtol=1e-11).calc_radiocarbon_ratio_ss_fast()[0]
                for mu, sigma in parameters]
    predict_fm = cached_radiocarbon(atm)

    def repeated_integral(*args):
        raise AssertionError('cached predictions must reuse the atmospheric integrals')

    monkeypatch.setattr(lognormal, 'inner_integral', repeated_integral)
    for (mu, sigma), fm in zip(parameters, expected):
        model = LognormalDisKinFast(mu, sigma, atm, fm_evaluator=predict_fm)
        assert model.fm_evaluator is predict_fm
        np.testing.assert_allclose(model.calc_radiocarbon_ratio_ss_fast(), [fm, 0.], rtol=0, atol=1e-10)
        assert model.calc_radiocarbon_ratio_ss() == model.calc_radiocarbon_ratio_ss_fast()


def test_cache_checks_its_supported_bounds_and_atmosphere(atmosphere):
    predict_fm = cached_radiocarbon(atmosphere)
    assert all(np.isfinite(predict_fm(mu, sigma)) for mu, sigma in [(-15., 5.), (10., .01)])
    for mu, sigma in [(-16., 1.), (0., .001), (0., 6.), (np.nan, 1.)]:
        with pytest.raises(ValueError, match='fitting bounds'):
            predict_fm(mu, sigma)
    bad_atm = AtmC14(np.array([1.]), np.array([1.]), 1.)
    with pytest.raises(ValueError, match='atmosphere'):
        cached_radiocarbon(bad_atm)
