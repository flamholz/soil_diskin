from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from notebooks.depth_resolved_powerlaw import fit_layers
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere
from soil_diskin.radiocarbon_utils import AtmC14, load_atm14c
from tests.test_02_turnover import npp_table, synthetic_shi

step02c = import_module('notebooks.02c_get_layer_turnover_14C')


def test_recovers_broad_root_and_predicts_independent_layer_scenarios():
    # A bomb peak admits two exact timescale pairs. Generate the broad branch's
    # target with direct age integration, including the constant ancient tail.
    atm = AtmC14(np.array([0, 10, 25, 45, 55]), np.array([1, 1.2, 1.9, 1.1, 1.3]), 1.)
    truth = PowerLawDisKin(.4, 1000., atm=AtmC14(np.array([0.]), np.array([1.])))
    periods = zip(atm.ages, [*atm.ages[1:], np.inf], [*atm.fm[:-1], atm.tail_fm])
    fm = sum(r * quad(lambda a: truth.pA(a) * np.exp(-LAMBDA_14C * a),
                      left, right, epsabs=1e-12)[0] for left, right, r in periods)
    layers = pd.DataFrame({
        'source_excel_row': [8, 9, 10], 'profile_id': ['001'] * 3,
        'turnover': [truth.T, truth.T, np.nan], 'fm_obs': fm,
        'turnover_q05': [np.nan, truth.T * .8, np.nan],
        'turnover_q95': [np.nan, truth.T * 1.2, np.nan],
        'fnew_obs': [.1, np.nan, .3], 'Duration_labeling': 20.,
    })
    fitted = fit_layers(layers, PowerLawAtmosphere(atm))
    pd.testing.assert_frame_equal(fitted[layers.columns], layers)
    assert fitted.calibration_status.tolist() == ['calibrated', 'calibrated', 'invalid_input']
    assert fitted.n_roots.tolist()[:2] == [2, 2]
    np.testing.assert_allclose(fitted.t_min[:2], truth.t_min, rtol=1e-7)
    np.testing.assert_allclose(fitted.t_max[:2], truth.t_max, rtol=1e-7)
    np.testing.assert_allclose(fitted.predicted_fnew[:2], quad(truth.pA, 0, 20)[0], rtol=1e-7)
    assert np.isnan(fitted.predicted_fnew.iloc[2])
    for suffix, target in [('_05', 'turnover_q05'), ('_95', 'turnover_q95')]:
        assert fitted['predicted_fnew' + suffix].notna().tolist() == [False, True, False]
        np.testing.assert_allclose(fitted['model_turnover_years' + suffix].iloc[1], layers[target].iloc[1])
        np.testing.assert_allclose(fitted['fm_pred' + suffix].iloc[1], fm, atol=1e-8)


def step02c_layers():
    """Three usable layers of one profile, as step 02c writes them (column fm_obs), plus one without stock."""
    rows = [dict(latitude=.1, longitude=.1, z_top_cm=top, z_bottom_cm=bottom, stock_kg_m2=stock,
                 stock_kg_m2_q05=stock/2, stock_kg_m2_q95=stock*2)
            for top, bottom, stock in [(0, 10, 3.), (10, 30, 4.), (30, 60, 5.), (60, 100, np.nan)]]
    data = pd.DataFrame(rows).assign(source_excel_row=[1, 2, 3, 4], profile_id='001', Duration_labeling=20.,
                                     fnew_obs=[.3, .2, .1, .05])
    return step02c.layer_turnover(data, synthetic_shi(), npp_table(data))


def test_fits_every_usable_layer_in_the_format_step_02c_writes():
    layers = step02c_layers()
    fitted = fit_layers(layers, PowerLawAtmosphere(load_atm14c()))
    usable = layers.fm_obs.gt(0) & layers.turnover.gt(0)
    assert usable.sum() == 3
    assert fitted.calibration_status[usable].isin(['calibrated', 'approximate_fit']).all()
    assert fitted.predicted_fnew[usable].between(0, 1).all()
    assert fitted.calibration_status[~usable].eq('invalid_input').all()


def test_a_table_without_fm_obs_is_refused():
    """A layer table in the pre-merge format (fm, not fm_obs) must fail loudly, not fit nothing."""
    layers = step02c_layers().rename(columns={'fm_obs': 'fm'})
    with pytest.raises(KeyError, match='fm_obs'):
        fit_layers(layers, PowerLawAtmosphere(load_atm14c()))


def test_stock_scenarios_may_be_absent_but_turnover_may_not():
    layers = step02c_layers()
    bulk_like = layers.drop(columns=['turnover_q05', 'turnover_q95'])
    fitted = fit_layers(bulk_like, PowerLawAtmosphere(load_atm14c()))
    assert fitted.calibration_status_05.eq('invalid_input').all()
    assert fitted.calibration_status[layers.turnover.gt(0)].isin(['calibrated', 'approximate_fit']).all()
    with pytest.raises(KeyError, match='turnover'):
        fit_layers(layers.drop(columns=['turnover']), PowerLawAtmosphere(load_atm14c()))
