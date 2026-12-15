import numpy as np
import pandas as pd
from scipy.integrate import quad

from notebooks.depth_resolved_powerlaw import fit_layers
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere
from soil_diskin.radiocarbon_utils import AtmC14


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
        'turnover': [truth.T, truth.T, np.nan], 'fm': fm,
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
