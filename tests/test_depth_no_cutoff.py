import numpy as np
import pandas as pd

from notebooks.experimental.depth_no_cutoff import prepare_layers


def test_full_intervals_use_constant_radiocarbon_tail_and_keep_missing_inputs():
    layers = pd.DataFrame({
        'z_top_cm': [0., 98.5, 100., 0., 0., 100., -1., 5., np.nan, 0.],
        'z_bottom_cm': [10., 100.5, 200., 1., 1., 200., 10., 5., 10., np.inf],
        'npp_kg_m2_yr': 2., 'input_depth_cm': 30.,
        'surface_fraction': .5, 'soil_npp_fraction': 1.,
        'stock_kg_m2': 10., 'stock_kg_m2_q05': 8., 'stock_kg_m2_q95': 12.,
    })
    layers.loc[2, ['stock_kg_m2', 'stock_kg_m2_q95']] = np.nan
    original = layers.copy(deep=True)
    delta = np.tile(-np.arange(100, dtype=float), (len(layers), 1))
    delta[3, 99] = np.nan  # Outside this shallow interval: must not affect its mean.
    delta[4, 0] = np.nan
    delta[5, 99] = np.nan  # The tail has no valid boundary value to extend.
    filled = np.zeros(delta.shape, dtype=bool)
    filled[:3, 99] = True

    out = prepare_layers(layers, delta, filled)

    pd.testing.assert_frame_equal(layers, original)
    np.testing.assert_allclose(out['14C'].iloc[:4], [-4.5, -98.75, -99., 0.])
    np.testing.assert_allclose(out.fm.iloc[:4], [0.9955, 0.90125, .901, 1.])
    np.testing.assert_allclose(out.radiocarbon_extrapolated_fraction.iloc[:4], [0., .25, 1., 0.])
    assert out.radiocarbon_depth_extrapolated.iloc[:4].tolist() == [False, True, True, False]
    assert out.radiocarbon_spatially_filled.iloc[:4].tolist() == [False, True, True, False]
    assert out['14C'].iloc[4:6].isna().all()
    assert out.fm.iloc[4:6].isna().all()
    np.testing.assert_allclose(out.turnover.iloc[:2], 10/out.input_kg_m2_yr.iloc[:2])
    np.testing.assert_allclose(out.turnover_q05.iloc[:3], 8/out.input_kg_m2_yr.iloc[:3])
    np.testing.assert_allclose(out.turnover_q95.iloc[:2], 12/out.input_kg_m2_yr.iloc[:2])
    assert np.isnan(out.turnover.iloc[2]) and np.isnan(out.turnover_q95.iloc[2])
    targets = ['14C', 'fm', 'input_kg_m2_yr', 'turnover', 'turnover_q05', 'turnover_q95']
    assert out.loc[6:, targets].isna().all().all()


def test_input_allocation_conserves_npp_across_the_full_depth_domain():
    layers = pd.DataFrame({
        'z_top_cm': [0., 5., 10., 100., 400.],
        'z_bottom_cm': [5., 10., 100., 400., 1e6],
        'npp_kg_m2_yr': 2., 'input_depth_cm': 30.,
        'surface_fraction': .5, 'soil_npp_fraction': .7, 'stock_kg_m2': 10.,
    })
    delta = np.zeros((len(layers), 100))
    out = prepare_layers(layers, delta, np.zeros_like(delta, dtype=bool))

    np.testing.assert_allclose(out.input_kg_m2_yr.sum(), 1.4, rtol=1e-14)
    np.testing.assert_allclose(out.input_kg_m2_yr.iloc[0], 1.4*(.25 + .5*(1-np.exp(-5/30))))
    np.testing.assert_allclose(out.input_kg_m2_yr.iloc[3:].sum(), .7*np.exp(-100/30))
    assert out.input_kg_m2_yr.gt(0).all()
