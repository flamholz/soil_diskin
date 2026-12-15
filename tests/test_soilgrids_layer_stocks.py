"""Depth overlap, units, source preservation, and cached network reads."""
import json
import numpy as np
import pandas as pd
import pytest
import requests

from soil_diskin import soilgrids_utils_w_unc as soilgrids
from soil_diskin.soilgrids_utils_w_unc import backfill_missing_soc


def test_layer_backfill_preserves_observations_and_integrates_depth_bands(tmp_path, monkeypatch):
    calls = []

    def fetch(lat, lon, *, depths, stats, stat_type):
        calls.append((lat, lon, stat_type, stats))
        if stat_type == 'ocs':
            return {depth: {s: {'mean': 100., 'q05': 20., 'q95': 180.}[s] for s in stats} for depth in depths}
        values = {'soc': {'mean': [10., 20., 30., 40., 50.], 'q05': [2., 8., 9., 20., 5.],
                          'q95': [20., 30., 60., 80., 150.]},
                  'bdod': {'mean': [1.1, 1.2, 1.3, 1.4, 1.5], 'q05': [.8, 1., 1.1, 1.2, 1.3],
                           'q95': [1.4, 1.5, 1.6, 1.7, 1.8]}}
        return {depth: {stats[0]: value} for depth, value in zip(depths, values[stat_type][stats[0]])}

    monkeypatch.setattr(soilgrids, 'get_stats_at_point', fetch)
    layers = pd.DataFrame({'latitude': [1.]*6, 'longitude': [2.]*6,
        'z_top_cm': [2., 20., 2., 95., 0., 98.], 'z_bottom_cm': [20., 30., 20., 110., 0., 100.],
        'zmid_cm': [10., 25., 10., 100., 0., 99.5],
        'stock_kg_m2': [np.nan, np.nan, 123., np.nan, 0., np.nan],
        'fnew_obs': [.1, .2, .3, .4, .5, .6]})
    cache = tmp_path/'cache.json'
    filled, info = backfill_missing_soc(layers, cache)
    # 2–20 cm overlaps 3 cm, 10 cm and 5 cm of three SoilGrids bands.
    np.testing.assert_allclose(filled.stock_kg_m2, [4.68, 3.9, 123., np.nan, 0., 1.5])
    np.testing.assert_allclose(filled.stock_kg_m2_q05, [.936, .78, np.nan, np.nan, np.nan, .3])
    np.testing.assert_allclose(filled.stock_kg_m2_q95, [8.424, 7.02, np.nan, np.nan, np.nan, 2.7])
    np.testing.assert_array_equal(filled.stock_kg_m2_reported, layers.stock_kg_m2)
    np.testing.assert_array_equal(filled.fnew_obs, layers.fnew_obs)
    assert filled.stock_source.tolist() == ['SoilGrids backfill']*2 + ['Balesdent Layers', 'missing', 'Balesdent Layers', 'SoilGrids backfill']
    assert info['requested_layers'] == info['filled_layers'] == 3
    assert info['unfilled_layers'] == 0 and info['uncertainty_propagated'] is True
    assert info['uncertainty_layers'] == 3
    assert len(calls) == 5  # SOC/density means and three OCS statistics, shared by all layers.
    assert json.loads(cache.read_text())['points']['1.0000000000,2.0000000000']['soc']['0-5cm']['mean'] == 10.
    again, _ = backfill_missing_soc(layers, cache)
    pd.testing.assert_frame_equal(filled, again)
    assert len(calls) == 5
    again, _ = backfill_missing_soc(filled, cache)
    pd.testing.assert_frame_equal(filled, again)
    # Existing bounds from an older method are refreshed without replacing means.
    old = json.loads(cache.read_text())
    values = old['points']['1.0000000000,2.0000000000']['ocs']['0-30cm']
    values.pop('q05')
    values.pop('q95')
    cache.write_text(json.dumps(old))
    legacy = filled.copy()
    legacy[['stock_kg_m2_q05', 'stock_kg_m2_q95']] *= 2
    upgraded, info = backfill_missing_soc(legacy, cache)
    pd.testing.assert_frame_equal(upgraded[filled.columns], filled)
    assert info['filled_layers'] == 0 and info['uncertainty_layers'] == 3
    assert len(calls) == 7 and all(call[-1] != ['mean'] for call in calls[5:])
    changed = json.loads(cache.read_text())
    changed['wcs_config']['soc_scale'] = 1.
    cache.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='cache settings differ'):
        backfill_missing_soc(layers, cache)


def test_missing_depth_or_failed_request_never_fabricates_a_stock(tmp_path, monkeypatch):
    def fetch(lat, lon, *, depths, stats, stat_type):
        if lat == 3.:
            raise requests.ConnectionError('Unavailable service')
        return {depth: {stats[0]: None if depth == '5-15cm' or stats != ['mean'] else 10. if stat_type == 'soc' else 1.}
                for depth in depths}

    monkeypatch.setattr(soilgrids, 'get_stats_at_point', fetch)
    layers = pd.DataFrame({'latitude': [1., 1., 3.], 'longitude': [2.]*3,
        'z_top_cm': [0., 0., 0.], 'z_bottom_cm': [5., 10., 5.], 'zmid_cm': [2., 5., 2.],
        'stock_kg_m2': np.nan})
    filled, info = backfill_missing_soc(layers, tmp_path/'cache.json')
    np.testing.assert_allclose(filled.stock_kg_m2, [.5, np.nan, np.nan])
    assert info['filled_layers'] == 1 and info['unfilled_layers'] == 2
    assert 'required depth band' in filled.stock_fill_error.iloc[1]
    assert 'Unavailable service' in filled.stock_fill_error.iloc[2]
    assert filled[['stock_kg_m2_q05', 'stock_kg_m2_q95']].isna().all().all()
    assert 'quantiles' in filled.stock_uncertainty_error.iloc[0]
    assert info['uncertainty_layers'] == 0


@pytest.mark.parametrize('problem', ['network', 'reversed_quantiles', 'missing_ocs_mean'])
def test_bad_quantiles_preserve_mean_stock(tmp_path, monkeypatch, problem):
    def fetch(lat, lon, *, depths, stats, stat_type):
        if problem == 'network' and stats != ['mean']:
            raise requests.ConnectionError('Quantiles unavailable')
        value = {'mean': 10., 'q05': 8., 'q95': 2.}[stats[0]] if stat_type in ['soc', 'ocs'] else 1.
        if problem == 'missing_ocs_mean' and stat_type == 'ocs':
            value = {'mean': None, 'q05': 2., 'q95': 8.}[stats[0]]
        return {depth: {stats[0]: value} for depth in depths}

    monkeypatch.setattr(soilgrids, 'get_stats_at_point', fetch)
    layers = pd.DataFrame({'latitude': [1.], 'longitude': [2.], 'z_top_cm': [0.],
                          'z_bottom_cm': [5.], 'stock_kg_m2': [np.nan]})
    filled, _ = backfill_missing_soc(layers, tmp_path/'cache.json')
    assert filled.stock_kg_m2.iloc[0] == .5
    assert filled[['stock_kg_m2_q05', 'stock_kg_m2_q95']].isna().all().all()
    assert filled.stock_uncertainty_error.str.len().gt(0).all()
    assert filled.stock_fill_error.eq('').all()
