"""Tests for notebooks/02d_permute_layer_profiles.py, the profile-swap null for the layer calibrations."""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from soil_diskin.site_inputs import DEFAULT_ALLOCATION

RADIOCARBON = ['14C', 'fm_obs', 'radiocarbon_spatially_filled', 'radiocarbon_source_latitude',
               'radiocarbon_source_longitude', 'radiocarbon_source_km']
SCRIPT = Path(__file__).resolve().parents[1]/'notebooks/02d_permute_layer_profiles.py'
module = runpy.run_path(str(SCRIPT))
donor_values, donor_radiocarbon, permute_profiles, check_self_mapping = (
    module[name] for name in ['donor_values', 'donor_radiocarbon', 'permute_profiles', 'check_self_mapping'])


def profile(profile_id, bounds, stocks, npp):
    """One profile's layers, with turnover computed as in 02c."""
    top, bottom = np.array(bounds, float).T
    layers = pd.DataFrame({'profile_id': profile_id, 'z_top_cm': top, 'z_bottom_cm': bottom,
                           'stock_kg_m2': stocks, 'npp_kg_m2_yr': npp})
    layers['input_kg_m2_yr'] = DEFAULT_ALLOCATION.layer_input(npp, top, bottom)
    layers['turnover'] = layers.stock_kg_m2/layers.input_kg_m2_yr
    return layers


def radiocarbon():
    """A one-cm Delta14C profile for each profile's location (stand-in for the Shi map), as profile_radiocarbon returns."""
    depth = np.arange(100)
    return {profile_id: (surface - 4.*depth, depth >= 90,
                         pd.Series({'radiocarbon_source_latitude': lat, 'radiocarbon_source_longitude': -lat,
                                    'radiocarbon_source_km': lat/10}))
            for profile_id, surface, lat in [('a', 50., 10.), ('b', 0., 20.), ('c', -80., 30.)]}


def layers():
    """Three profiles with different layer bounds and depths, plus per-layer observations.

    Radiocarbon is aggregated from radiocarbon(), as 02c does from the map.
    """
    table = pd.concat([profile('a', [(0, 10), (10, 30), (30, 100)], [2., 4., 6.], .5),
                       profile('b', [(0, 5), (5, 20), (20, 50)], [1., 3., 2.], .8),
                       profile('c', [(0, 0), (0, 20), (20, 60), (60, 100)], [0., 5., 4., 3.], .3)],
                      ignore_index=True)
    for profile_id, (delta, filled, source) in radiocarbon().items():
        rows = table.profile_id == profile_id
        delta14c, fm, spatially_filled = donor_radiocarbon(delta, filled, table.z_top_cm[rows], table.z_bottom_cm[rows])
        table.loc[rows, ['14C', 'fm_obs']] = np.column_stack([delta14c, fm])
        table.loc[rows, 'radiocarbon_spatially_filled'] = spatially_filled
        table.loc[rows, source.index] = source.to_numpy()
    rng = np.random.default_rng(0)
    return table.assign(fnew_obs=rng.uniform(0, 1, len(table)), Duration_labeling=rng.integers(5, 50, len(table)),
                        turnover_q05=np.nan, turnover_q95=np.nan)


def test_a_profile_that_is_its_own_donor_keeps_its_turnover():
    table = layers()
    for _, own in table.groupby('profile_id'):
        np.testing.assert_allclose(donor_values(own, own.z_top_cm, own.z_bottom_cm, DEFAULT_ALLOCATION)[2],
                                   own.turnover, rtol=1e-12)
    check_self_mapping(table, DEFAULT_ALLOCATION, radiocarbon())
    with pytest.raises(ValueError, match='reproduce its own turnover'):
        check_self_mapping(table.assign(turnover=table.turnover*1.1), DEFAULT_ALLOCATION)
    with pytest.raises(ValueError, match='reproduce its own fm_obs'):
        check_self_mapping(table.assign(fm_obs=table.fm_obs*1.1), DEFAULT_ALLOCATION, radiocarbon())


def test_donor_stock_is_spread_evenly_within_its_layers():
    """Donor a (0-10: 2, 10-30: 4 kg/m2) over 0-20 cm: 2 + 4 * 10/20; over 5-10 cm: 2 * 5/10."""
    donor = layers().query('profile_id == "a"')
    stock, inputs, turnover = donor_values(donor, [0, 5], [20, 10], DEFAULT_ALLOCATION)
    np.testing.assert_allclose(stock, [4., 1.])
    np.testing.assert_allclose(inputs, DEFAULT_ALLOCATION.layer_input(.5, [0, 5], [20, 10]))
    np.testing.assert_allclose(turnover, stock/inputs)


def test_layers_the_donor_does_not_cover_get_no_turnover():
    """Donor b stops at 50 cm; a stock gap also leaves the layers that include it uncovered."""
    table = layers()
    donor = table.query('profile_id == "b"')
    stock, _, turnover = donor_values(donor, [30, 40, 0], [50, 60, 10], DEFAULT_ALLOCATION)
    assert np.isfinite(turnover[0]) and np.isnan(stock[1]) and np.isnan(turnover[1])
    gap = donor.assign(stock_kg_m2=[1., np.nan, 2.])
    stock = donor_values(gap, [0, 0, 20], [5, 10, 50], DEFAULT_ALLOCATION)[0]
    np.testing.assert_allclose(stock, [1., np.nan, 2.])


def test_each_replicate_swaps_whole_turnover_profiles_only():
    table = layers()
    permuted = permute_profiles(table, replicates=4, seed=3, allocation=DEFAULT_ALLOCATION)
    assert len(permuted) == 4*len(table)
    assert list(permuted.columns[:2]) == ['replicate', 'layer_index']
    assert 'turnover_q05' not in permuted and 'turnover_q95' not in permuted
    for _, frame in permuted.groupby('replicate'):
        frame = frame.set_index('layer_index')
        # Everything but turnover stays with its layer.
        kept = ['profile_id', 'z_top_cm', 'z_bottom_cm', 'stock_kg_m2', 'fnew_obs', 'Duration_labeling', *RADIOCARBON]
        pd.testing.assert_frame_equal(frame[kept], table[kept], check_names=False)
        np.testing.assert_array_equal(frame.turnover_original, table.turnover)
        # One donor per profile, each profile donating once; turnover is the donor's over the layer.
        donors = frame.groupby('profile_id').turnover_donor_profile_id.unique()
        assert donors.map(len).eq(1).all() and sorted(donors.str[0]) == ['a', 'b', 'c']
        for recipient, rows in frame.groupby('profile_id'):
            donor = table[table.profile_id == rows.turnover_donor_profile_id.iloc[0]]
            np.testing.assert_allclose(rows.turnover, donor_values(donor, rows.z_top_cm, rows.z_bottom_cm,
                                                                   DEFAULT_ALLOCATION)[2])
        np.testing.assert_allclose(frame.turnover, frame.stock_kg_m2_donor/frame.input_kg_m2_yr_donor)


def test_replicates_are_reproducible_and_independent_of_their_number():
    table = layers()
    few = permute_profiles(table, replicates=2, seed=11, allocation=DEFAULT_ALLOCATION)
    more = permute_profiles(table, replicates=5, seed=11, allocation=DEFAULT_ALLOCATION)
    pd.testing.assert_frame_equal(few, more[more.replicate < 2])


def test_radiocarbon_is_the_thickness_weighted_mean_over_one_cm_levels():
    delta, filled, _ = radiocarbon()['a']
    delta14c, fm, spatially_filled = donor_radiocarbon(delta, filled, [0, 5, 85, 90], [10, 7.5, 95, 110])
    np.testing.assert_allclose(delta14c[:3], [delta[:10].mean(), (delta[5] + delta[6] + delta[7]/2)/2.5,
                                              delta[85:95].mean()])
    assert np.isnan(delta14c[3])  # No extrapolation below 100 cm.
    np.testing.assert_allclose(fm, delta14c/1000 + 1)
    assert spatially_filled.tolist() == [False, False, True, False]


def test_fm_profiles_are_swapped_and_turnover_kept():
    table = layers()
    permuted = permute_profiles(table, replicates=3, seed=5, allocation=DEFAULT_ALLOCATION, columns=('fm_obs',),
                                radiocarbon=radiocarbon())
    assert 'turnover_donor_profile_id' not in permuted
    for _, frame in permuted.groupby('replicate'):
        frame = frame.set_index('layer_index')
        kept = ['profile_id', 'z_top_cm', 'z_bottom_cm', 'turnover', 'fnew_obs', 'Duration_labeling']
        pd.testing.assert_frame_equal(frame[kept], table[kept], check_names=False)
        np.testing.assert_array_equal(frame.fm_obs_original, table.fm_obs)
        for recipient, rows in frame.groupby('profile_id'):
            donor = rows.fm_donor_profile_id.unique()
            assert len(donor) == 1
            delta, filled, source = radiocarbon()[donor[0]]
            np.testing.assert_allclose(rows.fm_obs, donor_radiocarbon(delta, filled, rows.z_top_cm, rows.z_bottom_cm)[1])
            np.testing.assert_allclose(rows[source.index].to_numpy(float), np.tile(source.to_numpy(float), (len(rows), 1)))


def test_both_shuffles_combine_the_single_shuffles():
    """Turnover and fm donors are drawn independently; each matches its single-column null."""
    table, args = layers(), dict(replicates=6, seed=2, allocation=DEFAULT_ALLOCATION, radiocarbon=radiocarbon())
    turnover = permute_profiles(table, columns=('turnover',), **args)
    fm = permute_profiles(table, columns=('fm_obs',), **args)
    both = permute_profiles(table, columns=('turnover', 'fm_obs'), **args)
    pd.testing.assert_frame_equal(both[turnover.columns.drop(RADIOCARBON)], turnover.drop(columns=RADIOCARBON))
    pd.testing.assert_frame_equal(both[fm.columns], fm.assign(**turnover[['turnover']]))
    assert (both.turnover_donor_profile_id != both.fm_donor_profile_id).any()
