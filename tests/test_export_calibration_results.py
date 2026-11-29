"""Tests for notebooks/04_export_calibration_results.py."""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from soil_diskin.constants import LAMBDA_14C

SCRIPT = Path(__file__).resolve().parents[1]/'notebooks/04_export_calibration_results.py'
main = runpy.run_path(str(SCRIPT))['main']


@pytest.mark.parametrize('shuffled', ['turnover', 'fm_obs'])
def test_exports_real_and_permuted_calibrations(tmp_path, shuffled):
    """The permutation null shuffles turnover (02b_permute_data.py's default) or fm_obs; either way
    the export keeps the shuffled column's original value right after it."""
    sites = pd.DataFrame({'Latitude': [10., 20., 30.], 'Longitude': [-1., -2., -3.], 'site_id': ['N1', 'N2', 'N3'],
                          'total_fnew': [.1, .2, .3], 'Duration_labeling': [5., 10., 15.]})
    sites.to_csv(tmp_path/'sites.csv', index=False)
    calibration = tmp_path/'calibration'
    calibration.mkdir()
    real = pd.DataFrame({'turnover': [10., 20., 30.], 'fm_obs': [.9, 1.1, .8],
                         't_min': [1., 2., 3.], 't_max': [1e3, 2e3, 3e3], 'mu': [-1., -2., -3.],
                         'sigma': [1., 1.5, 2.], 'model_T': [10., 20., 30.], 'model_A': [100., 200., 300.]})
    # Permuted rows name their site in site_index; the shuffled column holds another site's value.
    permuted = real.iloc[[2, 0, 1]].assign(replicate=0, site_index=[2, 0, 1])
    permuted[f'{shuffled}_original'] = permuted[shuffled]
    permuted[shuffled] = real[shuffled].to_numpy()
    for model in ['powerlaw', 'lognormal']:
        real.to_csv(calibration/f'{model}_model_optimization_results.csv', index=False)
        permuted.to_csv(calibration/f'{model}_model_optimization_results_permuted_turnover.csv', index=False)

    main(tmp_path/'sites.csv', calibration, tmp_path/'out')

    out = pd.read_csv(tmp_path/'out'/'lognormal_calibration_results_balesdent.csv')
    assert list(out.columns) == ['source_row', 'site_id', 'latitude', 'longitude', 'turnover', 'fm_obs', 'A_r',
                                 'fnew_obs', 'labeling_duration', 'mu', 'sigma', 'model_T', 'model_A']
    out = pd.read_csv(tmp_path/'out'/'powerlaw_calibration_results_permuted_turnover_balesdent.csv')
    observations = ['turnover', 'turnover_original', 'fm_obs'] if shuffled == 'turnover' else \
        ['turnover', 'fm_obs', 'fm_obs_original']
    assert list(out.columns) == ['replicate', 'source_row', 'site_id', 'latitude', 'longitude'] + observations + \
        ['A_r', 'fnew_obs', 'labeling_duration', 't_min', 't_max', 'model_T', 'model_A']
    assert out.source_row.tolist() == [2, 0, 1]
    assert out.site_id.tolist() == ['N3', 'N1', 'N2']
    # 13C labeling observations are never shuffled: they follow source_row.
    assert out.fnew_obs.tolist() == [.3, .1, .2]
    assert out.labeling_duration.tolist() == [15., 5., 10.]
    assert out.latitude.tolist() == [30., 10., 20.]
    np.testing.assert_array_equal(out[f'{shuffled}_original'], real[shuffled].iloc[[2, 0, 1]])
    # A_r is the apparent age of the fm the model was calibrated to (shuffled or not).
    np.testing.assert_allclose(out.A_r, -np.log(out.fm_obs) / LAMBDA_14C)
    assert out.t_min.tolist() == [3., 1., 2.]


def test_exports_only_the_requested_suffixes(tmp_path):
    """The fm_obs-shuffled null (Snakefile rule permute_fm) is exported on its own, as _permuted_fm."""
    sites = pd.DataFrame({'Latitude': [10., 20.], 'Longitude': [-1., -2.], 'site_id': ['N1', 'N2'],
                          'total_fnew': [.1, .2], 'Duration_labeling': [5., 10.]})
    sites.to_csv(tmp_path/'sites.csv', index=False)
    calibration = tmp_path/'calibration'
    calibration.mkdir()
    permuted = pd.DataFrame({'replicate': 0, 'site_index': [0, 1], 'turnover': [10., 20.],
                             'fm_obs': [1.1, .9], 'fm_obs_original': [.9, 1.1],
                             't_min': [1., 2.], 't_max': [1e3, 2e3], 'mu': [-1., -2.],
                             'sigma': [1., 1.5], 'model_T': [10., 20.], 'model_A': [100., 200.]})
    for model in ['powerlaw', 'lognormal']:
        permuted.to_csv(calibration/f'{model}_model_optimization_results_permuted_fm.csv', index=False)

    main(tmp_path/'sites.csv', calibration, tmp_path/'out', suffixes=['_permuted_fm'])

    assert sorted(p.name for p in (tmp_path/'out').iterdir()) == [
        'lognormal_calibration_results_permuted_fm_balesdent.csv',
        'powerlaw_calibration_results_permuted_fm_balesdent.csv']
    out = pd.read_csv(tmp_path/'out'/'lognormal_calibration_results_permuted_fm_balesdent.csv')
    assert out.fm_obs_original.tolist() == [.9, 1.1]


def test_misaligned_coordinates_are_rejected(tmp_path):
    sites = pd.DataFrame({'Latitude': [10., 20.], 'Longitude': [-1., -2.], 'site_id': ['N1', 'N2'],
                          'total_fnew': [.1, .2], 'Duration_labeling': [5., 10.]})
    sites.to_csv(tmp_path/'sites.csv', index=False)
    calibration = tmp_path/'calibration'
    calibration.mkdir()
    rows = pd.DataFrame({'turnover': [10., 20.], 'fm_obs': [.9, 1.], 't_min': 1., 't_max': 1e3,
                         'mu': -1., 'sigma': 1., 'model_T': 1., 'model_A': 1.})
    for model in ['powerlaw', 'lognormal']:
        rows.to_csv(calibration/f'{model}_model_optimization_results.csv', index=False)
        # site_index points at the wrong sites for these coordinates.
        rows.assign(replicate=0, site_index=[1, 0], Latitude=[10., 20.]).to_csv(
            calibration/f'{model}_model_optimization_results_permuted_turnover.csv', index=False)
    with pytest.raises(ValueError, match='Latitude'):
        main(tmp_path/'sites.csv', calibration, tmp_path/'out')


def test_exports_israd_calibrations_with_identifiers(tmp_path):
    main_israd = runpy.run_path(str(SCRIPT))['main_israd']
    real = pd.DataFrame({'entry_name': ['A_2020', 'A_2020', 'B_2024'], 'site_name': ['s1', 's2', 's3'],
                         'pro_name': ['p1', 'p2', 'p3'], 'sampling_year': [1990, 2005, 2019],
                         'latitude': [10., 20., 30.], 'longitude': [-1., -2., -3.], 'stock_kg_m2': 5.,
                         'turnover': [10., 20., 30.], 'fm_obs': [.9, 1.1, .8],
                         't_min': [1., 2., np.nan], 't_max': [1e3, 2e3, np.nan], 'mu': [-1., -2., np.nan],
                         'sigma': [1., 1.5, np.nan], 'model_T': [10., 20., np.nan],
                         'model_A': [100., 200., np.nan], 'model_fm': .9,
                         'calibration_status': ['calibrated', 'calibrated', 'no_atmosphere']})
    # The null shuffles turnover among the profiles within the atmospheric record.
    permuted = real.iloc[:2].assign(replicate=0, site_index=[0, 1], turnover=[20., 10.],
                                    turnover_original=[10., 20.])
    for model in ['powerlaw', 'lognormal']:
        real.to_csv(tmp_path/f'{model}_model_optimization_results.csv', index=False)
        permuted.to_csv(tmp_path/f'{model}_model_optimization_results_permuted_turnover.csv', index=False)

    main_israd(tmp_path, tmp_path/'out')

    out = pd.read_csv(tmp_path/'out'/'lognormal_calibration_results_israd.csv')
    assert list(out.columns) == ['source_row', 'entry_name', 'site_name', 'pro_name', 'sampling_year',
                                 'latitude', 'longitude', 'turnover', 'fm_obs', 'A_r',
                                 'mu', 'sigma', 'model_T', 'model_A', 'calibration_status']
    assert out.calibration_status.tolist() == ['calibrated', 'calibrated', 'no_atmosphere']
    out = pd.read_csv(tmp_path/'out'/'powerlaw_calibration_results_permuted_turnover_israd.csv')
    assert list(out.columns) == ['replicate', 'source_row', 'entry_name', 'site_name', 'pro_name',
                                 'sampling_year', 'latitude', 'longitude', 'turnover', 'turnover_original',
                                 'fm_obs', 'A_r', 't_min', 't_max', 'model_T', 'model_A', 'calibration_status']
    assert out.turnover.tolist() == [20., 10.]
    # fm_obs, and so A_r, stay with the profile.
    np.testing.assert_allclose(out.A_r, -np.log([.9, 1.1]) / LAMBDA_14C)


def test_exports_layer_calibrations_and_profile_swap_nulls(tmp_path):
    main_depth_resolved = runpy.run_path(str(SCRIPT))['main_depth_resolved']
    real = pd.DataFrame({'profile_id': ['007', '007', 'b'], 'layer': [0, 1, 0], 'latitude': [10., 10., 20.],
                         'longitude': [-1., -1., -2.], 'z_top_cm': [0., 10., 0.], 'z_bottom_cm': [10., 30., 20.],
                         'land_use': ['CROP', 'CROP', 'FOREST'], 'stock_kg_m2': 2.,
                         'turnover': [10., 50., np.nan], 'fm_obs': [1.05, .9, np.nan],
                         'fnew_obs': [.4, .2, .3], 'Duration_labeling': [20., 20., 35.],
                         'mu': [-1., -3., np.nan], 'sigma': [1., 1.5, np.nan], 'model_T': [10., 50., np.nan],
                         'model_A': [100., 200., np.nan], 'model_fm': 1.,
                         'calibration_status': ['calibrated', 'calibrated', 'invalid_input']})
    # Both observations swapped between the two profiles, each with its own donor.
    both = real.assign(replicate=0, layer_index=[0, 1, 2], turnover_original=real.turnover,
                       turnover_donor_profile_id=['b', 'b', '007'], turnover=[np.nan, np.nan, 20.],
                       fm_obs_original=real.fm_obs, fm_donor_profile_id=['007', '007', 'b'])
    real.to_csv(tmp_path/'lognormal_model_optimization_results.csv', index=False)
    both.to_csv(tmp_path/'lognormal_model_optimization_results_permuted_turnover_fm.csv', index=False)

    main_depth_resolved(tmp_path, tmp_path/'out', suffixes=['', '_permuted_turnover_fm'])

    identifiers = ['profile_id', 'layer', 'latitude', 'longitude', 'z_top_cm', 'z_bottom_cm', 'land_use']
    fits = ['A_r', 'fnew_obs', 'labeling_duration', 'mu', 'sigma', 'model_T', 'model_A', 'calibration_status']
    out = pd.read_csv(tmp_path/'out'/'lognormal_calibration_results_balesdent_depth_resolved.csv',
                      dtype={'profile_id': str})
    assert list(out.columns) == ['source_row', *identifiers, 'turnover', 'fm_obs', *fits]
    assert out.profile_id.tolist() == ['007', '007', 'b']  # Read as text, keeping leading zeros.
    assert out.fnew_obs.tolist() == [.4, .2, .3] and out.labeling_duration.tolist() == [20., 20., 35.]
    out = pd.read_csv(tmp_path/'out'/'lognormal_calibration_results_permuted_turnover_fm_balesdent_depth_resolved.csv',
                      dtype={'profile_id': str, 'turnover_donor_profile_id': str, 'fm_donor_profile_id': str})
    assert list(out.columns) == ['replicate', 'source_row', *identifiers, 'turnover', 'turnover_original',
                                 'fm_obs', 'fm_obs_original', 'turnover_donor_profile_id',
                                 'fm_donor_profile_id', *fits]
    assert out.turnover_donor_profile_id.tolist() == ['b', 'b', '007']
    assert out.calibration_status.tolist() == ['calibrated', 'calibrated', 'invalid_input']
