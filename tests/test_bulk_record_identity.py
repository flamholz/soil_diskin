"""Experiments identify a bulk record as the pipeline does: location, labeling duration and land use.

Main's step 01 keeps two land uses at one location and duration apart (101 records, not
October's 99). An experiment that joined or grouped records by location and duration
alone failed on a duplicate key, or merged the two land uses into one. The table here
has both kinds of split pair, two same-use profiles of one record (still averaged) and
an unsplit record.
"""
import pytest
import numpy as np
import pandas as pd

from notebooks.experimental import fig4_stock_ratio, rmse_by_land_use
from soil_diskin.data_wrangling import BULK_RECORD_KEYS, process_balesdent_data
from tests.test_01_preprocess_balesdent_data import mock_raw_data

# Workbook rows: (place, land use, Cnew/Ctotal over 0-100 cm).
ROWS = [('A', 'CROP', .10), ('A', 'GRASSLAND', .30),      # a split pair
        ('B', 'CROP', .20), ('B', 'GRASSLAND', .50),      # another
        ('C', 'FOREST', .40), ('C', 'FOREST', .60),       # same-use replicates: one record
        ('D', 'CROP', .25)]                               # unsplit
PLACES = {'A': (-27.5, 151.9, 20.), 'B': (32.7, 35.6, 25.), 'C': (48.1, 11.6, 40.), 'D': (5.3, -52.9, 12.)}


def raw_workbook():
    base = mock_raw_data().iloc[[0]]
    raw = pd.concat([base] * len(ROWS), ignore_index=True)
    for i, (place, land_use, ratio) in enumerate(ROWS):
        raw.loc[i, ['Latitude', 'Longitude', 'Duration_labeling']] = PLACES[place]
        raw.loc[i, ['Land_Use', 'Identifier_1']] = land_use, f'N{i:03d}'
        raw.loc[i, 'f_0'] = ratio  # a different total_fnew per profile
        for suffix in ('', 'estim'):
            raw.loc[i, f'Ctotal_0-100{suffix}'] = 50.
            raw.loc[i, f'Cnew_0-100{suffix}'] = 50. * ratio
    return raw


def expected_ratio(place, land_use):
    return np.mean([r for p, u, r in ROWS if (p, u) == (place, land_use)])


def records():
    sites = process_balesdent_data(raw_workbook())
    place = {coordinates[:2]: name for name, coordinates in PLACES.items()}
    return sites, [place[(lat, lon)] for lat, lon in zip(sites.Latitude, sites.Longitude)]


def test_the_fixture_has_six_records_at_four_places():
    sites, places = records()
    assert len(sites) == 6 and len(set(places)) == 4
    assert not sites.duplicated(BULK_RECORD_KEYS).any()
    assert sites.duplicated(['Latitude', 'Longitude', 'Duration_labeling']).sum() == 2


def test_stock_ratios_follow_each_record_and_keep_land_uses_apart():
    sites, places = records()
    observations, coverage = fig4_stock_ratio.stock_ratio_observations(sites, raw_workbook())
    assert observations.Land_Use.tolist() == sites.Land_Use.tolist()
    for column in ('direct', 'estimated'):
        np.testing.assert_allclose(observations[column],
                                   [expected_ratio(p, u) for p, u in zip(places, sites.Land_Use)])
        # Control: the two FOREST profiles of one record are still averaged into it.
        assert coverage[column] == {'raw_profiles': 7, 'bulk_records': 6}


def prediction_tables(root, sites):
    predictions = root / 'results/04_model_predictions'
    (predictions / 'depth_resolved').mkdir(parents=True)
    for model, offset in [('lognormal', .01), ('power_law', -.02)]:
        sites.assign(predicted_fnew=sites.total_fnew + offset).to_csv(
            predictions / f'{model}_model_predictions.csv', index=False)
        layers = pd.DataFrame({'profile_id': ['p1', 'p1', 'p2', 'p3'],
                               'land_use': ['CROP', 'CROP', 'FOREST', 'GRASSLAND'],
                               'fnew_obs': [.2, .1, .3, .4], 'alpha': 1., 'predicted_fnew': [.25, .1, .2, .4]})
        layers.to_csv(predictions / f'depth_resolved/{model}_model_predictions.csv', index=False)
    return predictions


def test_land_use_rmse_scores_each_record_in_its_own_land_use(tmp_path, monkeypatch):
    sites, _ = records()
    monkeypatch.setattr(rmse_by_land_use, 'PREDICTIONS', prediction_tables(tmp_path, sites))
    bulk = rmse_by_land_use.load_pairs()['bulk']
    assert bulk.land_use.value_counts().to_dict() == {'CROP': 3, 'GRASSLAND': 2, 'FOREST': 1}
    summary = rmse_by_land_use.summarize(rmse_by_land_use.load_pairs())
    counts = summary[summary.scale == 'bulk'].set_index('land_use').N.to_dict()
    assert counts == {'CROP': 3, 'FOREST': 1, 'GRASSLAND': 2, 'All': 6}
    np.testing.assert_allclose(summary[summary.scale == 'bulk'].lognormal_RMSE, .01)


def test_land_use_rmse_refuses_predictions_without_land_use(tmp_path, monkeypatch):
    """October's tables carry no Land_Use; they cannot be scored by land use."""
    sites, _ = records()
    monkeypatch.setattr(rmse_by_land_use, 'PREDICTIONS', prediction_tables(tmp_path, sites.drop(columns='Land_Use')))
    try:
        rmse_by_land_use.load_pairs()
    except ValueError as error:
        assert 'Land_Use' in str(error)
    else:
        raise AssertionError('predictions without land use were scored')


def test_land_use_rmse_names_a_group_left_with_nothing_to_score(tmp_path, monkeypatch):
    """Found on oort: a depth power-law table with no predictions left every group empty, and the bootstrap
    died in np.concatenate. The refusal names the scale and the group; the scoring test above is the control."""
    sites, _ = records()
    predictions = prediction_tables(tmp_path, sites)
    path = predictions / 'depth_resolved/power_law_model_predictions.csv'
    pd.read_csv(path).assign(predicted_fnew=np.nan).to_csv(path, index=False)
    monkeypatch.setattr(rmse_by_land_use, 'PREDICTIONS', predictions)
    with pytest.raises(ValueError, match='No depth-resolved rows to score for CROP'):
        rmse_by_land_use.summarize(rmse_by_land_use.load_pairs())
