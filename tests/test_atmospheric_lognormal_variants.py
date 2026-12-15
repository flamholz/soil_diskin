"""Check the scientific boundaries of the alternate atmospheric-forcing pipeline."""
import numpy as np
import pandas as pd
import pytest

from notebooks.experimental.atmospheric_lognormal_variants import (
    ROOT, atmospheric_regions, prepare_atmospheres, refit_group, splice_history,
)
from soil_diskin.experimental.lognormal import cached_radiocarbon, lognormal_radiocarbon
from soil_diskin.radiocarbon_utils import AtmC14, load_atm14c
from tests.conftest import require_inputs

SOURCE_FILES = {'hua_2022': 'data/atmospheric_radiocarbon/hua_2022_monthly.xls',
                'graven_2017': 'data/atmospheric_radiocarbon/graven_2017_supplement.zip'}


def test_latitude_bands_and_invalid_locations():
    latitude = [-90, -30.001, -30, -.1, 0, 30, 30.001, 90]
    assert atmospheric_regions(latitude, 'hua_2022').tolist() == ['sh'] * 4 + ['nh'] * 4
    assert atmospheric_regions(latitude, 'graven_2017').tolist() == ['sh'] * 2 + ['tropics'] * 4 + ['nh'] * 2
    for invalid in [[np.nan], [91], [-91]]:
        with pytest.raises(ValueError, match='latitude'):
            atmospheric_regions(invalid, 'hua_2022')


@pytest.mark.parametrize('source,start,end', [('hua_2022', 1941, 2019), ('graven_2017', 1850, 2015)])
def test_full_history_preserves_ancient_values_and_model_reference(tmp_path, source, start, end):
    require_inputs(SOURCE_FILES[source])
    metadata = prepare_atmospheres(source, tmp_path)
    original = pd.read_csv(ROOT / 'data/14C_atm_annot.csv').set_index('year')
    baseline = load_atm14c(ROOT / 'data/14C_atm_annot.csv')
    for region, info in metadata.items():
        history = pd.read_csv(tmp_path / f'atmosphere_{region}.csv').set_index('year')
        assert history.index.max() == end and history.index.min() == -53050
        pd.testing.assert_series_equal(history.loc[history.index < start, 'Delta_14C'],
                                       original.loc[original.index < start, 'Delta_14C'])
        assert not np.array_equal(history.loc[2000:start, 'Delta_14C'], original.loc[2000:start, 'Delta_14C'])
        atmosphere = load_atm14c(tmp_path / f'atmosphere_{region}.csv')
        np.testing.assert_array_equal(atmosphere.ages, baseline.ages)
        np.testing.assert_allclose(atmosphere.tail_fm, baseline.tail_fm, rtol=0, atol=1e-14)
        assert atmosphere.fm[0] == pytest.approx(1 + history.loc[2000, 'Delta_14C'] / 1000)
        assert info['new_source_start_year'] == start


def test_splice_rejects_missing_source_years():
    original = pd.DataFrame({'year': np.arange(1995, 2002), 'Delta_14C': 0.})
    with pytest.raises(ValueError, match='consecutive'):
        splice_history(original, pd.Series([100., 90.], index=[1998, 2000]))


def test_refit_uses_supplied_atmosphere_preserves_rows_and_ignores_fnew():
    atmosphere = AtmC14(np.array([0., 5., 30., 50.]), np.array([1.05, 1.1, 1.6, 1.]), 1.)
    evaluator = cached_radiocarbon(atmosphere)
    turnover, age = 20., 1000.
    fm = lognormal_radiocarbon(atmosphere, turnover, age, rtol=1e-11)
    sites = pd.DataFrame({'turnover': [turnover, np.nan], 'fm': [fm, fm],
                          'turnover_q05': [16., np.nan], 'fnew_obs': [.1, .8]}, index=[4, 9])
    result = refit_group(sites, atmosphere, evaluator, n_jobs=1)
    pd.testing.assert_frame_equal(result[sites.columns], sites)
    assert result.loc[4, 'calibration_status'] == 'calibrated'
    assert result.loc[9, 'calibration_status'] == 'invalid_input'
    np.testing.assert_allclose(result.loc[4, ['model_turnover_years', 'fm_pred']].to_numpy(float), [turnover, fm], atol=1e-9)
    assert result.loc[4, 'calibration_status_05'] == 'calibrated'
    assert result['mu_95'].isna().all()
    other = refit_group(sites.assign(fnew_obs=.99), atmosphere, evaluator, n_jobs=1)
    pd.testing.assert_frame_equal(result.drop(columns='fnew_obs'), other.drop(columns='fnew_obs'))
