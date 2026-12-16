"""Tests for notebooks/01_preprocess_fujisaki2026.py, the Fujisaki et al. (2026) bare-fallow table."""
from pathlib import Path
import logging
import runpy

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'notebooks/01_preprocess_fujisaki2026.py'
module = runpy.run_path(str(SCRIPT))
add_barre2010 = module['add_barre2010']
bare_fallow_table, known_oddities = module['bare_fallow_table'], module['known_oddities']
TABLE = ROOT/'results/fujisaki2026/bare_fallow_soc.csv'

EXPECTED = {'A_fallow': ('site_a', 1950, 'grassland'), 'B_fallow': ('site_b', 1980, 'arable')}
EXCLUDED = {'A_straw': 'receives straw'}


def inputs():
    """A grassland and an arable fallow, a straw-amended fallow and a cropped plot."""
    treatments = pd.DataFrame({'site_name': ['site_a', 'site_a', 'site_b', 'site_b'],
                               'treatment': ['A_fallow', 'A_straw', 'B_fallow', 'B_crop'],
                               'eom': ['no', 'yes', 'no', 'no'], 'bare_fallow': ['yes', 'yes', 'yes', 'no']})
    sites = pd.DataFrame({'site_name': ['site_a', 'site_b'], 'start_date': [1950, 1980],
                          'previous_lu': ['grassland', 'arable']})
    soc = pd.DataFrame({
        'site_name': ['site_a']*3 + ['site_a']*2 + ['site_b']*2 + ['site_b'],
        'treatment': ['A_fallow']*3 + ['A_straw']*2 + ['B_fallow']*2 + ['B_crop'],
        'upper_sampling_depth': 0, 'lower_sampling_depth': [25]*5 + [30]*3,
        'sampling_date': [1950, 1960, 1990, 1950, 1990, 1980, 2000, 1980],
        'n_replicates': [4, 4, 4, 4, 4, np.nan, np.nan, 4],
        'soc_stock': [60., 45., 30., 60., 55., 80., 72., 80.], 'soc_stock_sd': [3., 3., 6., 1., 1., np.nan, 8., 1.],
        'soc_stock_calculation': ['equivalent soil mass']*5 + ['fixed depth']*3,
        'bd_status': ['measurement']*5 + ['estimation']*3, 'esm_method': ['manual']*5 + [np.nan]*3})
    return soc, sites, treatments


def test_keeps_bare_fallows_without_organic_inputs_and_normalizes_to_t0():
    table = bare_fallow_table(*inputs(), expected=EXPECTED, excluded=EXCLUDED)
    assert table.treatment.tolist() == ['A_fallow']*3 + ['B_fallow']*2
    assert table.t_years.tolist() == [0, 10, 40, 0, 20]
    np.testing.assert_allclose(table.frac_remaining, [1, .75, .5, 1, .9])
    np.testing.assert_allclose(table.frac_remaining_sd, [.05, .05, .1, np.nan, .1])
    assert table.previous_lu.tolist() == ['grassland']*3 + ['arable']*2
    assert table.esm.tolist() == [True]*3 + [False]*2
    assert table.stock_method.iloc[0] == 'equivalent soil mass (manual); bulk density: measurement'
    assert table.stock_method.iloc[-1] == 'fixed depth; bulk density: estimation'
    assert list(table.columns) == module['COLUMNS']


@pytest.mark.parametrize('change, match', [
    (lambda soc, sites, treatments: (soc[soc.sampling_date != 1980], sites, treatments), 't = 0'),
    (lambda soc, sites, treatments: (soc.iloc[[1, 0, 2, 3, 4, 5, 6, 7]], sites, treatments), 'strictly increase'),
    (lambda soc, sites, treatments: (soc, sites.assign(start_date=[1951, 1980]), treatments), 'site_metadata'),
    (lambda soc, sites, treatments: (soc, sites, treatments.assign(eom='no')), 'organic inputs'),
])
def test_rejects_inconsistent_inputs(change, match):
    with pytest.raises(ValueError, match=match):
        bare_fallow_table(*change(*inputs()), expected=EXPECTED, excluded=EXCLUDED)


def test_warns_about_known_oddities_without_dropping_data(caplog):
    table = pd.DataFrame({'site': ['rothamsted_ltbf']*3 + ['askov_ltbf']*2,
                          'treatment': ['S5_Rothamsted']*3 + ['S1_Askov_B3']*2,
                          'sampling_year': [2000, 2008, 2014, 1956, 1985], 't_years': [41, 49, 55, 0, 29],
                          'soc_stock_tC_ha': [31.1, 28.6, 30.7, 50., 35.]})
    with caplog.at_level(logging.WARNING):
        messages = known_oddities(table)
    assert len(messages) == 2 and len(caplog.records) == 2
    assert '[2014]' in messages[0] and 'ends in 1985' in messages[1]


def test_year_correction_moves_the_start_and_first_sample_only():
    fix = {'A_fallow': {'year': 1951, 'dataset_year': 1950, 'reason': 'test'}}
    plain = bare_fallow_table(*inputs(), expected=EXPECTED, excluded=EXCLUDED)
    table = bare_fallow_table(*inputs(), expected=EXPECTED, excluded=EXCLUDED, corrections=fix)
    assert table.t_years.tolist() == [0, 9, 39, 0, 20]
    assert table.sampling_year.tolist() == [1951, 1960, 1990, 1980, 2000]
    assert table.dataset_sampling_year.tolist() == plain.sampling_year.tolist()
    assert table.dataset_start_year.tolist() == plain.start_year.tolist()
    assert table.frac_remaining.equals(plain.frac_remaining)
    fix['A_fallow']['dataset_year'] = 1949
    with pytest.raises(ValueError, match='review YEAR_CORRECTIONS'):
        bare_fallow_table(*inputs(), expected=EXPECTED, excluded=EXCLUDED, corrections=fix)


def barre_inputs():
    table = bare_fallow_table(*inputs(), expected=EXPECTED, excluded=EXCLUDED)
    barre = pd.DataFrame({'site': ['A', 'Unused'], 'experiment_start_year': [1950, 1900],
                          'first_sample_year': [1950, None], 'last_sampling_year': [1960, 2000],
                          'history': ['Grassland', 'Arable'], 'initial_soc_stock_tC_ha': [60.5, 1.],
                          'final_soc_stock_tC_ha': [40., 1.], 'clay_pct': [30, 5]})
    return table, barre


def test_adds_barre2010_to_the_series_it_covers_and_reports_stock_differences():
    table, barre = barre_inputs()
    added, messages = add_barre2010(table, barre, names={'A_fallow': 'A'})
    pd.testing.assert_frame_equal(added[table.columns], table)
    covered = added.treatment == 'A_fallow'
    assert (added.barre2010_clay_pct[covered] == 30).all() and (added.barre2010_site[covered] == 'A').all()
    assert added.filter(like='barre2010_')[~covered].isna().all(axis=None)
    # 1950 agrees within the tolerance (60 and 60.5); 1960 does not (45 and 40).
    assert len(messages) == 1 and '1960' in messages[0]


@pytest.mark.parametrize('first_sample, reported', [(1950, False), (None, False), (1951, True)])
def test_reports_a_different_first_sampling_year(first_sample, reported):
    table, barre = barre_inputs()
    added, messages = add_barre2010(table, barre.assign(first_sample_year=[first_sample, None]), names={'A_fallow': 'A'})
    assert any('first sampled in 1951' in message for message in messages) == reported
    assert added.t_years.tolist() == table.t_years.tolist()


@pytest.mark.parametrize('change', [{'experiment_start_year': [1951, 1900]}, {'history': ['Arable', 'Arable']}, {'site': ['B', 'C']}])
def test_barre2010_must_agree_with_the_dataset(change):
    table, barre = barre_inputs()
    with pytest.raises(ValueError, match='Barré'):
        add_barre2010(table, barre.assign(**change), names={'A_fallow': 'A'})


@pytest.mark.skipif(not TABLE.exists(), reason='run `snakemake fujisaki2026` first')
def test_bare_fallow_table_matches_the_published_series():
    table = pd.read_csv(TABLE)
    series = table.groupby('treatment')
    # Every treatment has one sample at t = 0, where it is 1.
    start = table[table.t_years == 0]
    assert start.treatment.is_unique and set(start.treatment) == set(table.treatment)
    assert (start.frac_remaining == 1).all()
    assert series.size().to_dict() == {
        'S7_Versailles': 9, 'S5_Rothamsted': 9, 'S3_Grignon': 11, 'FAG_L06': 11, 'ULT_A': 24,
        'S1_Askov_B3': 30, 'S2_Askov_B4': 29, 'BL_MBF': 30, 'BL_CBF': 30, 'COL_SN_TEM': 9}
    assert table[table.treatment == 'S7_Versailles'].t_years.tolist() == [0, 10, 20, 33, 43, 52, 62, 73, 79]
    changed = table.start_year != table.dataset_start_year
    assert set(table.treatment[changed]) == {'S7_Versailles'}
    last = series.tail(1).set_index('treatment')
    assert last.loc[['S7_Versailles', 'S5_Rothamsted', 'S3_Grignon', 'FAG_L06'], 'sampling_year'].tolist() == \
        [2008, 2023, 2007, 2021]
    # Final stock relative to t = 0 in dataset version 1.0. Versailles and Rothamsted
    # differ from the ~0.40 and ~0.53 quoted when this check was specified (2026-11-28):
    # v1.0 gives 22.7/65.5 = 0.347 and 32.7/71.7 = 0.456 t C/ha.
    np.testing.assert_allclose(last.loc[['S7_Versailles', 'S5_Rothamsted', 'S3_Grignon', 'FAG_L06'],
                                        'frac_remaining'], [.35, .46, .61, .69], atol=.01)
