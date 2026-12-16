"""The ISRaD lognormal experiment reads its NPP from a cache and never queries Earth Engine.

Its cohort (41 locations on the 2026-12-16 download) is its own, not the 57 the pipeline
queried. A run without a complete cache used to query Earth Engine, which stops a job on
a machine without the login. The cache is made where the login is (--fetch-npp) and the
run refuses a missing, altered or incomplete one. The network is closed in every test.
"""
import json
import socket

import pandas as pd
import pytest

from notebooks.experimental import calibrate_lognormal_israd as israd
from soil_diskin import npp as modis
from soil_diskin.utils import file_digest

PROFILES = pd.DataFrame({'latitude': [61.1, 61.1, -3.25, 45.5], 'longitude': [24.3, 24.3, -60.1, -122.7],
                         'stock': [10., 12., 8., 20.], 'lyr_obs_date_y': [2001, 2005, 1999, 2010]})
NPP = pd.DataFrame({'latitude': [61.1, -3.25, 45.5], 'longitude': [24.3, -60.1, -122.7],
                    'NPP': [310., 1150., 640.], 'NPP_sd': [20., 60., 45.]})


@pytest.fixture(autouse=True)
def no_earth_engine(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError('Earth Engine or the network was reached')
    monkeypatch.setattr(socket, 'socket', refuse)
    monkeypatch.setattr(socket, 'create_connection', refuse)
    monkeypatch.setattr(modis, 'initialize', refuse)
    monkeypatch.setattr(modis, 'fetch_modis_npp', refuse)


def write_cache(folder, table):
    cache = folder / 'israd_npp.csv'
    table.to_csv(cache, index=False)
    cache.with_suffix('.json').write_text(json.dumps({'table_sha256': file_digest(cache)}))
    return cache


def test_a_complete_cache_gives_every_profile_its_npp(tmp_path):
    merged = israd.site_npp(PROFILES, write_cache(tmp_path, NPP))
    assert merged.NPP.tolist() == [310., 310., 1150., 640.]
    assert merged.NPP_sd.notna().all() and len(merged) == len(PROFILES)


def test_a_cache_without_one_location_is_refused(tmp_path):
    with pytest.raises(ValueError, match='lacks 1 of the cohort'):
        israd.site_npp(PROFILES, write_cache(tmp_path, NPP.iloc[:2]))


def test_no_cache_is_refused_naming_the_command_that_makes_it(tmp_path):
    with pytest.raises(FileNotFoundError, match='--fetch-npp'):
        israd.site_npp(PROFILES, tmp_path / 'israd_npp.csv')


def test_a_cache_that_is_not_the_recorded_table_is_refused(tmp_path):
    cache = write_cache(tmp_path, NPP)
    NPP.assign(NPP=NPP.NPP * 2).to_csv(cache, index=False)
    with pytest.raises(ValueError, match='is not the table'):
        israd.site_npp(PROFILES, cache)


def test_fetch_writes_a_cache_the_run_accepts(tmp_path, monkeypatch):
    """Control: --fetch-npp (here with Earth Engine mocked) queries the cohort's locations once each."""
    queried = []
    (tmp_path / 'layers.csv').write_text('a layer table\n')
    monkeypatch.setattr(israd, 'ISRAD', tmp_path / 'layers.csv')
    monkeypatch.setattr(modis, 'initialize', lambda interactive=None: None)
    monkeypatch.setattr(modis, 'fetch_modis_npp',
                        lambda locations, sd: queried.append(len(locations)) or locations.merge(NPP))
    israd.fetch_npp_cache(PROFILES, tmp_path / 'israd_npp.csv')
    assert queried == [3]
    record = json.loads((tmp_path / 'israd_npp.json').read_text())
    assert record['n_locations'] == 3 and record['n_missing_npp'] == 0
    assert israd.site_npp(PROFILES, tmp_path / 'israd_npp.csv').NPP.notna().all()


# Round 2: a location present in the cache but without a usable measurement. The query returns a
# NaN row for a disk with no valid pixel (soil_diskin/npp.py), and the fit used to drop that
# location's profile-years silently (turnover not finite), or their SD scenarios (SD NaN).

@pytest.mark.parametrize('column', ['NPP', 'NPP_sd'])
def test_a_present_location_without_a_measurement_is_refused_before_fitting(tmp_path, column):
    table = NPP.copy()
    table.loc[0, column] = float('nan')
    with pytest.raises(ValueError, match=r'1 of the cohort\'s 3 locations have no usable NPP measurement'):
        israd.site_npp(PROFILES, write_cache(tmp_path, table))


def test_a_zero_npp_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r'\(-3.25, -60.1\): NPP 0.0'):
        israd.site_npp(PROFILES, write_cache(tmp_path, NPP.assign(NPP=[310., 0., 640.])))


def test_a_genuine_zero_sd_and_repeated_profile_years_are_kept(tmp_path):
    """Controls: the same NPP every year is an SD of zero, and two profile-years at one place are two rows."""
    merged = israd.site_npp(PROFILES, write_cache(tmp_path, NPP.assign(NPP_sd=[0., 60., 45.])))
    assert len(merged) == len(PROFILES) == 4
    assert merged.NPP_sd.tolist() == [0., 0., 60., 45.]


def test_a_fetch_that_leaves_a_location_unmeasured_stops_and_names_it(tmp_path, monkeypatch, capsys):
    (tmp_path / 'layers.csv').write_text('a layer table\n')
    monkeypatch.setattr(israd, 'ISRAD', tmp_path / 'layers.csv')
    monkeypatch.setattr(modis, 'initialize', lambda interactive=None: None)
    monkeypatch.setattr(modis, 'fetch_modis_npp',
                        lambda locations, sd: locations.merge(NPP.assign(NPP=[310., float('nan'), 640.])))
    with pytest.raises(SystemExit, match=r'(?s)STOP: 1 of the cohort\'s 3 locations .*\(-3.25, -60.1\): NPP nan'):
        israd.fetch_npp_cache(PROFILES, tmp_path / 'israd_npp.csv')
    record = json.loads((tmp_path / 'israd_npp.json').read_text())  # kept for inspection
    assert record['n_unusable'] == 1 and record['n_missing_npp'] == 1


def test_the_fetch_never_starts_a_sign_in(tmp_path, monkeypatch):
    """Quiet initialization: an expired login stops the fetch instead of opening a browser."""
    calls = []
    (tmp_path / 'layers.csv').write_text('a layer table\n')
    monkeypatch.setattr(israd, 'ISRAD', tmp_path / 'layers.csv')
    monkeypatch.setattr(modis, 'initialize', lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(modis, 'fetch_modis_npp', lambda locations, sd: locations.merge(NPP))
    israd.fetch_npp_cache(PROFILES, tmp_path / 'israd_npp.csv')
    assert calls == [{'interactive': False}]
