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
    monkeypatch.setattr(modis, 'initialize', lambda: None)
    monkeypatch.setattr(modis, 'fetch_modis_npp',
                        lambda locations, sd: queried.append(len(locations)) or locations.merge(NPP))
    israd.fetch_npp_cache(PROFILES, tmp_path / 'israd_npp.csv')
    assert queried == [3]
    record = json.loads((tmp_path / 'israd_npp.json').read_text())
    assert record['n_locations'] == 3 and record['n_missing_npp'] == 0
    assert israd.site_npp(PROFILES, tmp_path / 'israd_npp.csv').NPP.notna().all()
