"""Tests for site NPP: matching the NPP table to sites (soil_diskin.site_inputs) and
matching Earth Engine results to locations (soil_diskin.npp, with Earth Engine mocked).
"""
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from soil_diskin.npp import fetch_modis_npp
from soil_diskin.site_inputs import npp_at, read_npp

NPP = pd.DataFrame({'latitude': [-28.666666666666668, 10.], 'longitude': [153.33333333333334, 20.],
                    'NPP': [1388.5520000000001, 258.568]})


def test_read_npp_round_trips_exactly(tmp_path):
    """The NPP table survives writing and reading bit for bit."""
    NPP.to_csv(tmp_path/'npp.csv', index=False)
    pd.testing.assert_frame_equal(read_npp(tmp_path/'npp.csv'), NPP, check_exact=True)


def test_npp_at_matches_locations_despite_last_bit_differences():
    """Rows get their location's NPP even when their coordinates differ from the table's in
    the last bits, as when two CSV readers parse the same text; invalid coordinates get NaN."""
    lat = np.nextafter(NPP.latitude[0], 0)
    data = pd.DataFrame({'latitude': [10., lat, 10., 95.], 'longitude': [20., NPP.longitude[0], 20., 0.]})
    np.testing.assert_array_equal(npp_at(data, NPP), [258.568, 1388.5520000000001, 258.568, np.nan])


def test_npp_at_raises_for_unknown_locations():
    """A valid location missing from the table means the table is out of date."""
    with pytest.raises(ValueError, match='no NPP'):
        npp_at(pd.DataFrame({'latitude': [5.], 'longitude': [5.]}), NPP)


def fake_earth_engine(table):
    """Mock `ee` and `geemap` modules whose query returns `table`."""
    geemap = MagicMock()
    geemap.ee_to_df.return_value = table
    return patch.dict(sys.modules, {'ee': MagicMock(), 'geemap': geemap})


def test_fetch_matches_results_to_locations_by_row_id():
    """Results are matched on the row id each disk carries, whatever order they come back in.
    A disk without valid pixels (no NPP_mean) gets NaN NPP and 0 valid pixels, and the
    valid share is the valid pixels over all the disk's pixels."""
    locations = pd.DataFrame({'latitude': [0., 1., 2.], 'longitude': [0., 1., 2.]})
    returned = pd.DataFrame({'row': [2, 0, 1], 'NPP_mean': [30., 10., np.nan], 'NPP_count': [400, 100, np.nan],
                             'pixel_mean': [1., 1., 1.], 'pixel_count': [400, 400, 400]})
    with fake_earth_engine(returned):
        result = fetch_modis_npp(locations)
    np.testing.assert_array_equal(result.NPP, [10., np.nan, 30.])
    np.testing.assert_array_equal(result.n_valid_pixels, [100, 0, 400])
    np.testing.assert_array_equal(result.valid_share, [.25, 0., 1.])


def test_fetch_rounds_npp():
    """NPP is rounded to npp.DECIMALS, removing the ~1e-15 summation-order noise between requests."""
    locations = pd.DataFrame({'latitude': [0.], 'longitude': [0.]})
    returned = pd.DataFrame({'row': [0], 'NPP_mean': [500.0000000000003], 'NPP_count': [400], 'pixel_count': [400]})
    with fake_earth_engine(returned):
        assert fetch_modis_npp(locations).NPP.iloc[0] == 500.


def test_fetch_with_sd_returns_both_statistics():
    locations = pd.DataFrame({'latitude': [0., 1.], 'longitude': [0., 1.]})
    returned = pd.DataFrame({'row': [1, 0], 'NPP_mean': [20., 10.], 'NPP_sd_mean': [2., 1.],
                             'NPP_count': [4, 4], 'NPP_sd_count': [4, 4], 'pixel_count': [4, 4]})
    with fake_earth_engine(returned):
        result = fetch_modis_npp(locations, sd=True)
    np.testing.assert_array_equal(result.NPP, [10., 20.])
    np.testing.assert_array_equal(result.NPP_sd, [1., 2.])


def test_fetch_rejects_unexpected_columns():
    locations = pd.DataFrame({'latitude': [0.], 'longitude': [0.]})
    with fake_earth_engine(pd.DataFrame({'row': [0], 'mean': [10.], 'pixel_count': [4]})), pytest.raises(ValueError, match='unexpected'):
        fetch_modis_npp(locations)


class EEException(Exception):
    """Stands in for ee.EEException, which ee.Initialize raises for a missing or expired login."""


def earth_engine_login(valid):
    """A mocked `ee` whose saved login is `valid`; ee.Authenticate() signs in (in a test, at once).

    ee.Initialize opens nothing: without a valid login it raises, as earthengine-api 1.5.23's
    data.get_persistent_credentials does. ee.Authenticate is what opens a sign-in.
    """
    ee = MagicMock()
    ee.EEException = EEException
    state = {'valid': valid}

    def initialize(project=None):
        if not state['valid']:
            raise EEException('Please authorize access to your Earth Engine account')

    def authenticate():
        state['valid'] = True
    ee.Initialize.side_effect = initialize
    ee.Authenticate.side_effect = authenticate
    return ee


class Stdin:
    def __init__(self, tty):
        self.tty = tty

    def isatty(self):
        return self.tty


def initializers():
    """Every function that starts Earth Engine: npp's, and the two that now go through it."""
    from soil_diskin import npp, soilgrids_utils
    from soil_diskin.experimental import site_inputs
    return {'npp.initialize': npp.initialize,
            'soilgrids_utils.initialize_earth_engine': soilgrids_utils.initialize_earth_engine,
            'experimental.site_inputs.fetch_npp': lambda: site_inputs.fetch_npp(
                pd.DataFrame({'Latitude': [0.], 'Longitude': [0.]}))}


@pytest.mark.parametrize('name', list(initializers()))
def test_a_job_with_an_expired_login_stops_at_once_naming_the_sign_in(monkeypatch, name):
    """A queued job has no terminal: it must not start a sign-in nobody can finish."""
    ee = earth_engine_login(valid=False)
    monkeypatch.setitem(sys.modules, 'ee', ee)
    monkeypatch.setitem(sys.modules, 'geemap', MagicMock())
    monkeypatch.setattr('soil_diskin.soilgrids_utils.ee', ee)
    monkeypatch.setattr(sys, 'stdin', Stdin(tty=False))
    with pytest.raises(RuntimeError, match=r'uv run python -c "import ee; ee.Authenticate\(\)"'):
        initializers()[name]()
    ee.Authenticate.assert_not_called()


def test_a_job_with_a_valid_login_initializes_with_the_configured_project(monkeypatch):
    import yaml
    from soil_diskin import npp
    ee = earth_engine_login(valid=True)
    monkeypatch.setitem(sys.modules, 'ee', ee)
    monkeypatch.setattr(sys, 'stdin', Stdin(tty=False))
    npp.initialize()
    project = yaml.safe_load((npp.ROOT / 'config.yaml').read_text())['earth_engine']['project']
    ee.Initialize.assert_called_with(project=project)


def test_a_person_at_a_terminal_with_an_expired_login_is_still_signed_in(monkeypatch):
    """Control: the interactive sign-in is kept."""
    from soil_diskin import npp
    ee = earth_engine_login(valid=False)
    monkeypatch.setitem(sys.modules, 'ee', ee)
    monkeypatch.setattr(sys, 'stdin', Stdin(tty=True))
    npp.initialize()
    ee.Authenticate.assert_called_once()
