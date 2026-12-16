import unittest
import numpy as np
import pandas as pd
import xarray as xr

from collections import namedtuple
from soil_diskin.compartmental_models import ReducedComplexModel
from soil_diskin.data_wrangling import he_parameters, he_site_parameters
from tests.conftest import require_inputs


# The parameterization of this class is quite obtuse, as evident
# from my need to copy this code from the script running the RC models.
# TODO: more clearly document and simplify the interface for this class.
def make_RC_params():
    require_inputs('results/processed_balesdent_2018.csv')
    # Load the site data
    site_data = pd.read_csv('results/processed_balesdent_2018.csv')

    #%% Create reduced complexity model predictions
    print("Generating reduced complexity model predictions...")
    return he_site_parameters(he_parameters('CESM'), *site_data.iloc[0][['Latitude', 'Longitude']]).values


def test_he_parameters_fill_gaps_and_a_site_takes_its_nearest_cell(monkeypatch):
    """Pipeline and age-distribution figure sample He et al. (2016)'s maps through one function: gaps
    filled, then the nearest cell. The figure took the cell at or below the site ('pad') from an
    unfilled map, a neighbour for most sites and NaN for a site beside a gap."""
    from soil_diskin import data_wrangling
    lat, lon = np.array([-22., -21., -20.]), np.array([54., 55., 56., 57.])
    cell = np.arange(lat.size * lon.size, dtype=float).reshape(lat.size, lon.size)
    values = np.stack([cell, 10 * cell])
    values[:, :, 1:3] = np.nan  # the sea: longitudes 55 and 56
    raw = xr.DataArray(values, dims=('parameter', 'lat', 'lon'),
                       coords={'parameter': ['a', 'b'], 'lat': lat, 'lon': lon}, name='CESM')
    monkeypatch.setattr(data_wrangling, 'parse_he_data', lambda model, file_names: raw)
    maps = data_wrangling.he_parameters('CESM')
    at = lambda latitude, longitude: data_wrangling.he_site_parameters(maps, latitude, longitude).values
    np.testing.assert_array_equal(at(-21.14, 55.77), [cell[1, 3], 10 * cell[1, 3]])  # sea: nearest land, (-21, 57)
    np.testing.assert_array_equal(at(-20.2, 56.9), [cell[2, 3], 10 * cell[2, 3]])  # nearest (-20, 57), not 'pad' (-21, 56)
    np.testing.assert_array_equal(at(-22., 54.), [cell[0, 0], 0.])  # the control: its own land cell


class TestReducedComplexModel(unittest.TestCase):
    """Test suite for ReducedComplexModel compartmental model."""

    def setUp(self):
        """Set up minimal config and params for testing."""
        RCMConfig = namedtuple('RCMConfig', ['model', 'rs_fac', 'tau_fac', 'correct'])
        self.config = RCMConfig(
            model='CESM',
            rs_fac={'CESM': 1.0, 'IPSL': 1.0, 'MRI': 1.0},
            tau_fac={'CESM': 1.0, 'IPSL': 1.0, 'MRI': 1.0},
            correct=True
        )
        
        RCMParams = namedtuple('RCMParams', ['params'])
        self.params = RCMParams(
            params=make_RC_params()
        )

    def test_initialization(self):
        """Test that ReducedComplexModel can be instantiated."""
        model = ReducedComplexModel(self.config, self.params)
        self.assertIsInstance(model, ReducedComplexModel)
        self.assertIsNotNone(model.A)
        self.assertIsNotNone(model.u)


if __name__ == '__main__':
    unittest.main()
