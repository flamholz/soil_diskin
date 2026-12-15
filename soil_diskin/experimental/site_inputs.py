"""Step 02 helpers that Yinon's experiments used before Avi's refactor of step 02.

Avi's main moved step 02's internals into soil_diskin/site_inputs.py and
soil_diskin/npp.py, and changed how NPP is fetched (02a_fetch_npp.py: a 5 km
radius over 2001-2025). The experiments keep the old forms here:

- SHI_MD5: checksum of the published Shi et al. (2020) Delta14C file.
- sample_radiocarbon: the pipeline's sampler, returning only (delta, filled) as before.
- DEFAULT_ALLOCATION: the pipeline's default input allocation (unchanged).
- fetch_npp: the old Earth Engine query, the MODIS mean at 10 km scale.
"""
import ssl
from pathlib import Path

from soil_diskin.site_inputs import DEFAULT_ALLOCATION, InputAllocation
from soil_diskin.site_inputs import sample_radiocarbon as _sample_radiocarbon

__all__ = ['SHI_MD5', 'DEFAULT_ALLOCATION', 'InputAllocation', 'sample_radiocarbon', 'fetch_npp']

SHI_MD5 = '645aa8d54cbc36cb329c29bcffc4352b'  # Published delta-14C file; metadata says 'year'.


def sample_radiocarbon(shi, sites):
    """Delta14C and gap-filled flags per site and one-cm level (soil_diskin.site_inputs.sample_radiocarbon without the source cells)."""
    delta, filled, _ = _sample_radiocarbon(shi, sites)
    return delta, filled


def fetch_npp(sites):
    """Original MODIS mean at 10 km resolution, returned in g C/m²/year."""
    import ee
    import geemap
    import yaml

    config = yaml.safe_load(Path('config.yaml').read_text())
    ee.Authenticate()
    ee.Initialize(project=config['earth_engine']['project'])
    ssl._create_default_https_context = ssl._create_unverified_context
    points = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([row.Longitude, row.Latitude]))
                                  for row in sites.itertuples()])
    npp = ee.ImageCollection('MODIS/061/MOD17A3HGF').select('Npp').mean().multiply(0.0001*1e3)
    result = geemap.ee_to_df(npp.reduceRegions(collection=points, reducer=ee.Reducer.mean(), scale=10_000))
    result.columns = ['NPP']
    return result.NPP.to_numpy()
