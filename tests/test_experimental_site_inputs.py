"""The old step 02 helpers kept for experiments must leave HTTPS verification alone."""
import ssl
import sys
import types

import pandas as pd

from soil_diskin.experimental import site_inputs


def _fake_earth_engine(monkeypatch):
    """Stand-ins for ee and geemap that return one NPP value per point."""
    ee = types.ModuleType('ee')
    ee.Authenticate = ee.Initialize = lambda *a, **k: None
    ee.Geometry = types.SimpleNamespace(Point=lambda xy: xy)
    ee.Feature = lambda geometry: geometry
    ee.FeatureCollection = lambda features: features

    class Image:
        def select(self, *a): return self
        def mean(self): return self
        def multiply(self, *a): return self
        def reduceRegions(self, collection, **k): return collection

    ee.ImageCollection = lambda name: Image()
    ee.Reducer = types.SimpleNamespace(mean=lambda: None)
    geemap = types.ModuleType('geemap')
    geemap.ee_to_df = lambda points: pd.DataFrame({'mean': [500.0]*len(points)})
    monkeypatch.setitem(sys.modules, 'ee', ee)
    monkeypatch.setitem(sys.modules, 'geemap', geemap)


def test_fetch_npp_keeps_https_verification(monkeypatch):
    _fake_earth_engine(monkeypatch)
    monkeypatch.setattr(ssl, '_create_default_https_context', ssl.create_default_context)
    sites = pd.DataFrame({'Latitude': [45.0, 50.0], 'Longitude': [10.0, 12.0]})
    npp = site_inputs.fetch_npp(sites)
    assert list(npp) == [500.0, 500.0]
    assert ssl._create_default_https_context is ssl.create_default_context
    assert ssl._create_default_https_context().verify_mode == ssl.CERT_REQUIRED
