"""The bare-fallow scripts read the Fujisaki SOC table once per process and build
the single-pool radiocarbon curve once per distinct year.

notebooks/experimental/bare_fallow_pool_plus_inert.py and
bare_fallow_weighted_fits.py take the stock errors from load_series(), whose
tables come from a per-process cache, and share pool_radiocarbon(), which is
cached by year.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import notebooks.experimental.bare_fallow_log_time as log_time
import notebooks.experimental.bare_fallow_pool_plus_inert as pool
import notebooks.experimental.bare_fallow_weighted_fits as weighted
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE, inner_integral
from soil_diskin.radiocarbon_utils import load_atm14c
from tests.conftest import ROOT, require_inputs

FUJISAKI = ('data/fujisaki2026/soc.csv', 'data/fujisaki2026/site_metadata.csv')


@pytest.fixture
def fresh_caches():
    """Empty every cache in the scripts before and after the test, so no result leaks between tests."""
    def clear():
        for module in (log_time, pool, weighted):
            for value in vars(module).values():
                if callable(getattr(value, 'cache_clear', None)):
                    value.cache_clear()
    clear()
    yield
    clear()


@pytest.mark.parametrize('per_series', [pool.ratio_errors, weighted.fallow], ids=['pool_plus_inert', 'weighted_fits'])
def test_soc_table_is_read_once_per_process(fresh_caches, monkeypatch, per_series):
    """Each script loads the series twice (fits and figure) and takes errors for every series."""
    require_inputs(*FUJISAKI)
    reads = []
    read_csv = pd.read_csv

    def counting_read_csv(path, *args, **kwargs):
        if Path(path).name == 'soc.csv':
            reads.append(path)
        return read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, 'read_csv', counting_read_csv)
    for _ in range(2):
        for series in log_time.load_series():
            per_series(series)
    assert len(reads) == 1


def test_errors_are_the_reported_standard_errors(fresh_caches):
    """SD / sqrt(n) of each date, as in soc.csv; None from ratio_errors when a date reports no spread."""
    require_inputs(*FUJISAKI)
    soc = pd.read_csv(ROOT / 'data/fujisaki2026/soc.csv')
    for series in log_time.load_series():
        rows = soc[(soc.site_name == series['site_name']) & (soc.treatment == series['treatment'])]
        rows = rows.sort_values('sampling_date')
        expected = (rows.soc_stock_sd / np.sqrt(rows.n_replicates)).to_numpy()
        years, stocks, errors = weighted.fallow(series)
        np.testing.assert_array_equal(stocks, rows.soc_stock.to_numpy())
        np.testing.assert_array_equal(errors, expected)
        ratio = pool.ratio_errors(series)
        if np.isfinite(expected).all():
            np.testing.assert_array_equal(ratio, expected / stocks[0])
        else:
            assert ratio is None


@pytest.fixture
def counted_curves(fresh_caches, monkeypatch):
    """Replace the integral with a cheap stand-in and count the curves built (one integral per turnover)."""
    calls = []

    def fake_integral(atmosphere, alpha):
        calls.append(alpha)
        return 1.

    monkeypatch.setattr(pool, 'inner_integral', fake_integral)
    return lambda: len(calls) / len(pool.POOL_TAUS)


def test_implied_ages_build_one_curve_per_distinct_year(counted_curves):
    names = sorted({name for name, *_ in pool.RADIOCARBON})
    table = pd.DataFrame({'name': names, 'decaying_share': .5, 'decaying_tau_years': 20.})
    regions = {name: (np.array([.4, .6]), np.array([10., 30.]), np.ones(2)) for name in names}
    implied = pool.implied_ages(table, regions)
    assert len(implied) == len(pool.RADIOCARBON)
    assert counted_curves() == len({year for _, year, *_ in pool.RADIOCARBON})


def test_weighted_fits_build_the_site_year_curve_once(counted_curves):
    """weighted_fits asks for the 1999 curve once per inert-model fit at Rothamsted."""
    for _ in range(2):
        weighted.pool_radiocarbon(weighted.SITE['year'])
    assert counted_curves() == 1


def test_cached_curve_matches_a_direct_computation(fresh_caches):
    year = 1999
    atmosphere = load_atm14c(str(ROOT / 'data/14C_atm_annot.csv'), reference_year=year)
    direct = np.array([inner_integral(atmosphere, 1 / tau + 1 / C14_MEAN_LIFE) / tau for tau in pool.POOL_TAUS])
    for _ in range(2):
        np.testing.assert_array_equal(pool.pool_radiocarbon(year), direct)
