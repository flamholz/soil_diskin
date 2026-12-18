"""The bare-fallow scan over scaled A_r and T: its unscaled cell is the imposed check, and its pooling.

notebooks/experimental/bare_fallow_ar_turnover_scan.py scales T by c_T and A_r by c_Ar and scores each cell as
the imposed check scores its one imposed curve. At c_T = c_Ar = 1 it must give back the check's RMSE exactly; the
first test reads both saved tables, so it runs where the scan has run (it skips without them). The pooled map
weights every sampling date equally and is blank where any series is.
"""
import numpy as np
import pandas as pd
import pytest

import notebooks.experimental.bare_fallow_ar_turnover_scan as scan
from notebooks.experimental.bare_fallow_imposed_check import GROUPS, MODELS, SOURCES


def test_unit_cell_is_the_imposed_check():
    grid_path, check_path = scan.table_path('grid'), scan.RESULTS / 'bare_fallow_imposed_check_series.csv'
    if not (grid_path.exists() and check_path.exists()):
        pytest.skip('needs the saved scan and check tables (run both scripts first)')
    grid = pd.read_csv(grid_path)
    check = pd.read_csv(check_path)
    check = check[check.source.isin(SOURCES)].set_index(['name', 'model', 'source'])
    unit = grid[(grid.c_T == 1) & (grid.c_Ar == 1)].set_index(['name', 'model', 'source'])
    assert len(unit) == len(check) == 9 * len(MODELS) * len(SOURCES)
    joined = unit.join(check, rsuffix='_check', how='inner')
    assert len(joined) == len(check)
    np.testing.assert_array_equal(joined.turnover_years, joined.turnover_years_check)
    np.testing.assert_array_equal(joined.fm, joined.fm_check)
    np.testing.assert_allclose(joined.rmse, joined.rmse_check, rtol=0, atol=1e-12)


def test_pooled_weights_every_date_and_blanks_a_failed_cell():
    # Two grassland series with 2 and 6 dates, one arable with 3; the second cell fails at the 6-date series.
    cells = [(1., 1.), (1., 2.)]
    rows = []
    for name, group, n, rmse in [('a', 'grassland', 2, [.1, .3]), ('b', 'grassland', 6, [.2, np.nan]),
                                 ('c', 'arable', 3, [.4, .5])]:
        for (c_t, c_ar), value in zip(cells, rmse):
            rows.append(dict(name=name, group=group, model='lognormal', source='products', c_T=c_t, c_Ar=c_ar,
                             n=n, rmse=value))
    pooled = scan.pooled(pd.DataFrame(rows)).set_index(['group', 'c_Ar'])

    grass = pooled.loc[(GROUPS['grassland'], 1.)]
    assert grass.n_points == 8 and grass.n_blank == 0
    np.testing.assert_allclose(grass.rmse_points, np.sqrt((2 * .1**2 + 6 * .2**2) / 8), rtol=1e-15)
    np.testing.assert_allclose(grass.rmse_series, np.sqrt((.1**2 + .2**2) / 2), rtol=1e-15)
    every = pooled.loc[(GROUPS['all'], 1.)]
    np.testing.assert_allclose(every.rmse_points, np.sqrt((2 * .1**2 + 6 * .2**2 + 3 * .4**2) / 11), rtol=1e-15)

    assert np.isnan(pooled.loc[(GROUPS['grassland'], 2.)].rmse_points)
    assert np.isnan(pooled.loc[(GROUPS['all'], 2.)].rmse_series)
    assert pooled.loc[(GROUPS['all'], 2.)].n_blank == 1
    np.testing.assert_allclose(pooled.loc[(GROUPS['arable'], 2.)].rmse_points, .5, rtol=1e-15)
