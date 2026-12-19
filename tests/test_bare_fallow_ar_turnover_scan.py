"""The bare-fallow scan over scaled A_r and T: its unscaled cell is the imposed check, and its pooling.

notebooks/experimental/bare_fallow_ar_turnover_scan.py scales T by c_T and A_r by c_Ar and scores each cell as
the imposed check scores its one imposed curve. At c_T = c_Ar = 1 it must give back the check's RMSE exactly; the
first test reads both saved tables, so it runs where the scan has run (it skips without them), for the default
scaling and for the Balesdent scan's bomb-peak variant. The pooled map weights every sampling date equally and is
blank where any series is. The variant maps a factor c to Fm = B (Fm / B)**c, and the free fit's coordinate inverts it.
"""
import numpy as np
import pandas as pd
import pytest

import notebooks.experimental.bare_fallow_ar_turnover_scan as scan
from notebooks.experimental.bare_fallow_imposed_check import GROUPS, MODELS, SOURCES
from soil_diskin.experimental.radiocarbon import scaled_fraction_modern


@pytest.mark.parametrize('variant', list(scan.VARIANTS))
def test_unit_cell_is_the_imposed_check(variant):
    grid_path, check_path = scan.table_path('grid', variant), scan.RESULTS / 'bare_fallow_imposed_check_series.csv'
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


def test_bomb_peak_factor_maps_fm_across_one_and_back():
    peak, fm = 1.2123, np.array([.924, .988, 1.011])
    factors = np.array([.01, .5, 1., 3.])
    targets = scaled_fraction_modern(fm, factors, peak)
    np.testing.assert_allclose(targets, peak * (fm / peak)**factors[:, None], rtol=1e-14)
    assert targets[0].min() > 1.2 and targets[-1].max() < fm.min()  # c -> 0 nears B, above 1; c > 1 goes older
    for i, factor in enumerate(factors):
        np.testing.assert_allclose(scan.ar_factor(targets[i], fm, peak), factor, rtol=1e-12)
    # Fm 1.07, a free fit's, sits at a positive factor from 0.924 under the variant, at none under the default.
    assert scan.ar_factor(1.07, .924, peak) > 0 and np.isnan(scan.ar_factor(1.07, .924))
    assert np.isnan(scan.ar_factor(1.3, .924, peak))  # beyond B: on the other side of the reference
