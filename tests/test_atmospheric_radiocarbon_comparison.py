"""Source-data checks for year alignment, units, aggregation and endpoints."""

import numpy as np
import pandas as pd

from notebooks.plot_atmospheric_radiocarbon_comparison import (
    ROOT,
    SOURCE_DIR,
    comparison_table,
)
from tests.conftest import require_inputs


def test_published_values_aggregation_and_pipeline_alignment():
    require_inputs('data/atmospheric_radiocarbon/hua_2022_monthly.xls',
                   'data/atmospheric_radiocarbon/graven_2017_supplement.zip')
    table = comparison_table(ROOT / "data/14C_atm.csv",
                             SOURCE_DIR / "hua_2022_monthly.xls",
                             SOURCE_DIR / "graven_2017_supplement.zip")
    # Independently checked against the original XLS and Table S1, not an image trace.
    np.testing.assert_allclose(table.loc[1964, ["graven_nh", "graven_tropics", "graven_sh"]],
                               [835.7, 672.3, 520.6], atol=1e-10)
    assert table.loc[1964, "graven_decimal_year"] == 1964.5
    np.testing.assert_allclose(table.loc[1964, "hua_nh_mean"], 777.144681, atol=1e-6, rtol=0)
    np.testing.assert_allclose(table.loc[1965, "hua_sh_mean"], 648.124676, atol=1e-6, rtol=0)
    np.testing.assert_allclose(table.loc[1962, ["pipeline_minus_hua_nh", "pipeline_minus_hua_sh"]],
                               [529.5052725, 611.7091258333333], atol=1e-8, rtol=0)
    assert table.hua_nh_mean.idxmax() == 1964
    assert table.hua_sh_mean.idxmax() == 1965
    assert table.pipeline_minus_hua_nh.idxmax() == 1962
    assert table.pipeline_minus_hua_sh.idxmax() == 1962

    raw = pd.read_csv(ROOT / "data/14C_atm.csv", header=0, names=["year", "pipeline"]).set_index("year")
    pd.testing.assert_series_equal(table.pipeline.dropna(), raw.loc[1940:2013, "pipeline"], check_dtype=False)
    assert table.loc[2014:, ["pipeline", "pipeline_minus_hua_nh", "pipeline_minus_hua_sh"]].isna().all().all()
    assert table.loc[2016:, "graven_nh"].isna().all()
    assert table.hua_nh_mean.first_valid_index() == 1941
    assert table.hua_nh_mean.last_valid_index() == 2019

    months = [column for column in table if column.endswith("_months")]
    assert (table.loc[1942:2018, months] == 12).all().all()
    assert (table.loc[2019, months] == 5).all()
    assert table.loc[1941, "hua_nh_zone_1_months"] == 10
    assert table.loc[1941, "hua_sh_zone_3_months"] == 7
