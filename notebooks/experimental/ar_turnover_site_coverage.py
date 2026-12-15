"""Measure depth-grid coverage by location using the original exact-fit sweep.

Run .venv/bin/python -m notebooks.experimental.ar_turnover_site_coverage.
One site is one unique latitude/longitude pair. Any unmatched layer marks
its site as failed in that cell. Errors weight individual layers equally.
The baseline comparison scores the original parameters on the same layers
as the complete-site RMSE in each cell.
"""

import numpy as np
import pandas as pd

from notebooks.experimental.depth_paired_permutation import SOURCE, aligned_fits
from notebooks.experimental.scaled_fl_radiocarbon import fl_predictions
from notebooks.experimental.scaled_lognormal_radiocarbon import ln_predictions
from notebooks.experimental.kinetics_plot import ROOT
from soil_diskin.radiocarbon_utils import load_atm14c
from soil_diskin.experimental.pipeline_tables import read_output


def site_layer_index(data):
    """Group layers by coordinates while retaining their original calculation order."""
    site = data.groupby(["latitude", "longitude"], sort=False).ngroup().to_numpy()
    site_order = np.argsort(site)
    first = np.r_[0, np.flatnonzero(np.diff(site[site_order])) + 1]
    return site, site_order, first


def masked_rmse(squared_error, retained):
    """Compute RMSE on each retained set. An empty set has no score."""
    count = retained.sum(axis=1)
    total = np.where(retained, squared_error, 0.).sum(axis=1)
    return np.sqrt(np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0))


def complete_site_scores(predicted, residual_sq, baseline_sq, site_index):
    """Score each scale pair on matched layers and on all layers of complete sites."""
    site, site_order, first = site_index
    failed = np.isnan(predicted)
    failed_sites = np.logical_or.reduceat(failed[:, site_order], first, axis=1)
    complete = ~failed_sites[:, site]
    return dict(
        n_sites=len(first), n_layers=len(site),
        n_failed_sites=failed_sites.sum(axis=1), n_failed_layers=failed.sum(axis=1),
        n_layers_complete_sites=complete.sum(axis=1),
        rmse_matched_layers=masked_rmse(residual_sq, ~failed),
        rmse_complete_sites=masked_rmse(residual_sq, complete),
        rmse_baseline_complete_sites=masked_rmse(baseline_sq, complete),
    )


def main():
    from notebooks.experimental.ar_turnover_scaling import FACTORS, OUTPUT

    records = read_output(SOURCE)
    data, fl, ln = aligned_fits(records.loc[records.npp_multiplier.eq(1)], "depth_resolved")
    site_index = site_layer_index(data)
    atm = load_atm14c(ROOT / "data/14C_atm_annot.csv")
    rows = []
    for model, predict, saved in [("lognormal", ln_predictions, ln), ("fl", fl_predictions, fl)]:
        baseline_sq = (saved.loc[data.index, "predicted_fnew"] - data.observed).to_numpy() ** 2
        for c_t in FACTORS:
            predicted = predict(data, c_t, FACTORS, atm)
            residual_sq = (predicted - data.observed.to_numpy()) ** 2
            rows.append(pd.DataFrame(dict(
                model=model, c_T=c_t, c_Ar=FACTORS,
                log10_c_T=np.log10(c_t), log10_c_Ar=np.log10(FACTORS),
                **complete_site_scores(predicted, residual_sq, baseline_sq, site_index),
            )))
        print(f"Scored {model}", flush=True)

    keys = ["model", "c_T", "c_Ar"]
    grid = pd.concat(rows, ignore_index=True).sort_values(keys)
    reference = read_output(OUTPUT / "surface.csv").query("cohort == 'depth_resolved'").sort_values(keys)
    np.testing.assert_array_equal(grid.model, reference.model)
    np.testing.assert_allclose(grid[keys[1:]], reference[keys[1:]], rtol=1e-14)
    np.testing.assert_array_equal(grid.n_failed_layers, reference.n_records - reference.n_matched)
    full = grid.n_failed_sites.eq(0).to_numpy()
    np.testing.assert_array_equal(full, reference.rmse_fnew.notna())
    for score in ["rmse_matched_layers", "rmse_complete_sites"]:
        np.testing.assert_allclose(grid.loc[full, score], reference.loc[full, "rmse_fnew"], atol=1e-12)
    grid.to_csv(OUTPUT / "site_coverage_grid.csv", index=False)


if __name__ == "__main__":
    main()
