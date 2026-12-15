"""Compare raw time, normalized time and power-law predictions for the same Balesdent layers.

Run with .venv/bin/python notebooks/experimental/depth_fnew_spearman.py. Each layer has
equal weight. A paired bootstrap samples whole geographic locations and
recomputes the tied ranks within each replicate, holding the model calibrations fixed.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from soil_diskin.experimental.pipeline_tables import read_output


FIGURES = Path(__file__).resolve().parents[2] / "figures/experimental"


def coefficients(values):
    raw, lognormal, powerlaw, prediction = spearmanr(values).statistic[0, 1:]
    return raw, lognormal, lognormal - raw, powerlaw, powerlaw - raw, prediction


def main():
    data = read_output(FIGURES / "lognormal_kinetics_depth_resolved.csv").set_index(
        "source_excel_row", verify_integrity=True)
    powerlaw = read_output(FIGURES / "powerlaw_alpha1_kinetics_depth_resolved.csv").set_index(
        "source_excel_row", verify_integrity=True)
    pd.testing.assert_index_equal(data.index.sort_values(), powerlaw.index.sort_values())
    powerlaw = powerlaw.loc[data.index]
    shared = ["latitude", "longitude", "profile_id", "Duration_labeling", "observed"]
    pd.testing.assert_frame_equal(data[shared], powerlaw[shared])
    values = np.column_stack((data.observed, np.log(data.Duration_labeling), data.z,
                              powerlaw.tau, powerlaw.predicted_fnew))
    if not np.isfinite(values).all():
        raise ValueError("Expected complete axis values and observations for every layer.")
    estimates = coefficients(values)

    sites = list(data.groupby(["latitude", "longitude"], sort=True).indices.values())
    rng = np.random.default_rng(20261112)
    bootstrap = np.empty((10_000, len(estimates)))
    for i in range(len(bootstrap)):
        draw = rng.integers(len(sites), size=len(sites))
        rows = np.concatenate([sites[j] for j in draw])
        bootstrap[i] = coefficients(values[rows])

    low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    results = pd.DataFrame({
        "comparison": ["log_transition_time", "lognormal_z", "lognormal_z_minus_log_transition_time",
                       "powerlaw_tau", "powerlaw_tau_minus_log_transition_time", "powerlaw_predicted_fnew"],
        "estimate": estimates, "ci95_low": low, "ci95_high": high,
        "layers": len(values), "profiles": data.profile_id.nunique(), "locations": len(sites),
    })
    results.to_csv(FIGURES / "depth_fnew_spearman.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
