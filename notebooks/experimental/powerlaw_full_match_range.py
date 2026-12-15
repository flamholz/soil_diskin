"""Find the shared fully calibrated bulk/layer alpha range on a 0.001 grid.

Run python -m notebooks.experimental.powerlaw_full_match_range from the project
root after running both alpha sweeps. Each cohort uses its original calibration,
including the bulk 03c timescale bounds. A record matches when the relative
errors for turnover and radiocarbon are both below 1e-6.
"""

from functools import cache

import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output

from notebooks.experimental import bulk_powerlaw_alpha_rmse as bulk
from notebooks.experimental import depth_powerlaw_alpha_rmse as depth


def main():
    bulk_sites = read_output(bulk.calibration.DATA_PATH)
    observations = read_output(bulk.ROOT / "results/processed_balesdent_2018.csv")
    keys = ["Latitude", "Longitude", "Ctotal_0-100estim"]
    np.testing.assert_allclose(bulk_sites[keys], observations[keys])
    records = np.column_stack((bulk_sites[["turnover", "fm"]],
                               observations[["Duration_labeling", "total_fnew"]]))
    if not np.isfinite(records).all():
        raise ValueError("Incomplete bulk data")

    columns = ["turnover", "fm", "Duration_labeling", "fnew_obs"]
    data = read_output(depth.LAYERS)
    layers = data.loc[np.isfinite(data[columns]).all(axis=1) & (data.turnover > 0)
                      & (data.fm > 0) & (data.Duration_labeling >= 0)]
    baseline = read_output(depth.PREDICTIONS)
    baseline = baseline.loc[np.isfinite(baseline[["fnew_obs", "predicted_fnew"]]).all(axis=1)]
    keys = ["source_excel_row", "profile_id", "z_top_cm", "z_bottom_cm", "Duration_labeling", "fnew_obs"]
    pd.testing.assert_frame_equal(layers[keys], baseline[keys])
    atmosphere = depth.PowerLawAtmosphere(depth.load_atm14c(depth.ATMOSPHERE))
    scores = {name: read_output(path, float_precision="round_trip").set_index("alpha")
              for name, path in [("bulk", bulk.OUTPUT), ("depth", depth.OUTPUT)]}

    @cache
    def evaluate(alpha):
        row = {"alpha": alpha}
        for name, table in scores.items():
            if alpha in table.index:
                metrics = table.loc[alpha]
            elif name == "bulk":
                metrics = bulk.score(alpha, records=records)
            else:
                metrics, _ = depth.fit_alpha(alpha, layers, atmosphere)
            if metrics["n"] != (len(records) if name == "bulk" else len(layers)):
                raise ValueError(f"Unexpected {name} cohort size at alpha={alpha}")
            for field in ("rmse", "n", "n_exact"):
                row[f"{name}_{field}"] = float(metrics[field]) if field == "rmse" else int(metrics[field])
        return row

    def both_match(milli):
        m = evaluate(milli / 1000)
        return all(m[f"{cohort}_n"] == m[f"{cohort}_n_exact"] for cohort in scores)

    def refine(failed, matched):
        while abs(failed - matched) > 1:
            mid = (failed + matched) // 2
            if both_match(mid):
                matched = mid
            else:
                failed = mid
        return matched

    # Identify the contiguous matched region of the existing common coarse grid,
    # then bracket each edge down to adjacent millialpha values.
    coarse = range(50, 1301, 50)
    matched = [i for i in coarse if both_match(i)]
    if (not matched or matched[0] == min(coarse) or matched[-1] == max(coarse)
            or matched != list(range(matched[0], matched[-1] + 1, 50))):
        raise ValueError("Expected a single bounded matched range on the coarse grid")
    lo = refine(matched[0] - 50, matched[0])
    hi = refine(matched[-1] + 50, matched[-1])
    for i in [lo - 1, lo, hi, hi + 1]:
        print(evaluate(i / 1000), flush=True)
    if not (both_match(lo) and both_match(hi) and not both_match(lo - 1) and not both_match(hi + 1)):
        raise ValueError("Could not verify adjacent full-match boundaries")

    alphas = {i / 1000 for i in range(25 * ((lo + 24) // 25), hi + 1, 25)}
    alphas.update([lo / 1000, hi / 1000])
    alphas.update(table.rmse.idxmin() for table in scores.values())
    if not all(lo / 1000 <= a <= hi / 1000 for a in alphas):
        raise ValueError("An optimum lies outside the jointly calibrated range")
    result = pd.DataFrame([evaluate(alpha) for alpha in sorted(alphas)])
    if not all(result[f"{name}_n"].eq(result[f"{name}_n_exact"]).all() for name in scores):
        raise ValueError("Interior scores include incomplete calibrations")
    result.to_csv(bulk.OUTPUT.with_name("full_match.csv"), index=False)


if __name__ == "__main__":
    main()
