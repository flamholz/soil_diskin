"""Plot depth-resolved power-law predictions with the Figure 4B conventions.

Run from the repository root with python -m notebooks.fig4b_powerlaw.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from notebooks.fig3 import ROOT, plot_panel
from notebooks.viz import color_palette
from soil_diskin.utils import file_digest


SOURCE = ROOT / "results/04_model_predictions/depth_resolved/power_law_model_predictions.csv"
OUTPUT = ROOT / "figures/fig4b_powerlaw_alpha1"


def summarize_by_depth(predictions):
    """Group scored intervals by arithmetic midpoint. Include 100 cm in the last band.

    Each interval counts once. Signed error is predicted minus observed F_new.
    """
    columns = ["fnew_obs", "predicted_fnew"]
    pairs = predictions.loc[np.isfinite(predictions[columns]).all(axis=1)]
    midpoint = (pairs.z_top_cm + pairs.z_bottom_cm) / 2
    if not midpoint.between(0, 100).all():
        raise ValueError("Scored layer midpoints must lie within 0–100 cm.")

    rows = []
    for lower, upper in [(0, 10), (10, 30), (30, 60), (60, 100)]:
        band = pairs.loc[midpoint.between(lower, upper, inclusive="both" if upper == 100 else "left")]
        error = band.predicted_fnew - band.fnew_obs
        rows.append({"midpoint_min_cm": lower, "midpoint_max_cm": upper, "N": len(band),
                     "mean_observed": band.fnew_obs.mean(), "mean_predicted": band.predicted_fnew.mean(),
                     "mean_signed_error": error.mean(), "RMSE": np.sqrt((error ** 2).mean())})
    return pd.DataFrame(rows)


def main(source=SOURCE, output=OUTPUT):
    source, output = Path(source).resolve(), Path(output)
    predictions = pd.read_csv(source)
    depths = summarize_by_depth(predictions)
    title = "Depth-resolved power law (α = 1)"
    with plt.style.context([ROOT / "notebooks/style.mpl",
                            {"axes.titlesize": 10, "axes.labelsize": 9,
                             "xtick.labelsize": 8, "ytick.labelsize": 8}]):
        fig, ax = plt.subplots(figsize=(3.7, 3.7), layout="constrained")
        metrics = plot_panel(ax, predictions, "fnew_obs", "stock_source", title,
                             color_palette()["blue"])
        pairs = predictions[["fnew_obs", "predicted_fnew"]]
        observed, predicted = pairs.loc[np.isfinite(pairs).all(axis=1)].to_numpy().T
        metrics["spearman_rho"] = spearmanr(observed, predicted).statistic
        ax.text(.96, .055, f"Spearman ρ = {metrics['spearman_rho']:.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
        ax.set_ylabel(r"predicted F$_{new}$")
        output.parent.mkdir(parents=True, exist_ok=True)
        for extension in [".png", ".pdf", ".svg"]:
            fig.savefig(output.with_suffix(extension), dpi=300, bbox_inches="tight")
        plt.close(fig)
    source_name = source.relative_to(ROOT) if source.is_relative_to(ROOT) else source
    summary = pd.DataFrame([{"panel": title, "source": str(source_name),
                             "source_sha256": file_digest(source), **metrics}])
    summary.to_csv(output.with_suffix(".csv"), index=False)
    depths.to_csv(output.with_name(output.name + "_by_depth.csv"), index=False)
    print(summary.drop(columns=["source", "source_sha256"]).to_string(index=False))


if __name__ == "__main__":
    main()
