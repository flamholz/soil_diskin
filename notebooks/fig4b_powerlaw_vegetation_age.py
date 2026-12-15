"""Figure 4B power-law sensitivity to the vegetation age distribution in Figure S6.

Run from the repository root with python -m notebooks.fig4b_powerlaw_vegetation_age.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad

from notebooks.fig3 import ROOT, plot_panel
from notebooks.fig4b_powerlaw import SOURCE, summarize_by_depth
from notebooks.viz import color_palette
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.radiocarbon_utils import AtmC14
from soil_diskin.utils import file_digest


MEAN_VEGETATION_AGE = 9.0  # Figure S6: 450 Gt C / (50 Gt C per year).
OUTPUT = ROOT / "figures/fig4b_powerlaw_alpha1_vegetation_age"
LAYER_OUTPUT = ROOT / "results/06_sensitivity_analysis/depth_resolved/power_law_vegetation_age.csv"
SUFFIXES = ("", "_05", "_95")
# A constant atmosphere of Fm 1: these models' radiocarbon is not used here.
UNIT_ATMOSPHERE = AtmC14(np.array([0.]), np.array([1.]))


def apply_vegetation_age(layers):
    """Predict P(soil age + independent vegetation age <= labeling duration).

    For V exponential with mean m, integrate the soil CDF at t - m*u against
    exp(-u) from zero to t/m. Beyond u=40 the omitted probability is <5e-18.
    Each stock scenario uses its own saved timescales.
    """
    out = layers.assign(vegetation_mean_age_years=MEAN_VEGETATION_AGE)
    for suffix in SUFFIXES:
        inputs = out[["t_min" + suffix, "t_max" + suffix, "Duration_labeling"]]
        valid = np.isfinite(inputs).all(axis=1) & inputs.Duration_labeling.ge(0)
        column = "predicted_fnew_vegetation" + suffix
        out[column] = np.nan
        for index, t_min, t_max, duration in inputs.loc[valid].itertuples(name=None):
            if not 0 < t_min < t_max:
                continue
            # The age CDF is independent of the atmosphere used for calibration.
            model = PowerLawDisKin(t_min, t_max, atm=UNIT_ATMOSPHERE)
            upper = min(duration / MEAN_VEGETATION_AGE, 40.)
            out.at[index, column] = quad(
                lambda u: np.exp(-u) * model.cdfA(duration - MEAN_VEGETATION_AGE * u),
                0., upper, epsabs=1e-11, epsrel=1e-11,
            )[0]
    return out


def main():
    layers = apply_vegetation_age(pd.read_csv(SOURCE, dtype={"profile_id": str}))
    columns = ["predicted_fnew" + s for s in SUFFIXES]
    delayed = ["predicted_fnew_vegetation" + s for s in SUFFIXES]
    if not np.array_equal(np.isfinite(layers[columns]), np.isfinite(layers[delayed])):
        raise ValueError("Prediction coverage differs between the two vegetation scenarios.")
    LAYER_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    layers.to_csv(LAYER_OUTPUT, index=False)

    palette = color_palette()
    scenarios = [("Direct soil input", 0., columns, palette["blue"]),
                 ("Exponential vegetation age (mean 9 yr)", MEAN_VEGETATION_AGE, delayed, palette["dark_blue"])]
    scores, depths = [], []
    source_hash = file_digest(SOURCE)
    with plt.style.context([ROOT / "notebooks/style.mpl", {"axes.titlesize": 10, "axes.labelsize": 9,
                                                          "xtick.labelsize": 8, "ytick.labelsize": 8}]):
        fig, axes = plt.subplots(1, 2, figsize=(7.24, 3.75), sharey=True, layout="constrained")
        for ax, (name, mean_age, predictions, color) in zip(axes, scenarios):
            table = layers[["z_top_cm", "z_bottom_cm", "stock_source", "fnew_obs", *predictions]].rename(
                columns=dict(zip(predictions, columns)))
            metrics = plot_panel(ax, table, "fnew_obs", "stock_source", name, color, metric_digits=4)
            scored = table.loc[np.isfinite(table[["predicted_fnew", "fnew_obs"]]).all(axis=1)]
            scores.append(dict(scenario=name, vegetation_mean_age_years=mean_age, **metrics,
                               mean_observed=scored.fnew_obs.mean(), mean_predicted=scored.predicted_fnew.mean(),
                               mean_signed_error=(scored.predicted_fnew - scored.fnew_obs).mean(),
                               source=str(SOURCE.relative_to(ROOT)), source_sha256=source_hash))
            depths.append(summarize_by_depth(table).assign(scenario=name, vegetation_mean_age_years=mean_age))
        axes[0].set_ylabel(r"predicted F$_{new}$")
        fig.suptitle("Depth-resolved power law (α = 1)", fontsize=12)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        for extension in [".png", ".pdf", ".svg"]:
            fig.savefig(OUTPUT.with_suffix(extension), dpi=300, bbox_inches="tight")
        plt.close(fig)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(OUTPUT.with_suffix(".csv"), index=False)
    pd.concat(depths, ignore_index=True).to_csv(OUTPUT.with_name(OUTPUT.name + "_by_depth.csv"), index=False)
    print(metrics[["scenario", "N", "RMSE", "KGE", "mean_signed_error"]].to_string(index=False))


if __name__ == "__main__":
    main()
