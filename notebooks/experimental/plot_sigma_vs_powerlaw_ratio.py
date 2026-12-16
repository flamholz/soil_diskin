"""Plot lognormal sigma against power-law t_max/t_min (alpha=1), for every bulk record.

Run: .venv/bin/python notebooks/experimental/plot_sigma_vs_powerlaw_ratio.py
Uses saved central bulk-soil fits, preserving every input row without refitting.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from soil_diskin.experimental.pipeline_tables import read_output

ROOT = Path(__file__).resolve().parents[2]
FITS = ROOT / "results/03_calibrate_models"
STEM = ROOT / "figures/experimental/sigma_vs_powerlaw_ratio"


def main():
    sites = read_output(ROOT / "results/all_sites_14C_turnover.csv")
    lognormal = read_output(FITS / "03b_lognormal_predictions_calcurve_python.csv")
    powerlaw = read_output(FITS / "powerlaw_model_optimization_results.csv")
    assert len(lognormal) == len(powerlaw) == len(sites), "fits and turnover table differ in records"
    # The power-law file has no site ID; its calibration preserves input order.
    for fits in (lognormal, powerlaw):
        for column in ("fm", "turnover", "Latitude", "Longitude"):
            if column in fits:
                np.testing.assert_allclose(fits[column], sites[column], rtol=1e-12)
    assert lognormal.calibration_status.eq("calibrated").all()
    assert powerlaw.params_valid.eq(True).all()

    data = sites[["Latitude", "Longitude", "fm", "turnover"]].copy()
    data.insert(0, "site_row", sites.index)
    data["sigma"] = lognormal.sigma
    data[["t_min", "t_max"]] = powerlaw[["t_min", "t_max"]]
    data["t_max_over_t_min"] = data.t_max / data.t_min
    assert np.isfinite(data[["sigma", "t_min", "t_max", "t_max_over_t_min"]]).all().all()
    assert (data.sigma > 0).all() and (data.t_min > 0).all()
    assert (data.t_max_over_t_min > 1).all()

    fig, ax = plt.subplots(figsize=(7.5, 5.5), layout="constrained")
    dots = ax.scatter(data.t_max_over_t_min, data.sigma, s=43, color="#247A91",
                      alpha=.78, edgecolors="white", linewidths=.5, zorder=3)
    assert len(dots.get_offsets()) == len(sites)
    ax.set(xscale="log", xlabel=r"Power law ($\alpha=1$): $t_{\max}/t_{\min}$",
           ylabel=r"Lognormal $\sigma$",
           title="Lognormal spread versus power-law timescale ratio")
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.set_title(ax.get_title(), fontsize=14, pad=16)
    ax.text(.03, .96, f"{len(data)} site records\nSaved central fits", transform=ax.transAxes,
            ha="left", va="top", fontsize=10, color="#444444")
    ax.grid(which="major", alpha=.18, linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=.09, y=.10)

    STEM.parent.mkdir(exist_ok=True)
    data.to_csv(STEM.with_suffix(".csv"), index=False)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(STEM.with_suffix(f".{extension}"), dpi=220)
    plt.close(fig)
    print(f"Plotted {len(data)} matched records: {STEM.with_suffix('.png')}")


if __name__ == "__main__":
    main()
