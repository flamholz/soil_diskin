"""Show the two local rate-density approximations on logarithmic rate and density axes.

Run from the repository root with .venv/bin/python notebooks/experimental/plot_rate_approximations.py
or pass --sites with the site_ids of other bulk records.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from soil_diskin.experimental.pipeline_tables import EXAMPLE_SITES, read_output, site_rows
from scipy.stats import lognorm

ROOT = Path(__file__).resolve().parents[2]
FITS = ROOT / "results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv"
OUTPUT = ROOT / "figures/experimental/median_mode"
INK, MODE, MEDIAN = "#253746", "#B85C12", "#7252A2"


def plot_record(row, site, output):
    sigma = row.sigma
    median = np.exp(row.mu)
    mode = median * np.exp(-sigma**2)
    density = lognorm(s=sigma, scale=median).pdf
    peak = density(mode)
    low, high = mode * np.exp(-2.1 * sigma), 4 * median
    rates = np.unique(np.r_[np.geomspace(low, high, 1600), mode, median])

    # Limit each tangent to one log-rate standard deviation on either side.
    def local_rates(center):
        return center * np.exp(np.linspace(-sigma, sigma, 301))

    near_mode, near_median = local_rates(mode), local_rates(median)
    constant = np.full_like(near_mode, peak)
    inverse_rate = density(median) * median / near_median

    fig, ax = plt.subplots(figsize=(8.3, 5.3))
    fig.subplots_adjust(left=.12, right=.97, bottom=.14, top=.82)
    fig.text(.12, .932, "Local approximations to the lognormal rate density",
             fontsize=17, fontweight="semibold", color=INK)
    fig.text(.12, .868,
             rf"Record {site}    ·    Modal rate {mode:.3g} yr$^{{-1}}$"
             rf"    ·    Median rate {median:.3g} yr$^{{-1}}$",
             fontsize=10.5, color=INK)

    ax.set(xscale="log", yscale="log", xlim=(low, high),
           ylim=(.68 * min(density(low), density(high)), 2.8 * peak),
           xlabel=r"Decay rate $k$ (yr$^{-1}$)", ylabel=r"Input-rate density $p(k)$ (yr)")
    ax.plot(rates, density(rates), color=INK, lw=2.6)
    ax.plot(near_mode, constant, "--", color=MODE, lw=2.2)
    ax.plot(near_median, inverse_rate, "-.", color=MEDIAN, lw=2.2)
    for center, color, marker in ((mode, MODE, "o"), (median, MEDIAN, "D")):
        ax.plot(center, density(center), marker=marker, ms=7.5, mec="white",
                mew=.9, color=color, zorder=4)

    ax.annotate("Near the mode\n" + r"$p(k) \approx \mathrm{constant}$",
                (mode, peak), xytext=(0, 11), textcoords="offset points",
                ha="center", va="bottom", fontsize=11.5, color=MODE)
    # Label the exposed part of the inverse-rate tangent, above the black curve.
    anchor = median * np.exp(-.92 * sigma)
    ax.annotate("Near the median\n" + r"$p(k) \approx C/k$  (log-uniform)",
                (anchor, density(median) * median / anchor),
                xytext=(9, 13), textcoords="offset points", va="bottom",
                fontsize=11.5, color=MEDIAN,
                arrowprops=dict(arrowstyle="-", color=MEDIAN, lw=.9,
                                relpos=(0, 0), shrinkB=3))
    anchor = mode * np.exp(-1.55 * sigma)
    ax.annotate("Lognormal density", (anchor, density(anchor)), xytext=(9, -11),
                textcoords="offset points", va="top", color=INK, fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", which="major", alpha=.2, lw=.7)
    ax.tick_params(labelsize=10)
    for extension in ("png", "svg"):
        fig.savefig(output / f"rate_approximations_record_{site}.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", default=EXAMPLE_SITES["plot_rate_approximations"],
                        help="site_ids of bulk records (default: the three October showed)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    fits = read_output(FITS)
    rows = site_rows(args.sites, fits)
    if any(fits.iloc[i]["calibration_status"] != "calibrated" for i in rows):
        parser.error("Choose records with a calibrated lognormal fit.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for site, i in zip(args.sites, rows):
        plot_record(fits.iloc[i], site, args.output_dir)
