"""Overlay calibration constraints on the bulk mu–sigma scatter.

Run: .venv/bin/python notebooks/experimental/plot_lognormal_constraint_slopes.py
Fits the original turnover/Fm pairs of the log-rate shuffle run (its
original_inputs.csv: October's run for the theory note, the current records
in a fresh run) with the frozen 03b fitter and the
current atmosphere, so the scatter and the representative input pair's
constant-Fm curve share one atmosphere. The run's own original_refits.csv was
fitted with the pre-merge tail and is left as that run's record.
"""

from importlib import import_module
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from soil_diskin.experimental.lognormal import cached_radiocarbon  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

SHUFFLE_RUN = ROOT / "results/experimental/bulk_log_rate_shuffle_completed"
# The run's observations. Its saved fits (original_refits.csv) used the old atmosphere tail and are
# read only by plot_lognormal_constraint_isolines.
INPUTS = SHUFFLE_RUN / "original_inputs.csv"
STEM = ROOT / "figures/experimental/lognormal_constraint_slopes"
COLORS = {"turnover": "#0072B2", "observed": "#171717", "predicted": "#009E73",
          "resident": "#9B78AA", "radiocarbon": "#D55E00"}
STYLES = {"turnover": "-", "observed": "-", "predicted": "--",
          "resident": ":", "radiocarbon": "-"}


def calculate():
    atmosphere = load_atm14c(str(ROOT / "data/14C_atm_annot.csv"))
    fm = cached_radiocarbon(atmosphere)
    fit_observation = import_module("soil_diskin.experimental.lognormal").fit_observation
    data = read_output(INPUTS)[["turnover", "fm"]].copy()
    fits = [fit_observation(atmosphere, fm, turnover, target) for turnover, target in data.itertuples(index=False)]
    assert all(fit["calibration_status"] == "calibrated" for fit in fits)
    data["mean_log_k"], data["sd_log_k"] = [fit["mu"] for fit in fits], [fit["sigma"] for fit in fits]
    regression = linregress(data.sd_log_k, data.mean_log_k)
    log_t = np.log(data.turnover.to_numpy())
    t0, f0 = float(np.exp(log_t.mean())), float(data.fm.mean())
    center = fit_observation(atmosphere, fm, t0, f0)
    assert center["calibration_status"] == "calibrated"
    mu0, sigma0 = center["mu"], center["sigma"]

    def derivatives(h):
        return np.array([(fm(mu0+h, sigma0)-fm(mu0-h, sigma0))/(2*h),
                         (fm(mu0, sigma0+h)-fm(mu0, sigma0-h))/(2*h)])

    f_mu, f_sigma = derivatives(1e-4)
    np.testing.assert_allclose([f_mu, f_sigma], derivatives(1e-5), rtol=1e-7)
    isotope_slope = -f_sigma/f_mu
    vt, vf = log_t.var(), data.fm.to_numpy().var()/f_mu**2
    predicted_slope = (isotope_slope*vt+sigma0*vf)/(vt+vf)
    slopes = {"turnover": sigma0, "observed": regression.slope,
              "predicted": predicted_slope, "resident": 2*sigma0,
              "radiocarbon": isotope_slope}
    xs = np.unique(np.r_[np.linspace(1.72, 3.23, 241), sigma0])
    isotope_mu = np.empty_like(xs)
    anchor = np.searchsorted(xs, sigma0)
    isotope_mu[anchor] = mu0
    # Follow the continuous isotope branch outwards from the representative fit.
    for indexes in (range(anchor+1, len(xs)), range(anchor-1, -1, -1)):
        previous = anchor
        for index in indexes:
            guess = isotope_mu[previous] + isotope_slope*(xs[index]-xs[previous])
            width = .15
            for _ in range(8):
                lo, hi = max(-15., guess-width), min(10., guess+width)
                if (fm(lo, xs[index])-f0)*(fm(hi, xs[index])-f0) < 0:
                    break
                width *= 2
            else:
                raise ValueError("Could not continue the constant-radiocarbon curve")
            isotope_mu[index] = brentq(lambda m: fm(m, xs[index])-f0, lo, hi,
                                      xtol=1e-12)
            previous = index

    curves = pd.DataFrame({
        "sigma": xs,
        "turnover": xs**2/2-np.log(t0),
        "observed": regression.intercept+regression.slope*xs,
        "predicted": mu0+predicted_slope*(xs-sigma0),
        "resident": mu0-sigma0**2+xs**2,
        "radiocarbon": isotope_mu,
    })
    fm_errors = np.array([fm(m, s)-f0 for s, m in zip(xs, isotope_mu)])
    np.testing.assert_allclose(fm_errors, 0, atol=1e-10)
    np.testing.assert_allclose(np.exp(-curves.turnover+xs**2/2), t0, rtol=1e-12)
    np.testing.assert_allclose(curves.resident-xs**2, mu0-sigma0**2, atol=1e-12)
    np.testing.assert_allclose(data.mean_log_k, data.sd_log_k**2/2-log_t, atol=1e-10)
    metadata = {
        "source": str(INPUTS.relative_to(ROOT)), "n_records": len(data),
        "fits": "each record refitted with soil_diskin.experimental.lognormal.fit_observation",
        "atmosphere_tail_fm": atmosphere.tail_fm,
        "center": {"mu": mu0, "sigma": sigma0, "turnover_years": t0, "fm": f0},
        "slopes_mu_on_sigma": slopes,
        "observed_intercept": regression.intercept, "observed_r": regression.rvalue,
        "fm_derivative_mu": f_mu, "fm_derivative_sigma": f_sigma,
        "predicted_slope_assumption": "Local linearization with independent empirical input marginals",
        "isotope_max_abs_residual": float(np.abs(fm_errors).max()),
        "right_panel": "All slopes translated to a common zero; first-order changes only",
    }
    return data, curves, metadata


def plot(data, curves, metadata):
    plt.style.use(ROOT / "notebooks/style.mpl")
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.labelpad": 9,
                         "axes.titlesize": 14, "axes.titlepad": 15,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "legend.fontsize": 11, "savefig.facecolor": "white"})
    fig, (ax, local) = plt.subplots(1, 2, figsize=(14.6, 8.4),
                                   gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=.075, right=.975, bottom=.34, top=.83, wspace=.27)
    center, slopes = metadata["center"], metadata["slopes_mu_on_sigma"]
    ax.scatter(data.sd_log_k, data.mean_log_k, color="#9CA6AF", s=32, alpha=.62,
               edgecolors="white", linewidths=.5, zorder=2)
    for name in ["resident", "turnover", "radiocarbon", "predicted", "observed"]:
        ax.plot(curves.sigma, curves[name], color=COLORS[name], ls=STYLES[name],
                lw=2.6 if name in {"observed", "radiocarbon"} else 2.2, zorder=3)
    ax.scatter([center["sigma"]], [center["mu"]], marker="D", s=80,
               facecolors="white", edgecolors="#171717", linewidths=1.6, zorder=6)
    ax.annotate("Reference soil", xy=(center["sigma"], center["mu"]),
                xytext=(2.77, -.55), fontsize=10.5,
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": .9})
    ax.set(xlim=(1.72, 3.23), ylim=(-4.1, 4.8), title="A   The usual μ–σ scatter",
           xlabel=r"Spread of incoming log rates, $\sigma$",
           ylabel=r"Mean incoming log rate, $\mu$")
    ax.text(.04, .96, rf"Observed: $\mu={slopes['observed']:.2f}\sigma"
            rf"{metadata['observed_intercept']:+.2f}$"+"\n"
            +f"{metadata['n_records']} bulk fits · r = {metadata['observed_r']:.3f}",
            transform=ax.transAxes, va="top", fontsize=11,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})

    delta = .10
    dx = np.linspace(0, delta, 51)
    short_labels = {"turnover": "Turnover fixed", "observed": "Observed",
                    "predicted": "Joint prediction", "resident": "Resident mean fixed",
                    "radiocarbon": "Radiocarbon fixed"}
    label_y = {"turnover": .245, "observed": .355, "predicted": .445,
               "resident": .535, "radiocarbon": .625}
    for name, slope in slopes.items():
        local.plot(dx, slope*dx, color=COLORS[name], ls=STYLES[name], lw=2.4)
        local.scatter([delta], [slope*delta], color=COLORS[name], s=28, zorder=4)
        local.annotate(f"{short_labels[name]}: {slope:.2f}\n"
                       +rf"$\Delta\mu\approx{slope*delta:.3f}$",
                       xy=(delta, slope*delta), xytext=(.119, label_y[name]),
                       va="center", color=COLORS[name], fontsize=10.5,
                       arrowprops={"arrowstyle": "-", "color": COLORS[name], "lw": .8},
                       annotation_clip=False)
    local.plot([delta, delta], [0, .66], color="#B8BFC4", ls=(0, (2, 3)), lw=.9,
               zorder=0)
    local.text(.04, .96, r"Same increase: $\Delta\sigma=0.10$"+"\n"
               "Local slopes, aligned at zero", transform=local.transAxes,
               va="top", fontsize=11)
    local.set(xlim=(-.004, .211), ylim=(-.025, .72),
              xlabel=r"Increase in spread, $\Delta\sigma$",
              ylabel=r"Increase in mean log rate, $\Delta\mu$",
              title="B   Compare the slopes directly")
    local.set_xticks([0, .05, .10], ["0", "0.05", "0.10"])
    local.set_yticks([0, .2, .4, .6])
    for axes in (ax, local):
        axes.spines[["top", "right"]].set_visible(False)
        axes.grid(alpha=.15, lw=.6)
        axes.set_axisbelow(True)

    legend_labels = {
        "turnover": r"Fixed turnover: $T=14.57$ yr",
        "observed": "Observed regression",
        "predicted": "Joint local prediction (independent inputs)",
        "resident": r"Fixed resident mean $\mu-\sigma^2$ (reference)",
        "radiocarbon": r"Fixed radiocarbon: $F_m=0.8954$",
    }
    handles = [Line2D([0], [0], color=COLORS[name], ls=STYLES[name], lw=2.5,
                      label=legend_labels[name])
               for name in ["turnover", "radiocarbon", "resident", "observed", "predicted"]]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.52, .205),
               frameon=False, columnspacing=2, handlelength=3)
    fig.suptitle("Why the observed slope lies between the two calibration constraints",
                 fontsize=19, y=.975)
    fig.text(.5, .919, f"The {metadata['n_records']} bulk-soil inputs of the log-rate shuffle run, "
             "refit under main's atmosphere; natural log rates with k in yr⁻¹",
             ha="center", fontsize=11.5, color="#50565C")
    fig.text(.5, .245, rf"Slopes evaluated at the reference soil: $\sigma_0={center['sigma']:.3f}$, "
             rf"$\mu_0={center['mu']:.3f}$.  Colored constraints curve; "
             "their slopes vary away from this point.", ha="center", fontsize=10.5,
             color="#50565C")
    fig.text(.5, .076, "Resident mean fixed is an explanatory reference, not a third fitted observation.",
             ha="center", fontsize=10.5, color="#50565C")
    fig.text(.5, .038, "Panel B compares first-order changes from a common zero; "
             "the observed regression keeps its actual intercept in panel A.",
             ha="center", fontsize=10.5, color="#50565C")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(STEM.with_suffix("."+extension), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    data, curves, metadata = calculate()
    STEM.parent.mkdir(parents=True, exist_ok=True)
    plot(data, curves, metadata)
    curves.to_csv(STEM.with_suffix(".csv"), index=False)
    STEM.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2))
    print(f"Saved {STEM}.[png,pdf,svg,csv,json]")


if __name__ == "__main__":
    main()
