"""Compare input log-rate moments of the three saved bulk calibrations.

Run: .venv/bin/python notebooks/experimental/plot_bulk_log_rate_moments.py
Derivation: docs/notes/modeling/bulk_log_rate_moments.md
Natural logarithms; rates are numerical values in yr^-1. No models are refitted.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.special import exp1
from scipy.stats import linregress, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
FITS = ROOT / "results/03_calibrate_models"
STEM = ROOT / "figures/experimental/bulk_log_rate_moments"
MODELS = {
    "lognormal": "03b_lognormal_predictions_calcurve_python.csv",
    "powerlaw_alpha1": "powerlaw_model_optimization_results.csv",
    "hockey_stick": "weibull_model_optimization_results.csv",
}


def powerlaw_log_moments(t_min, t_max):
    """Exact mean/SD of ln(K), for K = 1/t_max + Exp(rate=t_min).

    The repository's power-law domain is 0 < t_min < t_max. The series
    evaluates the incomplete-gamma shape derivative without numerical
    differentiation; 24 terms leave a remainder below 1.1e-28 for z <= 1.
    """
    t_min, t_max = np.broadcast_arrays(
        np.asarray(t_min, dtype=float), np.asarray(t_max, dtype=float)
    )
    if not (np.isfinite(t_min) & np.isfinite(t_max)
            & (t_min > 0) & (t_max > t_min)).all():
        raise ValueError("Power law requires finite 0 < t_min < t_max.")
    z = t_min / t_max
    if (z == 0).any():
        raise ValueError("t_min/t_max underflowed to zero.")
    r = np.exp(z) * exp1(z)
    term = np.ones_like(z)
    series = np.zeros_like(z)
    for n in range(1, 25):
        term *= -z / n
        series += term / n**2
    variance = np.exp(z) * (
        (np.log(z) + np.euler_gamma)**2 + np.pi**2 / 6 + 2 * series
    ) - r**2
    return -np.log(t_max) + r, np.sqrt(variance)


def hockey_stick_log_moments(k0, alpha):
    """Mean/SD of ln(K) for E[exp(-Kt)] = exp(-(k0*t)**alpha)."""
    k0, alpha = np.broadcast_arrays(
        np.asarray(k0, dtype=float), np.asarray(alpha, dtype=float)
    )
    if not (np.isfinite(k0) & np.isfinite(alpha)
            & (k0 > 0) & (alpha > 0) & (alpha <= 1)).all():
        raise ValueError("A nonnegative rate mixture requires k0 > 0 and 0 < alpha <= 1.")
    return (np.log(k0) + np.euler_gamma * (1 / alpha - 1),
            np.pi / np.sqrt(6) * np.sqrt(alpha**-2 - 1))


def load_moments():
    """Keep all bulk records, verifying alignment against their calibration inputs."""
    sites = read_output(ROOT / "results/all_sites_14C_turnover.csv")
    tables = []
    for model, filename in MODELS.items():
        fits = read_output(FITS / filename)
        # Older outputs have no record IDs: scripts 03a/03d preserve input order.
        assert len(fits) == len(sites), f"{model}: unmatched record count"
        for column in ["fm", "turnover", "Latitude", "Longitude"]:
            if column in fits:
                np.testing.assert_allclose(fits[column], sites[column], rtol=1e-12, atol=1e-12)
        if model == "lognormal":
            assert fits.calibration_status.isin(["calibrated", "approximate_fit"]).all()
            mean, sd, age = fits.mu, fits.sigma, fits.pred
            parameters = ["mu", "sigma", "calibration_status"]
        elif model == "powerlaw_alpha1":
            assert fits.params_valid.eq(True).all()
            mean, sd = powerlaw_log_moments(fits.t_min, fits.t_max)
            z = fits.t_min / fits.t_max
            age = fits.t_max / (np.exp(z) * exp1(z)) - fits.t_min
            parameters = ["t_min", "t_max", "objective_value"]
        else:
            assert fits.params_valid.eq(True).all()
            mean, sd = hockey_stick_log_moments(fits.k, fits.alpha)
            age = fits.modeled_age
            parameters = ["k", "alpha", "objective_value"]
        table = sites[["Latitude", "Longitude", "fm", "turnover"]].copy()
        table.insert(0, "site_row", sites.index)
        table.insert(1, "model", model)
        table["mean_log_k"] = mean
        table["sd_log_k"] = sd
        table["mean_age_years"] = age
        table[parameters] = fits[parameters]
        assert np.isfinite(table[["mean_log_k", "sd_log_k", "mean_age_years"]]).all().all()
        assert table.sd_log_k.ge(0).all() and table.mean_age_years.gt(0).all()
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main():
    data = load_moments()
    summary = []
    for model, group in data.groupby("model", sort=False):
        regression = linregress(group.sd_log_k, group.mean_log_k)
        reverse = linregress(group.mean_log_k, group.sd_log_k)
        summary.append({
            "model": model, "n_records": len(group),
            "n_locations": len(group[["Latitude", "Longitude"]].drop_duplicates()),
            "pearson_r": pearsonr(group.mean_log_k, group.sd_log_k).statistic,
            "spearman_rho": spearmanr(group.mean_log_k, group.sd_log_k).statistic,
            "slope_mean_on_sd": regression.slope, "intercept_mean_on_sd": regression.intercept,
            "slope_sd_on_mean": reverse.slope, "intercept_sd_on_mean": reverse.intercept,
            "mean_log_k_min": group.mean_log_k.min(), "mean_log_k_max": group.mean_log_k.max(),
            "sd_log_k_min": group.sd_log_k.min(), "sd_log_k_max": group.sd_log_k.max(),
        })
    summary = pd.DataFrame(summary).set_index("model")
    plt.style.use(ROOT / "notebooks/style.mpl")
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 14, "axes.titlepad": 13,
                         "axes.labelsize": 12, "axes.labelpad": 8,
                         "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 8.3))
    norm = LogNorm(data.mean_age_years.min(), data.mean_age_years.max())
    titles = ["A   Lognormal", r"B   Power law ($\alpha=1$)", "C   Hockey stick"]
    for ax, model, title in zip(axes, MODELS, titles):
        group = data.loc[data.model.eq(model)]
        dots = ax.scatter(group.sd_log_k, group.mean_log_k, c=group.mean_age_years,
                          norm=norm, cmap="viridis", s=34, alpha=.88,
                          edgecolors="white", linewidths=.45, zorder=3)
        assert len(dots.get_offsets()) == len(group)
        ax.set(title=title, xlabel=r"SD of $\ln(k)$, $s$", ylabel=r"Mean of $\ln(k)$, $m$")
        ax.grid(alpha=.16, linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=.08, y=.13)
        stats = summary.loc[model]
        equation = rf"OLS: $m = {stats.slope_mean_on_sd:.3f}\,s {stats.intercept_mean_on_sd:+.3f}$"
        x, y, ha, va = (.04, .96, "left", "top") if model == "powerlaw_alpha1" else (.96, .06, "right", "bottom")
        ax.text(x, y, equation + f"\nPearson r = {stats.pearson_r:.3f}\n"
                f"Spearman ρ = {stats.spearman_rho:.3f}", transform=ax.transAxes,
                ha=ha, va=va, fontsize=10,
                bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
        ax.ticklabel_format(axis="both", style="plain", useOffset=False)
        if model == "powerlaw_alpha1":
            limit = np.pi / np.sqrt(6)
            ax.axvline(limit, color="#888888", ls="--", lw=1, zorder=1)
            ax.text(limit + .00055, .97, r"Limit: $\pi/\sqrt{6}$",
                    transform=ax.get_xaxis_transform(), rotation=90, va="top",
                    fontsize=9, color="#666666")
    fig.suptitle("Bulk-soil input rate distributions: mean versus spread of log rate",
                 fontsize=18, y=.98)
    first = summary.iloc[0]
    fig.text(.5, .935, f"{int(first.n_records)} matched bulk records · "
             f"{int(first.n_locations)} locations · Saved central fits", ha="center", fontsize=11)
    fig.subplots_adjust(left=.065, right=.90, bottom=.43, top=.85, wspace=.34)
    cax = fig.add_axes([.925, .43, .014, .42])
    fig.colorbar(dots, cax=cax, label="Model mean carbon age, A (yr)")
    formulas = [
        [r"$m=\mu=\frac{1}{2}\ln(A/T)-\ln T$",
         r"$s=\sigma=\sqrt{\ln(A/T)}$",
         r"$T=\exp(-\mu+\sigma^2/2)$"],
        [r"$m=-\ln t_{\max}+e^z E_1(z)$",
         r"$s=\left[\left.\partial_v^2\ln\Gamma(v,z)\right|_{v=1}\right]^{1/2}$",
         r"$z=t_{\min}/t_{\max}$"],
        [r"$m=\ln k_0+\gamma_E(\alpha^{-1}-1)$",
         r"$s=\frac{\pi}{\sqrt{6}}\sqrt{\alpha^{-2}-1}$",
         r"$S(t)=\exp[-(k_0t)^\alpha],\quad 0<\alpha\leq1$"],
    ]
    for ax, lines in zip(axes, formulas):
        center = (ax.get_position().x0+ax.get_position().x1)/2
        fig.text(center, .305, "Analytical log-rate moments", ha="center",
                 fontsize=11, color="#444444")
        for y, formula in zip([.258, .207, .158], lines):
            fig.text(center, y, formula, ha="center", va="center", fontsize=13)
    fig.text(.5, .105, r"$T$: turnover time; $A$: mean carbon age; "
             r"$E_1$: exponential integral; $\Gamma(v,z)$: upper incomplete gamma; "
             r"$\gamma_E$: Euler–Mascheroni constant.", ha="center", fontsize=10, color="#444444")
    fig.text(.5, .065, "Each panel uses its own axis limits; the power-law SD varies only from "
             f"{summary.loc['powerlaw_alpha1', 'sd_log_k_min']:.3f} to "
             f"{summary.loc['powerlaw_alpha1', 'sd_log_k_max']:.3f}.",
             ha="center", fontsize=10, color="#444444")
    fig.text(.5, .025, r"Natural logarithms; rates in yr$^{-1}$ and times in years. "
             "OLS equations describe the fitted scatter.",
             ha="center", fontsize=10, color="#444444")
    STEM.parent.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(STEM.with_suffix("." + extension), dpi=220, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(STEM.with_suffix(".csv"), index=False)
    summary.to_csv(STEM.with_name(STEM.name + "_correlations.csv"))
    print(summary.to_string())
    print(f"Saved {STEM}.[png,pdf,svg,csv] and correlation summary.")


if __name__ == "__main__":
    main()
