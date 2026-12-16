"""Collapse every measured bulk F_new record on standardized log age.

Run: .venv/bin/python notebooks/experimental/plot_lognormal_age_collapse.py

At steady state, stock-weighted ln(K) is Normal(mu-sigma^2, sigma^2).
Age A = E/K, for an independent unit-mean exponential E. Thus
    mean(ln A) = -mu + sigma^2 - EulerGamma
    var(ln A) = sigma^2 + pi^2/6
and z = [ln(Duration_labeling) - mean(ln A)] / sd(ln A).
The moments are exact; the standardized CDF is only approximately Normal.
The residual shape depends on sigma (the ln(E) term is not Gaussian).
Gamma identities: https://dlmf.nist.gov/5.4.E11 and https://dlmf.nist.gov/5.4.E12

Observed F_new is unchanged. The horizontal transform uses saved mu/sigma,
which were calibrated to turnover and radiocarbon, not F_new. No refitting.
Every record is retained, including records that share coordinates.
Ranges show variation across full model curves, NOT confidence intervals.
All figures include the early-age contribution via the complete age CDF.

The model-comparison figure evaluates saved FL (alpha=1) and log-uniform fits
at t_i(z)=exp(mean_log_age_i+sd_log_age_i*z), using the SAME lognormal-derived
coordinate for every model. Colored bands are the full curve range over all records;
lines are pointwise medians. The input-rate landmarks are reciprocal rates:
    z(1/k_median) = (EulerGamma-sigma^2)/sd_log_age
    z(1/k_mode) = EulerGamma/sd_log_age.
These are not the median/mode of the age distribution. Rugs retain all records.

Outputs: collapsed, before/after, and three-model PNG/SVG figures; record-level
CSV; per-model curves CSV; numerical diagnostics JSON. No added physical cutoffs.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import check_fit_turnover, describe_approximate, fit_statuses, read_output
from scipy.integrate import quad, quad_vec
from scipy.special import ndtr

from soil_diskin.continuum_models import LogUniformDisKin, PowerLawDisKin
from soil_diskin.radiocarbon_utils import AtmC14

ROOT = Path(__file__).resolve().parents[2]
# A constant atmosphere of Fm 1: these models' radiocarbon is not used here.
UNIT_ATMOSPHERE = AtmC14(np.array([0.]), np.array([1.]))
DATA_COLOR, MODEL_COLOR, APPROX_COLOR = "#237F91", "#263746", "#B56920"
FL_COLOR, LU_COLOR = "#D12C4B", "#185CCB"
MEDIAN_RATE_COLOR, MODAL_RATE_COLOR = "#7252A2", "#B85C12"
AGE_BIN_WIDTH = 0.4


def standardized_age_cdf(z, sigma):
    """Full CDF, broadcasting z and sigma; only the time coordinates change."""
    z, sigma = np.broadcast_arrays(np.asarray(z, dtype=float), np.asarray(sigma, dtype=float))
    if not np.isfinite(z).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Finite z and positive finite sigma required")
    width = np.sqrt(sigma**2 + np.pi**2/6)
    def integrand(u):
        kt = np.exp(np.minimum(-np.euler_gamma + width*z + sigma*u, 700))
        return np.exp(-u*u/2)/np.sqrt(2*np.pi) * -np.expm1(-kt)
    result = quad_vec(integrand, -12, 12, epsabs=1e-10, epsrel=1e-10)[0]
    assert np.isfinite(result).all() and np.all((result >= -1e-12) & (result <= 1+1e-12))
    return result


def load_data():
    fit = read_output(ROOT / "results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv")
    obs = read_output(ROOT / "results/04_model_predictions/lognormal_model_predictions.csv")
    sites = read_output(ROOT / "results/all_sites_14C_turnover.csv")
    assert len(fit) == len(obs) == len(sites), "fits, predictions and turnover table differ in records"
    for table in (fit, obs):
        for column in ("Latitude", "Longitude", "turnover", "fm"):
            if column in table:
                np.testing.assert_allclose(table[column], sites[column], rtol=1e-12, atol=1e-12)
    assert fit.calibration_status.eq("calibrated").all()
    result = obs[["Latitude", "Longitude", "Duration_labeling", "total_fnew", "predicted_fnew"]].copy()
    result.insert(0, "site_row", np.arange(len(result)))
    result[["mu", "sigma"]] = fit[["mu", "sigma"]]
    result[["fm", "turnover"]] = fit[["fm", "turnover"]]
    assert np.isfinite(result.to_numpy()).all()
    assert result.Duration_labeling.gt(0).all() and result.sigma.gt(0).all()
    assert result.total_fnew.between(0, 1).all()
    result["mean_log_age"] = -result.mu + result.sigma**2 - np.euler_gamma
    result["sd_log_age"] = np.sqrt(result.sigma**2 + np.pi**2/6)
    result["z_log_age"] = (np.log(result.Duration_labeling)-result.mean_log_age)/result.sd_log_age
    result["z_email_sigma"] = (np.log(result.Duration_labeling)-result.mean_log_age)/result.sigma
    result["normal_cdf_at_z"] = ndtr(result.z_log_age)
    result["exact_cdf_at_z"] = standardized_age_cdf(result.z_log_age, result.sigma)
    result["observed_minus_model"] = result.total_fnew-result.exact_cdf_at_z
    result["z_reciprocal_median_rate"] = (np.euler_gamma-result.sigma**2)/result.sd_log_age
    result["z_reciprocal_modal_rate"] = np.euler_gamma/result.sd_log_age
    # Independent existing predictions evaluate the unscaled integral C(t)/T.
    np.testing.assert_allclose(result.exact_cdf_at_z, result.predicted_fnew, rtol=1e-8, atol=2e-8)
    return result


def alternative_model_curves(data, z_grid):
    """Evaluate other fits on the existing lognormal time coordinate, unchanged."""
    configurations = (
        ("FL", "powerlaw_model_optimization_results.csv", "power_law_model_predictions.csv",
         PowerLawDisKin, ("t_min", "t_max")),
        ("loguniform", "loguniform_model_optimization_results.csv", "loguniform_model_predictions.csv",
         LogUniformDisKin, ("k_min", "log_width")),
    )
    curves = {}
    for name, fit_file, pred_file, model_class, parameters in configurations:
        fit = read_output(ROOT / "results/03_calibrate_models" / fit_file)
        saved = read_output(ROOT / "results/04_model_predictions" / pred_file)
        assert len(fit) == len(saved) == len(data)
        assert fit.params_valid.eq(True).all()
        for column in ("fm", "turnover"):
            np.testing.assert_allclose(fit[column], data[column], rtol=1e-12, atol=1e-12)
        for column in ("Latitude", "Longitude", "Duration_labeling", "total_fnew"):
            np.testing.assert_allclose(saved[column], data[column], rtol=1e-12, atol=1e-12)
        predictions, model_curves, turnovers = [], [], []
        for i, row in data.iterrows():
            model = model_class(*(fit.loc[i, key] for key in parameters), atm=UNIT_ATMOSPHERE)
            assert model.params_valid()
            turnovers.append(model.T)
            # Identical physical ages at a given z for all models at this record.
            times = np.exp(row.mean_log_age+row.sd_log_age*z_grid)
            model_curves.append(model.cdfA(times))
            predictions.append(float(model.cdfA(row.Duration_labeling)))
        approximate = check_fit_turnover(turnovers, data.turnover, fit_statuses(fit), fit.get("modeled_tau"),
                                         name=f"{name} fits")
        if approximate.any():
            print(describe_approximate(name, approximate, turnovers, data.turnover))
        curves[name] = np.asarray(model_curves)
        assert np.isfinite(curves[name]).all()
        assert np.all((curves[name] >= -1e-10) & (curves[name] <= 1+1e-10))
        assert np.all(np.diff(curves[name], axis=1) >= -1e-10)
        np.testing.assert_allclose(predictions, saved.predicted_fnew, rtol=1e-8, atol=2e-8)
        data[f"predicted_fnew_{name}"] = predictions
        for parameter in parameters:
            data[f"{name}_{parameter}"] = fit[parameter]
    return curves


def verify_log_moments():
    """Check exponential log moments by integration, independently of constants."""
    mean = quad(lambda y: y*np.exp(y-np.exp(y)), -60, 8, epsabs=1e-12)[0]
    variance = quad(lambda y: (y-mean)**2*np.exp(y-np.exp(y)), -60, 8, epsabs=1e-12)[0]
    np.testing.assert_allclose([mean, variance], [-np.euler_gamma, np.pi**2/6], atol=1e-11)


def decorate(ax):
    ax.set_ylim(-.025, 1.025)
    ax.set_ylabel(r"Measured new-carbon fraction $F_{new}$")
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.grid(axis="y", color="#D9DEE3", alpha=.8, linewidth=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)


def draw_collapsed(ax, data, z_grid, curves):
    ax.fill_between(z_grid, curves.min(axis=0), curves.max(axis=0), color=MODEL_COLOR,
                    alpha=.18, label=f"Range of {len(data)} full model curves", zorder=1)
    ax.plot(z_grid, np.median(curves, axis=0), color=MODEL_COLOR, lw=2,
            label="Median full model curve", zorder=2)
    ax.plot(z_grid, ndtr(z_grid), color=APPROX_COLOR, ls="--", lw=1.8,
            label=r"Normal approximation $\Phi(z)$", zorder=3)
    dots = ax.scatter(data.z_log_age, data.total_fnew, s=38, color=DATA_COLOR,
                      alpha=.83, edgecolors="white", linewidths=.5, zorder=4,
                      label=f"{len(data)} measured fractions")
    assert len(dots.get_offsets()) == len(data)
    ax.axvline(0, color="#9BA5AE", ls=":", lw=1, zorder=0)
    ax.set(xlim=(z_grid[0], z_grid[-1]), xlabel="Standardized log age, z (site-specific SD units)")
    decorate(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.text(.97, .06, "Only observation times are rescaled.\nMeasured fractions are unchanged.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=MODEL_COLOR)


def save(fig, output, stem):
    for extension in ("png", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def bin_observations(data):
    z = data.z_log_age
    first, last = np.floor(np.array([z.min(), z.max()]) / AGE_BIN_WIDTH).astype(int)
    edges = np.round(AGE_BIN_WIDTH * np.arange(first, last + 2), 10)
    groups = pd.cut(z, edges, right=False)
    bins = data.groupby(groups, observed=False).agg(
        n=("total_fnew", "count"), mean_z=("z_log_age", "mean"),
        mean_fnew=("total_fnew", "mean"), sd_fnew=("total_fnew", "std"),
    ).reset_index(drop=True)
    bins.insert(0, "z_upper_exclusive", edges[1:])
    bins.insert(0, "z_lower_inclusive", edges[:-1])
    assert bins.n.sum() == len(data)
    return bins


def draw_model_comparison(data, z_grid, curves, output, bins=None):
    """Shared coordinate, full fitted-model ranges, and per-record rate landmarks."""
    fig, (landmarks, ax) = plt.subplots(2, 1, figsize=(8.6, 6.1), sharex=True,
                                       gridspec_kw={"height_ratios": [1, 10], "hspace": .04})
    model_styles = (("lognormal", "Lognormal", "#202020", "-"),
                    ("FL", r"Fluctuation limitation (FL, $\alpha=1$)", FL_COLOR, "--"),
                    ("loguniform", "Log-uniform rates", LU_COLOR, "-."))
    for name, label, color, style in model_styles:
        values = curves[name]
        ax.fill_between(z_grid, values.min(axis=0), values.max(axis=0), color=color,
                        alpha=.13 if name != "lognormal" else .18, linewidth=0, zorder=1)
        ax.plot(z_grid, np.median(values, axis=0), color=color, ls=style, lw=2.3,
                label=label, zorder=3)
    if bins is None:
        dots = ax.scatter(data.z_log_age, data.total_fnew, color=DATA_COLOR, s=40,
                          edgecolors="white", linewidths=.5, alpha=.85, zorder=5,
                          label=f"{len(data)} measured fractions")
        assert len(dots.get_offsets()) == len(data)
    else:
        occupied = bins.loc[bins.n > 0]
        spread = occupied.dropna(subset=["sd_fnew"])
        ax.bar(spread.z_lower_inclusive, height=2 * spread.sd_fnew,
               width=spread.z_upper_exclusive - spread.z_lower_inclusive,
               bottom=spread.mean_fnew - spread.sd_fnew, align="edge",
               facecolor=to_rgba(DATA_COLOR, .20), edgecolor=to_rgba(DATA_COLOR, .70),
               linewidth=.85, zorder=2, label=rf"Bin mean ± 1 SD (width {AGE_BIN_WIDTH:g} in $z$)")
        ax.scatter(occupied.mean_z, occupied.mean_fnew, s=48, color=DATA_COLOR,
                   edgecolors="white", linewidths=.8, zorder=5, label="Observed bin mean")
        for row in occupied.itertuples():
            upper = row.mean_fnew + (row.sd_fnew if row.n > 1 else 0)
            ax.annotate(f"n={row.n}", (row.mean_z, upper), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=DATA_COLOR, zorder=6,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .6})
    decorate(ax)
    ax.set_ylabel(r"New-carbon fraction $F_{new}$")
    ax.set(xlim=(z_grid[0], z_grid[-1]), xlabel=r"Standardized log age, $z$")
    ax.axvline(0, color="#9BA5AE", ls=":", lw=1, zorder=0)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    ax.text(.975, .065,
            "Lines show each model’s median prediction.\n"
            f"Model bands span all {len(data)} predictions at each $z$.",
            transform=ax.transAxes, ha="right", va="bottom", multialignment="left",
            fontsize=9.5, color="#303030",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 3})
    for column, color, label in (
        ("z_reciprocal_median_rate", MEDIAN_RATE_COLOR, "Reciprocal median rate"),
        ("z_reciprocal_modal_rate", MODAL_RATE_COLOR, "Reciprocal modal rate"),
    ):
        positions = data[column].to_numpy()
        landmarks.hlines(0, positions.min(), positions.max(), color=color, lw=1, alpha=.5)
        landmarks.plot(positions, np.zeros_like(positions), "|", color=color,
                       markersize=12, alpha=.6, markeredgewidth=1)
        center = (positions.min() + positions.max()) / 2
        landmarks.annotate(label, (center, 0), xytext=(0, 9), textcoords="offset points",
                           ha="center", va="bottom", fontsize=10, color=color)
        # Project the full position range onto the data panel as a bottom rug.
        ax.plot(positions, np.full(len(positions), -.008), "|", color=color, alpha=.25,
                markersize=7, markeredgewidth=.8, zorder=2)
    landmarks.set_ylim(-.4, 1.1)
    landmarks.set_axis_off()
    fig.subplots_adjust(left=.105, right=.98, top=.975, bottom=.115)
    stem = "all_models_with_landmarks" if bins is None else "all_models_binned_observations"
    save(fig, output, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/experimental/lognormal_age_collapse")
    args = parser.parse_args()
    verify_log_moments()
    data = load_data()
    sigma = data.sigma.to_numpy()[:, None]
    z_grid = np.linspace(min(-2.5, data.z_log_age.min()-.3), max(2.5, data.z_log_age.max()+.3), 501)
    curves = standardized_age_cdf(z_grid[None, :], sigma)
    assert np.all(np.diff(curves, axis=1) >= -1e-12)
    # This is an invertible time transformation for each site.
    recovered = np.exp(data.mean_log_age+data.sd_log_age*data.z_log_age)
    np.testing.assert_allclose(recovered, data.Duration_labeling, rtol=1e-13)
    raw_times = np.geomspace(data.Duration_labeling.min()/3, data.Duration_labeling.max()*3, 501)
    raw_z = (np.log(raw_times)[None, :]-data.mean_log_age.to_numpy()[:, None])/data.sd_log_age.to_numpy()[:, None]
    raw_curves = standardized_age_cdf(raw_z, sigma)
    comparison_z = np.linspace(min(z_grid[0], data.z_reciprocal_median_rate.min()-.45),
                               max(z_grid[-1], data.z_reciprocal_modal_rate.max()+.3), 601)
    comparison_curves = {"lognormal": standardized_age_cdf(comparison_z[None, :], sigma)}
    comparison_curves.update(alternative_model_curves(data, comparison_z))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir / "site_data.csv", index=False)
    pd.DataFrame(curves.T, index=pd.Index(z_grid, name="z"),
                 columns=[f"record_{i}" for i in data.site_row]).to_csv(args.output_dir / "model_curves.csv")
    for name, values in comparison_curves.items():
        pd.DataFrame(values.T, index=pd.Index(comparison_z, name="z"),
                     columns=[f"record_{i}" for i in data.site_row]).to_csv(args.output_dir / f"comparison_curves_{name}.csv")
    diagnostics = {
        "records": len(data),
        "distinct_coordinate_pairs": len(data[["Latitude", "Longitude"]].drop_duplicates()),
        "sigma_range": [float(data.sigma.min()), float(data.sigma.max())],
        "z_range_of_observations": [float(data.z_log_age.min()), float(data.z_log_age.max())],
        "plot_z_range": [float(z_grid[0]), float(z_grid[-1])],
        "max_full_model_curve_spread": float(np.max(np.ptp(curves, axis=0))),
        "max_normal_approximation_error_on_grid": float(np.max(abs(curves-ndtr(z_grid)))),
        "max_normal_approximation_error_at_observations": float(np.max(abs(data.exact_cdf_at_z-data.normal_cdf_at_z))),
        "observed_vs_full_model_rmse": float(np.sqrt(np.mean(data.observed_minus_model**2))),
        "mean_observed_minus_full_model": float(data.observed_minus_model.mean()),
        "max_difference_from_saved_predictions": float(np.max(abs(data.exact_cdf_at_z-data.predicted_fnew))),
        "normalization": "z=(ln(duration)+mu-sigma^2+EulerGamma)/sqrt(sigma^2+pi^2/6)",
        "z_reciprocal_median_rate_range": [float(data.z_reciprocal_median_rate.min()), float(data.z_reciprocal_median_rate.max())],
        "z_reciprocal_modal_rate_range": [float(data.z_reciprocal_modal_rate.min()), float(data.z_reciprocal_modal_rate.max())],
        "FL_rmse": float(np.sqrt(np.mean((data.total_fnew-data.predicted_fnew_FL)**2))),
        "loguniform_rmse": float(np.sqrt(np.mean((data.total_fnew-data.predicted_fnew_loguniform)**2))),
        "note": "No refitting or vertical rescaling. Curves vary across fitted sigma, not statistical uncertainty.",
    }
    (args.output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2)+"\n")
    formula = r"$z_i=\frac{\ln(\Delta t_i)+\mu_i-\sigma_i^2+\gamma}{\sqrt{\sigma_i^2+\pi^2/6}}$"
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "axes.titlesize": 14})
    draw_model_comparison(data, comparison_z, comparison_curves, args.output_dir)
    bins = bin_observations(data)
    bins.to_csv(args.output_dir / "binned_observations.csv", index=False)
    draw_model_comparison(data, comparison_z, comparison_curves, args.output_dir, bins=bins)
    fig, ax = plt.subplots(figsize=(9.6, 7.5))
    draw_collapsed(ax, data, z_grid, curves)
    fig.suptitle("All sites on a common age scale", fontsize=19, y=.97)
    records = f"{diagnostics['records']} records at {diagnostics['distinct_coordinate_pairs']} coordinate pairs"
    fig.text(.5, .91, f"{records} | Saved lognormal fits | No refitting",
             ha="center", fontsize=11)
    fig.text(.5, .12, formula, ha="center", fontsize=17)
    fig.text(.5, .045, "The mean and SD of log age are exact; a universal normal CDF is an approximation.\n"
             "The gray range is variation among model curves, not a confidence interval.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.11, right=.97, top=.855, bottom=.24)
    save(fig, args.output_dir, "all_sites_collapsed")

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 7.5), sharey=True)
    ax = axes[0]
    ax.fill_between(raw_times, raw_curves.min(axis=0), raw_curves.max(axis=0),
                    color=MODEL_COLOR, alpha=.10, zorder=0)
    ax.plot(raw_times, raw_curves.T, color=MODEL_COLOR, alpha=.12, lw=.7, zorder=1)
    ax.scatter(data.Duration_labeling, data.total_fnew, s=38, color=DATA_COLOR,
               edgecolors="white", linewidths=.5, alpha=.83, zorder=4)
    ax.set(xscale="log", xlim=(raw_times[0], raw_times[-1]),
           xlabel="Observed elapsed time (years; logarithmic axis)", title="A   Original observation times")
    decorate(ax)
    ax.text(.03, .96, f"Gray: the {len(data)} complete model curves\nBlue: measured fractions", transform=ax.transAxes,
            va="top", fontsize=10)
    draw_collapsed(axes[1], data, z_grid, curves)
    axes[1].set_title("B   Each site's log age centered and scaled")
    axes[1].set_ylabel("")
    fig.suptitle("Rescaling ages brings the site predictions onto nearly one curve", fontsize=18, y=.97)
    fig.text(.5, .91, f"The same {len(data)} measured fractions appear in both panels; only their horizontal coordinates change.",
             ha="center", fontsize=11)
    fig.text(.72, .13, formula, ha="center", fontsize=16)
    fig.text(.09, .11, f"{records}\nParameters fitted to turnover and radiocarbon", fontsize=10)
    fig.text(.5, .035, "The age distribution is an exponential mixture, so standardizing its exact log moments gives an approximate collapse.\n"
             "Gray ranges show between-site model variation, not uncertainty; all early-age contributions are included.",
             ha="center", fontsize=9.5)
    fig.subplots_adjust(left=.075, right=.98, bottom=.245, top=.815, wspace=.10)
    save(fig, args.output_dir, "before_after_collapse")
    print(json.dumps(diagnostics, indent=2))
    print(f"Saved plots and all {len(data)} standardized records to {args.output_dir}")


if __name__ == "__main__":
    main()
