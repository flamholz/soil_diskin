"""Recreate Fig. 4A with uncertainty propagated from an absolute fm ± 0.1.

Run from any directory (using the project's Python environment):
    python notebooks/experimental/fig4a_lognormal_fm_sensitivity_01.py --n-jobs 4

Recompute the atmospheric radiocarbon age scans and use the same age grid,
LOWESS smoothing (frac=0.2), and linear inversion as 03b_lognormal_calibration.
Refit mean age at fm and fm ± fm_error, holding turnover fixed. Compute
F_new = C(Duration_labeling) / turnover with the existing lognormal integrator.
Unlike the original panel's time-grid interpolation, evaluate C at the actual
labeling duration. Observed F_new is used only for plotting and skill metrics.

The error is an absolute half-width in fraction-modern units, not a relative
error or a standard deviation. Bars show the propagated sensitivity range,
not a confidence interval; turnover and other uncertainties are excluded.
Bounds outside the original smoothed calibration range are fitted directly
to the radiocarbon forward model, extending the age bracket as needed. This
avoids the negative mean ages produced by linear extrapolation at fm ± 0.1.
These fits are flagged in the output; the original central fits are preserved.
Non-monotonic calibration curves or unbracketed physical fits raise an error.

Writes calibration curves, fitted parameters, predictions, and a JSON summary
to results/experimental/lognormal_fm_sensitivity_01/, and PNG/SVG figures to
figures/experimental/fig4a_lognormal_fm_sensitivity_01.*.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from joblib import Parallel, delayed
from permetrics.regression import RegressionMetric
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import root_mean_squared_error
from statsmodels.nonparametric.smoothers_lowess import lowess

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from notebooks.viz import color_palette  # noqa: E402
from soil_diskin.exact_width import SIGMA_GRID, exact_roots, pick, within  # noqa: E402
from soil_diskin.experimental.lognormal import diskin_C_of_t, lognormal_radiocarbon, scan_ages  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402

AGES = np.logspace(3.0, 5.5, 101)
RESULTS = REPO / "results/experimental/lognormal_fm_sensitivity_01"
FIGURE = REPO / "figures/experimental/fig4a_lognormal_fm_sensitivity_01"


# A fit outside the age grid is exact when its Fm is within this of the target: ten times the forward model's
# relative quadrature tolerance (rtol=1e-6), since its adaptive integral can step by about that between nearby ages.
FM_TOL = 1e-5
# The oldest mean age the bracket below reaches: the grid's oldest, doubled 40 times.
OLDEST = AGES[-1] * 2.0**40


def fit_outside_grid(atm, turnover, target):
    """Extend the original age bracket and solve the physical forward model; take the broadest exact sigma.

    Approach younger ages from the original grid to remain on its older-age
    branch if the atmospheric bomb pulse introduces additional young roots.
    That age is kept when its sigma (mean age T exp(sigma^2)) is the broadest
    exact one over the ages the bracket can reach; otherwise the broadest is
    taken (soil_diskin.exact_width).
    """
    def residual(log_age):
        return lognormal_radiocarbon(atm, turnover, np.exp(log_age), rtol=1e-6) - target

    def bracketed():
        lo, hi = AGES[0], AGES[-1]
        f_lo, f_hi = residual(np.log(lo)), residual(np.log(hi))
        for _ in range(40):
            if f_lo * f_hi <= 0:
                return float(np.exp(brentq(residual, np.log(lo), np.log(hi), xtol=1e-10)))
            if f_lo < 0:
                lo = turnover + (lo - turnover) / 2
                f_lo = residual(np.log(lo))
            else:
                hi *= 2
                f_hi = residual(np.log(hi))
        return None

    def fm_error(sigma):
        return residual(np.log(turnover) + sigma**2)

    age = bracketed()
    grid = within(SIGMA_GRID, lambda sigma: turnover * np.exp(sigma**2) <= OLDEST)
    roots = exact_roots(fm_error, grid, tol=FM_TOL)
    own = [] if age is None else [(np.sqrt(np.log(age / turnover)), abs(residual(np.log(age))) <= FM_TOL, 0.)]
    if roots and pick(roots, own) is None:
        age = float(turnover * np.exp(roots[-1].x**2))
    if age is None:
        raise ValueError(f"Cannot bracket a physical age for fm={target:g} at turnover={turnover:g}.")
    return age


def calibrate_and_predict(scan, turnover, fm, duration, atm, fm_error=0.1):
    """Refit the central measurement and both bounds on one calibration curve."""
    values = np.array([turnover, fm, duration, fm_error], dtype=float)
    if (not np.isfinite(values).all() or turnover <= 0 or duration < 0
            or fm_error < 0 or fm - fm_error <= 0):
        raise ValueError("Require finite inputs, turnover > 0, duration >= 0, "
                         "fm_error >= 0, and fm - fm_error > 0.")
    scan = np.asarray(scan, dtype=float)
    if scan.shape != AGES.shape or not np.isfinite(scan).all():
        raise ValueError("Age scan must contain one finite fm for each age.")
    smooth = lowess(scan, AGES, frac=0.2)[:, 1]
    differences = np.diff(smooth)
    if not (np.all(differences < 0) or np.all(differences > 0)):
        raise ValueError("Non-monotonic calibration curve: fm does not identify one age.")
    targets = fm + fm_error * np.array([0, -1, 1])
    outside = (targets < smooth.min()) | (targets > smooth.max())
    ages = interp1d(smooth, AGES, bounds_error=False)(targets)
    for j in np.flatnonzero(outside):
        ages[j] = fit_outside_grid(atm, turnover, targets[j])
    if not np.isfinite(ages).all() or np.any(ages <= turnover):
        raise ValueError("Calibration produced mean age <= turnover "
                         "or a nonfinite age; cannot form a lognormal model.")
    sigmas = np.sqrt(np.log(ages / turnover))
    mus = 0.5 * sigmas**2 - np.log(turnover)
    predictions = np.array([
        diskin_C_of_t(np.array([duration]), mu, sigma)[0] / turnover
        for mu, sigma in zip(mus, sigmas)
    ])
    if not np.isfinite(predictions).all() or np.any((predictions < 0) | (predictions > 1)):
        raise ValueError("Model returned an invalid F_new prediction.")
    result = {"fm_error": fm_error, "calibration_fm_min": float(smooth.min()),
              "calibration_fm_max": float(smooth.max())}
    for j, suffix in enumerate(("", "_fm_minus", "_fm_plus")):
        result[f"fm_target{suffix}"] = float(targets[j])
        result[f"mean_age{suffix}"] = float(ages[j])
        result[f"mu{suffix}"] = float(mus[j])
        result[f"sigma{suffix}"] = float(sigmas[j])
        result[f"predicted_fnew{suffix}"] = float(predictions[j])
        result[f"refitted_outside_grid{suffix}"] = bool(outside[j])
    # F_new is monotonic in mean age at fixed turnover, so the endpoints
    # bound the response over this monotonic calibration branch.
    result["predicted_fnew_lower"] = float(predictions.min())
    result["predicted_fnew_upper"] = float(predictions.max())
    return result


def plot_panel(predictions, fm_error):
    """Match the lognormal panel's colors, markers, labels, and skill box."""
    pal = color_palette()
    observed = predictions["total_fnew"].to_numpy()
    central = predictions["predicted_fnew"].to_numpy()
    rmse = float(root_mean_squared_error(observed, central))
    kge = float(RegressionMetric(y_true=observed, y_pred=central).kling_gupta_efficiency())
    errors = np.vstack([
        central - predictions["predicted_fnew_lower"].to_numpy(),
        predictions["predicted_fnew_upper"].to_numpy() - central,
    ])
    with plt.style.context(REPO / "notebooks/style.mpl"):
        fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=300, constrained_layout=True)
        ax.plot([0, 1], [0, 1], color="grey", linestyle="--", zorder=-10, lw=1)
        ax.errorbar(observed, central, yerr=errors, fmt="o", color=pal["dark_blue"],
                    ecolor="k", elinewidth=0.5, capsize=2, mec="k", mew=0.5,
                    markersize=5, alpha=0.9)
        ax.text(0.05, 0.95, f"KGE = {kge:.2f}\nRMSE = {rmse:.2f}",
                transform=ax.transAxes, fontsize=6, va="top",
                bbox=dict(boxstyle="round", facecolor=pal["light_yellow"],
                          edgecolor=pal["dark_grey"], alpha=0.8))
        ax.text(0.96, 0.05, rf"bars: $f_m \pm {fm_error:g}$",
                transform=ax.transAxes, ha="right", fontsize=6)
        ax.set(title="lognormal model", xlim=(-0.05, 1.05), ylim=(-0.05, 1.05),
               xticks=[0, 0.5, 1], yticks=[0, 0.5, 1],
               xlabel=r"observed F$_{new}$ ($\delta^{13}C$ based)",
               ylabel=r"predicted F$_{new}$", aspect="equal")
        ax.text(-0.20, 1.10, "A", transform=ax.transAxes, fontsize=7, va="top")
        FIGURE.parent.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "svg"):
            fig.savefig(FIGURE.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
        plt.close(fig)
    return {"KGE": kge, "RMSE": rmse}


def main(fm_error=0.1, n_jobs=4):
    if not np.isfinite(fm_error) or fm_error < 0:
        raise ValueError("fm_error must be a finite, nonnegative absolute half-width.")
    sites = read_output(REPO / "results/processed_balesdent_2018.csv")
    inputs = read_output(REPO / "results/all_sites_14C_turnover.csv")
    # These files have one corresponding row per observation, including repeat
    # coordinates with different labeling durations; a coordinate join duplicates them.
    alignment = ["Latitude", "Longitude", "Ctotal_0-100estim"]
    if len(sites) != len(inputs) or not np.allclose(
        sites[alignment], inputs[alignment], rtol=1e-10, atol=1e-10
    ):
        raise ValueError("Observation and calibration input rows are not aligned.")
    if (not np.isfinite(sites[["Duration_labeling", "total_fnew"]]).all().all()
            or not np.isfinite(inputs[["turnover", "fm"]]).all().all()
            or (sites["Duration_labeling"] < 0).any()
            or (inputs["fm"] - fm_error <= 0).any()
            or (inputs["turnover"] <= 0).any()
            or (inputs["turnover"] >= AGES[0]).any()):
        raise ValueError("Invalid data or turnover outside the calibration age grid.")

    atm = load_atm14c(str(REPO / "data/14C_atm_annot.csv"))
    print(f"Recomputing age scans for {len(sites)} observations (n_jobs={n_jobs})...",
          flush=True)
    scans = np.asarray(Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(scan_ages)(atm, tau, AGES) for tau in inputs["turnover"]
    ))
    print(f"Recalibrating at fm and fm ± {fm_error:g}; predicting F_new...", flush=True)
    records = []
    for i, row in inputs.iterrows():
        try:
            records.append(calibrate_and_predict(
                scans[i], row["turnover"], row["fm"],
                sites.loc[i, "Duration_labeling"], atm, fm_error,
            ))
        except ValueError as exc:
            raise ValueError(f"Observation {i}: {exc}") from exc
    out = sites.copy()
    out.insert(0, "site_index", np.arange(1, len(sites) + 1))
    out[["fm", "turnover"]] = inputs[["fm", "turnover"]]
    out = pd.concat([out, pd.DataFrame(records)], axis=1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "predictions.csv", index=False)
    curves = pd.DataFrame(scans, columns=AGES)
    curves.insert(0, "site_index", out["site_index"])
    curves.to_csv(RESULTS / "age_scans.csv", index=False)
    metrics = plot_panel(out, fm_error)
    refitted = out[["refitted_outside_grid", "refitted_outside_grid_fm_minus",
                    "refitted_outside_grid_fm_plus"]]
    summary = {
        "fm_error": fm_error,
        "interpretation": "absolute half-width; propagated range, not a confidence interval",
        "held_fixed": ["turnover", "Duration_labeling", "atmospheric radiocarbon history"],
        "calibration": "101 log-spaced ages, 1000 to 10**5.5 years; LOWESS frac=0.2; linear inversion",
        "outside_grid": "direct radiocarbon root solve with an expanded physical age bracket",
        "n_observations": len(out),
        "outside_grid_fits": {key: int(value) for key, value in refitted.sum().items()},
        "outside_grid_site_indices": out.loc[refitted.any(axis=1), "site_index"].tolist(),
        "median_prediction_range_width": float(
            (out["predicted_fnew_upper"] - out["predicted_fnew_lower"]).median()
        ),
        **metrics,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote results to {RESULTS}\nWrote {FIGURE.with_suffix('.png')} and .svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fm-error", type=float, default=0.1,
                        help="Absolute half-width of the fm measurement error (default: 0.1).")
    parser.add_argument("--n-jobs", type=int, default=4,
                        help="Parallel age-scan workers; -1 uses all cores (default: 4).")
    args = parser.parse_args()
    main(fm_error=args.fm_error, n_jobs=args.n_jobs)
