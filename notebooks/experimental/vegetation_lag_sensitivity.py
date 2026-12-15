"""Fixed-fit vegetation-delay sensitivity for bulk and depth-resolved soil.

Run: .venv/bin/python -m notebooks.experimental.vegetation_lag_sensitivity
Then: .venv/bin/python -m notebooks.experimental.plot_vegetation_lag_sensitivity

For independent vegetation V ~ Exponential(mean=m) and resident soil age A,
F_lag(t) = P(V+A <= t) = integral_0^t exp(-v/m)/m * F_soil(t-v) dv.
This implements the age convolution in Noor et al., PNAS (2026), section 1.5,
doi:10.1073/pnas.2525585123, with the user's assumed m=9 years.

The saved soil parameters, stock/input turnover and radiocarbon calibration
remain fixed. This isolates transition-response sensitivity; it is not a
recalibration using vegetation-delayed atmospheric radiocarbon inputs.

Original rescaled coordinates are retained. An additional, explicitly
model-based time coordinate satisfies F_soil(t_eff)=F_lag(t). Substituting
t_eff in the original transforms retains the exact FL guide and the existing
approximate lognormal Phi guide. No observed f_new enters this transformation.
"""
import json

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.special import exp1, ndtr
from scipy.stats import spearmanr

from notebooks.experimental.kinetics_plot import ROOT, kinetics_observations
from notebooks.experimental.plot_lognormal_age_collapse import standardized_age_cdf
from notebooks.experimental.plot_powerlaw_exact_scaling import exact_coordinates
from soil_diskin.utils import file_digest
from soil_diskin.experimental.pipeline_tables import read_output


OUTPUT = ROOT / "figures/experimental/vegetation_lag_sensitivity"
MEAN_VEGETATION_AGE = 9.0


def exponential_lag_cdf(cdf, duration, mean_years):
    """Convolve a broadcasting soil CDF with an independent exponential lag.

    Integrate in u=v/m, then map each record's interval to [0,1]. The tail
    beyond u=40 contributes at most exp(-40), without renormalization.
    This is the integral used in fig4b_powerlaw_vegetation_age, vectorized
    for reuse with the lognormal model's existing exact CDF quadrature.
    """
    duration = np.asarray(duration, dtype=float)
    if (not np.isfinite(duration).all() or np.any(duration < 0)
            or not np.isfinite(mean_years) or mean_years < 0):
        raise ValueError("Finite nonnegative times and lag mean required.")
    if mean_years == 0:
        return cdf(duration)
    upper = np.minimum(duration / mean_years, 40.)
    prediction, error = quad_vec(
        lambda fraction: upper * np.exp(-upper * fraction)
        * cdf(np.maximum(duration - mean_years * upper * fraction, 0.)),
        0., 1., epsabs=2e-10, epsrel=2e-10, norm="max",
    )
    if error > 2e-8:
        raise ValueError(f"Vegetation convolution quadrature error: {error}")
    return prediction


def soil_cdf(data, model):
    """Return the full resident-age CDF, broadcasting over the fitted rows."""
    if model == "fl":
        t_min, t_max = data.t_min.to_numpy(), data.t_max.to_numpy()
        scale = exp1(t_min / t_max)
        return lambda time: 1 - exp1((np.asarray(time) + t_min) / t_max) / scale

    mu, sigma = data.mu.to_numpy(), data.sigma.to_numpy()
    width = np.sqrt(sigma**2 + np.pi**2 / 6)

    def cdf(time):
        time = np.asarray(time, dtype=float)
        # At zero the CDF is exactly zero; avoid log(0) in the shared evaluator.
        z = (np.log(np.maximum(time, np.finfo(float).tiny))
             + mu - sigma**2 + np.euler_gamma) / width
        return np.where(time > 0, standardized_age_cdf(z, sigma), 0.)

    return cdf


def equivalent_soil_time(cdf, duration, predicted):
    """Invert each strictly increasing soil CDF on [0, transition duration]."""
    lower = np.zeros_like(duration, dtype=float)
    upper = np.asarray(duration, dtype=float).copy()
    for _ in range(45):
        midpoint = (lower + upper) / 2
        below = cdf(midpoint) < predicted
        lower = np.where(below, midpoint, lower)
        upper = np.where(below, upper, midpoint)
    time = (lower + upper) / 2
    np.testing.assert_allclose(cdf(time), predicted, atol=2e-9, rtol=2e-9)
    return time


def load_baseline(cohort, model):
    prefix = "lognormal" if model == "lognormal" else "powerlaw_alpha1"
    path = ROOT / "figures/experimental" / f"{prefix}_kinetics_{cohort}.csv"
    data = read_output(path, dtype={"profile_id": str})
    source = kinetics_observations(cohort == "depth_resolved").reset_index(drop=True)
    if cohort == "depth_resolved":
        source = source.set_index("source_excel_row").loc[data.source_excel_row]
    columns = ["observed", "Duration_labeling", "turnover_years", "fm", "latitude", "longitude"]
    np.testing.assert_allclose(data[columns], source[columns], rtol=1e-10, atol=1e-10)
    if not data.calibration_status.eq("calibrated").all():
        raise ValueError("Expected the fully calibrated baseline cohort.")
    data["cohort"], data["model"] = cohort, model
    data["source_row"] = np.arange(1, len(data) + 1)
    return data, path


def make_scenario(baseline, model, mean_years):
    data = baseline.copy()
    duration = data.Duration_labeling.to_numpy()
    cdf = soil_cdf(data, model)
    direct = cdf(duration)
    predicted = exponential_lag_cdf(cdf, duration, mean_years)
    if (not np.isfinite(predicted).all() or np.any(predicted < -1e-10)
            or np.any(predicted > direct + 1e-10) or np.any(direct > 1 + 1e-10)):
        raise ValueError("Lagged predictions must be between zero and the no-lag CDF.")
    time = duration.copy() if mean_years == 0 else equivalent_soil_time(cdf, duration, predicted)
    data["lag_mean_years"] = mean_years
    data["equivalent_soil_time_years"] = time
    data["predicted_fnew_no_lag"] = direct
    data["predicted_fnew"] = predicted
    if model == "lognormal":
        variance = data.sigma**2
        width = np.sqrt(variance + np.pi**2 / 6)
        data["x"] = (np.log(duration) + data.mu - variance + np.euler_gamma) / width
        data["x_effective"] = (np.log(time) + data.mu - variance + np.euler_gamma) / width
        data["y_observed"] = data.observed
        data["y_predicted"] = predicted
        data["y_curve"] = ndtr(data.x)
        data["y_curve_effective"] = ndtr(data.x_effective)
    else:
        # The existing exact-coordinate check uses the original no-lag CDF.
        data = exact_coordinates(data.assign(predicted_fnew=direct)).rename(columns={"y_model": "y_curve"})
        data["predicted_fnew"] = predicted
        data["x_effective"] = np.log((time + data.t_min) / data.t_max)
        data["y_predicted"] = (1 - predicted) * data.e1_scale
        data["y_curve_effective"] = exp1(np.exp(data.x_effective))
        np.testing.assert_allclose(data.y_predicted, data.y_curve_effective, atol=2e-8)
    return data


def metrics(data):
    error = data.predicted_fnew - data.observed
    return {
        "cohort": data.cohort.iloc[0], "model": data.model.iloc[0],
        "lag_mean_years": data.lag_mean_years.iloc[0], "n": len(data),
        "spearman_xy": spearmanr(data.x, data.y_observed).statistic,
        "spearman_xy_effective": spearmanr(data.x_effective, data.y_observed).statistic,
        "spearman_prediction": spearmanr(data.predicted_fnew, data.observed).statistic,
        "rmse_prediction": np.sqrt(np.mean(error**2)),
        "mean_bias_prediction": error.mean(),
        "mean_prediction_change": (data.predicted_fnew - data.predicted_fnew_no_lag).mean(),
        "max_absolute_prediction_change": (data.predicted_fnew - data.predicted_fnew_no_lag).abs().max(),
        "median_equivalent_time_shift_years": (data.Duration_labeling - data.equivalent_soil_time_years).median(),
    }


def main():
    records, summaries, sources = [], [], []
    for cohort in ("bulk", "depth_resolved"):
        for model in ("lognormal", "fl"):
            baseline, path = load_baseline(cohort, model)
            sources.append(path)
            for mean_years in (0., MEAN_VEGETATION_AGE):
                data = make_scenario(baseline, model, mean_years)
                result = metrics(data)
                records.append(data)
                summaries.append(result)
                print(f"{cohort} {model} lag={mean_years:g} yr: N={len(data)}, "
                      f"RMSE={result['rmse_prediction']:.6f}, "
                      f"rho_prediction={result['spearman_prediction']:.6f}, "
                      f"rho_rescaled={result['spearman_xy_effective']:.6f}", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    for name, table in (("records", pd.concat(records, ignore_index=True)),
                        ("metrics", pd.DataFrame(summaries))):
        temporary = OUTPUT / f"{name}.csv.tmp"
        table.to_csv(temporary, index=False)
        temporary.replace(OUTPUT / f"{name}.csv")
    settings = {
        "lag_mean_years": [0., MEAN_VEGETATION_AGE],
        "lag_distribution": "Independent exponential vegetation input age; mean 9 years is a user assumption.",
        "paper": "https://www.pnas.org/doi/full/10.1073/pnas.2525585123",
        "paper_equation": "Section 1.5, equation 16: independent age PDFs convolve.",
        "scope": "Forward transition-response sensitivity with all soil fits and turnover times fixed; no radiocarbon recalibration.",
        "cdf": "F_lag(t) = integral_0^t exp(-v/m)/m * F_soil(t-v) dv",
        "equivalent_time": "F_soil(t_eff)=F_lag(dt); model-derived coordinate, independent of observed f_new.",
        "lognormal_axes": "z_eff=(ln(t_eff)+mu-sigma^2+gamma)/sqrt(sigma^2+pi^2/6), y=f_obs; Phi is approximate.",
        "fl_axes": "x_eff=ln((t_eff+t_min)/t_max), y=(1-f_obs)*E1(t_min/t_max); E1(exp(x_eff)) is exact.",
        "original_axes": "x uses unadjusted transition duration and remains identical between scenarios.",
        "metrics": "Native prediction RMSE and Spearman use the full convolved CDF, not the normal approximation.",
        "source_sha256": {str(path.relative_to(ROOT)): file_digest(path) for path in sources},
    }
    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
