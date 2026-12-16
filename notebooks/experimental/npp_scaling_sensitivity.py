"""Refit bulk and layer lognormal/FL models over 0.5–2 times baseline site NPP.

Run with .venv/bin/python -m notebooks.experimental.npp_scaling_sensitivity.
Then plot with .venv/bin/python -m notebooks.experimental.plot_npp_scaling_sensitivity.
Baseline inputs are the 5 km MODIS estimates used in the existing kinetics plots.
"""
from importlib import import_module
import json

import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.special import ndtr
from scipy.stats import spearmanr

from notebooks.experimental.kinetics_plot import ROOT, kinetics_observations
from notebooks.experimental.plot_lognormal_age_collapse import standardized_age_cdf
from notebooks.experimental.plot_powerlaw_exact_scaling import exact_coordinates
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.experimental.lognormal import cached_radiocarbon
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere, fit_observation as fit_fl
from soil_diskin.radiocarbon_utils import load_atm14c
from soil_diskin.utils import file_digest


OUTPUT = ROOT / "figures/experimental/npp_scaling_sensitivity"
MULTIPLIERS = np.geomspace(.5, 2., 9)
fit_lognormal = import_module("soil_diskin.experimental.lognormal").fit_observation


def fit_scenario(baseline, model, multiplier, atmosphere, evaluator):
    data = baseline.copy()
    data["npp_multiplier"] = multiplier
    data["NPP"] = data.baseline_npp * multiplier
    data["turnover_years"] = data.baseline_turnover / multiplier
    pairs = zip(data.turnover_years, data.fm, strict=True)
    if model == "lognormal":
        fits = [fit_lognormal(atmosphere, evaluator, turnover, fm) for turnover, fm in pairs]
    else:
        fits = [fit_fl(evaluator, turnover, fm) for turnover, fm in pairs]
    data = data.join(pd.DataFrame(fits, index=data.index))
    if not data.calibration_status.isin(["calibrated", "approximate_fit"]).all():
        raise ValueError(f"Unusable {model} calibration at multiplier {multiplier}.")
    data["model"] = model
    if model == "lognormal":
        variance = data.sigma**2
        data["x"] = ((np.log(data.Duration_labeling) + data.mu - variance + np.euler_gamma)
                     / np.sqrt(variance + np.pi**2/6))
        data["y_observed"] = data.observed
        data["y_curve"] = ndtr(data.x)
        data["predicted_fnew"] = standardized_age_cdf(data.x, data.sigma)
    else:
        data["predicted_fnew"] = [
            PowerLawDisKin(row.t_min, row.t_max).cdfA(row.Duration_labeling)
            for row in data.itertuples()
        ]
        data = exact_coordinates(data).rename(columns={"y_model": "y_curve"})
    numeric = data[["x", "y_observed", "y_curve", "predicted_fnew"]]
    if not np.isfinite(numeric).all().all() or not data.predicted_fnew.between(0, 1).all():
        raise ValueError("Invalid transformed observation or prediction.")
    np.testing.assert_allclose(data.turnover_years * multiplier, data.baseline_turnover)
    return data


def metrics(data):
    error = data.predicted_fnew - data.observed
    return {
        "cohort": data.cohort.iloc[0], "model": data.model.iloc[0],
        "npp_multiplier": data.npp_multiplier.iloc[0], "n": len(data),
        "spearman_xy": spearmanr(data.x, data.y_observed).statistic,
        "spearman_prediction": spearmanr(data.predicted_fnew, data.observed).statistic,
        "rmse_prediction": np.sqrt(np.mean(error**2)),
        "mean_bias_prediction": error.mean(),
        "rmse_rescaled": np.sqrt(np.mean((data.y_curve - data.y_observed)**2)),
        "exact_fits": data.calibration_status.eq("calibrated").sum(),
        "approximate_fits": data.calibration_status.eq("approximate_fit").sum(),
        "max_turnover_relative_residual": data.turnover_relative_residual.abs().max(),
        "max_fm_residual": data.fm_residual.abs().max(),
    }


def verify_baseline(data, model, cohort):
    """Check the refit at multiplier 1 against the kinetics plot's saved table.

    The saved table must hold the same records as the current observations: a table
    made from an earlier step 01 or 02 output (e.g. October's bulk table) is
    refused with the command that remakes it, before any value is compared.
    """
    prefix = "lognormal_kinetics" if model == "lognormal" else "powerlaw_alpha1_kinetics"
    path = ROOT / "figures/experimental" / f"{prefix}_{cohort}.csv"
    saved = read_output(path)
    maker = "plot_lognormal_kinetics" if model == "lognormal" else "plot_powerlaw_kinetics"
    stale = (f"{path} holds other records than the current {cohort} observations "
             f"({len(saved)} saved, {len(data)} now); remake it from the current tables with "
             f"python -m notebooks.experimental.{maker}")
    if cohort == "depth_resolved":
        if len(saved) != len(data) or not saved.source_excel_row.isin(data.source_excel_row).all():
            raise ValueError(stale)
        saved = saved.set_index("source_excel_row").loc[data.source_excel_row]
    elif len(saved) != len(data) or not np.allclose(
            saved[["latitude", "longitude"]], data[["latitude", "longitude"]], rtol=0, atol=1e-7):
        raise ValueError(stale)
    columns = ["observed", "Duration_labeling", "fm", "turnover_years"]
    parameters = ["mu", "sigma"] if model == "lognormal" else ["t_min", "t_max"]
    np.testing.assert_allclose(data[columns], saved[columns], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(data[parameters], saved[parameters], rtol=1e-7, atol=1e-8)
    if model == "lognormal":
        np.testing.assert_allclose(data.x, saved.z, rtol=1e-7, atol=1e-8)
    else:
        np.testing.assert_allclose(data.predicted_fnew, saved.predicted_fnew, atol=1e-10)


def main():
    atmosphere = load_atm14c(str(ROOT / "data/14C_atm_annot.csv"))
    evaluators = {"lognormal": cached_radiocarbon(atmosphere), "fl": PowerLawAtmosphere(atmosphere)}
    records, summaries = [], []
    for cohort, depth_resolved in [("bulk", False), ("depth_resolved", True)]:
        source = kinetics_observations(depth_resolved).reset_index(drop=True)
        identifiers = ["latitude", "longitude"]
        if depth_resolved:
            identifiers += ["source_excel_row", "profile_id", "z_top_cm", "z_bottom_cm", "stock_source"]
        base = source[identifiers + ["Duration_labeling", "observed", "fm"]].copy()
        base["source_row"] = np.arange(1, len(source) + 1)
        base["baseline_turnover"] = source.turnover_years
        base["baseline_npp"] = source.NPP
        base["cohort"] = cohort
        for model in evaluators:
            for multiplier in MULTIPLIERS:
                fitted = fit_scenario(base, model, multiplier, atmosphere, evaluators[model])
                if multiplier == 1:
                    verify_baseline(fitted, model, cohort)
                records.append(fitted)
                result = metrics(fitted)
                summaries.append(result)
                print(f"{cohort} {model} NPP x{multiplier:.3f}: "
                      f"{result['exact_fits']}/{len(fitted)} exact, "
                      f"RMSE={result['rmse_prediction']:.6f}, rho_xy={result['spearman_xy']:.6f}", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    for name, table in [("records", pd.concat(records, ignore_index=True)),
                        ("metrics", pd.DataFrame(summaries))]:
        temporary = OUTPUT / f"{name}.csv.tmp"
        table.to_csv(temporary, index=False)
        temporary.replace(OUTPUT / f"{name}.csv")
    sources = [
        "data/balesdent_2018/modis_npp_5km_bulk.csv", "data/14C_atm_annot.csv",
        "results/processed_balesdent_2018.csv", "results/all_sites_14C_turnover.csv",
        "results/all_sites_14C_turnover_depth_resolved.csv",
        "notebooks/experimental/npp_scaling_sensitivity.py", "soil_diskin/experimental/lognormal.py",
        "soil_diskin/powerlaw_calibration.py",
    ]
    metadata = {
        "multipliers": MULTIPLIERS.tolist(),
        "baseline_npp": "5 km native-pixel mean, MODIS MOD17A3HGF, 2001–2025, g C/m2/yr",
        "perturbation": "Apply the same NPP multiplier to every site and refit each record to T0/m and its Fm.",
        "fixed": ["observed carbon stock", "radiocarbon", "labeling duration", "observed f_new",
                  "layer input fractions", "atmospheric history", "baseline record selection"],
        "lognormal_axes": "x=(ln(dt)+mu-sigma^2+gamma)/sqrt(sigma^2+pi^2/6), y=f_obs; guide=Phi(x)",
        "fl_axes": "x=ln((dt+t_min)/t_max), y=(1-f_obs)*E1(t_min/t_max); guide=E1(exp(x))",
        "prediction_metrics": "Spearman and RMSE use observed fractions and the full resident-age CDF for each model.",
        "sources_sha256": {source: file_digest(ROOT / source) for source in sources},
    }
    (OUTPUT / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
