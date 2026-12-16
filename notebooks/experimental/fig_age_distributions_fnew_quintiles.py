"""Plot normalized age distributions at five observed F_new quantiles.

The representative observations are nearest the 10th, 30th, 50th, 70th,
and 90th percentiles of observed ``total_fnew``. Each model's age is divided
by that model's own steady-state mean age, and the PDF is transformed by the
same scale factor so every curve remains a probability density.
"""

from __future__ import annotations

from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import OK_STATUSES, read_output
import xarray as xr
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import cumulative_trapezoid
from scipy.io import loadmat
from soil_diskin.age_dist_utils import box_model_ss_age_dist
from soil_diskin.compartmental_models import (
    CLM5,
    JSBACH,
    ConfigParams,
    GlobalData,
    ReducedComplexModel,
)
from soil_diskin.constants import DAYS_PER_YEAR, SECS_PER_DAY, T_MELT
from soil_diskin.continuum_models import LognormalDisKin, PowerLawDisKin


REPO = Path(__file__).resolve().parents[2]
QUANTILES = np.arange(0.1, 1.0, 0.2)
NORMALIZED_AGES = np.logspace(-7, 6, 700)
# The frozen lognormal fitter's bulk fits (python -m soil_diskin.experimental.lognormal), one row
# per row of the turnover table and so of the processed table; `pred` is the fitted mean age.
LOGNORMAL = REPO / "results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv"
OUTPUT = REPO / "figures/experimental/age_distributions_fnew_quintiles.png"
OUTPUT_LINEAR = REPO / "figures/experimental/age_distributions_fnew_quintiles_linear_y.png"
OUTPUT_CDF = REPO / "figures/experimental/age_distributions_fnew_quintiles_cdf.png"
RCM_LABELS = {
    "CESM": r"CESM1 ($^{14}$C)",
    "IPSL": r"IPSL ($^{14}$C)",
    "MRI": r"MRI ($^{14}$C)",
}


def representative_sites(site_data: pd.DataFrame) -> pd.DataFrame:
    """Return the observation nearest each target F_new quantile."""
    targets = site_data["total_fnew"].quantile(QUANTILES).to_numpy()
    indices = [(site_data["total_fnew"] - value).abs().idxmin() for value in targets]
    sites = site_data.loc[indices].copy()
    sites["quantile"] = QUANTILES
    sites["target_fnew"] = targets
    return sites


def lognormal_fits(site_data: pd.DataFrame) -> pd.DataFrame:
    """The frozen fitter's bulk fits, checked to follow `site_data` (the processed table) row for row."""
    fits = read_output(LOGNORMAL)
    if len(fits) != len(site_data) or not np.allclose(fits[["Latitude", "Longitude"]],
                                                      site_data[["Latitude", "Longitude"]], rtol=0, atol=1e-9):
        raise ValueError(f"{LOGNORMAL} does not follow the processed table row for row "
                         f"({len(fits)} fits, {len(site_data)} records); remake it with "
                         "python -m soil_diskin.experimental.lognormal")
    return fits


def lognormal_pdf(mean_age: float, transit_time: float) -> np.ndarray:
    """Lognormal-model PDF after changing variables to age / mean age."""
    model = LognormalDisKin.from_age_and_transit_time(mean_age, transit_time)
    nodes, weights = hermgauss(80)
    rates = np.exp(model.mu + np.sqrt(2) * model.sigma * nodes)
    survival = np.sum(
        weights[:, None] * np.exp(-np.outer(rates, mean_age * NORMALIZED_AGES)), axis=0
    ) / np.sqrt(np.pi)
    return mean_age * survival / model.T


def powerlaw_pdf(params: pd.Series) -> tuple[np.ndarray, float]:
    model = PowerLawDisKin(params["t_min"], params["t_max"])
    return model.A * model.pA(model.A * NORMALIZED_AGES), model.A


def box_pdf(operator: np.ndarray, inputs: np.ndarray) -> tuple[np.ndarray, float]:
    """Compartment-model PDF and mean age on the normalized-age grid."""
    xss = np.linalg.solve(-operator, inputs)
    eta = xss / xss.sum()
    mean_age = float(-np.ones(operator.shape[0]) @ np.linalg.solve(operator, eta))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        pdf = mean_age * np.asarray(
            box_model_ss_age_dist(operator, inputs, mean_age * NORMALIZED_AGES)
        ).squeeze()
    return np.maximum(pdf, 0), mean_age


def load_clm() -> tuple[GlobalData, ConfigParams]:
    depths = loadmat(REPO / "data/CLM5_global_simulation/soildepth.mat")
    dataset = xr.open_dataset(
        REPO / "data/CLM5_global_simulation/global_demo_in.nc", decode_timedelta=False
    )
    dataset = dataset.rename({"LON": "x", "LAT": "y"})
    dataset["x"] = xr.where(dataset["x"] >= 180, dataset["x"] - 360, dataset["x"])
    dataset = dataset.sortby("x")

    with xr.open_dataset(
        REPO / "data/CLM5_global_simulation/clm5_params.c171117.nc", decode_timedelta=False
    ) as params:
        taus = np.array([
            params["tau_cwd"], params["tau_l1"], params["tau_l2_l3"],
            params["tau_l2_l3"], params["tau_s1"], params["tau_s2"], params["tau_s3"],
        ]).squeeze()

    config = ConfigParams(
        decomp_depth_efolding=0.5,
        taus=taus,
        Gamma_soil=1e-4,
        F_soil=0,
        zsoi=depths["zsoi"].squeeze(),
        zisoi=depths["zisoi"].squeeze(),
        dz=depths["dz"].squeeze(),
        dz_node=depths["dz_node"].squeeze(),
        nlevels=10,
        npools=7,
    )
    return GlobalData(dataset), config


def load_jsbach_drivers() -> tuple[xr.DataArray, xr.DataArray, object]:
    data_dir = REPO / "data/model_params/JSBACH"
    temperature = xr.open_dataarray(data_dir / "JSBACH_S3_tas.nc").groupby("time.month").mean()
    precipitation = xr.open_dataarray(data_dir / "JSBACH_S3_pr.nc").groupby("time.month").mean()
    config_type = namedtuple("Config", ["a_i", "a_h", "b1", "b2", "gamma", "phi1", "phi2", "r"])
    config = config_type(np.array([0.72, 5.9, 0.28, 0.031]), 0.0016, 9.5e-2, -1.4e-3, -1.21, -1.71, 0.86, -0.306)
    return temperature, precipitation, config


def jsbach_operator(row: pd.Series, temperature: xr.DataArray, precipitation: xr.DataArray, config: object) -> tuple[np.ndarray, np.ndarray]:
    select = {"longitude": row["Longitude"], "latitude": row["Latitude"]}
    env_type = namedtuple("EnvParams", ["I", "T", "P", "d"])
    env = env_type(
        I=np.ones(12),  # Input magnitude cancels from the normalized steady-state PDF.
        T=temperature.sel(**select, method="nearest").values - T_MELT,
        P=precipitation.sel(**select, method="nearest").values * SECS_PER_DAY * DAYS_PER_YEAR / 1000,
        d=4,
    )
    model = JSBACH(config, env)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return model.A @ model.K.mean(axis=0), model.u


def rcm_pdf(row: pd.Series, model_name: str, parameters: xr.DataArray) -> tuple[np.ndarray, float]:
    """Normalized PDF for a 14C-corrected reduced-complexity model."""
    values = parameters.sel(
        lat=row["Latitude"], lon=row["Longitude"], method="pad"
    ).values
    config = SimpleNamespace(
        model=model_name,
        tau_fac={"CESM": 3.7, "IPSL": 14, "MRI": 13},
        rs_fac={"CESM": 0.34, "IPSL": 0.07, "MRI": 0.34},
        correct=True,
    )
    model = ReducedComplexModel(config, SimpleNamespace(params=values))
    return box_pdf(model.A, model.u)


def main() -> None:
    observations = read_output(REPO / "results/processed_balesdent_2018.csv")
    sites = representative_sites(observations)
    lognormal = lognormal_fits(observations)
    unusable = ~lognormal.loc[sites.index, "calibration_status"].isin(OK_STATUSES)
    if unusable.any():
        raise ValueError(f"lognormal fits of rows {list(sites.index[unusable])} are not usable")
    powerlaw = read_output(REPO / "results/03_calibrate_models/powerlaw_model_optimization_results.csv")
    clm_data, clm_config = load_clm()
    temperature, precipitation, jsbach_config = load_jsbach_drivers()
    rcm_parameters = {
        name: xr.open_dataset(REPO / f"results/process_he_2016/{name}_params.nc")[name]
        for name in RCM_LABELS
    }

    colors = {
        "Lognormal": "#D55E00",
        "Power law": "#0072B2",
        "CLM4.5": "#009E73",
        "JSBACH": "#CC79A7",
        RCM_LABELS["CESM"]: "#E69F00",
        RCM_LABELS["IPSL"]: "#56B4E9",
        RCM_LABELS["MRI"]: "#000000",
    }
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharex=True, sharey=True)
    linear_ymax = 0.0

    for ax, (index, site) in zip(axes, sites.iterrows()):
        ln_mean = float(lognormal.loc[index, "pred"])
        curves = {
            "Lognormal": (lognormal_pdf(ln_mean, float(lognormal.loc[index, "turnover"])), ln_mean),
            "Power law": powerlaw_pdf(powerlaw.loc[index]),
        }

        clm = CLM5(clm_config, clm_data.make_ldd(site["Latitude"], site["Longitude"]))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            clm_operator = clm.A @ clm.K_ts.mean(axis=0) - clm.V
        curves["CLM4.5"] = box_pdf(clm_operator, np.asarray(clm.I).mean(axis=0))
        jsbach_matrix, jsbach_inputs = jsbach_operator(site, temperature, precipitation, jsbach_config)
        curves["JSBACH"] = box_pdf(jsbach_matrix, jsbach_inputs)
        for name, label in RCM_LABELS.items():
            curves[label] = rcm_pdf(site, name, rcm_parameters[name])

        if not all(mean > 0 and np.isfinite(pdf).all() and np.any(pdf > 0) for pdf, mean in curves.values()):
            raise ValueError(f"Invalid age distribution for observation {index}")
        linear_ymax = max(linear_ymax, *(float(pdf.max()) for pdf, _ in curves.values()))

        for label, (pdf, mean_age) in curves.items():
            ax.plot(NORMALIZED_AGES, np.where(pdf > 0, pdf, np.nan), color=colors[label], lw=1.8,
                    ls="--" if label in RCM_LABELS.values() else "-",
                    label=f"{label} (mean={mean_age:,.0f} y)")

        ax.set_title(
            f"{int(site['quantile'] * 100)}th percentile\n"
            f"observed $F_{{new}}$={site['total_fnew']:.3f}\n"
            f"({site['Latitude']:.1f}°, {site['Longitude']:.1f}°)",
            fontsize=9.5,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-16, 1e4)
        ax.axvline(1, color="0.4", ls="--", lw=0.8, zorder=0)
        ax.grid(alpha=0.2, which="both")
        ax.legend(frameon=False, fontsize=5.7)

    axes[0].set_ylabel(r"density of normalized age")
    fig.supxlabel(r"normalized age, $a / \overline{a}_{model}$")
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    for ax in axes:
        ax.set_yscale("linear")
        ax.set_ylim(0, 1.05 * linear_ymax)
    fig.savefig(OUTPUT_LINEAR, dpi=300, bbox_inches="tight")

    for ax in axes:
        for line in ax.lines[:-1]:
            pdf = np.nan_to_num(line.get_ydata())
            cdf = cumulative_trapezoid(pdf, NORMALIZED_AGES, initial=0)
            line.set_ydata(cdf / cdf[-1])
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("CDF of normalized age")
    fig.savefig(OUTPUT_CDF, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        "Saved "
        f"{OUTPUT.relative_to(REPO)}, {OUTPUT_LINEAR.relative_to(REPO)}, "
        f"and {OUTPUT_CDF.relative_to(REPO)}"
    )


if __name__ == "__main__":
    main()
