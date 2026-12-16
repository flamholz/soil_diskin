"""Plot modeled mean carbon ages against modeled radiocarbon age for every bulk record.

Run: .venv/bin/python -m notebooks.experimental.plot_age_vs_radiocarbon_age

Uses the project's physical decay constant: age_14C = -ln(Fm)/lambda_14C.
This is an apparent decay age, not a calibrated calendar age or the
conventional Libby age (-8033 ln(Fm)). Saved central fits are not refitted.
The lognormal and power-law scatter trends are fit separately as
A = a * exp(b * R), by ordinary least squares on ln(A), retaining all records.
CENTURY uses the repository's CLM4.5 implementation (class CLM5), with the
same annual-mean operator, inputs, pools, and layers as its F_new pipeline.
Its mean age is 1^T (-M)^-1 x_ss / sum(x_ss), where x_ss = (-M)^-1 I_bar.
For every parameter set, Fm is predicted from its age distribution, historical
atmospheric Fm, and radioactive decay; observed Fm is retained only in the CSV.
The exponent-1 power law, lognormal, and hockey stick reuse their calibration
evaluators. The two generalized power laws integrate the atmospheric intervals
analytically to avoid adaptive-quadrature roundoff at atmospheric jumps.
Their final atmospheric tail matches the calibration interpolator. CENTURY integrates
the piecewise-constant atmospheric history (with the lognormal constant tail)
analytically over each interval using its annual-mean compartmental operator.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.special import gammaincc, gammaln
from scipy.stats import linregress

from notebooks.experimental.plot_bulk_log_rate_moments import load_moments
from notebooks.experimental.clm45_sasu_spinup import build_config_and_data
from soil_diskin.age_dist_utils import _expm_bilinear, calc_age_dist_cdf
from soil_diskin.compartmental_models import CLM5
from soil_diskin.constants import GAMMA, LAMBDA_14C
from soil_diskin.continuum_models import (
    GeneralPowerLawDisKin, LognormalDisKin, PowerLawDisKin, WeibullDisKin,
)
from soil_diskin.radiocarbon_utils import load_atm14c

ROOT = Path(__file__).resolve().parents[2]
STEM = ROOT / "figures/experimental/age_vs_radiocarbon_age"
MODELS = [
    ("lognormal", "Lognormal", "#247A91"),
    ("powerlaw_alpha1", r"Power law ($\alpha=1$)", "#4254A2"),
    ("powerlaw_alpha_exp_gamma", r"Power law ($\alpha=e^{-\gamma_E}$)", "#A34898"),
    ("powerlaw_alpha_exp_gamma_half", r"Power law ($\alpha=e^{-\gamma_E}/2$)", "#BD8B20"),
    ("hockey_stick", "Hockey stick", "#BA6236"),
    ("century_clm45", "CENTURY (CLM4.5)", "#53864C"),
]
GENERAL_POWERLAWS = {
    "powerlaw_alpha_exp_gamma": ("general_powerlaw_model_optimization_results.csv", np.exp(-GAMMA)),
    "powerlaw_alpha_exp_gamma_half": ("general_powerlaw_model_optimization_results_alpha_half.csv", np.exp(-GAMMA)/2),
}


def load_general_powerlaws(sites):
    """Align both saved generalized power-law fits with the same input rows, one fit per row."""
    tables = []
    for name, (filename, exponent) in GENERAL_POWERLAWS.items():
        fits = read_output(ROOT / "results/03_calibrate_models" / filename)
        assert len(fits) == len(sites), f"{filename}: {len(fits)} fits for {len(sites)} records"
        assert fits.params_valid.eq(True).all() and fits.fit_success.eq(True).all()
        np.testing.assert_allclose(fits[["fm", "turnover"]],
                                   sites[["observed_fm", "turnover"]], rtol=1e-12)
        np.testing.assert_allclose(fits.beta, exponent, rtol=1e-12)
        table = sites[["site_row", "Latitude", "Longitude", "observed_fm", "turnover"]].copy()
        table["model"] = name
        table[["t_min", "t_max", "beta"]] = fits[["t_min", "t_max", "beta"]].to_numpy()
        table["mean_age_years"] = [
            GeneralPowerLawDisKin(row.t_min, row.t_max, alpha=row.beta).A
            for row in fits.itertuples()
        ]
        assert np.isfinite(table.mean_age_years).all() and table.mean_age_years.gt(0).all()
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def general_powerlaw_fm(model, atmosphere):
    """Exact atmospheric-interval integral for the saved exponents 0 < beta < 1.

    The tail of exp(-lambda*a) p_A(a) is proportional to
    Gamma(1-beta, c*(t_min+a)), with c = lambda + 1/t_max.
    Atmospheric Fm after the final knot is the last value, as in calibration.
    """
    assert model.params_valid() and 0 < model.alpha < 1
    c = LAMBDA_14C + 1 / model.t_max
    scale = np.exp(model.alpha * np.log(model.t_min) - np.log(model.T)
                   + c * model.t_min + (model.alpha - 1) * np.log(c)
                   + gammaln(1 - model.alpha))
    tail = scale * gammaincc(1 - model.alpha, c * (model.t_min + atmosphere.ages))
    return float(np.sum(atmosphere.fm[:-1] * (tail[:-1] - tail[1:]))
                 + atmosphere.fm[-1] * tail[-1])


def compartmental_fm(operator, input_mean, atmosphere):
    """Integrate F_atm(a) exp(-lambda*a) p_A(a) over atmospheric intervals.

    H(a) = 1^T exp((M-lambda*Id)*a) (lambda*Id-M)^-1 u / sum(x_ss)
    is the tail integral of the decayed age density. Each constant-atmosphere
    interval contributes F_atm * (H(left)-H(right)); the final tail is exact.
    """
    stock_total = np.linalg.solve(-operator, input_mean).sum()
    decayed_operator = operator - LAMBDA_14C * np.eye(len(operator))
    decayed_stock = np.linalg.solve(-decayed_operator, input_mean) / stock_total
    tail = _expm_bilinear(decayed_operator, np.ones(len(operator)),
                         decayed_stock, atmosphere.ages)
    return float(np.sum(atmosphere.fm[:-1] * (tail[:-1] - tail[1:]))
                 + atmosphere.tail_fm * tail[-1])


def continuum_predictions(data, atmosphere):
    """Recompute Fm and verify mean ages from each saved central parameter set."""
    data = data.copy()
    for row in data.itertuples():
        if row.model == "lognormal":
            model = LognormalDisKin(mu=row.mu, sigma=row.sigma,
                                        atm=atmosphere)
        elif row.model == "powerlaw_alpha1":
            model = PowerLawDisKin(row.t_min, row.t_max)
        elif row.model in GENERAL_POWERLAWS:
            model = GeneralPowerLawDisKin(row.t_min, row.t_max, alpha=row.beta)
        else:
            assert row.model == "hockey_stick"
            model = WeibullDisKin(row.k, row.alpha)
        np.testing.assert_allclose(model.A, row.mean_age_years, rtol=1e-12)
        data.loc[row.Index, "modeled_fm"] = (
            general_powerlaw_fm(model, atmosphere) if row.model in GENERAL_POWERLAWS
            else model.calc_radiocarbon_ratio_ss()[0]
        )
    return data


def century_predictions(sites, atmosphere):
    """Compute steady-state ages/Fm and verify existing CLM4.5 predictions."""
    inputs = read_output(ROOT / "results/processed_balesdent_2018.csv")
    np.testing.assert_allclose(inputs[["Latitude", "Longitude"]],
                               sites[["Latitude", "Longitude"]], rtol=1e-12)
    config, global_data = build_config_and_data()
    ages, fm, fnew = [], [], []
    for row in inputs.itertuples():
        model = CLM5(config, global_data.make_ldd(row.Latitude, row.Longitude))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            operator = model.A @ model.K_ts.mean(axis=0) - model.V
            input_mean = np.asarray(model.I).mean(axis=0)
            stock = np.linalg.solve(-operator, input_mean)
            first_moment = np.linalg.solve(-operator, stock)
            assert np.isfinite(stock).all() and stock.min() >= 0 and stock.sum() > 0
            np.testing.assert_allclose(operator @ stock, -input_mean, atol=1e-8)
            ages.append(first_moment.sum() / stock.sum())
            fm.append(compartmental_fm(operator, input_mean, atmosphere))
            fnew.append(calc_age_dist_cdf(operator, input_mean, row.Duration_labeling).item())
    ages = np.asarray(ages)
    assert np.isfinite(ages).all() and (ages > 0).all()
    saved_fnew = np.loadtxt(ROOT / "results/04_model_predictions/CLM45_fnew.csv")
    np.testing.assert_allclose(fnew, saved_fnew, rtol=1e-10, atol=1e-12)
    print(f"CENTURY: {len(ages)} ages, {ages.min():.1f}–{ages.max():.1f} years; "
          "all F_new values match the saved CLM4.5 predictions.")
    return ages, np.asarray(fm)


def main():
    # Reuse the existing loader's checks of fit/input alignment and valid ages.
    data = load_moments()[[
        "site_row", "model", "Latitude", "Longitude", "fm", "turnover",
        "mean_age_years", "mu", "sigma", "t_min", "t_max", "k", "alpha",
    ]].rename(columns={"fm": "observed_fm"})
    extra_powerlaws = load_general_powerlaws(data.loc[data.model.eq("lognormal")])
    data = pd.concat([data, extra_powerlaws], ignore_index=True)
    atmosphere = load_atm14c(ROOT / "data/14C_atm_annot.csv")
    data = continuum_predictions(data, atmosphere)
    century = data.loc[data.model.eq("lognormal")].copy()
    century["model"] = "century_clm45"
    century[["mu", "sigma", "t_min", "t_max", "k", "alpha", "beta"]] = np.nan
    century["mean_age_years"], century["modeled_fm"] = century_predictions(century, atmosphere)
    data = pd.concat([data, century], ignore_index=True)
    n_records = len(century)
    assert data.groupby("model").size().eq(n_records).all()
    assert np.isfinite(data.modeled_fm).all() and data.modeled_fm.gt(0).all()
    data["radiocarbon_age_years"] = -np.log(data.modeled_fm) / LAMBDA_14C
    np.testing.assert_allclose(
        np.exp(-LAMBDA_14C * data.radiocarbon_age_years), data.modeled_fm
    )

    plt.style.use(ROOT / "notebooks/style.mpl")
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 12, "axes.labelpad": 9,
        "axes.titlesize": 14, "axes.titlepad": 13,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10,
    })
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 7.3), sharex=True, sharey=True,
                             width_ratios=[1.55, 1, 1])
    xmin = min(0, data.radiocarbon_age_years.min()) - 150
    xmax = data.radiocarbon_age_years.max() + 200
    ymin = 10 ** np.floor(np.log10(data.mean_age_years.min()))
    ymax = 10 ** np.ceil(np.log10(data.mean_age_years.max()))
    fit_summary = []
    equations = []
    data["fitted_mean_age_years"] = np.nan
    for model, title, color in MODELS:
        ax = axes[{"hockey_stick": 1, "century_clm45": 2}.get(model, 0)]
        group = data.loc[data.model.eq(model)]
        points = ax.scatter(
            group.radiocarbon_age_years, group.mean_age_years,
            s=36, color=color, alpha=.7, edgecolors="white", linewidths=.5,
            marker={"powerlaw_alpha1": "^", "powerlaw_alpha_exp_gamma": "s",
                    "powerlaw_alpha_exp_gamma_half": "D"}.get(model, "o"),
            label=title, zorder=3,
        )
        assert len(points.get_offsets()) == n_records
        if model == "lognormal" or model.startswith("powerlaw_"):
            r = group.radiocarbon_age_years.to_numpy()
            log_age = np.log(group.mean_age_years.to_numpy())
            fit = linregress(r, log_age)
            a, b = np.exp(fit.intercept), fit.slope
            fitted_log_age = fit.intercept + b * r
            assert np.isfinite(fitted_log_age).all()
            np.testing.assert_allclose((log_age - fitted_log_age).mean(), 0, atol=1e-12)
            r_squared = 1 - np.sum((log_age - fitted_log_age)**2) / np.sum(
                (log_age - log_age.mean())**2
            )
            np.testing.assert_allclose(r_squared, fit.rvalue**2)
            grid = np.linspace(r.min(), r.max(), 300)
            ax.plot(grid, a * np.exp(b * grid), color=color, lw=2.2, zorder=4,
                    ls={"powerlaw_alpha_exp_gamma": "--",
                        "powerlaw_alpha_exp_gamma_half": ":"}.get(model, "-"))
            data.loc[group.index, "fitted_mean_age_years"] = np.exp(fitted_log_age)
            fit_summary.append({
                "model": model, "n_records": len(group), "a_years": a,
                "b_per_year": b, "r_squared_log_age": r_squared,
                "method": "OLS: ln(mean_age_years) = ln(a) + b * radiocarbon_age_years",
            })
            equations.append((color, title + rf": $A = {a:,.0f}\,e^{{{b:.7f}\,R}}$"
                              + rf"     $R^2_{{\ln A}} = {r_squared:.3f}$"))

    ymax = max(ymax, 1.15 * data.fitted_mean_age_years.max())
    for ax, title in zip(axes, ["Lognormal and power laws", "Hockey stick", "CENTURY (CLM4.5)"]):
        equal_ages = np.geomspace(ymin, xmax, 200)
        ax.plot(equal_ages, equal_ages, "--", color="#7A7A7A",
                lw=1.3, label="Equal ages (1:1)", zorder=2)
        ax.axvline(0, color="#B0B0B0", lw=.8, zorder=1)
        ax.set(title=title, yscale="log", xlim=(xmin, xmax), ylim=(ymin, ymax))
        ax.set_xticks([-500, 0, 1000, 2000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.grid(which="major", color="#E4E7EB", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Modeled mean carbon age (years; log scale)")
    axes[0].legend(loc="upper left", frameon=False)
    axes[2].text(.04, .95, "Annual-mean steady state\nFm calculated from model parameters",
                 transform=axes[2].transAxes, va="top", fontsize=10, color="#555555")
    fig.suptitle("Modeled mean carbon age versus modeled radiocarbon age", fontsize=19, y=.97)
    n_locations = len(data[["Latitude", "Longitude"]].drop_duplicates())
    fig.text(.5, .90, f"{n_records} bulk records · {n_locations} locations · "
             "Shared axes", ha="center", color="#555555")
    fig.supxlabel("Modeled apparent radiocarbon age (years)", y=.265, fontsize=12)
    fig.text(.5, .215, "Separate exponential fits by least squares on ln(age); "
             "A and R in years; power-law exponents 1, 0.561, and 0.281",
             ha="center", fontsize=10, color="#555555")
    for (x, y), (color, equation) in zip([(.27, .16), (.27, .11), (.75, .16), (.75, .11)], equations):
        fig.text(x, y, equation, ha="center", fontsize=11, color=color)
    fig.text(.5, .06, r"Radiocarbon age = $-8267\,\ln(F_{m,\mathrm{model}})$; "
             "model Fm includes atmospheric history and radioactive decay.",
             ha="center", fontsize=10, color="#555555")
    fig.text(.5, .027, f"All {n_records} parameter sets retained per model; repeated values overlap. "
             "Negative radiocarbon ages are retained.",
             ha="center", fontsize=10, color="#555555")
    fig.subplots_adjust(left=.065, right=.985, top=.79, bottom=.35, wspace=.12)
    STEM.parent.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(STEM.with_suffix(f".{extension}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(STEM.with_suffix(".csv"), index=False)
    pd.DataFrame(fit_summary).to_csv(STEM.with_name(STEM.name + "_fits.csv"), index=False)
    print(pd.DataFrame(fit_summary).to_string(index=False))
    print(data.groupby("model")[["modeled_fm", "radiocarbon_age_years"]].agg(["min", "max"]))
    print(f"Saved {STEM}.[png,pdf,svg,csv] and _fits.csv; {n_records} records per model.")


if __name__ == "__main__":
    main()
