"""Fit smooth-cutoff power laws to bulk turnover/Fm; evaluate Balesdent f_new.

Run from the repository root:
    .venv/bin/python notebooks/experimental/soft_cutoff_powerlaw.py

The two fixed alpha values match the existing generalized power-law runs.
Only beta (years) and epsilon (year^-1) are fitted. Observed f_new is evaluation
data, never an optimization target. The atmosphere and its constant oldest-age
tail match GeneralPowerLawDisKin, including the years-before-2000 convention.
"""

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import EXAMPLE_SITES, read_output, site_rows
from scipy.integrate import quad
from scipy.optimize import least_squares
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.fig3 import plot_panel  # noqa: E402
from soil_diskin import constants  # noqa: E402
from soil_diskin.experimental.soft_cutoff import GIGPowerLawDisKin  # noqa: E402
from soil_diskin.experimental.lognormal import inner_integral  # noqa: E402
from soil_diskin.radiocarbon_utils import AtmC14  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir  # noqa: E402
from soil_diskin.utils import file_digest  # noqa: E402

ALPHAS = (float(np.exp(-constants.GAMMA)), float(np.exp(-constants.GAMMA) / 2))
COLORS = ("#287e9b", "#c87835")
# Bounds on log10(beta), log10(epsilon). Any active boundary is reported.
LOWER = np.array([-12., -12.])
UPPER = np.array([4., 0.])
BASELINE_FILES = ("general_power_law_model_predictions.csv",
                  "general_power_law_model_predictions_alpha_half.csv")


class RateQuadrature:
    """Cache each rate class's exact piecewise-constant atmospheric response."""

    def __init__(self, atmosphere, step=.01):
        self.atmosphere = atmosphere
        self.log_rates = np.linspace(-34., 34., round(68 / step) + 1)
        self.rates = np.exp(self.log_rates)
        self.response = np.array([
            k * inner_integral(atmosphere, k + constants.LAMBDA_14C) for k in self.rates
        ])

    def fm(self, model):
        # Resident density in d ln(k) is p(k)/T, not k*p(k).
        density = model.rate_pdf(self.rates) / model.T
        mass = np.trapezoid(density, self.log_rates)
        if not np.isfinite(mass) or abs(mass - 1) > 1e-8:
            raise ArithmeticError(f"Unresolved resident-rate density: mass={mass}")
        return float(np.trapezoid(density * self.response, self.log_rates))

    def adaptive_fm(self, model):
        def integrand(u):
            k = np.exp(u)
            return (model.rate_pdf(k) / model.T * k
                    * inner_integral(self.atmosphere, k + constants.LAMBDA_14C))

        return quad(integrand, -34., 34., epsabs=2e-10, epsrel=2e-9, limit=200)[0]


def fit_site(turnover, fm, alpha, quadrature, *, beta_lower_bound=-12., initial_guess=None):
    """Multistart relative least squares, using only turnover and fraction modern."""
    if not np.isfinite([turnover, fm]).all() or min(turnover, fm) <= 0:
        raise ValueError("positive finite turnover and Fm required")

    def residuals(x):
        model = GIGPowerLawDisKin(*10.**x, alpha=alpha)
        return np.array([model.T / turnover - 1, quadrature.fm(model) / fm - 1])

    lower = np.array([beta_lower_bound, LOWER[1]])
    starts = [(-4., -3.), (-1., -3.), (1., -2.)]
    if initial_guess is not None:
        starts.insert(0, initial_guess)
    attempts = [least_squares(residuals, start, bounds=(lower, UPPER),
                              xtol=1e-11, ftol=1e-11, gtol=1e-11, max_nfev=250)
                for start in starts]
    fit = min(attempts, key=lambda item: np.sum(item.fun**2))
    beta, epsilon = 10.**fit.x
    model = GIGPowerLawDisKin(beta, epsilon, alpha)
    modeled_fm = quadrature.fm(model)
    checked_fm = quadrature.adaptive_fm(model)
    np.testing.assert_allclose(modeled_fm, checked_fm, atol=2e-8, rtol=0)
    residual = [model.T / turnover - 1, checked_fm / fm - 1]
    on_boundary = bool(np.any(np.minimum(fit.x - lower, UPPER - fit.x) < 1e-5))
    return dict(alpha=alpha, beta=beta, epsilon=epsilon, inverse_epsilon_years=1 / epsilon,
                turnover=turnover, fm=fm, modeled_T=model.T, modeled_14C=checked_fm,
                mean_age=model.A, objective_value=float(np.sum(np.square(residual))),
                relative_turnover_error=residual[0], relative_14C_error=residual[1],
                fit_success=bool(fit.success), fit_message=fit.message,
                calibrated=bool(fit.success and max(np.abs(residual)) < 1e-6 and not on_boundary),
                at_bound=on_boundary, log10_beta_lower_bound=beta_lower_bound,
                nfev_total=sum(item.nfev for item in attempts),
                radiocarbon_quadrature_error=abs(modeled_fm - checked_fm))


def save_figure(fig, output, name):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def make_comparison(predictions, baselines, figures):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey=True)
    metrics = []
    for col, (alpha, baseline, color) in enumerate(zip(ALPHAS, baselines, COLORS)):
        smooth = predictions[predictions.alpha.eq(alpha)]
        for row, (name, table) in enumerate([("Shifted cutoff", baseline), ("Soft cutoff", smooth)]):
            ax = axes[row, col]
            stats = plot_panel(ax, table, "total_fnew", "C_data_source",
                               rf"{name}: $\alpha={alpha:.3f}$", color)
            metrics.append(dict(model=name, alpha=alpha, **stats))
            ax.text(-.13, 1.04, "ABCD"[2 * row + col], transform=ax.transAxes,
                    fontsize=13, fontweight="bold")
            if col == 0:
                ax.set_ylabel("Predicted new-carbon fraction")
            ax.set_xlabel("Observed new-carbon fraction (Balesdent)")
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Power-law cutoff comparison", fontsize=20, y=.97)
    fig.text(.5, .035, "Bulk soil, 0–100 cm · Fit: turnover + radiocarbon · Evaluation: new-carbon fraction\n"
             "Bars propagate SoilGrids stock q05/q95 scenarios; they are not prediction confidence intervals.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.10, right=.97, bottom=.13, top=.89, hspace=.30, wspace=.18)
    save_figure(fig, figures, "balesdent_comparison")
    return pd.DataFrame(metrics)


def make_distributions(fits, sites, site_row, site_id, output, figures):
    central = fits[fits.scenario.eq("central")]
    # Covers the smooth slow/fast rolloffs of every fitted input distribution.
    lo = min(central.epsilon) / 100
    hi = 100 / min(central.beta)
    rates = np.geomspace(lo, hi, 3000)
    curves = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for alpha, color in zip(ALPHAS, COLORS):
        row = central[central.alpha.eq(alpha) & central.site_row.eq(site_row)].iloc[0]
        model = GIGPowerLawDisKin(row.beta, row.epsilon, alpha)
        pdf = model.rate_pdf(rates)
        per_decade = np.log(10) * rates * pdf
        label = rf"$\alpha={alpha:.3f}$; $\beta={row.beta:.3g}$ yr; $\epsilon={row.epsilon:.3g}$ yr$^{{-1}}$"
        for ax, values in zip(axes, (pdf, per_decade)):
            ax.plot(rates, values, color=color, lw=2.3, label=label)
        for k, p, q in zip(rates, pdf, per_decade):
            curves.append(dict(site_row=site_row, alpha=alpha, k_per_year=k,
                               input_rate_density=p, input_density_per_decade=q))
        np.testing.assert_allclose(np.trapezoid(per_decade, np.log10(rates)), 1., atol=2e-6)
    for ax, title, ylabel in zip(axes, ["Density per unit rate", "Density per log decade"],
                                [r"$p(k)$ (yr)", r"$\ln(10)\,k\,p(k)$"]):
        ax.set(xscale="log", xlim=(lo, hi), ylim=(0, None), title=title,
               xlabel=r"Decomposition rate $k$ (yr$^{-1}$)", ylabel=ylabel)
        ax.grid(alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    site = sites.iloc[site_row]
    fig.suptitle(f"Smooth input-rate distributions · site {site_id}", fontsize=19, y=.98)
    fig.text(.5, .87, f"{site.Latitude:.4f}°, {site.Longitude:.4f}° · "
             f"Turnover {site.turnover:.2f} yr · Fm {site.fm:.4f}", ha="center", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .04), fontsize=10, frameon=False)
    fig.text(.5, .015, "Input rates: S(t) = ∫ exp(−kt) p(k) dk. No hard minimum rate; both tails smoothly vanish.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, top=.76, bottom=.27, wspace=.28)
    save_figure(fig, figures, f"rate_distributions_site_{site_id}")
    pd.DataFrame(curves).to_csv(output / f"rate_distributions_site_{site_id}.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
    for ax, alpha, color in zip(axes, ALPHAS, COLORS):
        rows = central[central.alpha.eq(alpha)]
        for row in rows.itertuples():
            model = GIGPowerLawDisKin(row.beta, row.epsilon, alpha)
            ax.plot(rates, np.log(10) * rates * model.rate_pdf(rates), color=color, alpha=.15, lw=.8)
        ax.set(xscale="log", xlim=(lo, hi), ylim=(0, None),
               title=rf"$\alpha={alpha:.3f}$ · {len(rows)} records",
               xlabel=r"Decomposition rate $k$ (yr$^{-1}$)")
        ax.grid(alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"Input density per decade, $\ln(10)\,k\,p(k)$")
    fig.suptitle("Fitted rate distributions across all bulk records", fontsize=19, y=.97)
    fig.text(.5, .035, "Each curve is one record's normalized input distribution; repeated site observations may overlap.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, bottom=.18, top=.80, wspace=.20)
    save_figure(fig, figures, "rate_distributions_all_sites")


def main(output, site_id=EXAMPLE_SITES['single_site'][0], limit=None, figure_dir=None, overwrite_figures=False):
    output = Path(output)
    require_empty_output(output)
    figures = run_figure_dir(output, figure_dir, overwrite_figures)
    sources = [ROOT / "results/all_sites_14C_turnover.csv",
               ROOT / "results/processed_balesdent_2018.csv",
               ROOT / "data/14C_atm_annot.csv"]
    sources += [ROOT / "results/04_model_predictions" / filename for filename in BASELINE_FILES]
    sites, observed = (read_output(p) for p in sources[:2])
    baselines = [read_output(p) for p in sources[3:]]
    assert len(sites) == len(observed)
    np.testing.assert_allclose(sites[["Latitude", "Longitude"]], observed[["Latitude", "Longitude"]])
    for baseline in baselines:
        np.testing.assert_allclose(baseline[["Latitude", "Longitude", "Duration_labeling", "total_fnew"]],
                                   observed[["Latitude", "Longitude", "Duration_labeling", "total_fnew"]])
    site_row, = site_rows([site_id], sites)
    if limit is not None:
        sites, observed = sites.iloc[:limit].copy(), observed.iloc[:limit].copy()
        baselines = [frame.iloc[:limit].copy() for frame in baselines]
    if not 0 <= site_row < len(sites):
        raise ValueError("site-row must be a retained, zero-based row in the input table")
    atmosphere = constants.C14_DATA.sort_values("years_before_2000")
    atmosphere = atmosphere[atmosphere.years_before_2000.ge(0)]
    atm = AtmC14(atmosphere.years_before_2000.to_numpy(), atmosphere.R_14C.to_numpy(),
                 atmosphere.R_14C.iloc[-1])
    sources += [Path(__file__), ROOT / "soil_diskin/continuum_models.py",
                ROOT / "soil_diskin/experimental/lognormal.py", ROOT / "notebooks/fig3.py"]
    metadata = dict(alphas=ALPHAS, n_records=len(sites), method=__doc__,
                    log10_beta_epsilon_bounds=[LOWER.tolist(), UPPER.tolist()],
                    log_rate_grid=[-34., 34., .01], selected_site=site_id, selected_site_row=site_row,
                    source_sha256={str(p.relative_to(ROOT)): file_digest(p) for p in sources})
    output.mkdir(parents=True, exist_ok=True)
    with run_record(output / "run.json", metadata):
        print("Preparing exact atmospheric responses on the log-rate grid...", flush=True)
        quadrature = RateQuadrature(atm)
        cached_fit = lru_cache(maxsize=None)(lambda turnover, fm, alpha: fit_site(turnover, fm, alpha, quadrature))
        fits, predictions = [], []
        for alpha in ALPHAS:
            for record, site in tqdm(sites.iterrows(), total=len(sites), desc=f"alpha={alpha:.6f}"):
                prediction = dict(site_row=record, alpha=alpha, **observed.loc[record].to_dict())
                for scenario, column, suffix in [("central", "turnover", ""),
                                                  ("q05", "turnover_q05", "_05"),
                                                  ("q95", "turnover_q95", "_95")]:
                    prediction["predicted_fnew" + suffix] = np.nan
                    if not np.isfinite(site[column]):
                        continue
                    result = cached_fit(float(site[column]), float(site.fm), alpha).copy()
                    fits.append(dict(site_row=record, scenario=scenario, **result))
                    model = GIGPowerLawDisKin(result["beta"], result["epsilon"], alpha)
                    prediction["predicted_fnew" + suffix] = float(model.cdfA(prediction["Duration_labeling"]))
                predictions.append(prediction)
            pd.DataFrame(fits).to_csv(output / "fits.csv", index=False)
            pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
        fits, predictions = pd.DataFrame(fits), pd.DataFrame(predictions)
        figures.mkdir(parents=True, exist_ok=True)
        scores = make_comparison(predictions, baselines, figures)
        scores.to_csv(output / "metrics.csv", index=False)
        make_distributions(fits, sites, site_row, site_id, output, figures)
        summary = fits.groupby(["alpha", "scenario"]).agg(
            N=("calibrated", "size"), calibrated=("calibrated", "sum"),
            boundary_fits=("at_bound", "sum"), max_objective=("objective_value", "max"),
            max_quadrature_error=("radiocarbon_quadrature_error", "max"))
        summary.to_csv(output / "calibration_summary.csv")
        metadata["all_calibrated"] = bool(fits.calibrated.all())
        print(summary.to_string())
        print(scores[["model", "alpha", "N", "RMSE", "KGE"]].to_string(index=False))
        print(f"Saved fits, predictions and figures to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/experimental/soft_cutoff_powerlaw")
    add_figure_arguments(parser)
    parser.add_argument("--site", dest="site_id", default=EXAMPLE_SITES["single_site"][0],
                        help="the bulk record's site_id")
    parser.add_argument("--limit", type=int)
    main(**vars(parser.parse_args()))
