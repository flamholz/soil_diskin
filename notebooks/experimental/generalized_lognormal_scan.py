"""Scan 20 symmetric generalized-normal shapes for input ln(k): beta=1.2,...,5.

Fit location and scale from turnover and radiocarbon, then score Balesdent f_new.
Turnover determines mu exactly at a trial scale; scan/bracket all detected Fm
roots and prefer the largest scale, as in the existing lognormal calibration.
beta=2 is the ordinary lognormal (sigma=scale/sqrt(2)). beta>1 guarantees finite
turnover at any scale; beta<1 has infinite turnover without a separate cutoff.

Run: .venv/bin/python notebooks/experimental/generalized_lognormal_scan.py
Uses the pipeline atmosphere, with main's constant tail (the last record value). The saved
lognormal fits used the mean of the last 50,000 rows instead, so beta=2 matches them only after a refit.
KGE uses the repository's correlation/mean-ratio/CV-ratio convention.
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
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.soft_cutoff_alpha_sweep import score_alpha  # noqa: E402
from notebooks.experimental.soft_cutoff_powerlaw import RateQuadrature, save_figure  # noqa: E402
from notebooks.fig3 import plot_panel  # noqa: E402
from soil_diskin.constants import LAMBDA_14C  # noqa: E402
from soil_diskin.experimental.generalized_lognormal import GeneralizedLognormalDisKin  # noqa: E402
from soil_diskin.experimental.lognormal import inner_integral  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir  # noqa: E402
from soil_diskin.utils import file_digest  # noqa: E402

SCALE_GRID = np.geomspace(.01, 32., 65)


class AtmosphericResponse:
    """Interpolate the exact per-rate atmospheric integral; verify final fits exactly."""

    def __init__(self, atmosphere):
        grid = RateQuadrature(atmosphere)
        self.interpolate = PchipInterpolator(grid.log_rates, grid.response)
        self.atmosphere = atmosphere
        self.slow_coefficient = inner_integral(atmosphere, LAMBDA_14C)
        self.fast_limit = float(atmosphere.fm[0])

    def __call__(self, log_rates):
        log_rates = np.asarray(log_rates)
        values = self.interpolate(np.clip(log_rates, -34, 34))
        return np.where(log_rates < -34, np.exp(np.clip(log_rates, -745, -34))*self.slow_coefficient,
                        np.where(log_rates > 34, self.fast_limit, values))

    def exact(self, log_rate):
        if log_rate < -34:
            return np.exp(max(log_rate, -745))*self.slow_coefficient
        if log_rate > 34:
            return self.fast_limit
        k = np.exp(log_rate)
        return k*inner_integral(self.atmosphere, k+LAMBDA_14C)

    def fm(self, model):
        return float(model.resident_weights @ self(model.log_rates))


def fit_site(turnover, fm, beta, response):
    if not np.isfinite([turnover, fm, beta]).all() or min(turnover, fm) <= 0 or beta <= 1:
        raise ValueError("positive finite turnover/Fm and beta>1 required")

    def residual(scale, n=192):
        return response.fm(GeneralizedLognormalDisKin.from_turnover(turnover, scale, beta, n=n)) - fm

    values = [residual(scale) for scale in SCALE_GRID]
    brackets = [(lo, hi) for lo, hi, a, b in zip(SCALE_GRID[:-1], SCALE_GRID[1:], values[:-1], values[1:])
                if a*b <= 0]
    roots = [brentq(residual, lo, hi, xtol=2e-11) for lo, hi in brackets]
    if roots:
        scale = max(roots)
        bracket = brackets[int(np.argmax(roots))]
        success = True
    else:
        best = int(np.argmin(np.abs(values)))
        bracket = (SCALE_GRID[max(0, best-1)], SCALE_GRID[min(len(SCALE_GRID)-1, best+1)])
        result = minimize_scalar(lambda a: residual(a)**2, bounds=bracket, method="bounded")
        scale, success = result.x, result.success

    for n in (192, 384, 768):
        if roots and n > 192:
            scale = brentq(lambda a: residual(a, n=n), *bracket, xtol=2e-11)
        model = GeneralizedLognormalDisKin.from_turnover(turnover, scale, beta, n=n)
        mass = model.adaptive_resident_expectation(lambda x: 1.)
        checked_fm = model.adaptive_resident_expectation(response.exact) / mass
        error = max(abs(response.fm(model)-checked_fm), abs(mass-1))
        if error < 2e-7:
            break
    if error >= 2e-7:
        raise ArithmeticError(f"Unresolved quadrature at beta={beta}, scale={scale}: {error}")
    at_bound = bool(scale < SCALE_GRID[0]*(1+1e-5) or scale > SCALE_GRID[-1]*(1-1e-5))
    modeled_T = model.T*mass
    turnover_error, fm_error = modeled_T/turnover-1, checked_fm/fm-1
    return dict(beta=beta, mu=model.mu, scale=scale, sigma_log_k=model.sigma_log_k,
                turnover=turnover, fm=fm, modeled_T=modeled_T, modeled_14C=checked_fm,
                log_mean_age=model.log_A, objective_value=turnover_error**2+fm_error**2,
                relative_turnover_error=turnover_error, relative_14C_error=fm_error,
                fit_success=bool(success), calibrated=bool(success and not at_bound
                    and max(abs(turnover_error), abs(fm_error)) < 1e-6),
                at_bound=at_bound, n_roots=len(roots), quadrature_order=n,
                radiocarbon_quadrature_error=abs(response.fm(model)-checked_fm),
                normalization_error=abs(mass-1))


def make_plots(metrics, predictions, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    for ax, metric, color in zip(axes, ["RMSE", "KGE"], ["#287e9b", "#c87835"]):
        best = metrics.loc[metrics[metric].idxmin() if metric == "RMSE" else metrics[metric].idxmax()]
        ax.plot(metrics.beta, metrics[metric], "o-", color=color, ms=5)
        ax.axvline(2, color="#888888", ls="--", lw=1, label=r"$\beta=2$: ordinary lognormal")
        ax.scatter([best.beta], [best[metric]], marker="*", color="#222222", s=170, zorder=4,
                   label=rf"Best: $\beta={best.beta:.1f}$, {metric}={best[metric]:.4f}")
        ax.set(xlabel=r"Log-rate shape $\beta$", ylabel=metric,
               title="Lower is better" if metric == "RMSE" else "Higher is better")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Generalized lognormal: Balesdent comparison", fontsize=18, y=.97)
    fig.text(.5, .035, f"{int(metrics.N.iloc[0])} bulk records per shape · Fit: turnover + radiocarbon\n"
             "Heavier log-rate tails below β=2; lighter tails above β=2. Shape selection uses these Balesdent observations.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, bottom=.24, top=.80, wspace=.28)
    save_figure(fig, output, "metrics_vs_beta")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.9))
    for ax, metric, color in zip(axes, ["RMSE", "KGE"], ["#287e9b", "#c87835"]):
        best = metrics.loc[metrics[metric].idxmin() if metric == "RMSE" else metrics[metric].idxmax()]
        frame = predictions[np.isclose(predictions.beta, best.beta)].copy()
        frame["predicted_fnew_05"] = frame["predicted_fnew_95"] = np.nan
        stats = plot_panel(ax, frame, "total_fnew", "C_data_source",
                          rf"Best {metric}: $\beta={best.beta:.1f}$", color)
        ax.texts[0].set_text(f"N = {stats['N']}\nRMSE = {stats['RMSE']:.4f}\nKGE = {stats['KGE']:.4f}")
        ax.set_ylabel(r"Predicted F$_{new}$")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Generalized lognormal: best scanned shapes", fontsize=18, y=.97)
    fig.text(.5, .045, "Bulk soil, 0–100 cm · Central stock estimates\n"
             "Local parameters fit turnover and radiocarbon; shapes selected on the shown Balesdent observations.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, top=.83, bottom=.20, wspace=.24)
    save_figure(fig, output, "best_shape_scatter")


def main(output, beta_min=1.2, beta_max=5., n_betas=20, limit=None, figure_dir=None,
         overwrite_figures=False):
    if not 1 < beta_min < beta_max or n_betas < 2:
        raise ValueError("1 < beta-min < beta-max and n-betas>=2 required")
    output = Path(output)
    require_empty_output(output)
    figures = run_figure_dir(output, figure_dir, overwrite_figures)
    sources = [ROOT / "results/all_sites_14C_turnover.csv", ROOT / "results/processed_balesdent_2018.csv",
               ROOT / "data/14C_atm_annot.csv", Path(__file__), ROOT / "soil_diskin/experimental/generalized_lognormal.py",
               ROOT / "soil_diskin/experimental/lognormal.py", ROOT / "soil_diskin/radiocarbon_utils.py",
               ROOT / "notebooks/experimental/soft_cutoff_alpha_sweep.py",
               ROOT / "notebooks/experimental/soft_cutoff_powerlaw.py"]
    sites, observed = (read_output(p) for p in sources[:2])
    assert len(sites) == len(observed)
    np.testing.assert_allclose(sites[["Latitude", "Longitude", "Ctotal_0-100estim"]],
                               observed[["Latitude", "Longitude", "Ctotal_0-100estim"]])
    if limit is not None:
        sites, observed = sites.iloc[:limit].copy(), observed.iloc[:limit].copy()
    betas = np.linspace(beta_min, beta_max, n_betas)
    metadata = dict(betas=betas.tolist(), n_records=len(sites), method=__doc__,
                    scale_grid=SCALE_GRID.tolist(), preferred_root="largest scale",
                    atmosphere="load_atm14c: constant tail_fm tail (the last record value; the saved fits used mean_R)",
                    source_sha256={str(p.relative_to(ROOT)): file_digest(p) for p in sources})
    output.mkdir(parents=True, exist_ok=True)
    with run_record(output / "run.json", metadata):
        print("Preparing atmospheric rate responses...", flush=True)
        response = AtmosphericResponse(load_atm14c(str(sources[2])))
        cached_fit = lru_cache(maxsize=None)(lambda turnover, fm, beta: fit_site(turnover, fm, beta, response))
        rows, scores = [], []
        for beta in betas:
            current = []
            for record, site in sites.iterrows():
                result = cached_fit(float(site.turnover), float(site.fm), float(beta)).copy()
                model = GeneralizedLognormalDisKin(result["mu"], result["scale"], beta, n=result["quadrature_order"])
                observation = observed.loc[record]
                predicted = float(model.cdfA(observation.Duration_labeling))
                checked = model.adaptive_resident_expectation(lambda x: -np.expm1(
                    -np.exp(np.clip(np.log(observation.Duration_labeling)+x, -745, 709))))
                np.testing.assert_allclose(predicted, checked, atol=2e-7, rtol=0)
                result.update(site_row=record, Latitude=site.Latitude, Longitude=site.Longitude,
                              Duration_labeling=observation.Duration_labeling, total_fnew=observation.total_fnew,
                              C_data_source=observation.C_data_source, predicted_fnew=predicted,
                              fnew_quadrature_error=abs(predicted-checked))
                current.append(result)
            rows.extend(current)
            scores.append(dict(beta=beta, **score_alpha(pd.DataFrame(current))))
            pd.DataFrame(rows).to_csv(output / "fits_and_predictions.csv", index=False)
            pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False)
            score = scores[-1]
            print(f"beta={beta:.2f}: RMSE={score['RMSE']:.6f}, KGE={score['KGE']:.6f}; "
                  f"calibrated={score['calibrated_N']}/{len(sites)}, boundaries={score['boundary_N']}", flush=True)
        fits, metrics = pd.DataFrame(rows), pd.DataFrame(scores)
        figures.mkdir(parents=True, exist_ok=True)
        make_plots(metrics, fits, figures)
        metadata.update(all_calibrated=bool(fits.calibrated.all()),
                        best_rmse_beta=float(metrics.loc[metrics.RMSE.idxmin(), "beta"]),
                        best_kge_beta=float(metrics.loc[metrics.KGE.idxmax(), "beta"]))
        print(f"Saved fits, scores and plots to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/experimental/generalized_lognormal_scan")
    add_figure_arguments(parser)
    parser.add_argument("--beta-min", type=float, default=1.2)
    parser.add_argument("--beta-max", type=float, default=5.)
    parser.add_argument("--n-betas", type=int, default=20)
    parser.add_argument("--limit", type=int)
    main(**vars(parser.parse_args()))
