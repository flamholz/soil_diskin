"""Fit 19 fixed GIG exponents, alpha=0.05, 0.10, ..., 0.95, and score Balesdent f_new.

Each record fits beta/epsilon to turnover and radiocarbon only. Scores use all
finite observation/prediction pairs, with equal weight per Balesdent record,
as in Figure 4. KGE uses correlation, mean ratio, and coefficient-of-variation
ratio (the repository's permetrics convention). They evaluate central stock
estimates; no uncertainty scenarios.
Selecting alpha using these scores makes this a model-selection comparison.

Run: .venv/bin/python notebooks/experimental/soft_cutoff_alpha_sweep.py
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
from permetrics.regression import RegressionMetric

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.soft_cutoff_powerlaw import RateQuadrature, fit_site, save_figure  # noqa: E402
from soil_diskin import constants  # noqa: E402
from soil_diskin.experimental.soft_cutoff import GIGPowerLawDisKin  # noqa: E402
from soil_diskin.radiocarbon_utils import AtmC14  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir  # noqa: E402
from soil_diskin.utils import file_digest  # noqa: E402


def fit_sweep_site(turnover, fm, alpha, quadrature):
    """Relax a limiting fast-cutoff bound near alpha=0, recording every expansion.

    At alpha=0, turnover depends logarithmically on beta; matching turnover and
    Fm can require beta many orders below the original 1e-12 year bound. The
    resident-rate quadrature still checks its integrated mass at every trial.
    """
    total_nfev, guess = 0, None
    for bound in [-12., -52., -92., -132., -172., -212., -250., -300.]:
        result = fit_site(turnover, fm, alpha, quadrature,
                          beta_lower_bound=bound, initial_guess=guess)
        total_nfev += result["nfev_total"]
        if np.log10(result["beta"]) - bound >= 1e-5:
            break
        guess = np.log10([result["beta"], result["epsilon"]])
    result["nfev_total"] = total_nfev
    return result


def score_alpha(frame):
    observed, predicted = frame[["total_fnew", "predicted_fnew"]].to_numpy().T
    finite = np.isfinite(observed) & np.isfinite(predicted)
    observed, predicted = observed[finite], predicted[finite]
    if len(observed) < 2:
        raise ValueError("At least two finite observation/prediction pairs required")
    return dict(N=len(observed), RMSE=float(np.sqrt(np.mean((predicted - observed)**2))),
                KGE=float(RegressionMetric(observed, predicted).kling_gupta_efficiency(force_finite=False)),
                calibrated_N=int(frame.calibrated.sum()), boundary_N=int(frame.at_bound.sum()),
                optimizer_success_N=int(frame.fit_success.sum()),
                max_relative_turnover_error=float(frame.relative_turnover_error.abs().max()),
                max_relative_14C_error=float(frame.relative_14C_error.abs().max()),
                max_quadrature_error=float(frame.radiocarbon_quadrature_error.max()))


def plot_metrics(metrics, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metric, color, minimize in zip(axes, ["RMSE", "KGE"], ["#287e9b", "#c87835"], [True, False]):
        ax.plot(metrics.alpha, metrics[metric], "o-", color=color, lw=2, ms=5)
        best = metrics.loc[metrics[metric].idxmin() if minimize else metrics[metric].idxmax()]
        ax.scatter([best.alpha], [best[metric]], marker="*", s=190, color="#333333", zorder=4,
                   label=rf"Best: $\alpha={best.alpha:.2f}$, {metric}={best[metric]:.4f}")
        ax.set(xlabel=r"Fixed exponent $\alpha$", ylabel=metric, xlim=(-.025, 1.025),
               xticks=np.linspace(0, 1, 6), title="Lower is better" if minimize else "Higher is better")
        ax.legend(frameon=False, fontsize=10, loc="best")
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Soft-cutoff power law: Balesdent comparison across alpha", fontsize=17, y=.97)
    fig.text(.5, .035, f"{int(metrics.N.iloc[0])} bulk records per alpha · Local fit: turnover + radiocarbon\n"
             "Scores compare predicted and observed new-carbon fractions; alpha selection uses these same observations.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, bottom=.23, top=.79, wspace=.28)
    save_figure(fig, output, "metrics_vs_alpha")


def main(output, n_alphas=19, alpha_min=.05, alpha_max=.95, limit=None, figure_dir=None,
         overwrite_figures=False):
    if n_alphas < 2 or not 0 <= alpha_min < alpha_max <= 1:
        raise ValueError("n-alphas must be at least two and 0 <= alpha-min < alpha-max <= 1")
    output = Path(output)
    require_empty_output(output)
    figures = run_figure_dir(output, figure_dir, overwrite_figures)
    sources = [ROOT / "results/all_sites_14C_turnover.csv",
               ROOT / "results/processed_balesdent_2018.csv", ROOT / "data/14C_atm_annot.csv",
               Path(__file__), ROOT / "notebooks/experimental/soft_cutoff_powerlaw.py",
               ROOT / "soil_diskin/continuum_models.py", ROOT / "soil_diskin/experimental/lognormal.py"]
    sites, observed = (read_output(p) for p in sources[:2])
    assert len(sites) == len(observed)
    np.testing.assert_allclose(sites[["Latitude", "Longitude", "Ctotal_0-100estim"]],
                               observed[["Latitude", "Longitude", "Ctotal_0-100estim"]])
    if limit is not None:
        sites, observed = sites.iloc[:limit].copy(), observed.iloc[:limit].copy()
    alphas = np.linspace(alpha_min, alpha_max, n_alphas)
    atmosphere = constants.C14_DATA.sort_values("years_before_2000")
    atmosphere = atmosphere[atmosphere.years_before_2000.ge(0)]
    atm = AtmC14(atmosphere.years_before_2000.to_numpy(), atmosphere.R_14C.to_numpy(),
                 atmosphere.R_14C.iloc[-1])
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(alphas=alphas.tolist(), n_records=len(sites), method=__doc__,
                    log10_beta_lower_bounds=[-12., -52., -92., -132., -172., -212., -250., -300.],
                    log10_beta_upper_bound=4., log10_epsilon_bounds=[-12., 0.],
                    log_rate_grid=[-34., 34., .01],
                    source_sha256={str(p.relative_to(ROOT)): file_digest(p) for p in sources})
    with run_record(output / "run.json", metadata):
        print("Preparing atmospheric responses...", flush=True)
        quadrature = RateQuadrature(atm)
        cached_fit = lru_cache(maxsize=None)(lambda turnover, fm, alpha: fit_sweep_site(turnover, fm, alpha, quadrature))
        rows, scores = [], []
        for alpha in alphas:
            current = []
            for record, site in sites.iterrows():
                result = cached_fit(float(site.turnover), float(site.fm), float(alpha)).copy()
                model = GIGPowerLawDisKin(result["beta"], result["epsilon"], alpha)
                observation = observed.loc[record]
                result.update(site_row=record, Latitude=site.Latitude, Longitude=site.Longitude,
                              Duration_labeling=observation.Duration_labeling, total_fnew=observation.total_fnew,
                              predicted_fnew=float(model.cdfA(observation.Duration_labeling)))
                current.append(result)
            rows.extend(current)
            scores.append(dict(alpha=alpha, **score_alpha(pd.DataFrame(current))))
            pd.DataFrame(rows).to_csv(output / "fits_and_predictions.csv", index=False)
            pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False)
            score = scores[-1]
            print(f"alpha={alpha:.2f}: RMSE={score['RMSE']:.6f}, KGE={score['KGE']:.6f}; "
                  f"calibrated={score['calibrated_N']}/{len(sites)}, boundaries={score['boundary_N']}", flush=True)
        metrics = pd.DataFrame(scores)
        figures.mkdir(parents=True, exist_ok=True)
        plot_metrics(metrics, figures)
        metadata.update(all_calibrated=bool(metrics.calibrated_N.eq(len(sites)).all()),
                        best_rmse_alpha=float(metrics.loc[metrics.RMSE.idxmin(), "alpha"]),
                        best_kge_alpha=float(metrics.loc[metrics.KGE.idxmax(), "alpha"]))
        print(f"Saved {len(alphas)} alpha fits and metrics to {output} and the figure to {figures}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/experimental/soft_cutoff_alpha_sweep_interior")
    parser.add_argument("--n-alphas", type=int, default=19)
    parser.add_argument("--alpha-min", type=float, default=.05)
    parser.add_argument("--alpha-max", type=float, default=.95)
    parser.add_argument("--limit", type=int)
    add_figure_arguments(parser)
    main(**vars(parser.parse_args()))
