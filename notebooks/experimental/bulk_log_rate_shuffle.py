"""Refit all bulk turnover/Fm pairings, then evaluate a repeated shuffle null.

Run from the repo root with OPENBLAS_NUM_THREADS=1:
  .venv/bin/python notebooks/experimental/bulk_log_rate_shuffle.py

Turnover stays in its original row; Fm is permuted without replacement.
The lognormal fitter is reused unchanged. Hockey-stick fits pin turnover
analytically and solve for shape, resolving the annual atmospheric steps.
Each distinct pair is fitted once and reused exactly, without interpolation.
"""

import argparse
import hashlib
from importlib import import_module
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.special import gammaln, roots_legendre
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.plot_bulk_log_rate_moments import hockey_stick_log_moments  # noqa: E402
from soil_diskin import constants  # noqa: E402
from soil_diskin.experimental.lognormal import cached_radiocarbon  # noqa: E402
from soil_diskin.radiocarbon_utils import default_atmosphere, load_atm14c  # noqa: E402
from soil_diskin.run_output import require_empty_output, run_record  # noqa: E402
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir  # noqa: E402

fit_lognormal = import_module("soil_diskin.experimental.lognormal").fit_observation
SITES = ROOT / "results/all_sites_14C_turnover.csv"
OUTPUT = ROOT / "results/experimental/bulk_log_rate_shuffle"
MODELS = ["lognormal", "hockey_stick"]


def hockey_evaluator(order=4, interpolator=None):
    """Integrate S(age)*Fm_atm(age)*exp(-lambda*age)/T on atmospheric intervals.

    Annual discontinuities are explicit. Resolve the singular survival slope
    below age 1 on a geometric grid. The tail extends to 1 million years,
    where radioactive decay suppresses any omitted contribution below 1e-45
    for this experiment's turnover times. Extrapolation matches the original
    hockey-stick atmospheric interpolator, including its constant final tail.
    """
    interpolator = constants.INTERP_R_14C if interpolator is None else interpolator
    knots = default_atmosphere().ages  # the record's ages; only the positive ones are used
    positive = knots[knots > 0]
    edges = np.unique(np.r_[0., np.geomspace(1e-12, positive[0], 49), positive,
                            np.geomspace(positive[-1], 1e6, 101)])
    nodes, weights = roots_legendre(order)
    left, right = edges[:-1], edges[1:]
    age = (left[:, None]+right[:, None])/2 + (right-left)[:, None]*nodes/2
    weight = ((right-left)[:, None]*weights/2 * interpolator(age)
              * np.exp(-constants.LAMBDA_14C*age))
    log_age, weight = np.log(age.ravel()), weight.ravel()

    def evaluate(k0, alpha, turnover):
        survival = np.exp(-np.exp(alpha*(np.log(k0)+log_age)))
        return float(np.sum(weight*survival)/turnover)

    return evaluate


def fit_hockey_row(turnover, targets, evaluator):
    """Find every scanned shape root, choosing the broadest if there is a tie."""
    def predict(alpha):
        k0 = np.exp(gammaln(1+1/alpha)-np.log(turnover))
        return evaluator(k0, alpha, turnover)

    grid = np.linspace(.08, 1., 121)
    predictions = np.array([predict(a) for a in grid])
    rows = []
    for fm in targets:
        residual = predictions-fm
        brackets = np.flatnonzero(residual[:-1]*residual[1:] < 0)
        exact = grid[residual == 0].tolist()
        roots = exact + [brentq(lambda a: predict(a)-fm, grid[i], grid[i+1],
                                xtol=1e-12, rtol=1e-12) for i in brackets]
        if not roots:
            raise ValueError(f"No hockey-stick root for turnover={turnover}, Fm={fm}")
        alpha = min(roots)
        k0 = np.exp(gammaln(1+1/alpha)-np.log(turnover))
        mean, sd = hockey_stick_log_moments(k0, alpha)
        rows.append({"turnover": turnover, "fm": fm, "k0": k0, "alpha": alpha,
                     "mean_log_k": mean, "sd_log_k": sd, "root_count": len(roots),
                     "fm_residual": predict(alpha)-fm,
                     "turnover_relative_residual": np.exp(gammaln(1+1/alpha))/k0/turnover-1,
                     "calibration_status": "calibrated"})
    return rows


def fit_lognormal_row(turnover, targets, atm, evaluator):
    rows = []
    for fm in targets:
        fit = fit_lognormal(atm, evaluator, turnover, fm)
        rows.append({"turnover": turnover, "fm": fm,
                     "mean_log_k": fit.pop("mu"), "sd_log_k": fit.pop("sigma"), **fit})
    return rows


def statistics(mean, sd):
    """Statistics along the last dimension; slope is SD-on-mean, as plotted."""
    mean, sd = np.asarray(mean), np.asarray(sd)

    def correlation(x, y):
        x = x-x.mean(axis=-1, keepdims=True)
        y = y-y.mean(axis=-1, keepdims=True)
        cross = np.sum(x*y, axis=-1)
        return cross/np.sqrt(np.sum(x*x, axis=-1)*np.sum(y*y, axis=-1))

    dx = mean-mean.mean(axis=-1, keepdims=True)
    dy = sd-sd.mean(axis=-1, keepdims=True)
    slope = np.sum(dx*dy, axis=-1)/np.sum(dx*dx, axis=-1)
    return {"pearson_r": correlation(mean, sd),
            "spearman_rho": correlation(rankdata(mean, axis=-1), rankdata(sd, axis=-1)),
            "slope_sd_on_mean": slope,
            "intercept": sd.mean(axis=-1)-slope*mean.mean(axis=-1)}


def plot_results(original, example, null, summary, output):
    with plt.style.context(ROOT / "notebooks/style.mpl"):
        plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 13,
                             "xtick.labelsize": 10, "ytick.labelsize": 10,
                             "axes.titlepad": 10, "axes.labelpad": 7})
        fig, axes = plt.subplots(2, 3, figsize=(14.3, 9.2))
        for row, (model, title) in enumerate(zip(MODELS, ["Lognormal", "Hockey stick"])):
            ax = axes[row, 0]
            for frame, label, color in [(example, "First shuffle", "#287d9e"),
                                         (original, "Original pairs", "#d55e00")]:
                points = frame.loc[frame.model.eq(model)]
                ax.scatter(points.mean_log_k, points.sd_log_k, s=24, alpha=.65,
                           color=color, edgecolors="white", linewidths=.35, label=label)
            ax.set(title=f"{title}: refitted parameters", xlabel="Mean of ln(k)", ylabel="SD of ln(k)")
            ax.legend(frameon=False, fontsize=9, loc="lower right")
            for col, (metric, label) in enumerate([
                ("pearson_r", "Pearson correlation"),
                ("slope_sd_on_mean", "OLS slope: SD on mean"),
            ], 1):
                ax = axes[row, col]
                values = null.loc[null.model.eq(model), metric]
                actual = summary.loc[(summary.model == model) & (summary.metric == metric)].iloc[0]
                ax.hist(values, bins=30, color="#287d9e", alpha=.8, edgecolor="white", linewidth=.4)
                ax.axvline(actual.original_refit, color="#d55e00", lw=2,
                           label=f"Original: {actual.original_refit:.3f}")
                ax.set(title=f"{title}: {label.lower()}", xlabel=label, ylabel="Shuffles")
                ax.legend(frameon=False, fontsize=9, loc="upper left")
                ax.text(.03, .84, f"Shuffle 95% range:\n{actual.null_q025:.3f}–{actual.null_q975:.3f}",
                        transform=ax.transAxes, va="top", fontsize=10)
        for ax in axes.ravel():
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.12, lw=.6)
            ax.set_axisbelow(True)
        count = len(null.loc[null.model.eq(MODELS[0])])
        fig.suptitle("Does the log-rate correlation survive shuffled radiocarbon?", fontsize=18, y=.98)
        records = original.source_row.nunique()
        fig.text(.5, .93, f"{count:,} shuffles · {records} bulk records · Turnover fixed; Fm permuted without replacement",
                 ha="center", fontsize=11)
        fig.text(.5, .045, "Each distinct input pair is fully refitted; original and shuffled pairs use the same solver.\n"
                 "Record-level reference distributions preserve repeated records; they are not spatially independent significance tests.",
                 ha="center", fontsize=10, color="#444444")
        fig.subplots_adjust(left=.065, right=.98, bottom=.15, top=.85, wspace=.28, hspace=.38)
        for extension in ["png", "pdf", "svg"]:
            fig.savefig(output / f"shuffle_comparison.{extension}", dpi=220, bbox_inches="tight")
        plt.close(fig)


def main(output_dir=OUTPUT, n_permutations=1000, seed=20261019, n_jobs=4, pair_fit_cache=None, figure_dir=None,
         overwrite_figures=False):
    output = Path(output_dir)
    require_empty_output(output)
    figures = run_figure_dir(output, figure_dir, overwrite_figures)
    sites = read_output(SITES)
    assert np.isfinite(sites[["turnover", "fm"]]).all().all()
    assert sites[["turnover", "fm"]].gt(0).all().all()
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    if pair_fit_cache is not None:
        pair_fit_cache = Path(pair_fit_cache)
        pd.testing.assert_frame_equal(read_output(pair_fit_cache / "original_inputs.csv"), sites)
    turnovers, t_index = np.unique(sites.turnover, return_inverse=True)
    targets, f_index = np.unique(sites.fm, return_inverse=True)
    rng = np.random.default_rng(seed)
    donors = np.array([rng.permutation(len(sites)) for _ in range(n_permutations)])
    assert np.all(np.sort(donors, axis=1) == np.arange(len(sites)))
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "fm_donor_rows.npy", donors)
    sites.to_csv(output / "original_inputs.csv", index=False)
    sources = [SITES, ROOT / "data/14C_atm_annot.csv", Path(__file__),
               ROOT / "soil_diskin/experimental/lognormal.py"]
    metadata = {"seed": seed, "n_permutations": n_permutations, "n_records": len(sites),
                "n_locations": len(sites[["Latitude", "Longitude"]].drop_duplicates()),
                "n_unique_pairs_per_model": len(turnovers)*len(targets),
                "method": "Permute Fm across fixed turnover rows without replacement. Reuse exact refits of identical input pairs.",
                "lognormal_solver": "Unmodified 03b fit_observation; higher-sigma exact branch preference.",
                "hockey_solver": "Pin T analytically; scan 121 alpha values in [0.08,1], Brent-refine every crossing; broadest root if tied.",
                "hockey_integration": "4-point Gauss-Legendre per annual atmosphere interval; geometric sub-year and far-tail intervals.",
                "slope_orientation": "SD of ln(k) on mean of ln(k)",
                "pair_fit_cache": str(pair_fit_cache) if pair_fit_cache is not None else None,
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    with run_record(output / "run.json", metadata):
        atm = load_atm14c(str(ROOT / "data/14C_atm_annot.csv"))
        print("Preparing lognormal atmospheric response", flush=True)
        ln_evaluator = cached_radiocarbon(atm)
        h_evaluator = hockey_evaluator()
        h_fine = hockey_evaluator(order=8)
        # Check resolution at deliberately wider parameter combinations than the fitted range.
        integration_errors = []
        for turnover in [turnovers.min(), np.median(turnovers), turnovers.max()]:
            for alpha in [.08, .12, .2, .4, .7, 1.]:
                k0 = np.exp(gammaln(1+1/alpha))/turnover
                integration_errors.append(abs(h_evaluator(k0, alpha, turnover)-h_fine(k0, alpha, turnover)))
        metadata["hockey_max_fm_change_doubling_quadrature"] = max(integration_errors)
        assert max(integration_errors) < 1e-8
        originals, examples, nulls, summaries = [], [], [], []
        for model in MODELS:
            print(f"{model}: fitting {len(turnovers)*len(targets)} distinct pairs", flush=True)
            cached_path = pair_fit_cache / f"{model}_pair_fits.csv" if pair_fit_cache is not None else None
            if cached_path is not None and cached_path.exists():
                fits = read_output(cached_path)
                metadata[model+"_reused_pair_fits_sha256"] = hashlib.sha256(cached_path.read_bytes()).hexdigest()
                fits.to_csv(output / f"{model}_pair_fits.csv", index=False)
                print(f"{model}: reused completed pair fits from the interrupted run", flush=True)
            else:
                if model == "lognormal":
                    tasks = (delayed(fit_lognormal_row)(tau, targets, atm, ln_evaluator) for tau in turnovers)
                else:
                    tasks = (delayed(fit_hockey_row)(tau, targets, h_evaluator) for tau in turnovers)
                # Threads share the read-only response arrays and avoid serializing SciPy ufuncs.
                blocks = Parallel(n_jobs=n_jobs, prefer="threads", return_as="generator")(tasks)
                rows = []
                for i, block in enumerate(blocks, 1):
                    rows.extend(block)
                    if i % 20 == 0 or i == len(turnovers):
                        pd.DataFrame(rows).to_csv(output / f"{model}_pair_fits.csv", index=False)
                        print(f"{model}: {i}/{len(turnovers)} turnover batches fitted", flush=True)
                fits = pd.DataFrame(rows)
            assert len(fits) == len(turnovers)*len(targets)
            np.testing.assert_allclose(fits.turnover, np.repeat(turnovers, len(targets)), rtol=1e-14)
            np.testing.assert_allclose(fits.fm, np.tile(targets, len(turnovers)), rtol=1e-14)
            assert fits.calibration_status.eq("calibrated").all(), fits.calibration_status.value_counts()
            assert fits.fm_residual.abs().max() < 1e-9
            assert fits.turnover_relative_residual.abs().max() < 1e-9
            metadata[model+"_max_abs_fm_residual"] = float(fits.fm_residual.abs().max())
            metadata[model+"_max_abs_turnover_relative_residual"] = float(fits.turnover_relative_residual.abs().max())
            if model == "hockey_stick":
                metadata["hockey_root_counts"] = {str(k): int(v) for k, v in fits.root_count.value_counts().items()}
                metadata["hockey_alpha_range"] = [float(fits.alpha.min()), float(fits.alpha.max())]
                saved = read_output(ROOT / "results/03_calibrate_models/weibull_model_optimization_results.csv")
                old_mean, old_sd = hockey_stick_log_moments(saved.k, saved.alpha)
                old_fm = [h_evaluator(r.k, r.alpha, r.modeled_tau) for r in saved.itertuples()]
                metadata["hockey_saved_fm_max_difference_resolved_integral"] = float(np.max(np.abs(old_fm-saved.modeled_14C)))
            else:
                saved = read_output(ROOT / "results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv")
                old_mean, old_sd = saved.mu.to_numpy(), saved.sigma.to_numpy()
            mean_grid = fits.mean_log_k.to_numpy().reshape(len(turnovers), len(targets))
            sd_grid = fits.sd_log_k.to_numpy().reshape(len(turnovers), len(targets))
            original = sites[["Latitude", "Longitude", "turnover", "fm"]].copy()
            original.insert(0, "source_row", np.arange(len(sites)))
            original["model"] = model
            original["mean_log_k"] = mean_grid[t_index, f_index]
            original["sd_log_k"] = sd_grid[t_index, f_index]
            original["saved_mean_log_k"], original["saved_sd_log_k"] = old_mean, old_sd
            originals.append(original)
            mean = mean_grid[t_index[None, :], f_index[donors]]
            sd = sd_grid[t_index[None, :], f_index[donors]]
            null = pd.DataFrame(statistics(mean, sd))
            null.insert(0, "permutation", np.arange(n_permutations))
            null.insert(1, "model", model)
            nulls.append(null)
            example = pd.DataFrame({"source_row": np.arange(len(sites)), "model": model,
                                    "fm_donor_row": donors[0], "turnover": sites.turnover,
                                    "fm": sites.fm.to_numpy()[donors[0]],
                                    "mean_log_k": mean[0], "sd_log_k": sd[0]})
            examples.append(example)
            actual = statistics(original.mean_log_k, original.sd_log_k)
            old_stats = statistics(old_mean, old_sd)
            for metric, value in actual.items():
                distribution = null[metric]
                summaries.append({"model": model, "metric": metric, "original_saved": old_stats[metric],
                                  "original_refit": value, "null_mean": distribution.mean(),
                                  "null_median": distribution.median(), "null_sd": distribution.std(),
                                  "null_q025": distribution.quantile(.025), "null_q975": distribution.quantile(.975),
                                  "fraction_null_below_original": (distribution < value).mean(),
                                  "original_within_null_95pct": distribution.quantile(.025) <= value <= distribution.quantile(.975)})
            print(f"{model}: original r={actual['pearson_r']:.6f}; shuffle r range "
                  f"{null.pearson_r.quantile(.025):.6f}–{null.pearson_r.quantile(.975):.6f}", flush=True)
        original, example = pd.concat(originals, ignore_index=True), pd.concat(examples, ignore_index=True)
        null, summary = pd.concat(nulls, ignore_index=True), pd.DataFrame(summaries)
        original.to_csv(output / "original_refits.csv", index=False)
        example.to_csv(output / "first_shuffle_refits.csv", index=False)
        null.to_csv(output / "permutation_statistics.csv", index=False)
        summary.to_csv(output / "summary.csv", index=False)
        figures.mkdir(parents=True, exist_ok=True)
        plot_results(original, example, null, summary, figures)
        print(summary.to_string(index=False), flush=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--n-jobs", type=int, default=4)
    add_figure_arguments(parser)
    parser.add_argument("--pair-fit-cache", type=Path, help="Optional completed pair tables from a matching interrupted run.")
    main(**vars(parser.parse_args()))
