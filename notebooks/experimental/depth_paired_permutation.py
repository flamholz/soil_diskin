"""Apply Dan Rothman's paired-permutation null to depth-resolved f_new.

Run from the repo root with
    .venv/bin/python -m notebooks.experimental.depth_paired_permutation

Inputs are the saved 5 km MODIS central fits (NPP multiplier 1) produced by
notebooks.experimental.npp_scaling_sensitivity. Each interval has equal weight. Reassign
whole fitted pairs without replacement, retaining the recipient's labeling
duration and observed fraction. The pooled test allows any layer to donate;
the within-profile test only exchanges layers of the same calibration profile.
Run the pooled test on the original bulk records as a replication control.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import pearsonr, rankdata

from notebooks.experimental.plot_depth_paired_permutation import (
    save_all_comparisons, save_comparison, save_normalized_time_comparison,
)
from notebooks.experimental.plot_depth_paired_permutation_stats import save_stats_table
from notebooks.experimental.plot_fnew_rank_comparison import save_fnew_comparison
from notebooks.experimental.kinetics_plot import ROOT
from notebooks.experimental.plot_lognormal_age_collapse import standardized_age_cdf
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.experimental.pipeline_tables import read_output


SOURCE = ROOT / "figures/experimental/npp_scaling_sensitivity/records.csv"
OUTPUT = ROOT / "figures/experimental/depth_paired_permutation"
# The original five scores select the illustrated draws. More negative FL collapse
# correlations are a better match to its decreasing curve.
ORIGINAL_METRICS = {"fl_rmse": "lower", "fl_rho": "lower", "ln_scaling_rmse": "lower",
                    "ln_rho": "higher", "ln_exact_rmse": "lower"}
DIRECTION = {**ORIGINAL_METRICS, "fl_x_fnew_rho": "higher", "fl_prediction_rho": "higher",
             "fl_tau_rho": "higher", "ln_prediction_rho": "higher"}


def aligned_fits(baseline, cohort):
    selected = baseline.loc[baseline.cohort.eq(cohort)]
    key = "source_excel_row" if cohort == "depth_resolved" else "source_row"
    tables = [selected.loc[selected.model.eq(model)].set_index(key, verify_integrity=True)
              .sort_index() for model in ("fl", "lognormal")]
    fl, ln = tables
    shared = ["latitude", "longitude", "Duration_labeling", "observed", "turnover_years", "fm"]
    if cohort == "depth_resolved":
        shared += ["profile_id", "z_top_cm", "z_bottom_cm"]
    pd.testing.assert_frame_equal(fl[shared], ln[shared])
    data = fl[shared + ["t_min", "t_max"]].join(ln[["mu", "sigma"]])
    if (data.empty or data.isna().any().any() or
            not np.isfinite(data.select_dtypes("number")).all().all() or
            not data.observed.between(0, 1).all() or
            not data[["Duration_labeling", "sigma", "t_min"]].gt(0).all().all() or
            not data.t_max.gt(data.t_min).all()):
        raise ValueError(f"Invalid observations or fitted pairs in {cohort}")
    return data, fl, ln


def prediction_grid(data):
    """Evaluate each donor at every unique recipient time, including off-diagonal pairs."""
    times, time_id = np.unique(data.Duration_labeling, return_inverse=True)
    dt = times[:, None]
    model = PowerLawDisKin(data.t_min.to_numpy(), data.t_max.to_numpy())
    x = np.log((dt + model.t_min) / model.t_max)
    # Normalized time from plot_powerlaw_kinetics; the corresponding f_new is approximate.
    tau = np.log1p(dt / model.t_min) / (np.log(model.t_max / model.t_min) - np.euler_gamma)
    sigma = data.sigma.to_numpy()
    z = ((np.log(dt) + data.mu.to_numpy() - sigma**2 + np.euler_gamma)
         / np.sqrt(sigma**2 + np.pi**2 / 6))
    return dict(time_id=time_id, obs=data.observed.to_numpy(), scale=model.e1_term,
                x=x, tau=tau, fl=model.cdfA(dt), z=z, phi=ndtr(z), exact=standardized_age_cdf(z, sigma))


def assignments(grid, donor):
    pair = (grid["time_id"], donor)
    return (grid["x"][pair], (1 - grid["obs"]) * grid["scale"][donor],
            grid["fl"][pair], grid["z"][pair], grid["phi"][pair], grid["exact"][pair])


def scores(grid, donor):
    """Score one or more assignments, using midranks for ties."""
    x, y, fl, z, phi, exact = assignments(grid, donor)
    obs = grid["obs"]

    def rmse(pred):
        return np.sqrt(np.mean((pred - obs)**2, axis=-1))

    def rho(a, b):
        return pearsonr(rankdata(a, axis=-1), rankdata(b, axis=-1), axis=-1).statistic

    tau = grid["tau"][grid["time_id"], donor]
    return dict(fl_rmse=rmse(fl), fl_rho=rho(x, y), ln_scaling_rmse=rmse(phi),
                ln_rho=rho(z, obs), ln_exact_rmse=rmse(exact),
                fl_x_fnew_rho=rho(x, obs), fl_prediction_rho=rho(fl, obs),
                fl_tau_rho=rho(tau, obs), ln_prediction_rho=rho(exact, obs))


def draw_donors(rng, n, n_draws, groups):
    donors = np.empty((n_draws, n), dtype=np.int32)
    for group in groups:
        rows = np.broadcast_to(group, (n_draws, len(group)))
        donors[:, group] = rng.permuted(rows, axis=1)
    return donors


def summarize(matched, null):
    rows = []
    for metric, values in null.items():
        direction = DIRECTION[metric]
        lo, median, hi = values.quantile([.025, .5, .975])
        at_least_as_good = values <= matched[metric] if direction == "lower" else values >= matched[metric]
        hits = int(at_least_as_good.sum())
        rows.append(dict(metric=metric, matched=matched[metric], null_median=median,
                         null_q025=lo, null_q975=hi, better_direction=direction, tail_count=hits,
                         permutation_p=(hits + 1) / (len(values) + 1)))
    return pd.DataFrame(rows)


def save_example(data, grid, donor, output, scheme="pooled"):
    cases = {"fl": [], "ln": []}
    example = data.copy()
    example["permuted_donor_row"] = data.index.to_numpy()[donor]
    for label, indices in [("matched", np.arange(len(data))), ("permuted", donor)]:
        x, y, fl, z, phi, exact = assignments(grid, indices)
        stat = scores(grid, indices)
        tau = grid["tau"][grid["time_id"], indices]
        for model, u, v, rmse in [("fl", x, y, "fl_rmse"), ("ln", z, grid["obs"], "ln_scaling_rmse")]:
            cases[model].append(dict(x=u, y=v, duration=data.Duration_labeling.to_numpy(),
                                     rmse=stat[rmse], rho=stat[model + "_rho"],
                                     time=tau if model == "fl" else z, observed=grid["obs"],
                                     time_rho=stat["fl_tau_rho" if model == "fl" else "ln_rho"],
                                     exact_rmse=stat["fl_rmse" if model == "fl" else "ln_exact_rmse"]))
        for name, values in [("fl_fnew", fl), ("ln_scaling_fnew", phi), ("ln_exact_fnew", exact)]:
            example[label + "_" + name] = values
    within_profile = scheme == "within_profile"
    suffix = "_within_profile" if within_profile else ""
    if within_profile:
        np.testing.assert_array_equal(data.profile_id, data.profile_id.to_numpy()[donor])
    example.to_csv(output / f"example_layers{suffix}.csv")
    column_title = "Within-profile shuffle" if within_profile else "All data shuffle"
    save_comparison(cases, output / f"comparison{suffix}.png", column_title)
    return cases


def main(output=OUTPUT, n_draws=20_000, seed=20261122):
    if n_draws < 1:
        raise ValueError("At least one permutation is required")
    output.mkdir(parents=True, exist_ok=True)
    records = read_output(SOURCE)
    baseline = records.loc[records.npp_multiplier.eq(1)]
    rng = np.random.default_rng(seed)
    summaries, draws = [], []
    depth_examples = {}
    for cohort in ("bulk", "depth_resolved"):
        data, fl, ln = aligned_fits(baseline, cohort)
        grid = prediction_grid(data)
        identity = np.arange(len(data))
        x, y, pred, z, phi, exact = assignments(grid, identity)
        for actual, saved in [(x, fl.x), (y, fl.y_observed), (pred, fl.predicted_fnew),
                              (z, ln.x), (phi, ln.y_curve), (exact, ln.predicted_fnew)]:
            np.testing.assert_allclose(actual, saved, atol=1e-9, rtol=1e-9)
        matched = scores(grid, identity)
        ln_center = -data.mu + data.sigma**2 - np.euler_gamma
        sd_ratio = np.log(data.Duration_labeling).std() / ln_center.std()
        schemes = {"pooled": [identity]}
        if cohort == "depth_resolved":
            schemes["within_profile"] = data.groupby("profile_id").indices.values()
        for scheme, groups in schemes.items():
            donors = draw_donors(rng, len(data), n_draws, groups)
            # Rank in batches to keep memory bounded when scoring the 635-layer draws.
            null = pd.concat([pd.DataFrame(scores(grid, donors[i:i + 128]))
                              for i in range(0, n_draws, 128)], ignore_index=True)
            draws.append(null.assign(cohort=cohort, shuffle=scheme, draw=null.index + 1))
            summary = summarize(matched, null).assign(
                cohort=cohort, shuffle=scheme, n_records=len(data), permutations=n_draws,
                seed=seed, sd_log_duration_over_sd_ln_center=sd_ratio)
            if cohort == "depth_resolved":
                # One actual draw, close to all five null medians in standard-deviation units.
                original_scores = null[list(ORIGINAL_METRICS)]
                spread = original_scores.std(ddof=0).replace(0, 1)
                representative = ((original_scores - original_scores.median()) / spread).pow(2).sum(axis=1).idxmin()
                summary["example_draw"] = representative + 1
                depth_examples[scheme] = save_example(data, grid, donors[representative], output, scheme)
            summaries.append(summary)
    pd.concat(draws, ignore_index=True).to_csv(output / "null_draws.csv.gz", index=False,
                                               compression={"method": "gzip", "mtime": 0})
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(output / "summary.csv", index=False)
    cases = {model: [*pair, depth_examples["within_profile"][model][1]]
             for model, pair in depth_examples["pooled"].items()}
    save_all_comparisons(cases, output / "comparison_six_panel.png")
    save_normalized_time_comparison(cases, output / "comparison_normalized_time.png")
    save_stats_table(summary, output / "comparison_stats.png")
    save_fnew_comparison(read_output(output / "example_layers.csv"),
                         read_output(output / "example_layers_within_profile.csv"),
                         output / "comparison_observed_fnew.png")
    print(summary[["cohort", "shuffle", "metric", "matched", "null_median", "permutation_p"]]
          .to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--permutations", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261122)
    args = parser.parse_args()
    main(args.output, args.permutations, args.seed)
