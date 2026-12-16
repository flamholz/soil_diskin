"""Scale fitted mean resident age A and turnover T for the FL and lognormal models.

Run .venv/bin/python -m notebooks.experimental.age_moment_scaling_surface from
the repository root. The starting moments are model-derived from the 5 km NPP
baseline. A is the physical mean age, distinct from apparent radiocarbon age.
At each grid point invert the two scaled moments and evaluate the resident age
CDF at the original labeling duration. Every record has equal weight. Save the
full-cohort RMSE only if every record admits the requested pair of moments.

For lognormal rates, variance of ln(k) is ln(A/T). At A=T the distribution
collapses to a single rate. FL with ordered cutoffs t_min < t_max requires
A/T > 1.13503483195, the limit approached as t_min/t_max tends to 1.
"""
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize.elementwise import find_root

from notebooks.experimental.depth_paired_permutation import SOURCE, aligned_fits
from notebooks.experimental.kinetics_plot import ROOT
from notebooks.experimental.plot_lognormal_age_collapse import standardized_age_cdf
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.experimental.pipeline_tables import check_fit_turnover, describe_approximate, read_output

OUTPUT = ROOT / "figures/experimental/age_moment_scaling"
LOG_FACTORS = np.linspace(-1., 1., 81)


def fl_ratio(width):
    """A/T depends only on width = ln(t_max/t_min)."""
    model = PowerLawDisKin(1., np.exp(width))
    return model.A / model.T


def predict(model, ratio, turnover, duration):
    """Rows are scale pairs on a diagonal, columns are observation records."""
    if model == "fl":
        # At t_min=1, the moments depend only on width. Then rescale both
        # cutoffs together to reproduce each desired turnover exactly.
        upper = 4.
        while fl_ratio(upper) < ratio.max():
            upper *= 2
        roots = find_root(lambda w, target: fl_ratio(w) - target,
                          (np.zeros_like(ratio), np.full_like(ratio, upper)),
                          args=(ratio,), tolerances={"xatol": 1e-13, "xrtol": 1e-14})
        if not roots.success.all():
            raise ArithmeticError("Could not invert FL age/turnover ratio")
        width = roots.x
        unit = PowerLawDisKin(1., np.exp(width))
        short = turnover / unit.T
        fitted = PowerLawDisKin(short, short * np.exp(width))
        np.testing.assert_allclose(fitted.T, turnover, rtol=1e-12)
        np.testing.assert_allclose(fitted.A, ratio * turnover, rtol=1e-11)
        return fitted.cdfA(duration)

    variance = np.log(ratio)
    sigma = np.sqrt(variance)
    positive = variance > 0
    values = -np.expm1(-duration / turnover)  # single-rate limit at variance zero
    if positive.any():
        z = ((np.log(duration[positive] / turnover[:, positive]) - variance[positive]/2
              + np.euler_gamma) / np.sqrt(variance[positive] + np.pi**2/6))
        values[:, positive] = standardized_age_cdf(z, sigma[positive])
    return values


def surface(data, model, saved, logs=LOG_FACTORS, fits=None):
    """`fits`: the records' fit table (calibration_status, turnover_relative_residual); without
    it every fit is taken as calibrated, so each must reproduce its turnover exactly."""
    if model == "fl":
        base = PowerLawDisKin(data.t_min.to_numpy(), data.t_max.to_numpy())
        turnover, base_ratio = base.T, base.A / base.T
        lower = float(fl_ratio(0.))
    else:
        variance = data.sigma.to_numpy()**2
        turnover = np.exp(-data.mu.to_numpy() + variance/2)
        base_ratio = np.exp(variance)
        lower = 1.
    fitted_to = data.turnover_years.to_numpy()
    if fits is None:
        np.testing.assert_allclose(turnover, fitted_to, rtol=1e-10)
    else:
        # npp_scaling_sensitivity keeps approximate fits; each must reach the T its fit reported.
        reached = fitted_to * (1 + fits.turnover_relative_residual.to_numpy())
        approximate = check_fit_turnover(turnover, fitted_to, fits.calibration_status.to_numpy(), reached,
                                         rtol=1e-10, name=f"{model} fits")
        if approximate.any():
            print(describe_approximate(model, approximate, turnover, fitted_to, data.index.to_numpy()))
    duration, obs = data.Duration_labeling.to_numpy(), data.observed.to_numpy()
    pairs = []
    for offset in range(1 - len(logs), len(logs)):
        it = np.arange(max(0, -offset), min(len(logs), len(logs)-offset))
        ia = it + offset
        ratio = base_ratio * 10**(logs[ia[0]] - logs[it[0]])
        admissible = ratio > lower if model == "fl" else ratio >= lower
        rmse = np.full(len(it), np.nan)
        if admissible.all():
            target = 10**logs[it, None] * turnover
            values = predict(model, ratio, target, duration)
            if not (np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()):
                raise ArithmeticError("Invalid new-carbon fraction")
            rmse = np.sqrt(np.mean((values - obs)**2, axis=1))
            if offset == 0:
                center = np.flatnonzero(logs[it] == 0).item()
                np.testing.assert_allclose(values[center], saved, atol=1e-9, rtol=1e-9)
        pairs.append(pd.DataFrame(dict(
            log10_c_T=logs[it], log10_c_A=logs[ia], c_T=10**logs[it], c_A=10**logs[ia],
            n_records=len(data), n_T_exceeds_A=(ratio < 1).sum(),
            n_in_family=admissible.sum(), rmse_fnew=rmse)))
    return pd.concat(pairs, ignore_index=True), lower / base_ratio.min()


def plot(surfaces, summaries):
    fig = Figure(figsize=(8.4, 8.0), layout="constrained")
    grid = fig.add_gridspec(3, 3, width_ratios=(1, 1, .055), height_ratios=(1, 1, .10))
    limits = Normalize(surfaces.rmse_fnew.min(), surfaces.rmse_fnew.max())
    invalid = "#dfe2e4"
    ticks = [-1., -.5, 0., .5, 1.]
    for idx, row in enumerate(summaries.itertuples()):
        ax = fig.add_subplot(grid[idx//2, idx%2], aspect="equal")
        points = surfaces.loc[surfaces.cohort.eq(row.cohort) & surfaces.model.eq(row.model)]
        tab = points.pivot(index="log10_c_A", columns="log10_c_T", values="rmse_fnew")
        ax.set_facecolor(invalid)
        mesh = ax.pcolormesh(tab.columns, tab.index, tab, cmap="viridis_r", norm=limits,
                             shading="nearest", rasterized=True)
        levels = np.array([.10, .12, .14, .16, .20, .30, .40, .50])
        levels = levels[(levels > tab.min().min()) & (levels < tab.max().max())]
        contours = ax.contour(tab.columns, tab.index, tab, levels=levels, colors="#263a47",
                              linewidths=.55, alpha=.76)
        ax.clabel(contours, fmt="%.2f", fontsize=7)
        x = np.asarray([-1., 1.])
        ax.plot(x, x + np.log10(row.min_c_A_over_c_T), lw=.9, color="#737b82")
        ax.plot(0., 0., marker="o", ms=6.5, mec="black", mfc="white")
        ax.plot(np.log10(row.best_c_T), np.log10(row.best_c_A), marker="*", ms=13,
                mec="#252526", mfc="#ff9743", clip_on=False)
        cohort = "bulk records" if row.cohort == "bulk" else "depth intervals"
        family = "FL power law" if row.model == "fl" else "Lognormal"
        ax.set_title(f"{row.n_records} {cohort} · {family}", fontsize=11)
        ax.set(xlim=x, ylim=x, xticks=ticks, yticks=ticks)
        if idx % 2 == 0:
            ax.set_ylabel(r"Mean resident age multiplier, $\log_{10} c_A$")
        if idx // 2 == 1:
            ax.set_xlabel(r"Turnover multiplier, $\log_{10} c_T$")
    cax = fig.add_subplot(grid[:2, 2])
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_label("New-carbon fraction RMSE")
    legend = fig.add_subplot(grid[2, :])
    legend.axis("off")
    legend.legend(handles=[
        Line2D([], [], marker="o", ms=6.5, mec="black", mfc="white", ls="", label="Unscaled"),
        Line2D([], [], marker="*", ms=13, mec="#252526", mfc="#ff9743", ls="", label="Grid minimum"),
        Patch(facecolor=invalid, label="Scaled moments infeasible for ≥1 record")],
        loc="center", frameon=False, ncol=3, fontsize=9)
    fig.suptitle("Sensitivity to fitted turnover and mean resident age", fontsize=16)
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"surface.{ext}", dpi=180)


def main():
    records = read_output(SOURCE)
    baseline = records.loc[records.npp_multiplier.eq(1)]
    surfaces, summaries = [], []
    for cohort in ("bulk", "depth_resolved"):
        data, fl, ln = aligned_fits(baseline, cohort)
        for model, saved in (("fl", fl), ("lognormal", ln)):
            points, threshold = surface(data, model, saved.predicted_fnew.to_numpy(), fits=saved)
            surfaces.append(points.assign(cohort=cohort, model=model))
            best = points.loc[points.rmse_fnew.idxmin()]
            center = points.loc[points.c_A.eq(1) & points.c_T.eq(1), "rmse_fnew"].item()
            summaries.append(dict(cohort=cohort, model=model, n_records=len(data),
                                  min_c_A_over_c_T=threshold, feasible_cells=points.rmse_fnew.count(),
                                  total_cells=len(points), baseline_rmse=center,
                                  best_c_T=best.c_T, best_c_A=best.c_A, best_grid_rmse=best.rmse_fnew))
    points = pd.concat(surfaces, ignore_index=True).sort_values(["cohort","model","log10_c_T","log10_c_A"])
    summary = pd.DataFrame(summaries)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    points.to_csv(OUTPUT / "surface.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    plot(points, summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
