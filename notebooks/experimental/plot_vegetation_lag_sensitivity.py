"""Plot saved vegetation-lag predictions on equivalent-time and original axes.

Run from the repository root with
    .venv/bin/python -m notebooks.experimental.plot_vegetation_lag_sensitivity

Reads records.csv and metrics.csv in figures/experimental/vegetation_lag_sensitivity.
The primary plots use model-based equivalent soil time, with the soil fits
fixed. Supplemental original-axis plots show each record's full prediction.
"""
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy.special import exp1, ndtr

from notebooks.experimental.kinetics_plot import KINETICS_STYLE
from notebooks.experimental.plot_raw_fnew_ols import PALETTE, ROOT
from soil_diskin.experimental.pipeline_tables import read_output


DIRECTORY = ROOT / "figures/experimental/vegetation_lag_sensitivity"
COHORTS = (("bulk", "Bulk"), ("depth_resolved", "Depth-resolved"))
MODELS = (("lognormal", "Lognormal"), ("fl", r"FL $\alpha=1$"))
SCENARIOS = ((0., "No lag", "#237F91"), (9., "Exponential lag (mean 9 yr)", "#C16A32"))


def validate_records(records):
    columns = ["observed", "Duration_labeling", "turnover_years", "x", "x_effective",
               "y_observed", "y_predicted", "predicted_fnew"]
    if not np.isfinite(records[columns]).all().all() or not records.turnover_years.gt(0).all():
        raise ValueError("Every plotted record needs finite coordinates and positive turnover.")
    if not records.observed.between(0, 1).all() or not records.predicted_fnew.between(0, 1).all():
        raise ValueError("Observed and predicted fractions must lie between zero and one.")
    fixed = ["observed", "Duration_labeling", "turnover_years", "x", "y_observed"]
    for (cohort, model), data in records.groupby(["cohort", "model"]):
        baseline = data.loc[data.lag_mean_years.eq(0)].set_index("source_row").sort_index()
        lagged = data.loc[data.lag_mean_years.eq(9)].set_index("source_row").sort_index()
        if (baseline.empty or not baseline.index.is_unique or not lagged.index.is_unique
                or not baseline.index.equals(lagged.index)):
            raise ValueError(f"The two lag settings need the same unique {cohort}, {model} records.")
        np.testing.assert_allclose(baseline[fixed], lagged[fixed], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(baseline.x, baseline.x_effective, rtol=1e-12, atol=1e-12)


def draw_rescaled(records, metrics, model, effective_time=True):
    """Use fixed limits and turnover colors across the two lag settings."""
    lognormal = model == "lognormal"
    x_column = "x_effective" if effective_time else "x"
    rank_column = "spearman_xy_effective" if effective_time else "spearman_prediction"
    rank_symbol = "xy" if effective_time else "pred"
    time = r"t_{\mathrm{eff}}" if effective_time else r"\Delta t"
    x_label = (rf"$z=(\ln {time}+\mu-\sigma^2+\gamma)/(\sigma^2+\pi^2/6)^{{1/2}}$"
               if lognormal else rf"$x=\ln\left[({time}+t_{{\mathrm{{min}}}})/t_{{\mathrm{{max}}}}\right]$")
    y_label = (r"$f_{\mathrm{new}}^{\mathrm{obs}}$" if lognormal else
               r"$(1-f_{\mathrm{new}}^{\mathrm{obs}})E_1(t_{\mathrm{min}}/t_{\mathrm{max}})$")
    curve = ndtr if lognormal else lambda x: exp1(np.exp(x))
    reference = r"$\Phi(z)$ approximation" if lognormal else r"$E_1(e^x)$"
    if not effective_time:
        reference = "Soil-only " + reference
    fig = Figure(figsize=(10.1, 8.5))
    layout = fig.add_gridspec(2, 3, width_ratios=[1, 1, .045],
                             left=.105, right=.93, bottom=.17, top=.82,
                             hspace=.48, wspace=.18)
    cmap = LinearSegmentedColormap.from_list("reference_parula", PALETTE)
    for row, (cohort, label) in enumerate(COHORTS):
        data = records.loc[records.model.eq(model) & records.cohort.eq(cohort)]
        color = np.log(data.turnover_years)
        norm = Normalize(np.floor(color.min()), np.ceil(color.max()))
        step = .5 if lognormal else 1.
        padding = .025 * max(float(np.ptp(data[x_column])), step)
        x_limits = (step * np.floor((data[x_column].min() - padding) / step),
                    step * np.ceil((data[x_column].max() + padding) / step))
        upper = float(data[["y_observed", "y_predicted"]].max().max())
        y_limits = (-.035, 1.035) if lognormal else (-.3, np.ceil(upper * 1.05))
        grid = np.linspace(*x_limits, 600)
        axes = []
        for column, (lag, name, _) in enumerate(SCENARIOS):
            panel = data.loc[data.lag_mean_years.eq(lag)]
            summary = metrics.loc[metrics.model.eq(model) & metrics.cohort.eq(cohort)
                                  & metrics.lag_mean_years.eq(lag)]
            if panel.empty or len(summary) != 1 or len(panel) != int(summary.iloc[0].n):
                raise ValueError(f"Missing or inconsistent panel for {model}, {cohort}, lag {lag}.")
            summary = summary.iloc[0]
            ax = fig.add_subplot(layout[row, column], sharex=axes[0] if axes else None,
                                 sharey=axes[0] if axes else None)
            axes.append(ax)
            points = ax.scatter(panel[x_column], panel.y_observed, c=np.log(panel.turnover_years),
                                cmap=cmap, norm=norm, s=20, edgecolors="#424242", linewidths=.4,
                                alpha=1 if effective_time else .75, zorder=2)
            if not effective_time:
                marks = ax.scatter(panel.x, panel.y_predicted, marker="+", color="#171717",
                                   s=12, linewidths=.6, alpha=.55, zorder=4)
                assert len(marks.get_offsets()) == len(panel)
            style = "--" if lag and not effective_time else "-"
            ax.plot(grid, curve(grid), color="red", linestyle=style, linewidth=1, zorder=3)
            ax.set(xlim=x_limits, ylim=y_limits)
            ax.set_title(name + "\n" + rf"$\mathrm{{RMSE}}_f={summary.rmse_prediction:.4f},\quad"
                         + rf"\rho_{{{rank_symbol}}}={summary[rank_column]:.3f}$", fontsize=11.5, pad=9)
            ax.tick_params(direction="in", top=True, right=True, length=3.2,
                           width=.55, labelleft=column == 0, labelsize=10.5)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            if column == 0:
                ax.set_ylabel(label + rf" ($N={len(panel)}$)" + "\n" + y_label,
                              fontsize=12, labelpad=8)
            assert len(points.get_offsets()) == len(panel)
            assert panel[x_column].between(*x_limits).all()
            assert panel.y_observed.between(*y_limits).all() and panel.y_predicted.between(*y_limits).all()
        bar = fig.colorbar(points, cax=fig.add_subplot(layout[row, 2]), format="%g")
        bar.set_label(r"$\ln T$", fontsize=12, labelpad=4)
        bar.ax.tick_params(direction="in", length=2.8, width=.55, labelsize=10.5)
    title = "Lognormal" if lognormal else r"Exact FL $\alpha=1$"
    title += " vegetation-lag sensitivity" if effective_time else " predictions on original axes"
    fig.suptitle(title, fontsize=16, y=.99)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=5, color="#00a5e8",
                      markeredgecolor="#424242", markeredgewidth=.5, label="observations"),
               Line2D([], [], color="red", linewidth=1, linestyle="-" if effective_time else "--",
                      label=reference)]
    if not effective_time:
        handles.insert(1, Line2D([], [], linestyle="none", marker="+", color="#171717",
                                 markersize=6, label="full-model prediction"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .952),
               ncol=2 if effective_time else 3, frameon=False, fontsize=11)
    fig.supxlabel(x_label, fontsize=14, y=.085)
    note = (r"Model-based equivalent time: $F_{\mathrm{soil}}(t_{\mathrm{eff}})=F_{\mathrm{lag}}(\Delta t)$. "
            "Soil fits and turnover fixed." if effective_time else
            "Soil fits and turnover fixed. Model marks are record-specific predictions.")
    fig.text(.5, .03, note, ha="center", fontsize=10)
    return fig


def draw_predictions(records, metrics):
    """Compare the two lag predictions against identical observed fractions."""
    fig = Figure(figsize=(9.1, 8.4))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    for row, (cohort, label) in enumerate(COHORTS):
        for column, (model, name) in enumerate(MODELS):
            ax = axes[row, column]
            for lag, scenario, color in SCENARIOS:
                panel = records.loc[records.cohort.eq(cohort) & records.model.eq(model)
                                    & records.lag_mean_years.eq(lag)]
                style = {"facecolors": "none", "edgecolors": color} if lag == 0 else {"color": color}
                ax.scatter(panel.observed, panel.predicted_fnew, s=20, marker="o" if lag == 0 else "+",
                           linewidths=.65, alpha=.65 if lag == 0 else .8, label=scenario, **style)
            summary = metrics.loc[metrics.cohort.eq(cohort) & metrics.model.eq(model)].sort_values("lag_mean_years")
            base, lagged = summary.iloc[0], summary.iloc[1]
            ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=.8, zorder=0)
            ax.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), aspect="equal",
                   xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1])
            ax.set_title(label + ", " + name + "\n"
                         + rf"$\mathrm{{RMSE}}_f:\ {base.rmse_prediction:.4f}\ \to\ {lagged.rmse_prediction:.4f}$",
                         fontsize=12, pad=8)
            ax.tick_params(direction="in", top=True, right=True, width=.55, labelsize=10.5)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    fig.suptitle("Vegetation lag and new-carbon predictions", fontsize=16, y=.995)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .956), ncol=2, frameon=False, fontsize=12)
    fig.supxlabel(r"Observed $f_{\mathrm{new}}$", fontsize=13, y=.06)
    fig.supylabel(r"Predicted $f_{\mathrm{new}}$", fontsize=13, x=.035)
    fig.text(.5, .015, "Soil fits and turnover fixed. Dashed line shows equal observed and predicted fractions.",
             ha="center", fontsize=9.5)
    fig.subplots_adjust(left=.11, right=.97, bottom=.13, top=.82, hspace=.39, wspace=.20)
    return fig


def main(directory=DIRECTORY):
    directory = Path(directory)
    records = read_output(directory / "records.csv")
    metrics = read_output(directory / "metrics.csv")
    validate_records(records)
    with mpl.rc_context(KINETICS_STYLE):
        for model, _ in MODELS:
            for effective_time in (True, False):
                figure = draw_rescaled(records, metrics, model, effective_time)
                suffix = "" if effective_time else "_original_axes"
                for extension in (".png", ".svg"):
                    figure.savefig(directory / f"{model}_vegetation_lag{suffix}{extension}", dpi=220)
        figure = draw_predictions(records, metrics)
        for extension in (".png", ".svg"):
            figure.savefig(directory / f"vegetation_lag_observed_predicted{extension}", dpi=220)
    print(f"Saved vegetation-lag figures in {directory}")


if __name__ == "__main__":
    main()
