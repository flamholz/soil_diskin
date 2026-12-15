"""Plot saved NPP sensitivity fits and native-fraction prediction metrics.

Run from the repository root with
    .venv/bin/python -m notebooks.experimental.plot_npp_scaling_sensitivity

Reads records.csv and metrics.csv in figures/experimental/npp_scaling_sensitivity.
The scatter panels show NPP multipliers 0.5, 1 and 2. Axis limits and turnover
colors are shared within each cohort across all nine fitted multipliers.
"""
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator
from scipy.special import exp1, ndtr

from notebooks.experimental.kinetics_plot import KINETICS_STYLE
from notebooks.experimental.plot_raw_fnew_ols import PALETTE, ROOT
from soil_diskin.experimental.pipeline_tables import read_output


DIRECTORY = ROOT / "figures/experimental/npp_scaling_sensitivity"
COHORTS = (("bulk", "Bulk"), ("depth_resolved", "Depth-resolved"))
MODELS = (("lognormal", "Lognormal", "#237F91"),
          ("fl", r"FL $\alpha=1$", "#B54A42"))


def draw_model(records, metrics, model):
    """Keep every displayed observation inside fixed cohort-wide plot limits."""
    lognormal = model == "lognormal"
    curve = ndtr if lognormal else lambda x: exp1(np.exp(x))
    curve_label = r"$\Phi(z)$" if lognormal else r"$E_1(e^x)$"
    y_label = (r"$f_{\mathrm{new}}^{\mathrm{obs}}$" if lognormal else
               r"$(1-f_{\mathrm{new}}^{\mathrm{obs}})E_1(t_{\mathrm{min}}/t_{\mathrm{max}})$")
    x_label = (r"$z=(\ln\Delta t+\mu-\sigma^2+\gamma)/(\sigma^2+\pi^2/6)^{1/2}$"
               if lognormal else
               r"$x=\ln\left[(\Delta t+t_{\mathrm{min}})/t_{\mathrm{max}}\right]$")
    fig = Figure(figsize=(11.5, 7.8))
    layout = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, .055],
                             left=.095, right=.935, bottom=.12, top=.855,
                             hspace=.48, wspace=.16)
    cmap = LinearSegmentedColormap.from_list("reference_parula", PALETTE)
    for row, (cohort, label) in enumerate(COHORTS):
        data = records.loc[records.model.eq(model) & records.cohort.eq(cohort)]
        required = data[["x", "y_observed", "y_curve", "turnover_years"]]
        if data.empty or not np.isfinite(required).all().all() or not data.turnover_years.gt(0).all():
            raise ValueError(f"Incomplete plotted values for {model}, {cohort}.")
        np.testing.assert_allclose(data.y_curve, curve(data.x), rtol=1e-10, atol=1e-12)
        colors = np.log(data.turnover_years)
        norm = Normalize(np.floor(colors.min()), np.ceil(colors.max()))
        step = .5 if lognormal else 1.
        padding = .025 * max(float(np.ptp(data.x)), step)
        x_limits = (step * np.floor((data.x.min() - padding) / step),
                    step * np.ceil((data.x.max() + padding) / step))
        y_limits = (-.035, 1.035) if lognormal else (-.3, np.ceil(data.y_observed.max() * 1.05))
        grid = np.linspace(*x_limits, 600)
        axes = []
        for column, multiplier in enumerate((.5, 1., 2.)):
            panel = data.loc[np.isclose(data.npp_multiplier, multiplier)]
            summary = metrics.loc[metrics.model.eq(model) & metrics.cohort.eq(cohort)
                                  & np.isclose(metrics.npp_multiplier, multiplier)]
            if panel.empty or len(summary) != 1 or len(panel) != int(summary.iloc[0].n):
                raise ValueError(f"Missing or inconsistent panel for {model}, {cohort}, {multiplier}.")
            ax = fig.add_subplot(layout[row, column], sharex=axes[0] if axes else None,
                                 sharey=axes[0] if axes else None)
            axes.append(ax)
            points = ax.scatter(panel.x, panel.y_observed, c=np.log(panel.turnover_years),
                                cmap=cmap, norm=norm, s=18, edgecolors="#424242", linewidths=.4)
            ax.plot(grid, curve(grid), color="red", linewidth=1, zorder=3)
            ax.set(xlim=x_limits, ylim=y_limits)
            ax.set_title(rf"NPP $\times {multiplier:g}$" + "\n"
                         + rf"$N={len(panel)},\quad\rho_{{xy}}={summary.iloc[0].spearman_xy:.3f}$",
                         fontsize=11.4, pad=9)
            ax.tick_params(direction="in", top=True, right=True, length=3.2,
                           width=.55, labelleft=column == 0, labelsize=10.5)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            if column == 0:
                ax.set_ylabel(label + "\n" + y_label, fontsize=12, labelpad=8)
            assert len(points.get_offsets()) == len(panel)
            assert panel.x.between(*ax.get_xlim()).all() and panel.y_observed.between(*ax.get_ylim()).all()
        bar = fig.colorbar(points, cax=fig.add_subplot(layout[row, 3]), format="%g")
        bar.set_label(r"$\ln T$", fontsize=12, labelpad=4)
        bar.ax.tick_params(direction="in", length=2.8, width=.55, labelsize=10.5)
    title = "Lognormal NPP sensitivity" if lognormal else r"Exact FL $\alpha=1$ NPP sensitivity"
    fig.suptitle(title, fontsize=17, y=.995)
    fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", markersize=5,
                              color="#00a5e8", markeredgecolor="#424242", markeredgewidth=.5,
                              label="observations"),
                        Line2D([], [], color="red", linewidth=1, label=curve_label)],
               loc="upper center", bbox_to_anchor=(.5, .965), ncol=2, frameon=False, fontsize=12)
    fig.supxlabel(x_label, fontsize=15, y=.038)
    return fig


def draw_metrics(metrics):
    """Compare each model in the original fraction units across all multipliers."""
    fig = Figure(figsize=(9, 6.6))
    axes = fig.subplots(2, 2, sharex=True)
    for row, (cohort, label) in enumerate(COHORTS):
        for column, (field, y_label) in enumerate((("spearman_prediction", r"Spearman $\rho$"),
                                                  ("rmse_prediction", "RMSE"))):
            ax = axes[row, column]
            for model, name, color in MODELS:
                data = metrics.loc[metrics.cohort.eq(cohort) & metrics.model.eq(model)].sort_values("npp_multiplier")
                if len(data) != 9 or not np.isfinite(data[["npp_multiplier", field]]).all().all():
                    raise ValueError(f"Expected nine complete metric values for {model}, {cohort}.")
                ax.plot(data.npp_multiplier, data[field], "o-", color=color,
                        markersize=4, linewidth=1.6, label=name)
            ax.axvline(1, color="#a7a7a7", linestyle=":", linewidth=.8, zorder=0)
            ax.set_xscale("log", base=2)
            ax.set_xticks([.5, 1, 2], ["0.5", "1", "2"])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_ylabel(y_label, fontsize=12)
            ax.set_title(label, fontsize=13)
            ax.tick_params(direction="in", top=True, right=True, width=.55, labelsize=11)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .935), ncol=2, frameon=False, fontsize=12)
    fig.suptitle("Observed versus predicted new-carbon fraction", fontsize=16, y=.99)
    fig.supxlabel("NPP / baseline NPP", fontsize=13, y=.035)
    fig.subplots_adjust(left=.105, right=.97, bottom=.12, top=.80, hspace=.33, wspace=.30)
    return fig


def main(directory=DIRECTORY):
    directory = Path(directory)
    records = read_output(directory / "records.csv")
    metrics = read_output(directory / "metrics.csv")
    with mpl.rc_context(KINETICS_STYLE):
        for model, _, _ in MODELS:
            figure = draw_model(records, metrics, model)
            for extension in (".png", ".svg"):
                figure.savefig(directory / f"{model}_npp_sensitivity{extension}", dpi=220)
        figure = draw_metrics(metrics)
        for extension in (".png", ".svg"):
            figure.savefig(directory / f"npp_prediction_metrics{extension}", dpi=220)
    print(f"Saved NPP sensitivity figures in {directory}")


if __name__ == "__main__":
    main()
