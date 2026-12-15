"""Bin ordinary fraction-new RMSE on the time axes of the paired-permutation figure.

Run with .venv/bin/python -m notebooks.experimental.binned_curve_rmse.
Use the matched predictions and horizontal coordinates for the 635 original layers.
"""

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from notebooks.experimental.curve_rmse_tables import add_bin_tables
from notebooks.experimental.depth_paired_permutation import OUTPUT, assignments, prediction_grid
from soil_diskin.experimental.pipeline_tables import read_output


WIDTH = {"FL": 2.0, "LN": 0.5}
DATA_COLOR = "#17597B"


def chart_points(data):
    grid = prediction_grid(data)
    x, _, fl, z, phi, exact_ln = assignments(grid, np.arange(len(data)))
    for name, values in [("fl_fnew", fl), ("ln_scaling_fnew", phi), ("ln_exact_fnew", exact_ln)]:
        np.testing.assert_allclose(values, data[f"matched_{name}"], rtol=1e-12, atol=1e-12)
    fl_points = pd.DataFrame(dict(model="FL", x=x, residual=grid["obs"] - fl))
    ln_points = pd.DataFrame(dict(model="LN", x=z, residual=grid["obs"] - phi,
                                  exact_ln_residual=grid["obs"] - exact_ln, guide_gap=phi - exact_ln))
    return pd.concat([fl_points, ln_points], ignore_index=True).assign(panel="Original data")


def rms(values):
    return np.sqrt(np.mean(np.square(values)))


def summarize_bins(points):
    rows = []
    for model, model_points in points.groupby("model", sort=False):
        width = WIDTH[model]
        centers = np.floor(model_points.x / width + .5).astype(int)
        fixed = (np.arange(centers.min(), centers.max() + 2) - .5) * width
        for panel, data in model_points.groupby("panel", sort=False):
            decile_ids, deciles = pd.qcut(data.x, 10, labels=False, retbins=True)
            fixed_ids = pd.cut(data.x, fixed, right=False, labels=False)
            for method, ids, edges in [("fixed_width", fixed_ids, fixed),
                                       ("equal_count", decile_ids, deciles)]:
                if ids.isna().any():
                    raise ValueError(f"Unassigned {model} points in {panel}, {method}")
                for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
                    group = data.loc[ids.eq(i)]
                    row = dict(model=model, panel=panel, method=method, bin=i + 1, left=a, right=b,
                               include_left=method == "fixed_width" or i == 0,
                               include_right=method == "equal_count", n=len(group),
                               x_median=group.x.median(), rmse=rms(group.residual) if len(group) else np.nan)
                    if model == "LN" and len(group):
                        row.update(rmse_exact_ln=rms(group.exact_ln_residual),
                                   rms_phi_minus_exact_ln=rms(group.guide_gap))
                    rows.append(row)
    bins = pd.DataFrame(rows)
    # Either partition must reconstruct the fraction-new RMSE for the whole chart.
    for (model, panel, _), group in bins.groupby(["model", "panel", "method"]):
        data = points.loc[points.model.eq(model) & points.panel.eq(panel)]
        assert group.n.sum() == len(data)
        np.testing.assert_allclose((group.n * group.rmse**2).sum(), np.sum(data.residual**2))
    return bins


def plot_bins(bins, pooled, n):
    fig = Figure(figsize=(11, 5.2))
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.22, top=.70, wspace=.09)
    fig.suptitle("Fraction-new RMSE by rescaled labeling time", x=.08, y=.98,
                 ha="left", fontweight="bold", fontsize=16)
    fig.legend(handles=[
        Line2D([], [], color=DATA_COLOR, ls="--", marker="s", mfc="white", ms=5, label="Fixed width"),
        Line2D([], [], color=DATA_COLOR, marker="o", ms=4, label="Equal count"),
    ], loc="upper left", bbox_to_anchor=(.077, .905), ncol=2, frameon=False, fontsize=10.5,
       borderaxespad=0, columnspacing=2.0)
    for ax, model, title in zip(axes, ("FL", "LN"), ("FL", r"Lognormal $\Phi(z)$"), strict=True):
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=21)
        ax.text(0, 1.022, f"Overall RMSE   {pooled[model]:.4f}",
                transform=ax.transAxes, color="#384859", fontsize=9.5)
        if model == "FL":
            ax.set_xlabel(r"$x=\ln[(\Delta t+t_{\min})/t_{\max}]$")
        else:
            ax.axvline(0, color="#79828A", linestyle=":", linewidth=.9)
            ax.set_xlabel("Standardized log time, z")
        for method, line, marker in [("fixed_width", "--", "s"), ("equal_count", "-", "o")]:
            b = bins.loc[bins.model.eq(model) & bins.method.eq(method)]
            edges = np.r_[b.left, b.right.iloc[-1]]
            ax.stairs(b.rmse, edges, baseline=None, linewidth=1.4, linestyle=line, color=DATA_COLOR)
            ax.plot(b.x_median, b.rmse, marker, ms=4.3, color=DATA_COLOR,
                    markerfacecolor="white" if method == "fixed_width" else DATA_COLOR)
        ax.tick_params(length=3, color="#768593")
        ax.grid(axis="y", color="#DDE3E8", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A5AFB8")
        ax.margins(x=.015, y=.07)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("RMSE (fraction new)")
    axes[0].yaxis.set_major_locator(MultipleLocator(.05))
    fig.text(.08, .055, f"{n} observed layers  ·  Fixed widths of 2 in x and 0.5 in z  ·  "
             f"{n // 10}–{(n + 9) // 10} layers per equal-count bin  ·  Markers show bin medians",
             fontsize=9.6, color="#384859")
    return fig


def main():
    data = read_output(OUTPUT / "example_layers.csv").set_index("source_excel_row", verify_integrity=True)
    points = chart_points(data)
    bins = summarize_bins(points)
    bins.to_csv(OUTPUT / "red_curve_rmse_bins.csv", index=False)
    figure = plot_bins(bins, points.groupby("model").residual.agg(rms), len(data))
    figure.savefig(OUTPUT / "red_curve_rmse.png", dpi=200)
    with PdfPages(OUTPUT / "red_curve_rmse.pdf") as pdf:
        pdf.savefig(figure)
        add_bin_tables(pdf, bins)


if __name__ == "__main__":
    main()
