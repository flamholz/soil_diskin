"""Shared Balesdent observations, turnover colors and legend for kinetics figures."""
import numpy as np
from soil_diskin.experimental.pipeline_tables import read_output
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from notebooks.experimental.plot_raw_fnew_ols import PALETTE, ROOT, observations


KINETICS_STYLE = {
    "font.family": "cmr10", "font.size": 12, "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.linewidth": 0.6, "axes.edgecolor": "#222222",
}


def kinetics_observations(depth_resolved):
    data = observations(depth_resolved).copy()
    if not depth_resolved:
        # The bulk pipeline retains profile order. Co-located profiles can have different Fm.
        bulk = read_output(ROOT / "results/all_sites_14C_turnover.csv")
        np.testing.assert_allclose(
            data[["latitude", "longitude", "Ctotal_0-100estim"]],
            bulk[["Latitude", "Longitude", "Ctotal_0-100estim"]], rtol=0, atol=1e-8,
        )
        data["fm"] = bulk["fm"].to_numpy()
    return data


def plot_turnover_points(ax, cax, time, data, depth_resolved):
    color = np.log(data.turnover_years)
    vmin, vmax = color.min(), color.max()
    color_ticks = np.arange(1.5, 4.1, 0.5)
    if depth_resolved:
        vmin, vmax = np.floor(vmin), np.ceil(vmax)
        color_ticks = np.arange(vmin, vmax + 1)
    cmap = LinearSegmentedColormap.from_list("reference_parula", PALETTE)
    points = ax.scatter(time, data.observed, c=color, cmap=cmap, vmin=vmin, vmax=vmax,
                        s=28, edgecolors="#424242", linewidths=0.65)
    bar = ax.figure.colorbar(points, cax=cax, ticks=color_ticks, format="%g")
    bar.ax.tick_params(direction="in", length=2.8, width=0.55, pad=3)
    bar.set_label(r"$\ln T$", fontsize=12, labelpad=4.5)


def add_kinetics_legend(ax, curve, symbol):
    key = Line2D([], [], linestyle="none", marker="o", markersize=3.8, markerfacecolor="#00a5e8",
                 markeredgecolor="#424242", markeredgewidth=0.6,
                 label=r"$\left(" + symbol + r"_i, f^{\mathrm{obs}}_{\mathrm{new},i}\right)$")
    legend = ax.legend(handles=[key, curve], loc="upper left", fancybox=False, framealpha=1,
                       edgecolor="#222222", fontsize=12.6, borderaxespad=0.4, borderpad=0.12,
                       labelspacing=0.06, handlelength=1.5, handletextpad=0.1)
    legend.get_frame().set_linewidth(0.6)
