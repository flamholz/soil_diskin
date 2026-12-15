"""Plot depth RMSE when up to 5% of locations can have unmatched layers.

Run .venv/bin/python -m notebooks.experimental.plot_ar_turnover_site_cutoff
after running notebooks.experimental.ar_turnover_site_coverage.
"""
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from notebooks.experimental.ar_turnover_scaling import MODEL_LABEL, OUTPUT
from soil_diskin.experimental.pipeline_tables import read_output


def main():
    grid = read_output(OUTPUT / "site_coverage_grid.csv")
    n_sites = grid.n_sites.unique().item()
    max_failed = int(n_sites * 5 // 100)
    allowed = grid.n_failed_sites.le(max_failed)
    rmse = grid.rmse_complete_sites.where(allowed)
    norm = Normalize(rmse.min(), rmse.max())
    fig = Figure(figsize=(10.0, 5.8), layout="constrained")
    layout = fig.add_gridspec(2, 3, height_ratios=[.16, 1], width_ratios=[1, 1, .042])
    header = fig.add_subplot(layout[0, :])
    header.axis("off")
    header.text(0, .9, "Depth-resolved RMSE with a 5% location cutoff",
                transform=header.transAxes, va="top", fontsize=18, fontweight="semibold")
    header.text(0, .10, f"At most {max_failed} of {n_sites} locations may fail. "
                "RMSE uses the layers at locations where every layer fits.",
                transform=header.transAxes, va="bottom", fontsize=10.5)
    grey = "#e2e5e7"
    edge = "#293742"
    for col, (model, label) in enumerate(MODEL_LABEL.items()):
        data = grid.assign(displayed_rmse=rmse).loc[grid.model.eq(model)]
        matrix = data.pivot(index="log10_c_Ar", columns="log10_c_T", values="displayed_rmse")
        failed = data.pivot(index="log10_c_Ar", columns="log10_c_T", values="n_failed_sites")
        ax = fig.add_subplot(layout[1, col])
        ax.set_facecolor(grey)
        im = ax.pcolormesh(matrix.columns, matrix.index, matrix, shading="nearest",
                           cmap="viridis_r", norm=norm, rasterized=True)
        boundary = ax.contour(failed.columns, failed.index, failed.eq(0).astype(float),
                              levels=[.5], colors=[edge], linewidths=1.3)
        boundary.set_path_effects([patheffects.withStroke(linewidth=2.8, foreground="white")])
        ax.plot(0, 0, "o", ms=6, color="white", mec=edge)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal",
               xticks=np.arange(-1, 1.1, .5), yticks=np.arange(-1, 1.1, .5),
               xlabel=r"Turnover multiplier, $\log_{10} c_T$")
        if col == 0:
            ax.set_ylabel(r"Radiocarbon age multiplier, $\log_{10} c_{A_r}$")
        ax.set_title(f"{label}  ·  {matrix.notna().to_numpy().mean():.1%} of grid",
                     fontsize=12, loc="left", pad=8)
        ax.tick_params(labelsize=9, length=3)
    fig.colorbar(im, cax=fig.add_subplot(layout[1, 2]), label=r"RMSE in $f_{\mathrm{new}}$ (fraction)")
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="white", mec=edge, label="Data"),
        Line2D([], [], color=edge, lw=1.4, label="Boundary where all locations fit"),
        Patch(facecolor=grey, label=f"More than {max_failed} locations fail"),
    ], loc="outside lower center", ncols=3, frameon=False, fontsize=10)
    for ext in ["png", "pdf"]:
        fig.savefig(OUTPUT / f"partial_site_rmse.{ext}", dpi=180)


if __name__ == "__main__":
    main()
