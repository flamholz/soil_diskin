"""Apply FL_scaling_exact.pdf's axes to the saved depth-resolved alpha=1 fits.

Run from the project root with
    .venv/bin/python -m notebooks.experimental.plot_powerlaw_exact_scaling

Uses x = ln((Duration_labeling + t_min) / t_max) and
y = (1 - observed) E1(t_min / t_max). The exact model curve is E1(exp(x)).
"""
import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from scipy.special import exp1
from scipy.stats import spearmanr

from notebooks.experimental.kinetics_plot import KINETICS_STYLE
from notebooks.experimental.plot_raw_fnew_ols import PALETTE, ROOT
from soil_diskin.experimental.pipeline_tables import read_output


SOURCE = ROOT / "figures/experimental/powerlaw_alpha1_kinetics_depth_resolved.csv"
OUTPUT = ROOT / "figures/experimental/powerlaw_alpha1_exact_scaling_depth_resolved"


def exact_coordinates(data):
    values = data[["Duration_labeling", "observed", "t_min", "t_max", "turnover_years"]]
    if (not np.isfinite(values).all().all()
            or not values[["Duration_labeling", "t_min", "turnover_years"]].gt(0).all().all()
            or not data.t_max.gt(data.t_min).all()
            or not data.observed.between(0, 1).all()):
        raise ValueError("Every layer needs a valid observed fraction and positive, ordered timescales.")
    scale = exp1(data.t_min / data.t_max)
    x = np.log((data.Duration_labeling + data.t_min) / data.t_max)
    transformed = data.assign(x=x, y_observed=(1 - data.observed) * scale,
                              y_model=exp1(np.exp(x)), e1_scale=scale)
    # Verify the transform against the separately saved full model predictions.
    np.testing.assert_allclose(
        transformed.y_model, (1 - data.predicted_fnew) * scale, rtol=1e-12, atol=1e-12,
    )
    return transformed


def draw(data):
    fig = Figure(figsize=(6.7, 5.6))
    ax = fig.add_axes([.145, .165, .70, .755])
    cax = fig.add_axes([.866, .165, .023, .755])
    colors = np.log(data.turnover_years)
    cmap = LinearSegmentedColormap.from_list("reference_parula", PALETTE)
    dots = ax.scatter(data.x, data.y_observed, c=colors, cmap=cmap,
                      vmin=np.floor(colors.min()), vmax=np.ceil(colors.max()),
                      s=28, edgecolors="#424242", linewidths=.6, label="observations")
    # Match the reference's upper endpoint and retain the broader layer range.
    x_limits = (np.floor(data.x.min()), max(1., np.ceil(data.x.max())))
    grid = np.linspace(*x_limits, 800)
    ax.plot(grid, exp1(np.exp(grid)), color="red", linewidth=1, label=r"$E_1(e^x)$")
    ax.set(xlim=x_limits, ylim=(-.2, np.ceil(data.y_observed.max()) + .4))
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.tick_params(direction="in", top=True, right=True, length=3.2, width=.55, pad=4)
    ax.set_title(r"Exact FL $\alpha=1$ collapse, depth-resolved", fontsize=13.5, pad=8)
    ax.set_xlabel(r"$x=\ln\frac{\Delta t+t_{\mathrm{min}}}{t_{\mathrm{max}}}$",
                  fontsize=15, labelpad=6)
    ax.set_ylabel(r"$(1-f_{\mathrm{new}}^{\mathrm{obs}})E_1(t_{\mathrm{min}}/t_{\mathrm{max}})$",
                  fontsize=14, labelpad=6)
    legend = ax.legend(loc="upper right", fancybox=False, framealpha=1, edgecolor="#222222",
                       fontsize=12.5, borderaxespad=.5, labelspacing=.35, handletextpad=.5)
    legend.get_frame().set_linewidth(.6)
    rho = spearmanr(data.x, data.y_observed).statistic
    ax.text(.98, .73, rf"$N={len(data)}$" + "\n" + rf"Spearman $\rho_{{xy}}={rho:.3f}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=11.5)
    ticks = np.arange(np.floor(colors.min()), np.ceil(colors.max()) + 1)
    bar = fig.colorbar(dots, cax=cax, ticks=ticks, format="%g")
    bar.ax.tick_params(direction="in", length=2.8, width=.55, pad=3)
    bar.set_label(r"$\ln T$", fontsize=12.5, labelpad=5)
    return fig


def main():
    data = exact_coordinates(read_output(SOURCE))
    OUTPUT.parent.mkdir(exist_ok=True)
    with mpl.rc_context(KINETICS_STYLE):
        figure = draw(data)
        for extension in [".png", ".svg"]:
            figure.savefig(OUTPUT.with_suffix(extension), dpi=240)
    data.to_csv(OUTPUT.with_suffix(".csv"), index=False)
    print(f"{len(data)} layers, {data.profile_id.nunique()} profiles")
    print(f"x range {data.x.min():.6f} to {data.x.max():.6f}")
    print(f"y range {data.y_observed.min():.6f} to {data.y_observed.max():.6f}")
    print(f"Spearman rho(x, y) = {spearmanr(data.x, data.y_observed).statistic:.9f}")


if __name__ == "__main__":
    main()
