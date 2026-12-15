"""Exact Balesdent scaling at the bulk and depth-resolved RMSE minima.

Run from the project root with
    .venv/bin/python -m notebooks.experimental.plot_powerlaw_exact_scaling_optima

Writing q=t_min/t_max and z=(duration+t_min)/t_max, integration of the
generalized power-law survival gives 1-F_new = Γ(1-α,z)/Γ(1-α,q).
Multiplying the observed old-carbon fraction by the denominator leaves
the site-independent model curve Γ(1-α,exp(x)), where x=ln(z).
"""
import matplotlib as mpl
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
from scipy.special import exp1, gamma, gammaincc
from scipy.stats import spearmanr

from notebooks.depth_resolved_powerlaw import ATMOSPHERE, LAYERS
from notebooks.experimental import bulk_powerlaw_alpha_rmse as bulk
from notebooks.experimental.depth_powerlaw_alpha_rmse import fit_alpha
from notebooks.experimental.plot_powerlaw_alpha_rmse import SCORES
from notebooks.experimental.kinetics_plot import KINETICS_STYLE
from notebooks.experimental.plot_raw_fnew_ols import PALETTE, ROOT
from soil_diskin.continuum_models import GeneralPowerLawDisKin
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere
from soil_diskin.radiocarbon_utils import load_atm14c


OUTPUT = ROOT / "figures/experimental/generalized_powerlaw_exact_scaling_optima"


def upper_gamma(alpha, z):
    """Unregularized upper Γ(1−α,z) for the two fitted exponents and their α=1 limit."""
    if alpha == 1:
        return exp1(z)
    if not 0 < alpha < 1:
        raise ValueError("This plot expects a fitted exponent in (0, 1].")
    return gamma(1 - alpha) * gammaincc(1 - alpha, z)


def bulk_fits(alpha):
    data = read_output(bulk.calibration.DATA_PATH)
    obs = read_output(ROOT / "results/processed_balesdent_2018.csv")
    shared = ["Latitude", "Longitude", "Ctotal_0-100estim"]
    np.testing.assert_allclose(data[shared], obs[shared])
    inputs, inverse = np.unique(data[["turnover", "fm"]].to_numpy(), axis=0, return_inverse=True)
    short, gap, _ = bulk.fit_records(alpha, *inputs.T)
    frame = data[["Latitude", "Longitude", "turnover", "fm"]].rename(
        columns={"Latitude": "latitude", "Longitude": "longitude"})
    frame = frame.assign(Duration_labeling=obs.Duration_labeling, observed=obs.total_fnew,
                         t_min=short[inverse], t_max=(short + gap)[inverse])
    frame["predicted_fnew"] = [
        GeneralPowerLawDisKin(r.t_min, r.t_max, alpha).cdfA(r.Duration_labeling)
        for r in frame.itertuples()
    ]
    return frame


def coordinates(frame, alpha):
    z = (frame.Duration_labeling + frame.t_min) / frame.t_max
    scale = upper_gamma(alpha, frame.t_min / frame.t_max)
    theory = upper_gamma(alpha, z)
    np.testing.assert_allclose((1 - frame.predicted_fnew) * scale, theory, rtol=1e-11, atol=1e-13)
    return frame.assign(alpha=alpha, x=np.log(z), scale=scale,
                        y_observed=(1 - frame.observed) * scale, y_model=theory)


def draw(data, optima):
    fig = Figure(figsize=(9.3, 7.5))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=.112, right=.882, bottom=.125, top=.83, hspace=.10, wspace=.08)
    cmap = LinearSegmentedColormap.from_list("reference_parula", PALETTE)
    colors = np.log(data.turnover)
    norm = Normalize(np.floor(colors.min()), np.ceil(colors.max()))
    xlim = (np.floor(data.x.min()), np.ceil(data.x.max()))
    grid = np.linspace(*xlim, 650)
    ylim = (-.12, max(data.y_observed.max(), *(upper_gamma(a, np.exp(grid[0])) for a in optima)) * 1.06)
    for col, (alpha, title) in enumerate(zip(optima, ("Bulk optimum", "Depth optimum"))):
        axes[0, col].set_title(rf"{title}, $\alpha={alpha:.4f}$", fontsize=14, pad=8)
        for row, cohort in enumerate(("Bulk", "Depth-resolved")):
            frame = data.loc[(data.alpha == alpha) & (data.cohort == cohort)]
            ax = axes[row, col]
            points = ax.scatter(frame.x, frame.y_observed, c=np.log(frame.turnover),
                                norm=norm, cmap=cmap, s=19, linewidths=.48,
                                edgecolors="#424242", clip_on=False)
            ax.plot(grid, upper_gamma(alpha, np.exp(grid)), color="#db2328", lw=1.5)
            rho = spearmanr(frame.x, frame.y_observed).statistic
            ax.text(.965, .95, rf"{cohort} ($N={len(frame)}$)" + "\n"
                    + rf"Spearman $\rho_{{xy}}={rho:.3f}$",
                    transform=ax.transAxes, ha="right", va="top", fontsize=11.2)
            ax.set(xlim=xlim, ylim=ylim)
            ax.xaxis.set_major_locator(MultipleLocator(2))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.tick_params(direction="in", top=True, right=True, labelsize=11)

    bar = fig.colorbar(points, cax=fig.add_axes([.907, .125, .018, .705]),
                       ticks=np.arange(norm.vmin, norm.vmax + 1))
    bar.ax.tick_params(direction="in", labelsize=10)
    bar.set_label(r"$\ln(T/\mathrm{yr})$", fontsize=13)
    fig.supxlabel(r"$x=\ln[(\Delta t+t_{\min})/t_{\max}]$", x=.50, y=.036, fontsize=15)
    fig.supylabel(r"$(1-F_{\mathrm{new}}^{\mathrm{obs}})\,\Gamma(1-\alpha,\,t_{\min}/t_{\max})$",
                  x=.034, y=.48, fontsize=15)
    fig.suptitle("Exact generalized power-law collapse", y=.978, fontsize=19)
    legend = [Line2D([], [], ls="none", marker="o", mec="#424242", mew=.6, color="#00a5e8",
                     markersize=5, label="Balesdent observations"),
              Line2D([], [], color="#db2328", lw=1.5, label=r"Exact curve $\Gamma(1-\alpha,e^x)$")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.50, .936), ncol=2,
               frameon=False, fontsize=11.5)
    return fig


def main():
    layers = read_output(LAYERS)
    cols = ["turnover", "fm", "Duration_labeling", "fnew_obs"]
    layers = layers.loc[np.isfinite(layers[cols]).all(axis=1) & layers.turnover.gt(0)
                        & layers.fm.gt(0) & layers.Duration_labeling.ge(0)]
    atmosphere = PowerLawAtmosphere(load_atm14c(ATMOSPHERE))
    panels, optima = [], []
    for name in ("bulk", "depth"):
        scores = read_output(SCORES / f"{name}.csv")
        best = scores.loc[scores.rmse.idxmin()]
        alpha = best.alpha
        optima.append(alpha)
        _, fits = fit_alpha(alpha, layers, atmosphere, return_fits=True)
        depth = layers[["latitude", "longitude", "source_excel_row", "profile_id", "z_top_cm",
                        "z_bottom_cm", "Duration_labeling", "turnover", "fm", "fnew_obs"]]
        depth = depth.rename(columns={"fnew_obs": "observed"}).join(fits, validate="one_to_one")
        for cohort, frame in (("Bulk", bulk_fits(alpha)), ("Depth-resolved", depth)):
            if name == ("bulk" if cohort == "Bulk" else "depth"):
                np.testing.assert_allclose(np.mean((frame.observed - frame.predicted_fnew)**2)**.5,
                                           best.rmse, rtol=1e-10)
                assert len(frame) == best.n
            panel = coordinates(frame, alpha).assign(cohort=cohort, source_index=frame.index)
            panels.append(panel)
    data = pd.concat(panels, ignore_index=True)
    with mpl.rc_context(KINETICS_STYLE):
        fig = draw(data, optima)
        for suffix in (".png", ".pdf"):
            fig.savefig(OUTPUT.with_suffix(suffix), dpi=240, facecolor="white")
    data.to_csv(OUTPUT.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
