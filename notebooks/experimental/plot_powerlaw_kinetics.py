"""Power-law kinetics (alpha=1) for Balesdent bulk observations and sampled layers.

Run from the project root with .venv/bin/python -m notebooks.experimental.plot_powerlaw_kinetics.
The normalized-time panels use the reference figure's linear approximation.
The observed-versus-predicted layer panel uses the model's exact resident-age CDF.
"""
import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from scipy.stats import spearmanr

from notebooks.depth_resolved_powerlaw import ATMOSPHERE, fit_layers
from notebooks.fig4b_powerlaw import main as save_observed_predicted
from notebooks.experimental.kinetics_plot import (
    KINETICS_STYLE, ROOT, add_kinetics_legend, kinetics_observations, plot_turnover_points,
)
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere
from soil_diskin.radiocarbon_utils import load_atm14c


TAU_EQUATION = (
    r"$\tau_i=\dfrac{\ln(1+\Delta t_i/t_{\mathrm{min},i})}"
    r"{\ln(t_{\mathrm{max},i}/t_{\mathrm{min},i})-\gamma}$"
)
CURVE = r"$\mathcal{F}_{\mathrm{FL}}(\tau)$"


def calibrated_observations(depth_resolved, atmosphere):
    data = kinetics_observations(depth_resolved)
    data["turnover"] = data.turnover_years
    if depth_resolved:
        # Recompute stock-uncertainty scenarios using the same 5 km NPP as the central fit.
        layer_share = data.input_kg_m2_yr / data.npp_kg_m2_yr
        layer_input = data.NPP / 1000 * layer_share
        for suffix in ["_q05", "_q95"]:
            data["turnover" + suffix] = data["stock_kg_m2" + suffix] / layer_input
    fitted = fit_layers(data.assign(fm_obs=data.fm), atmosphere)  # the pipeline's fit_layers takes main's fm_obs
    if not fitted.calibration_status.isin(["calibrated", "approximate_fit"]).all():
        raise ValueError("Each plotted observation needs a successful power-law calibration.")
    width = np.log(fitted.t_max / fitted.t_min) - np.euler_gamma
    if not (np.isfinite(width) & (width > 0)).all():
        raise ValueError("The reference normalization requires ln(t_max/t_min) > Euler's constant.")
    fitted["tau"] = np.log1p(fitted.Duration_labeling / fitted.t_min) / width
    return fitted


def draw_kinetics(data, depth_resolved):
    fig = Figure(figsize=(6.37, 5.19))
    ax = fig.add_axes([112 / 637, 62 / 519, 414 / 637, 397 / 519])
    cax = fig.add_axes([546 / 637, 62 / 519, 14 / 637, 397 / 519])
    plot_turnover_points(ax, cax, data.tau, data, depth_resolved)
    # The reference line is meaningful over the physical range of a fraction.
    guide = [data.tau.min(), min(1.0, data.tau.max())]
    curve, = ax.plot(guide, guide, color="red", linewidth=0.85, label=CURVE)
    if depth_resolved:
        ax.set(xlim=(0, np.ceil(data.tau.max() * 5) / 5 + .02), ylim=(-.012, 1.012))
    else:
        ax.set(xlim=(.1, .9), ylim=(0, 1))
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.xaxis.set_major_locator(MultipleLocator(.2 if depth_resolved else .1))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.tick_params(direction="in", top=True, right=True, length=3.2, width=.55, pad=4)
    title = r"FL $\alpha=1$ kinetics"
    ax.set_title("depth-resolved " + title if depth_resolved else title, fontsize=13.5, pad=6)
    ax.set_xlabel(r"normalized log transition age $\tau$", fontsize=12.9, labelpad=4)
    ax.set_ylabel(r"$f^{\mathrm{obs}}_{\mathrm{new},i}$", fontsize=12.4, labelpad=1)
    add_kinetics_legend(ax, curve, r"\tau")
    left, top = (.55, .30) if depth_resolved else (.03, .805)
    size = 11.8 if depth_resolved else 13
    ax.text(left, top, TAU_EQUATION, transform=ax.transAxes, va="top", fontsize=size)
    ax.text(left, top - .13, r"$\mathcal{F}_{\mathrm{FL}}(\tau)=\tau$",
            transform=ax.transAxes, va="top", fontsize=size)
    if depth_resolved:
        rho = spearmanr(data.tau, data.observed).statistic
        ax.text(left, .075, rf"Spearman $\rho={rho:.3f}$", transform=ax.transAxes, va="top", fontsize=size)
    return fig


def main():
    evaluator = PowerLawAtmosphere(load_atm14c(ATMOSPHERE))
    for depth_resolved, cohort in [(False, "bulk"), (True, "depth_resolved")]:
        data = calibrated_observations(depth_resolved, evaluator)
        stem = ROOT / "figures/experimental" / f"powerlaw_alpha1_kinetics_{cohort}"
        stem.parent.mkdir(exist_ok=True)
        with mpl.rc_context(KINETICS_STYLE):
            figure = draw_kinetics(data, depth_resolved)
            for ext in [".png", ".svg"]:
                figure.savefig(stem.with_suffix(ext), dpi=200)
        cols = ["latitude", "longitude", "Duration_labeling", "observed", "turnover_years", "fm",
                "t_min", "t_max", "calibration_status", "tau", "predicted_fnew"]
        if depth_resolved:
            cols += ["source_excel_row", "profile_id", "z_top_cm", "z_bottom_cm", "stock_source",
                     "fnew_obs", "predicted_fnew_05", "predicted_fnew_95"]
        data[cols].to_csv(stem.with_suffix(".csv"), index=False)
        if depth_resolved:
            save_observed_predicted(stem.with_suffix(".csv"), stem.with_name("fig4b_powerlaw_alpha1_5km"))
        print(f"{cohort}: n={len(data)}, tau={data.tau.min():.6f} to {data.tau.max():.6f}")


if __name__ == "__main__":
    main()
