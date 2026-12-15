"""Plot observed bulk and layer fractions on standardized log transition age.

Run from the project root with .venv/bin/python -m notebooks.experimental.plot_lognormal_kinetics.
The central lognormal calibration uses turnover and radiocarbon for each record.
"""
from importlib import import_module

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from scipy.special import ndtr

from notebooks.experimental.kinetics_plot import (
    KINETICS_STYLE, ROOT, add_kinetics_legend, kinetics_observations, plot_turnover_points,
)
from soil_diskin.experimental.lognormal import cached_radiocarbon
from soil_diskin.radiocarbon_utils import load_atm14c


Z_EQUATION = (
    r"$z_i=\dfrac{\ln\Delta t_i+\mu_i-\sigma_i^2+\gamma}"
    r"{(\sigma_i^2+\pi^2/6)^{1/2}}$"
)
CDF = r"$\mathcal{F}_{\mathrm{LN}}(z)$"
CDF_EQUATION = r"$\mathcal{F}_{\mathrm{LN}}(z)=\Phi(z)$"


def normalized_observations(depth_resolved, atmosphere, fm_evaluator):
    data = kinetics_observations(depth_resolved)
    fit = import_module("soil_diskin.experimental.lognormal").fit_observation
    fits = pd.DataFrame([fit(atmosphere, fm_evaluator, t, fm)
                         for t, fm in zip(data.turnover_years, data.fm, strict=True)],
                        index=data.index)
    if not fits.calibration_status.isin(["calibrated", "approximate_fit"]).all():
        raise ValueError("A record has no usable lognormal calibration.")
    data = data.join(fits[["mu", "sigma", "calibration_status"]])
    variance = data.sigma ** 2
    data["z"] = ((np.log(data.Duration_labeling) + data.mu - variance + np.euler_gamma)
                 / np.sqrt(variance + np.pi**2 / 6))
    data["phi_z"] = ndtr(data.z)
    return data


def draw(data, depth_resolved):
    fig = Figure(figsize=(6.14, 5.26))
    ax = fig.add_axes([106 / 614, 63 / 526, 427 / 614, 400 / 526])
    cax = fig.add_axes([540 / 614, 63 / 526, 14 / 614, 400 / 526])
    z = data.z
    plot_turnover_points(ax, cax, z, data, depth_resolved)
    grid = np.linspace(z.min(), z.max(), 500)
    curve, = ax.plot(grid, ndtr(grid), color="red", linewidth=0.85, label=CDF)
    if depth_resolved:
        ax.set(xlim=(np.floor(2*z.min()) / 2, np.ceil(2*z.max()) / 2), ylim=(-0.012, 1.012))
    else:
        ax.set(xlim=(-1.5, 1.2), ylim=(0, 1))
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.tick_params(direction="in", top=True, right=True, length=3.2, width=0.55, pad=4)
    ax.set_title("depth-resolved lognormal kinetics" if depth_resolved else "lognormal kinetics",
                 fontsize=14, pad=7)
    ax.set_xlabel(r"standardized log transition age $z$", fontsize=14, labelpad=5)
    ax.set_ylabel(r"$f^{\mathrm{obs}}_{\mathrm{new},i}$", fontsize=12.4, labelpad=1)

    add_kinetics_legend(ax, curve, "z")
    # Place the equations in unoccupied regions of the two point clouds.
    left, top = (0.60, 0.28) if depth_resolved else (0.035, 0.805)
    eq_size = 11.5 if depth_resolved else 13.5
    ax.text(left, top, Z_EQUATION, transform=ax.transAxes, va="top", fontsize=eq_size)
    ax.text(left, top - 0.13, CDF_EQUATION, transform=ax.transAxes, va="top", fontsize=eq_size)
    return fig


def main():
    atmosphere = load_atm14c(str(ROOT / "data/14C_atm_annot.csv"))
    evaluator = cached_radiocarbon(atmosphere)
    mpl.rcParams.update(KINETICS_STYLE)
    for depth_resolved, label in [(False, "bulk"), (True, "depth_resolved")]:
        data = normalized_observations(depth_resolved, atmosphere, evaluator)
        output = ROOT / "figures/experimental" / f"lognormal_kinetics_{label}"
        output.parent.mkdir(exist_ok=True)
        fig = draw(data, depth_resolved)
        for ext in [".svg", ".png"]:
            fig.savefig(output.with_suffix(ext), dpi=200)
        identifiers = ["latitude", "longitude"]
        if depth_resolved:
            identifiers += ["profile_id", "source_excel_row", "z_top_cm", "z_bottom_cm", "stock_source"]
        columns = identifiers + ["Duration_labeling", "observed", "turnover_years", "fm", "mu", "sigma",
                                 "calibration_status", "z", "phi_z"]
        data[columns].to_csv(output.with_suffix(".csv"), index=False)
        print(f"{label}: {len(data)} points, z in [{data.z.min():.4f}, {data.z.max():.4f}]",
              data.calibration_status.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
