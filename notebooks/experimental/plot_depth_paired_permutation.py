"""Compare matched layer parameters with representative paired permutations."""

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from scipy.special import exp1, ndtr

from notebooks.experimental.kinetics_plot import KINETICS_STYLE


def save_comparison(cases, path, shuffle_title="All data shuffle"):
    """Plot each model's (matched, shuffled) pair on common axes and save it."""
    _save_panels(cases, path, ("Original data", shuffle_title))


def save_all_comparisons(cases, path):
    """Plot matched, pooled and within-profile assignments for both models."""
    _save_panels(
        cases, path,
        ("Original data", "All data shuffle", "Within-profile shuffle"),
        note="Each shuffled panel reports the RMSE and Spearman correlation of the draw shown.",
    )


def save_normalized_time_comparison(cases, path):
    """Plot measured f_new against FL normalized time and lognormal standardized log time."""
    time_cases = {
        model: [dict(x=case["time"], y=case["observed"], duration=case["duration"],
                     rmse=case["exact_rmse"], rho=case["time_rho"]) for case in row]
        for model, row in cases.items()
    }
    _save_panels(time_cases, path, ("Original data", "All data shuffle", "Within-profile shuffle"),
                 normalized_time=True)


def _save_panels(cases, path, titles, note=None, normalized_time=False):
    with mpl.rc_context(KINETICS_STYLE):
        fig = Figure(figsize=(5 * len(titles), 7), layout="constrained")
        axes = fig.subplots(2, len(titles), sharex="row", sharey="row")
        for ax, title in zip(axes[0], titles, strict=True):
            ax.set_title(title)
        title = ("Observed fraction new vs. normalized labeling time" if normalized_time
                 else "Depth-resolved paired-permutation test")
        fig.suptitle(title, fontsize=17)
        if note:
            fig.supxlabel(note, fontsize=11)
        log_duration = np.log(cases["fl"][0]["duration"])
        norm = mpl.colors.Normalize(log_duration.min(), log_duration.max())

        for model, row in zip(("fl", "ln"), axes, strict=True):
            x_all = np.concatenate([case["x"] for case in cases[model]])
            grid = np.linspace(x_all.min(), x_all.max(), 500)
            ylabel = r"Observed fraction new, $f_{\mathrm{new}}$"
            if model == "fl" and normalized_time:
                grid = np.array([0., min(1., x_all.max())])
                curve, label = grid, r"FL guide  $f_{\mathrm{new}}\approx\tau$"
                xlabel = r"$\tau=\ln(1+\Delta t/t_{\min})/[\ln(t_{\max}/t_{\min})-\gamma]$"
            elif model == "fl":
                curve, label = exp1(np.exp(grid)), r"Exact FL  $E_1(e^x)$"
                xlabel = r"$x = \ln[(\Delta t + t_{\min})/t_{\max}]$"
                ylabel = r"$(1-f_{\mathrm{new}}^{\mathrm{obs}})\,E_1(t_{\min}/t_{\max})$"
            else:
                curve, label = ndtr(grid), r"Lognormal scaling  $\Phi(z)$"
                xlabel = r"$z=(\ln\Delta t + \mu - \sigma^2 + \gamma)/\sqrt{\sigma^2 + \pi^2/6}$"
            if normalized_time:
                row[0].set_ylim(-.02, 1.02)
            row[0].set_ylabel(ylabel)
            for ax, case in zip(row, cases[model], strict=True):
                points = ax.scatter(case["x"], case["y"], c=np.log(case["duration"]),
                                    cmap="viridis", norm=norm, s=13, alpha=0.8,
                                    edgecolors="#303035", linewidths=0.25)
                ax.plot(grid, curve, color="#bf381d", linewidth=1.65, label=label)
                # Both metrics sit outside the data region even for crowded shuffles.
                error_label = "Exact model RMSE" if normalized_time else r"RMSE$_{f_{\mathrm{new}}}$"
                metrics = (f"{error_label} = {case['rmse']:.4f}"
                           rf"     Spearman $\rho$ = {case['rho']:.3f}")
                ax.set_xlabel(xlabel + "\n" + metrics, linespacing=1.4)
                ax.tick_params(direction="in", top=True, right=True)
                ax.grid(alpha=0.14, linewidth=0.5)
                ax.set_axisbelow(True)
                ax.legend(loc="upper right" if model == "fl" and not normalized_time else "upper left",
                          fontsize=10, frameon=True, framealpha=0.9)

        bar = fig.colorbar(points, ax=axes, shrink=0.75, pad=0.018, aspect=28)
        bar.set_label(r"Labeling duration, $\ln(\Delta t/\mathrm{yr})$")
        fig.savefig(path, dpi=200)
