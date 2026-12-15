"""Compare exact age-CDF predictions with observed fractions in sampled layers."""

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from scipy.stats import spearmanr

from notebooks.experimental.kinetics_plot import KINETICS_STYLE


def save_fnew_comparison(pooled, within, path):
    """Plot the original parameter matches and the two saved representative draws."""
    panels = (
        ("Original data", pooled, "matched"),
        ("All data shuffle", pooled, "permuted"),
        ("Within-profile shuffle", within, "permuted"),
    )
    duration = np.log(pooled["Duration_labeling"])
    norm = mpl.colors.Normalize(duration.min(), duration.max())

    with mpl.rc_context(KINETICS_STYLE):
        fig = Figure(figsize=(10.6, 7.0), layout="constrained")
        axes = fig.subplots(2, 3, sharex=True, sharey=True)
        fig.suptitle("Depth-resolved fraction new from the exact age CDFs", fontsize=16)
        for (model, field), row in zip(
            (("FL", "fl_fnew"), ("Lognormal", "ln_exact_fnew")), axes, strict=True
        ):
            row[0].set_ylabel(f"{model}\nObserved fraction new")
            for ax, (title, data, pairing) in zip(row, panels, strict=True):
                observed = data["observed"]
                predicted = data[f"{pairing}_{field}"]
                rmse = np.sqrt(np.mean((observed - predicted) ** 2))
                rho = spearmanr(observed, predicted).statistic
                if model == "FL":
                    ax.set_title(title)
                points = ax.scatter(predicted, observed, c=np.log(data["Duration_labeling"]),
                                    cmap="viridis", norm=norm, s=15, alpha=0.8,
                                    edgecolors="#303035", linewidths=0.25)
                ax.plot([0, 1], [0, 1], color="#bf381d", lw=1.1, zorder=1)
                ax.text(0.97, 0.035, f"RMSE = {rmse:.4f}\n" + rf"Spearman $\rho$ = {rho:.3f}",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2))
                ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
                       xticks=np.linspace(0, 1, 5), yticks=np.linspace(0, 1, 5))
                ax.tick_params(direction="in", top=True, right=True)
                ax.grid(alpha=0.15, linewidth=0.5)
                ax.set_axisbelow(True)

        axes[1, 1].set_xlabel("Model-predicted fraction new")
        bar = fig.colorbar(points, ax=axes, shrink=0.77, pad=0.02, aspect=30)
        bar.set_label(r"Labeling duration, $\ln(\Delta t/\mathrm{yr})$")
        fig.savefig(path, dpi=200)
