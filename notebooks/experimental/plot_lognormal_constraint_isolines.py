"""Draw the two contour families in the simple μ–σ note.

Run from the repository root with
.venv/bin/python -m notebooks.experimental.plot_lognormal_constraint_isolines
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, roots_hermitenorm
from scipy.stats import linregress

from notebooks.experimental.plot_lognormal_constraint_slopes import COLORS, ROOT, SHUFFLE_RUN
from soil_diskin.exact_width import SIGMA_GRID, exact_roots, pick, within
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE
from soil_diskin.experimental.pipeline_tables import read_output

# The shuffle run's own lognormal fits (old atmosphere tail; see the decision note's provenance list).
REFITS = SHUFFLE_RUN / "original_refits.csv"
NODES, WEIGHTS = roots_hermitenorm(192)
WEIGHTS = WEIGHTS / np.sqrt(2 * np.pi)
LOG_LAMBDA = -np.log(C14_MEAN_LIFE)


def fraction_modern(mu, sigma):
    """Average the class response over stored carbon for a unit atmosphere."""
    log_rate = mu - sigma**2 + sigma * NODES
    return np.sum(WEIGHTS * expit(log_rate - LOG_LAMBDA))


def draw_curve(ax, sigma, mu, label_sigma, label, color, reference=False):
    ax.plot(sigma, mu, color=color, linewidth=2.3 if reference else 1.15,
            alpha=1 if reference else .8, zorder=3 if reference else 1)
    angle = np.degrees(np.arctan(np.interp(label_sigma, sigma, np.gradient(mu, sigma))))
    ax.text(label_sigma, np.interp(label_sigma, sigma, mu), label,
            rotation=angle, transform_rotates_text=True, rotation_mode="anchor",
            color=color, fontsize=9, weight="bold" if reference else "normal",
            ha="center", va="center", zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})


def main():
    data = read_output(REFITS).query("model == 'lognormal'")
    turnover_ref = np.exp(np.log(data.turnover).mean())
    fm_ref = data.fm.mean()
    def fm_error(s):
        return fraction_modern(s**2 / 2 - np.log(turnover_ref), s) - fm_ref

    sigma_ref = brentq(fm_error, 1.72, 3.23)
    # The broadest exact sigma over the plotted range (soil_diskin.exact_width); brentq's own root is kept when it
    # is that one.
    roots = exact_roots(fm_error, within(SIGMA_GRID, lambda s: 1.72 <= s <= 3.23), tol=1e-10)
    if pick(roots, [(sigma_ref, abs(fm_error(sigma_ref)) <= 1e-10, 0.)]) is None:
        sigma_ref = roots[-1].x
    mu_ref = sigma_ref**2 / 2 - np.log(turnover_ref)
    sigma = np.sort(np.r_[np.linspace(1.72, 3.23, 250), sigma_ref])
    regression = linregress(data.sd_log_k, data.mean_log_k)

    fig, (turnover_ax, fm_ax) = plt.subplots(2, 1, figsize=(6.8, 7.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=.107, right=.985, top=.90, bottom=.080, hspace=.35)
    for ax in (turnover_ax, fm_ax):
        ax.set(xlim=(sigma[0], sigma[-1]), ylim=(-4.1, 4.8), ylabel="Mean log rate, μ")
        ax.set_xticks(np.arange(1.8, 3.21, .2))
        ax.set_yticks([-4, -2, 0, 2, 4])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#818991")
        ax.tick_params(color="#818991", labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(color="#E3E7E9", linewidth=.55)
        points = ax.scatter(data.sd_log_k, data.mean_log_k, s=20, facecolor="#667681",
                            edgecolor="white", linewidth=.45, alpha=.73, zorder=2)
        trend, = ax.plot(sigma, regression.intercept + regression.slope * sigma,
                         color="#343C42", linestyle=(0, (4, 3)), linewidth=1.35, zorder=4)
        ref = ax.scatter(sigma_ref, mu_ref, marker="D", s=45, facecolor="white",
                         edgecolor="#172027", linewidth=1.4, zorder=5)

    turnover_ax.set_title("A   Turnover time (years)", loc="left", fontsize=13, weight="bold", pad=8)
    turnover_ax.tick_params(labelbottom=True)
    for years, label_sigma in [(5, 1.94), (10, 2.10), (turnover_ref, 1.93), (30, 2.88), (60, 3.05)]:
        label = f"{years:.2f}" if years == turnover_ref else f"{years:d}"
        mu = sigma**2 / 2 - np.log(years)
        draw_curve(turnover_ax, sigma, mu, label_sigma, label, COLORS["turnover"], years == turnover_ref)

    fm_ax.set_title("B   Soil radiocarbon (fraction modern)", loc="left", fontsize=13, weight="bold", pad=8)
    fm_ax.set_xlabel("Spread of incoming log rates, σ", labelpad=6)
    for level, label_sigma in [(.50, 3.04), (.70, 2.94), (.80, 2.18),
                               (.85, 2.93), (fm_ref, 2.76), (.95, 2.13)]:
        mu = np.array([brentq(lambda m: fraction_modern(m, s) - level, -20, 20) for s in sigma])
        label = f"{level:.5f}" if level == fm_ref else f"{level:.2f}"
        draw_curve(fm_ax, sigma, mu, label_sigma, label, COLORS["radiocarbon"], level == fm_ref)

    fig.legend([points, trend, ref], [f"{len(data)} shuffle-run fits", f"Observed slope {regression.slope:.2f}",
                                     "Fixed-atmosphere reference"],
               loc="upper center", bbox_to_anchor=(.52, .985), ncol=3, frameon=False,
               fontsize=9, handlelength=1.8, columnspacing=1.6, handletextpad=.5)
    for ext in ("png", "svg"):
        fig.savefig(ROOT / "figures/experimental" / f"lognormal_constraint_isolines.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
