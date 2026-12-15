"""Draw the depth-resolved statistics from the paired-permutation summary."""

import matplotlib as mpl
from matplotlib.figure import Figure

from notebooks.experimental.kinetics_plot import KINETICS_STYLE


def save_stats_table(summary, path):
    """Save matched scores and the median and central 95% of each shuffle."""
    layers = summary.loc[summary.cohort.eq("depth_resolved")]
    n_layers, = layers.n_records.unique()
    n_draws, = layers.permutations.unique()
    rows = layers.set_index(["metric", "shuffle"], verify_integrity=True)
    metrics = [
        ("fl_rmse", "Exact CDF RMSE", .685),
        ("fl_rho", r"Spearman $\rho(x,y)$", .60),
        ("ln_scaling_rmse", r"Gaussian scaling RMSE, $\Phi(z)$", .447),
        ("ln_rho", r"Spearman $\rho(z,f_{\mathrm{new}}^{\mathrm{obs}})$", .362),
        ("ln_exact_rmse", "Exact CDF RMSE", .277),
    ]
    with mpl.rc_context(KINETICS_STYLE):
        fig = Figure(figsize=(10.8, 4.5))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(.18, 1))
        ax.axis("off")
        # STIX includes bold table headings and typographic minus signs.
        def label(x, y, value, size=13, **kw):
            ax.text(x, y, value, fontsize=size, va="center", family="STIXGeneral", **kw)

        left, matched, pooled, within = .04, .47, .661, .866
        label(left, .94, "Depth-resolved paired-permutation statistics", 21)
        label(left, .875, f"{n_layers:,} sampled layers. "
              f"Each shuffle column gives the median [central 95% interval] of {n_draws:,} permutations.",
              13, color="#444444")
        for x, heading in [(left, "Metric"), (matched, "Original data"),
                           (pooled, "All data shuffle"), (within, "Within-profile shuffle")]:
            label(x, .801, heading, 14, weight="bold", ha="left" if x == left else "center")
        for y, title in [(.739, r"FL ($\alpha=1$)"), (.502, "Lognormal")]:
            ax.axhspan(y - .025, y + .025, xmin=.033, xmax=.97, color="#edf0f1", lw=0)
            label(left, y, title, 13, weight="bold", color="#273e48")
        for metric, title, y in metrics:
            label(left + .015, y, title)
            observed = rows.loc[(metric, "pooled"), "matched"]
            label(matched, y, f"{observed:.4f}".replace("-", "−"), ha="center")
            for scheme, x in [("pooled", pooled), ("within_profile", within)]:
                row = rows.loc[(metric, scheme)]
                label(x, y + .012, f"{row.null_median:.4f}".replace("-", "−"), ha="center")
                interval = f"[{row.null_q025:.4f}, {row.null_q975:.4f}]".replace("-", "−")
                label(x, y - .020, interval, 11, ha="center", color="#444444")
        ax.hlines([.775, .215], .033, .97, color="#667076", linewidth=.7)
        fig.savefig(path, dpi=200)
