"""Plot Balesdent F_new scores and counts of records matching turnover and Fm.

From the repository root, run the bulk_powerlaw_alpha_rmse and
depth_powerlaw_alpha_rmse modules in notebooks.experimental, then run
python -m notebooks.experimental.plot_powerlaw_alpha_rmse.
For the jointly calibrated range, run powerlaw_full_match_range first and
pass --full-match to this plotting module.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from soil_diskin.experimental.pipeline_tables import read_output


ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / "results/experimental/generalized_powerlaw_alpha_sweep"
OUTPUT = ROOT / "figures/experimental/generalized_powerlaw_alpha_rmse"


def main(full_match=False):
    output = OUTPUT
    xlim = (.05, 1.30)
    if full_match:
        joint = read_output(SCORES / "full_match.csv").sort_values("alpha")
        for cohort in ("bulk", "depth"):
            if joint.empty or not joint[f"{cohort}_n_exact"].eq(joint[f"{cohort}_n"]).all():
                raise ValueError(f"Expected complete calibration for {cohort} at every exponent")
        xlim = (joint.alpha.min(), joint.alpha.max())
        output = OUTPUT.with_name(OUTPUT.name + "_full_match")
    fig, (rmse_axis, bulk_count, depth_count) = plt.subplots(
        3, 1, figsize=(9.2, 7.5), sharex=True, height_ratios=[3.4, 1, 1])
    fig.subplots_adjust(left=.115, right=.905, bottom=.145, top=.86, hspace=.42)
    zoom = rmse_axis.inset_axes([.48, .58, .50, .39] if full_match else [.48, .49, .50, .47])
    for name, label, color, marker, count_axis in [
        ("bulk", "Bulk", "#176482", "o", bulk_count),
        ("depth", "Depth-resolved", "#ac491b", "D", depth_count),
    ]:
        if full_match:
            metrics = {f"{name}_{key}": key for key in ("rmse", "n", "n_exact")}
            df = joint.rename(columns=metrics)
        else:
            df = read_output(SCORES / f"{name}.csv").sort_values("alpha")
        if (df.empty or df.n.nunique() != 1 or df.n.iloc[0] <= 0
                or not np.isfinite(df[["alpha", "rmse", "n_exact"]]).all().all()
                or not df.n_exact.between(0, df.n).all()):
            raise ValueError(f"Invalid scores or calibration counts for {name}")
        best = df.loc[df.rmse.idxmin()]
        for ax in (rmse_axis, zoom):
            ax.plot(df.alpha, df.rmse, lw=2, color=color, label=f"{label}  ($n$ = {int(best.n)})")
            ax.plot(best.alpha, best.rmse, marker=marker, ms=5.5, color=color,
                    mec="white", mew=.7, zorder=3)
        zoom.annotate(f"{best.alpha:.3f}", (best.alpha, best.rmse), xytext=(0, 5),
                      textcoords="offset points", ha="center", color=color, fontsize=8)
        total = int(best.n)
        count_axis.plot(df.alpha, df.n_exact, color=color, lw=1.6, marker=".", ms=3.5)
        count_axis.set_title(f"{label} records matching turnover and radiocarbon",
                             loc="left", fontsize=10, pad=4)
        count_scale = 10 ** np.floor(np.log10(total / 2))
        mid_tick = round(total / (2 * count_scale)) * count_scale
        count_axis.set(yticks=[0, mid_tick, total], ylim=(-total * .065, total * 1.08))
        last = df.iloc[-1]
        count_axis.annotate(f"{int(last.n_exact)}/{total}", (last.alpha, last.n_exact),
                            xytext=(6, 0), textcoords="offset points", va="center",
                            color=color, fontsize=9, annotation_clip=False)
        if name == "bulk" and not full_match:
            sensitivity = df.dropna(subset=["rmse_relaxed_floor", "n_exact_relaxed_floor"])
            if sensitivity.empty:
                raise ValueError("Run the bulk sweep to compute the short-timescale sensitivity")
            ls = dict(color="#4e636a", lw=1.6, ls=(0, (4, 2)))
            rmse_axis.plot(sensitivity.alpha, sensitivity.rmse_relaxed_floor, **ls,
                           label=r"Bulk, lower $t_{\min}$ floor")
            count_axis.plot(sensitivity.alpha, sensitivity.n_exact_relaxed_floor, **ls)
            dip = sensitivity.loc[sensitivity.rmse.idxmin()]
            rmse_axis.annotate(f"α = {dip.alpha:g}", (dip.alpha, dip.rmse),
                               xytext=(4, -12), textcoords="offset points", color=color, fontsize=8)
            count_axis.annotate(f"{int(dip.n_exact)}/{total}", (dip.alpha, dip.n_exact),
                                xytext=(0, 9), textcoords="offset points",
                                ha="center", color=color, fontsize=9)
    for ax in (rmse_axis, bulk_count, depth_count):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", lw=.65)
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
    rmse_axis.set(xlim=xlim, ylabel=r"RMSE of $F_{\mathrm{new}}$")
    zoom.set(xlim=(.73, 1.02), ylim=(.101, .156), xticks=[.75, .85, .95, 1.],
             yticks=[.11, .13, .15])
    zoom.tick_params(labelsize=7, pad=1, length=2)
    zoom.text(.025, .96, "Near the minima", transform=zoom.transAxes, va="top", fontsize=8)
    for spine in zoom.spines.values():
        spine.set_color("#b2b2b2")
    if full_match:
        # Keep both verified endpoints legible alongside the usual decimal ticks.
        ticks = [xlim[0], *(v for v in np.arange(0., 1.31, .1)
                            if xlim[0] + .055 < v < xlim[1] - .055), xlim[1]]
        depth_count.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
    else:
        depth_count.xaxis.set_major_locator(MultipleLocator(.1))
    depth_count.set_xlabel(r"Power-law exponent $\alpha$")
    fig.suptitle("Generalized power law on the Balesdent data", x=.115, y=.975,
                 ha="left", fontsize=16, fontweight="semibold")
    handles, labels = rmse_axis.get_legend_handles_labels()
    order = [0, 1] if full_match else [0, 2, 1]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper left", bbox_to_anchor=(.108, .938), frameon=False, ncol=3, fontsize=9)
    note = (f"Every record matches both calibration targets at each plotted exponent "
            f"from {xlim[0]:g} to {xlim[1]:g}.\n"
            "Both relative errors are below 10⁻⁶ under the original calibration bounds."
            if full_match else
            "A match requires relative error below 10⁻⁶ for both targets. "
            "The dashed line lowers the bulk short-time floor\n"
            "from 10⁻⁸ to 10⁻⁸⁰ years. Every observation contributes to RMSE.")
    fig.text(.115, .035, note, fontsize=9, color="#353c40", va="bottom")
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix), dpi=230, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-match", action="store_true", help="Plot only the shared fully calibrated range")
    main(**vars(parser.parse_args()))
