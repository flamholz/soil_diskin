"""RMSE of the original matched FL and LN fits by rescaled labeling duration.

Run from the project root with
    .venv/bin/python -m notebooks.experimental.binned_kinetics_rmse

Use the 5 km MODIS baseline fits. Score each prediction against its own observed
fraction new before pooling squared errors. Within each cohort and time coordinate,
both models use the same observations and bins. Quantile bins include their upper
edge, and the first bin also includes the sample minimum. Tied times stay together.
"""

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from notebooks.experimental.depth_paired_permutation import SOURCE, aligned_fits
from notebooks.experimental.kinetics_plot import ROOT
from soil_diskin.experimental.pipeline_tables import read_output


OUTPUT = ROOT / "figures/experimental/binned_kinetics_rmse"
FL_COLOR, LN_COLOR, GUIDE_COLOR = "#A34320", "#135C80", "#303844"


def matched_records(baseline, cohort):
    data, fl, ln = aligned_fits(baseline, cohort)
    data["tau"] = np.log1p(data.Duration_labeling / data.t_min) / (
        np.log(data.t_max / data.t_min) - np.euler_gamma
    )
    data["z"] = ln.x
    data["fl_exact"] = fl.predicted_fnew
    data["ln_exact"] = ln.predicted_fnew
    data["ln_gaussian"] = ln.y_curve
    if not np.isfinite(data[["tau", "z", "fl_exact", "ln_exact", "ln_gaussian"]]).all().all():
        raise ValueError(f"Missing or nonfinite time or prediction in {cohort}")
    return data


def rms(values):
    return np.sqrt(np.mean(np.square(values)))


def summarize(data, coord):
    return {
        "n_records": len(data),
        "n_layer_profiles": data.profile_id.nunique() if "profile_id" in data else pd.NA,
        "time_min": data[coord].min(),
        "time_median": data[coord].median(),
        "time_max": data[coord].max(),
        "rmse_fl_exact": rms(data.fl_exact - data.observed),
        "rmse_ln_exact": rms(data.ln_exact - data.observed),
        "rmse_ln_gaussian": rms(data.ln_gaussian - data.observed),
        "rms_gaussian_minus_exact_ln": rms(data.ln_gaussian - data.ln_exact),
        "mean_exact_ln_minus_observed": (data.ln_exact - data.observed).mean(),
        "observed_min": data.observed.min(),
        "observed_max": data.observed.max(),
        "ln_exact_min": data.ln_exact.min(),
        "ln_exact_max": data.ln_exact.max(),
    }


def bin_summaries(data):
    rows = []
    for coord in ("tau", "z"):
        labels, edges = pd.qcut(data[coord], 10, labels=False, retbins=True)
        for i, group in data.groupby(labels):
            rows.append(dict(group="decile", coordinate=coord, decile=i + 1,
                             lower_edge=edges[i], upper_edge=edges[i + 1], **summarize(group, coord)))
    for name, low, high in [("all", data.z.min(), data.z.max()), ("near_zero", -0.1, 0.1)]:
        group = data.loc[data.z.between(low, high)]
        if len(group):
            rows.append(dict(group=name, coordinate="z", decile=pd.NA, lower_edge=low,
                             upper_edge=high, **summarize(group, "z")))
    return pd.DataFrame(rows)


def draw(data, bins, title):
    fig = Figure(figsize=(10.4, 4.9))
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.081, right=.985, bottom=.21, top=.75, wspace=.09)
    fig.suptitle("New-carbon fraction RMSE by rescaled labeling duration", x=.081,
                 y=.982, ha="left", fontsize=16, fontweight="bold")
    fig.text(.081, .879, title, color="#344151", fontsize=11)
    ymax = bins[["rmse_fl_exact", "rmse_ln_exact", "rmse_ln_gaussian"]].to_numpy().max()
    for ax, coord, xlabel in zip(axes, ("tau", "z"),
                                 ("FL normalized log time, τ", "LN standardized log time, z"),
                                 strict=True):
        b = bins.loc[bins.coordinate.eq(coord)]
        edges = np.r_[b.lower_edge, b.upper_edge.iloc[-1]]
        if coord == "z":
            ax.axvline(0, color="#5E6570", linestyle=":", linewidth=1.0)
            ax.text(0, 1.009, "z = 0", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color="#444D57", fontsize=9)
        for field, color, marker in [("rmse_fl_exact", FL_COLOR, "D"),
                                     ("rmse_ln_exact", LN_COLOR, "o")]:
            ax.stairs(b[field], edges, baseline=None, color=color, linewidth=1.5)
            ax.plot(b.time_median, b[field], marker, color=color, markersize=4.3)
        if coord == "z":
            ax.plot(b.time_median, b.rmse_ln_gaussian, linestyle="none", marker="s",
                    markerfacecolor="none", markeredgecolor=GUIDE_COLOR, markersize=7.6)
        ax.plot(data[coord], np.full(len(data), .017), "|", color="#546476", alpha=.30,
                transform=ax.get_xaxis_transform(), markersize=4.8, markeredgewidth=.6)
        ax.set(xlabel=xlabel, xlim=(edges[0], edges[-1]), ylim=(0, np.ceil(ymax * 20) / 20 + .004))
        ax.yaxis.set_major_locator(MultipleLocator(.05))
        ax.tick_params(length=3, color="#788390")
        ax.grid(axis="y", linewidth=.6, color="#DEE3E7")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A5AFB8")
    axes[0].set_ylabel("RMSE (fraction new)")
    fig.legend(handles=[
        Line2D([], [], color=FL_COLOR, marker="D", markersize=4, label="Exact FL (α = 1)"),
        Line2D([], [], color=LN_COLOR, marker="o", markersize=4, label="Exact LN"),
        Line2D([], [], color=GUIDE_COLOR, linestyle="none", marker="s", markerfacecolor="none",
               markersize=7, label="LN approximation Φ(z)"),
    ], loc="upper left", bbox_to_anchor=(.075, .859), ncol=3, frameon=False,
       fontsize=10, borderaxespad=0, columnspacing=1.8)
    fig.text(.081, .041, "Each step spans one decile. Markers locate the median time. "
             "Ticks along the baseline mark individual observations.", fontsize=9.4, color="#384557")
    return fig


def main():
    baseline = read_output(SOURCE).query("npp_multiplier == 1")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = []
    for cohort in ("depth_resolved", "bulk"):
        data = matched_records(baseline, cohort)
        summary = bin_summaries(data)
        bins = summary.loc[summary.group.eq("decile")]
        # Pool the squared bin errors to recover the direct RMSE on every record.
        fields = ["rmse_fl_exact", "rmse_ln_exact", "rmse_ln_gaussian"]
        pooled = summary.loc[summary.group.eq("all"), fields].iloc[0]
        for _, group in bins.groupby("coordinate"):
            assert group.n_records.sum() == len(data)
            np.testing.assert_allclose(np.average(group[fields] ** 2, axis=0, weights=group.n_records),
                                       pooled ** 2)
        counts = f"{bins.n_records.min()}–{bins.n_records.max()} per bin"
        if cohort == "depth_resolved":
            title = f"{len(data)} sampled layers from {data.profile_id.nunique()} profiles   ·   {counts}"
        else:
            title = f"{len(data)} bulk records   ·   {counts}"
        with mpl.rc_context({"font.size": 10.5, "axes.labelpad": 7, "pdf.fonttype": 42}):
            fig = draw(data, bins, title)
            for extension in ("png", "pdf"):
                fig.savefig(OUTPUT / f"{cohort}.{extension}", dpi=200)
        tables.append(summary.assign(cohort=cohort))
    table = pd.concat(tables, ignore_index=True)
    table.insert(0, "cohort", table.pop("cohort"))
    table.to_csv(OUTPUT / "rmse_summary.csv", index=False)


if __name__ == "__main__":
    main()
