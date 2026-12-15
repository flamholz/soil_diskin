"""Scale observed radiocarbon age and turnover independently in the 5 km fits.

Run from the project root with
    .venv/bin/python -m notebooks.experimental.ar_turnover_scaling
Add --positive-ages-only to scale ages for Fm <= 1 and retain the measured
Fm for enriched records at every turnover. This trial is saved in positive_age_only/.
Use --bomb-reference soil or --bomb-reference atmosphere for a common reference B.
Both scale ln(B/Fm) by c_Ar for every record, with targets B*(Fm/B)**c_Ar.
The soil reference is the largest Fm a single steady-state pool can retain in 2000.
The atmospheric reference is the highest input-year Fm surviving to 2000.

Under the default scaling, Ar = -ln(Fm)/lambda and the new Fm target is Fm**c_Ar.
Refit each model to that target and c_T * T at fixed historical atmosphere.
Use the broadest matching rate distribution when the bomb pulse gives multiple
solutions. Score observed f_new at the original labeling duration with equal
weight per record. Bulk scores require every record to fit. Depth scores use
every matched observation when fewer than 5% of individual layer observations fail.
surface.csv stores these figure values in rmse_displayed and the original
all-record scores in rmse_fnew.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from notebooks.experimental.ar_turnover_site_coverage import complete_site_scores, masked_rmse, site_layer_index
from notebooks.experimental.depth_paired_permutation import SOURCE, aligned_fits
from notebooks.experimental.kinetics_plot import ROOT
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.experimental.radiocarbon import decayed_atmospheric_peak, scaled_fraction_modern
from soil_diskin.radiocarbon_utils import load_atm14c
from soil_diskin.experimental.pipeline_tables import read_output


OUTPUT = ROOT / "figures/experimental/ar_turnover_scaling"
FACTORS = np.logspace(-1, 1, 81)
MODEL_LABEL = {"fl": r"FL power law ($\alpha=1$)", "lognormal": "Lognormal"}
COHORT_LABEL = {"bulk": "Bulk", "depth_resolved": "Depth-resolved"}
DEPTH_MAX_FAILED_PCT = 5


def score_model(model, baseline, factors, atmosphere, *, positive_ages_only=False, reference_fm=1.):
    if model == "fl":
        from notebooks.experimental.scaled_fl_radiocarbon import fl_predictions as predict
    else:
        from notebooks.experimental.scaled_lognormal_radiocarbon import ln_predictions as predict
    tables = []
    unit = np.flatnonzero(factors == 1.).item()
    for cohort in COHORT_LABEL:
        data, fl, ln = aligned_fits(baseline, cohort)
        saved = fl if model == "fl" else ln
        turnover = data.turnover_years.to_numpy()
        age = -np.log(data.fm.to_numpy()) / LAMBDA_14C
        scaled_age = -np.log(scaled_fraction_modern(data.fm, factors, reference_fm)) / LAMBDA_14C
        groups = [(np.ones(len(data), dtype=bool), factors)]
        if positive_ages_only:
            enriched = data.fm.to_numpy() > 1
            scaled_age[:, enriched] = age[enriched]
            groups = [(~enriched, factors), (enriched, np.array([1.]))]
        groups = [(rows, data.loc[rows], scales) for rows, scales in groups if rows.any()]
        if cohort == "depth_resolved":
            sites = site_layer_index(data)
            baseline_sq = (saved.predicted_fnew - data.observed).to_numpy() ** 2
        for c_t in factors:
            pred = np.empty((len(factors), len(data)))
            for rows, subset, scales in groups:
                values = predict(subset, c_t, scales, atmosphere, reference_fm=reference_fm)
                if values.shape != (len(scales), len(subset)) or np.isinf(values).any():
                    raise ValueError("Expected one finite prediction or NaN per target pair.")
                # A single age factor broadcasts the fit at this turnover over the age axis.
                pred[:, rows] = values
            match = np.isfinite(pred)
            if ((pred[match] < 0) | (pred[match] > 1)).any():
                raise ValueError("Predicted new-carbon fraction outside [0, 1].")
            if c_t == 1:
                np.testing.assert_allclose(pred[unit], saved.predicted_fnew, atol=2e-7, rtol=0)
            residual_sq = (pred - data.observed.to_numpy())**2
            rmse = np.sqrt(np.mean(residual_sq, axis=1))
            scores = dict(
                cohort=cohort, model=model, c_T=c_t, c_Ar=factors,
                log10_c_T=np.log10(c_t), log10_c_Ar=np.log10(factors),
                n_records=len(data), n_matched=match.sum(axis=1),
                n_T_gt_Ar=(c_t * turnover > scaled_age).sum(axis=1),
                rmse_fnew=rmse, rmse_displayed=rmse,
            )
            if cohort == "depth_resolved":
                depth = complete_site_scores(pred, residual_sq, baseline_sq, sites)
                allowed = depth["n_failed_layers"] * 100 < DEPTH_MAX_FAILED_PCT * len(data)
                scores.update(depth, rmse_displayed=np.where(allowed, depth["rmse_matched_layers"], np.nan))
                scores["rmse_baseline_matched_layers"] = masked_rmse(baseline_sq, match)
            tables.append(pd.DataFrame(scores))
        print(f"Scored {model}, {cohort} ({len(data)} records)", flush=True)
    return pd.concat(tables, ignore_index=True)


def summarize(surface):
    rows = []
    for (cohort, model), grid in surface.groupby(["cohort", "model"], sort=False):
        feasible = grid.dropna(subset="rmse_displayed")
        baseline = feasible.loc[feasible.c_T.eq(1) & feasible.c_Ar.eq(1)].iloc[0]
        best = feasible.loc[feasible.rmse_displayed.idxmin()]
        baseline_on_best = (best.rmse_baseline_matched_layers if cohort == "depth_resolved"
                            else baseline.rmse_fnew)
        rows.append(dict(cohort=cohort, model=model, n_records=int(best.n_records),
                         n_grid=len(grid), n_full_cohort=grid.rmse_fnew.count(), n_displayed=len(feasible),
                         n_T_gt_Ar_unscaled=int(baseline.n_T_gt_Ar),
                         rmse_unscaled=baseline.rmse_fnew, c_T_best=best.c_T,
                         c_Ar_best=best.c_Ar, rmse_best=best.rmse_displayed,
                         rmse_unscaled_on_best_records=baseline_on_best,
                         relative_reduction=1 - best.rmse_displayed / baseline_on_best))
    return pd.DataFrame(rows)


def surface_figure(surface, output, coverage=False, *, positive_ages_only=False, bomb_reference=None):
    fig = Figure(figsize=(9.6, 8.0 if coverage else 8.8), layout="constrained")
    if coverage:
        panels = fig
    else:
        panels, key = fig.subfigures(2, 1, height_ratios=[1, .065])
    axes = panels.subplots(2, 2, sharex=True, sharey=True)
    low, high = surface.rmse_displayed.min(), surface.rmse_displayed.max()
    max_missing = (surface.n_records - surface.n_matched).max()
    norm = (colors.SymLogNorm(linthresh=1, vmin=0, vmax=max_missing) if coverage
            else colors.PowerNorm(0.60, low, high))
    grey = "#e3e6e8"
    for row, cohort in zip(axes, COHORT_LABEL, strict=True):
        for ax, model in zip(row, MODEL_LABEL, strict=True):
            data = surface.loc[surface.cohort.eq(cohort) & surface.model.eq(model)]
            data = data.assign(n_missing=data.n_records - data.n_matched)
            matrix = data.pivot(index="log10_c_Ar", columns="log10_c_T",
                                values="n_missing" if coverage else "rmse_displayed")
            x, y = matrix.columns.to_numpy(), matrix.index.to_numpy()
            ax.set_facecolor(grey)
            im = ax.pcolormesh(x, y, matrix, shading="nearest", norm=norm,
                               cmap="cividis_r" if coverage else "viridis_r", rasterized=True)
            if coverage:
                # Mark the cells where the full cohort can be calibrated.
                full = (matrix.to_numpy() == 0).astype(float)
                if full.min() != full.max():
                    ax.contour(x, y, full, levels=[.5], colors=["#38454e"], linewidths=1.3)
            else:
                best = data.loc[data.rmse_displayed.idxmin()]
                ax.contour(x, y, matrix, levels=[best.rmse_displayed * 1.05],
                           colors=["#38454e"], linewidths=1.15, corner_mask=False)
                ax.plot(best.log10_c_T, best.log10_c_Ar, "*", color="#faac32",
                        mec="#232a30", mew=.75, ms=13, zorder=4)
            ax.plot(0, 0, "o", mfc="white", mec="#38454e", ms=6.3, mew=1, zorder=5)
            ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal",
                   xticks=np.arange(-1, 1.1, .5), yticks=np.arange(-1, 1.1, .5))
            if coverage:
                title = f"{COHORT_LABEL[cohort]} (n={data.n_records.iloc[0]}) · {MODEL_LABEL[model]}"
            elif cohort == "bulk":
                title = f"Bulk · {MODEL_LABEL[model]}\nGray if any of {data.n_records.iloc[0]} records fails"
            else:
                n_records = int(data.n_records.iloc[0])
                min_records = n_records - (n_records * DEPTH_MAX_FAILED_PCT - 1) // 100
                title = (f"Depth-resolved · {MODEL_LABEL[model]}\n"
                         f"{DEPTH_MAX_FAILED_PCT}% cutoff · ≥{min_records} of {n_records} observations")
            ax.set_title(title, fontsize=12 if coverage else 11.5, loc="left")
            ax.tick_params(labelsize=9, length=3)
    ylabel = r"$\log_{10} c_{A_r}$"
    if bomb_reference:
        ylabel = r"Peak-relative age multiplier, $\log_{10} c$"
    elif positive_ages_only:
        ylabel = r"Positive apparent-age multiplier, $\log_{10} c_A$"
    for row in axes:
        row[0].set_ylabel(ylabel)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\log_{10} c_T$")
    bar = panels.colorbar(im, ax=axes, shrink=.74, aspect=28, pad=.025)
    bar.set_label("Records without a matching calibration" if coverage
                  else r"RMSE in $f_{\mathrm{new}}$ (fraction)")
    if coverage:
        ticks = [v for v in [0, 1, 2, 5, 10, 25, 50, 100, 200, 400] if v <= max_missing]
        bar.set_ticks(ticks, labels=[str(v) for v in ticks])
    items = [Line2D([], [], marker="o", ls="", mfc="white", mec="#38454e", label="Data")]
    if coverage:
        items.append(Line2D([], [], color="#596973", label="Full-cohort boundary"))
        fig.legend(handles=items, loc="outside lower center", frameon=False, ncols=2, fontsize=9)
    else:
        items.extend([Line2D([], [], marker="*", ls="", color="#faac32", mec="#232a30",
                             ms=12, label="Minimum RMSE"),
                      Line2D([], [], color="#596973", label="5% above minimum RMSE")])
        key.legend(handles=items, loc="center left", bbox_to_anchor=(.07, .5),
                   frameon=False, ncols=3, fontsize=9)
        key.legend(handles=[Patch(facecolor=grey, label="can't fit 5% of the data or more.")],
                   loc="center right", bbox_to_anchor=(.96, .5), frameon=False,
                   title="Depth shading", alignment="left", title_fontsize=9, fontsize=9)
    if bomb_reference:
        title = ("Calibration coverage" if coverage else "New-carbon RMSE") + " under peak-relative scaling"
        name = "Single-pool soil maximum" if bomb_reference == "soil" else "Decay-adjusted atmospheric peak"
        title += "\n" + name + rf" $B={surface.reference_fm.iloc[0]:.4f}$"
    elif positive_ages_only:
        title = "Calibration coverage for positive-age scaling" if coverage else "Sensitivity to turnover and positive apparent age"
        title += "\n" + r"Enriched observations retain their measured $F_m$"
    else:
        title = ("Coverage of scaled turnover and radiocarbon targets" if coverage
                 else "Sensitivity to turnover and apparent radiocarbon age")
    fig.suptitle(title, fontsize=15 if positive_ages_only or bomb_reference else 16, fontweight="semibold")
    fig.savefig(output, dpi=180)
    if not coverage:
        fig.savefig(output.with_suffix(".pdf"))


def main(output: Path = OUTPUT, *, positive_ages_only=False, bomb_reference=None):
    if bomb_reference not in (None, "soil", "atmosphere") or (positive_ages_only and bomb_reference):
        raise ValueError("Select one radiocarbon scaling convention")
    atmosphere = load_atm14c(ROOT / "data/14C_atm_annot.csv")
    reference_fm = 1.
    peak_turnover = None
    if positive_ages_only:
        output = output / "positive_age_only"
    elif bomb_reference:
        output = output / f"bomb_peak_{bomb_reference}"
        if bomb_reference == "soil":
            from soil_diskin.experimental.lognormal import single_pool_radiocarbon_peak
            reference_fm, peak_turnover = single_pool_radiocarbon_peak(atmosphere)
        else:
            reference_fm = decayed_atmospheric_peak(atmosphere)
    records = read_output(SOURCE)
    baseline = records.loc[records.npp_multiplier.eq(1)]
    surface = pd.concat([score_model(model, baseline, FACTORS, atmosphere, positive_ages_only=positive_ages_only,
                                     reference_fm=reference_fm)
                         for model in MODEL_LABEL], ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(surface)
    if bomb_reference:
        surface["reference_fm"] = summary["reference_fm"] = reference_fm
        summary["reference_apparent_age_years"] = -np.log(reference_fm) / LAMBDA_14C
        if peak_turnover is not None:
            summary["reference_pool_turnover_years"] = peak_turnover
    surface.to_csv(output / "surface.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    for filename, coverage in [("rmse_surface.png", False), ("coverage.png", True)]:
        surface_figure(surface, output / filename, coverage=coverage,
                       positive_ages_only=positive_ages_only, bomb_reference=bomb_reference)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--positive-ages-only", action="store_true",
                       help="Scale positive apparent ages and retain the measured Fm when Fm > 1.")
    modes.add_argument("--bomb-reference", choices=("soil", "atmosphere"),
                       help="Scale every apparent age relative to the selected bomb-enrichment maximum.")
    main(**vars(parser.parse_args()))
