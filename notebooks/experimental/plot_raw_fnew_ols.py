"""Recreate Figure 3 for bulk observations or reported Balesdent depth intervals.

The site NPP table was fetched with soil_diskin.npp.fetch_modis_npp from
commit f25741e. It averages annual MODIS MOD17A3HGF NPP (2001–2025)
over the native pixels within a 5 km radius of each bulk site.

Run with .venv/bin/python notebooks/experimental/plot_raw_fnew_ols.py from the project root.
Add --depth-resolved for a pooled fit to individual sampled layers in 0–100 cm.
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from soil_diskin.experimental.pipeline_tables import read_output
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[2]
OBSERVATIONS = ROOT / "results/processed_balesdent_2018.csv"
LAYERS = ROOT / "results/all_sites_14C_turnover_depth_resolved.csv"
SITE_NPP = ROOT / "data/balesdent_2018/modis_npp_5km_bulk.csv"
OUTPUT = ROOT / "figures/experimental/raw_fnew_ols"
# Evenly spaced colors sampled from the reference colorbar, converted to sRGB.
PALETTE = (
    "#372aad #3834cc #3841e5 #3a4ff4 #365dfe #2e6fff #197dff #0d8bfa "
    "#0199ee #00a5e8 #00b0dd #00b9cc #00c1bb #28c5a7 #3dcc8e #5bcc73 "
    "#83cc4c #a7c828 #cac100 #e4ba00 #fdb824 #ffc700 #fad700 #f8e900 #fcf900"
).split()


def observations(depth_resolved):
    data = read_output(LAYERS if depth_resolved else OBSERVATIONS)
    data = data.rename(columns={"Latitude": "latitude", "Longitude": "longitude"})
    coords = ["latitude", "longitude"]
    npp = read_output(SITE_NPP, usecols=[*coords, "NPP"])
    data[coords] = data[coords].round(8)
    npp[coords] = npp[coords].round(8)
    data = data.merge(npp, on=coords, how="left", validate="many_to_one")
    if not data["NPP"].gt(0).all():
        raise ValueError("Every site needs a positive 5 km MODIS NPP estimate.")
    site_input = data["NPP"] / 1000  # g to kg C/m²/yr
    if depth_resolved:
        # Preserve the saved fraction of site NPP allocated to each sampled interval.
        layer_share = data["input_kg_m2_yr"] / data["npp_kg_m2_yr"]
        data["turnover_years"] = data["stock_kg_m2"] / (site_input * layer_share)
        data["observed"] = data["fnew_reported"]
        eligible = (data["observed"].between(0, 1) & data["turnover_years"].gt(0)
                    & np.isfinite(data["turnover_years"]) & data["Duration_labeling"].gt(0))
        return data.loc[eligible]
    data["turnover_years"] = data["Ctotal_0-100estim"] / site_input
    data["observed"] = data["total_fnew"]
    return data


def main(depth_resolved=False):
    data = observations(depth_resolved)
    x = np.log(data["Duration_labeling"])  # Years since the transition
    y = data["observed"]
    color = np.log(data["turnover_years"])
    if not np.isfinite([x, y, color]).all() or not y.between(0, 1).all():
        raise ValueError("Each observation needs a valid duration, new-carbon fraction and turnover.")
    slope, intercept = np.polyfit(x, y, 1)

    mpl.rcParams.update({
        "font.family": "cmr10", "font.size": 12, "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.linewidth": 0.6,
        "axes.edgecolor": "#222222",
    })
    fig = Figure(figsize=(6.11, 5.76))
    ax = fig.add_axes([85 / 611, 121 / 576, 421 / 611, 399 / 576])
    # Leave room for the layer observations at exactly zero and one.
    ax.set(xlim=(1, 9), ylim=(-0.012, 1.012) if depth_resolved else (0, 1),
           xticks=range(1, 10), yticks=np.linspace(0, 1, 11))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.tick_params(direction="in", top=True, right=True, length=3.2, width=0.55, pad=4)
    ax.tick_params(axis="x", pad=6)
    ax.set_title("depth-resolved raw data" if depth_resolved else "raw data", fontsize=14, pad=7)
    xlabel = r"$\ln(\Delta t\,[\mathrm{yr}])$" if depth_resolved else r"$\ln(\Delta t[\mathrm{yr}]])$"
    ax.set_xlabel(xlabel, fontsize=12.6, labelpad=3)
    ax.set_ylabel(r"$f^{\mathrm{obs}}_{\mathrm{new},i}$", fontsize=12.4, labelpad=3)

    cmap = LinearSegmentedColormap.from_list("reference_parula", PALETTE)
    vmin, vmax = color.min(), color.max()
    ticks = np.arange(1.5, 4.1, 0.5)
    caption = "Figure 3: Raw data compared to an OLS regression line."
    output = OUTPUT
    if depth_resolved:
        vmin, vmax = np.floor(vmin), np.ceil(vmax)
        ticks = np.arange(vmin, vmax + 1)
        caption = f"Pooled OLS fit to {len(data)} layers from {data['profile_id'].nunique()} profiles."
        output = OUTPUT.with_name("raw_fnew_ols_depth_resolved")
    points = ax.scatter(x, y, c=color, cmap=cmap, vmin=vmin, vmax=vmax,
                        s=28, linewidths=0.65, edgecolors="#424242")
    endpoints = np.array([x.min(), x.max()])
    fit, = ax.plot(endpoints, intercept + slope * endpoints, color="red", lw=0.8,
                   linestyle=(0, (4.5, 4.5)), label="fit")

    data_key = Line2D([], [], linestyle="none", marker="o", markersize=3.8,
                      markerfacecolor="#00a5e8", markeredgecolor="#424242",
                      markeredgewidth=0.6, label="data")
    legend = ax.legend(handles=[data_key, fit], loc="upper left", fancybox=False,
                       framealpha=1, edgecolor="#222222", borderaxespad=0.4, fontsize=13,
                       borderpad=0.2, labelspacing=0.35, handlelength=1.45, handletextpad=0.08)
    legend.get_frame().set_linewidth(0.6)

    cax = fig.add_axes([519 / 611, 121 / 576, 14 / 611, 399 / 576])
    bar = fig.colorbar(points, cax=cax, ticks=ticks, format="%g")
    bar.ax.tick_params(direction="in", length=2.8, width=0.55, pad=3)
    bar.set_label(r"$\ln T$", fontsize=12, labelpad=4.5)
    fig.text(303 / 611, 0.065, caption,
             ha="center", va="center", family="STIXGeneral", fontsize=14.5)

    output.parent.mkdir(exist_ok=True)
    for extension in [".png", ".svg"]:
        fig.savefig(output.with_suffix(extension), dpi=200)
    print(f"n={len(data)}, slope={slope:.8f}, intercept={intercept:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth-resolved", action="store_true", help="plot individual sampled layers")
    main(parser.parse_args().depth_resolved)
