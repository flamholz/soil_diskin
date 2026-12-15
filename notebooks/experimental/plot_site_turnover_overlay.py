"""Overlay bulk site turnover on the user-supplied temperature scatter plot.

Run: .venv/bin/python notebooks/experimental/plot_site_turnover_overlay.py

Turnover is 0–100 cm soil C stock / annual NPP, in years. Climate comes from
the existing WorldClim v2.1 cache. All source records are retained, including
coincident points; no location averaging or jitter is applied. The reference
is a raster, so registration uses its visible tick centers (subpixel accuracy).
Marker fills use colors sampled from the reference precipitation colorbar.
Values above its 2,000 mm/year maximum use the final (dark blue) color.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
from soil_diskin.experimental.pipeline_tables import read_output

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "graphics/turnover_temperature_reference.png"
OUTPUT = ROOT / "figures/experimental/site_turnover_temperature_overlay"
COORDS = ["Latitude", "Longitude"]


def main():
    records = read_output(ROOT / "results/all_sites_14C_turnover.csv")
    records.insert(0, "source_row", np.arange(1, len(records) + 1))
    climate = read_output(ROOT / "results/figS2_calcs.csv")[
        COORDS + ["mean_annual_temp", "annual_precip"]
    ].drop_duplicates()
    assert not climate.duplicated(COORDS).any(), "Conflicting site climate."
    data = records.merge(climate, on=COORDS, how="left", validate="many_to_one")
    assert len(data) == len(records) > 0
    assert np.isfinite(data[COORDS + ["turnover", "mean_annual_temp", "annual_precip"]]).all().all()
    assert data.turnover.gt(0).all()
    np.testing.assert_allclose(
        data.turnover, data["Ctotal_0-100estim"] / (data.NPP / 1000), rtol=1e-12
    )

    # Pixel positions are measured on the original 1002 × 1084 attachment.
    # x is linear in °C; y is linear in log10(years), increasing down the image.
    x_values = np.array([-20, -10, 0, 10, 20, 30])
    x_pixels = np.array([237, 377.5, 517.5, 658, 798, 938])
    log_y_values = np.array([0, 1, 2, 3])
    y_pixels = np.array([808.5, 611, 414, 216.5])
    x_calibration = np.polyfit(x_values, x_pixels, 1)
    y_calibration = np.polyfit(log_y_values, y_pixels, 1)
    np.testing.assert_allclose(np.polyval(x_calibration, x_values), x_pixels, atol=.3)
    np.testing.assert_allclose(np.polyval(y_calibration, log_y_values), y_pixels, atol=.3)
    data["image_x_px"] = np.polyval(x_calibration, data.mean_annual_temp)
    data["image_y_px"] = np.polyval(y_calibration, np.log10(data.turnover))
    assert data.image_x_px.between(209, 938).all(), "Site outside reference x-axis."
    assert data.image_y_px.between(81.5, 808.5).all(), "Site outside reference y-axis."

    background = plt.imread(REFERENCE)
    height, width = background.shape[:2]
    assert (width, height) == (1002, 1084), "Reference image dimensions changed."
    # The raster colorbar spans x=184..969 in 21 equal, 100-mm/year bins.
    # Its 0, 300, ... 1800 tick centers align with the edges at x=221, 333, ...
    # Sample cell interiors to avoid the black borders and antialiasing.
    edges = np.linspace(184, 969, 22)
    centers = np.rint((edges[:-1] + edges[1:]) / 2).astype(int)
    colors = np.array([
        np.median(background[956:966, x - 5:x + 6, :3], axis=(0, 1))
        for x in centers
    ])
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-100, 2001, 100), cmap.N, clip=True)
    assert data.annual_precip.ge(0).all()
    np.testing.assert_array_equal(norm([50, 450, 1950, 3569]), [1, 5, 20, 20])
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    # Integer image coordinates denote pixel centers, matching the calibration.
    ax.imshow(background, interpolation="nearest")
    # Thick red borders separate the site markers from the background cloud.
    dots = ax.scatter(
        data.image_x_px, data.image_y_px, s=72, c=data.annual_precip,
        cmap=cmap, norm=norm, edgecolor="#e60000", linewidth=2.2, zorder=3,
    )
    assert len(dots.get_offsets()) == len(data)
    np.testing.assert_array_equal(dots.get_array(), data.annual_precip)
    locations = len(data[COORDS].drop_duplicates())
    handle = Line2D(
        [], [], marker="o", linestyle="", markersize=9,
        markerfacecolor="#bbbbbb", markeredgecolor="#e60000", markeredgewidth=2.2,
        label=f"Our sites: {len(data)} records\nat {locations} locations",
    )
    color_note = Line2D(
        [], [], linestyle="",
        label="Fill: precipitation (scale below)\nAbove 2,000 mm/yr: darkest blue",
    )
    legend = ax.legend(
        handles=[handle, color_note], loc="upper center", bbox_to_anchor=(.605, .89),
        fontsize=11, frameon=True, framealpha=.96, facecolor="white",
        edgecolor="#cccccc", borderpad=.8, handletextpad=.6,
        title="Bulk turnover = soil C / NPP", title_fontsize=11,
    )
    legend.set_zorder(4)
    ax.set(xlim=(-.5, width - .5), ylim=(height - .5, -.5))
    ax.set_axis_off()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf"]:
        fig.savefig(OUTPUT.with_suffix("." + extension), dpi=200)
    plt.close(fig)
    data.to_csv(OUTPUT.with_suffix(".csv"), index=False)
    print(f"Plotted all {len(data)} records at {locations} locations; no exclusions.")
    print(f"Temperature: {data.mean_annual_temp.min():.2f}–{data.mean_annual_temp.max():.2f} °C.")
    print(f"Turnover: {data.turnover.min():.2f}–{data.turnover.max():.2f} years.")
    print(f"Precipitation: {data.annual_precip.min():.0f}–{data.annual_precip.max():.0f} mm/year; "
          f"{data.annual_precip.gt(2000).sum()} records exceed the color scale.")
    print(f"Saved {OUTPUT}.png, .pdf, .csv")


if __name__ == "__main__":
    main()
