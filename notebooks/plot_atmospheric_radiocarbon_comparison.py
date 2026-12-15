"""Recreate the three-panel atmospheric radiocarbon comparison from source data.

Run: python -m notebooks.plot_atmospheric_radiocarbon_comparison
Or: snakemake figures/atmospheric_radiocarbon_comparison.png --cores 1

Hua curves average available months within each calendar year, then average
zones equally within each hemisphere, matching the supplied figure. These are
not area-weighted hemispheric means. Endpoint years 1941 and 2019 are partial.
The black line shows the raw pipeline CSV with post steps in calendar time;
it does not redefine the model's interpolation in years before 2000.
See docs/notes/atmospheric_radiocarbon_comparison.md for source details.
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data/atmospheric_radiocarbon"
OUTPUT = ROOT / "figures/atmospheric_radiocarbon_comparison"
HUA_URL = (
    "https://static.cambridge.org/content/id/urn:cambridge.org:id:"
    "article:S0033822221000953/resource/name/S0033822221000953sup002.xls"
)
GRAVEN_URL = "https://gmd.copernicus.org/articles/10/4405/2017/gmd-10-4405-2017-supplement.zip"
ZONES = {
    "NH zone 1": "hua_nh_zone_1",
    "NH zone 2": "hua_nh_zone_2",
    "NH zone 3": "hua_nh_zone_3",
    "SH zone 3": "hua_sh_zone_3",
    "SH zone 1-2": "hua_sh_zone_1_2",
}


def load_hua(path):
    """Read monthly Delta14C (not F14C); retain counts of available months."""
    annual = []
    with pd.ExcelFile(path, engine="xlrd") as workbook:
        for sheet, column in ZONES.items():
            monthly = pd.read_excel(workbook, sheet_name=sheet, skiprows=5,
                                    header=None, usecols=[1, 2])
            monthly.columns = ["decimal_year", "delta14c"]
            values = monthly.to_numpy(dtype=float)
            if not np.isfinite(values).all() or not np.all(np.diff(values[:, 0]) > 0):
                raise ValueError(f"Missing or unordered monthly data in {sheet}")
            monthly["year"] = np.floor(monthly.decimal_year).astype(int)
            grouped = monthly.groupby("year").delta14c.agg(["mean", "count"])
            annual.append(grouped.rename(columns={"mean": column, "count": column + "_months"}))
    annual = pd.concat(annual, axis=1)
    if annual.isna().any().any():
        raise ValueError("Hua zones have different calendar-year coverage")
    for hemisphere in ["nh", "sh"]:
        columns = [column for column in ZONES.values() if column.startswith(f"hua_{hemisphere}_")]
        annual[f"hua_{hemisphere}_mean"] = annual[columns].mean(axis=1, skipna=False)
    return annual


def load_graven(path):
    """Read original annual Table S1; map midyear dates YYYY.5 to year labels."""
    with ZipFile(path) as archive, archive.open("TableS1.csv") as source:
        annual = pd.read_csv(source, skiprows=[0, 1, 2, 4])
    annual = annual.rename(columns={
        "Date": "graven_decimal_year",
        "NH Delta14co2": "graven_nh",
        "Tropics Delta14co2": "graven_tropics",
        "SH Delta14co2": "graven_sh",
    }).drop(columns="Global delta13co2")
    if not np.isfinite(annual.to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-numeric Graven data")
    if not np.allclose(annual.graven_decimal_year % 1, .5):
        raise ValueError("Expected Graven annual means at midyear")
    annual["year"] = np.floor(annual.graven_decimal_year).astype(int)
    if annual.year.duplicated().any():
        raise ValueError("Duplicate Graven calendar years")
    return annual.set_index("year").sort_index()


def comparison_table(pipeline_path, hua_path, graven_path):
    pipeline = pd.read_csv(pipeline_path, header=0, names=["year", "pipeline"])
    if (not np.isfinite(pipeline.to_numpy(dtype=float)).all()
            or pipeline.year.duplicated().any() or not (pipeline.year % 1 == 0).all()):
        raise ValueError("Expected unique, finite annual pipeline records")
    pipeline = pipeline.set_index("year").sort_index()
    hua = load_hua(hua_path)
    graven = load_graven(graven_path)
    # Keep one preceding year for the figure's 1940 left edge, no extrapolation.
    table = pd.concat([pipeline, hua, graven], axis=1).loc[hua.index.min() - 1:hua.index.max()]
    for hemisphere in ["nh", "sh"]:
        table[f"pipeline_minus_hua_{hemisphere}"] = table.pipeline - table[f"hua_{hemisphere}_mean"]
    table.index.name = "year"
    return table


def plot_comparison(table):
    # Local styles reproduce the supplied image without changing other figures.
    style = {
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12,
        "axes.labelsize": 11, "axes.linewidth": 1.2, "legend.fontsize": 11,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    }
    red, blue = "#bf7869", "#788fb1"
    curves = [
        ("hua_nh_mean", "Hua et al. 2022, NH mean", red, "-"),
        ("hua_sh_mean", "Hua et al. 2022, SH mean", blue, "-"),
        ("graven_nh", "Graven et al. 2017, NH", "#ad817a", ":"),
        ("graven_tropics", "Graven et al. 2017, tropics", "#8a9e83", ":"),
        ("graven_sh", "Graven et al. 2017, SH", "#82939c", ":"),
    ]
    with plt.rc_context(style):
        fig = plt.figure(figsize=(12.8, 9.1))
        grid = fig.add_gridspec(2, 2)
        axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]),
                fig.add_subplot(grid[1, 1])]
        pipeline = table.pipeline.dropna()
        for ax in axes[:2]:
            ax.step(pipeline.index, pipeline, where="post", color="black", lw=2.8,
                    label="pipeline record (data/14C_atm.csv)")
            for column, label, color, linestyle in curves:
                series = table[column].dropna()
                ax.plot(series.index, series, color=color, ls=linestyle, lw=1.6, label=label)
            ax.set_ylim(-75, 990)
            ax.set_yticks(np.arange(0, 1000, 200))
            ax.set_xlabel("year", labelpad=2)

        full, peak, difference = axes
        hua_years = table.hua_nh_mean.dropna().index
        full.set_title(f"overlap with Hua et al. 2022 ({hua_years.min()}–{hua_years.max()})", pad=6)
        full.set_ylabel(r"atmospheric $\Delta^{14}$C (‰)")
        full.set_xlim(1940, 2022)
        full.set_xticks(np.arange(1940, 2021, 10))
        full.legend(loc="upper right", frameon=False)
        end = int(pipeline.index.max())
        full.axvline(end, color="0.3", ls="--", lw=.8)
        full.text(end + .5, 405, f"pipeline record\nends {end}", va="center")

        peak.set_title("bomb peak", pad=6)
        peak.set_ylabel(r"$\Delta^{14}$C (‰)")
        peak.set_xlim(1950, 1980)
        peak.set_xticks(np.arange(1950, 1981, 5))

        difference.set_title("pipeline record minus Hua et al. 2022", pad=6)
        for hemisphere, color in [("nh", red), ("sh", blue)]:
            series = table[f"pipeline_minus_hua_{hemisphere}"].dropna()
            difference.plot(series.index, series, color=color, lw=1.6,
                            label=f"pipeline − Hua {hemisphere.upper()}")
        difference.axhline(0, color="0.3", lw=.8)
        difference.set(xlim=(1945, 2014), ylim=(-120, 645), xlabel="year",
                       ylabel=r"difference in $\Delta^{14}$C (‰)")
        difference.set_xticks(np.arange(1950, 2011, 10))
        difference.set_yticks(np.arange(-100, 601, 100))
        difference.legend(loc="upper right", frameon=False)

        fig.subplots_adjust(left=.08, right=.993, bottom=.065, top=.968,
                            hspace=.235, wspace=.28)
        for ax, letter, offset in zip(axes, "ABC", [-.08, -.182, -.182]):
            ax.text(offset, 1.055, letter, transform=ax.transAxes, fontsize=15, va="top")
    return fig


def main(pipeline, source_dir, output):
    hua = source_dir / "hua_2022_monthly.xls"
    graven = source_dir / "graven_2017_supplement.zip"
    table = comparison_table(pipeline, hua, graven)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output.with_suffix(".csv"), float_format="%.12g")
    sources = [(pipeline, None), (hua, HUA_URL), (graven, GRAVEN_URL)]
    metadata = {
        "units": "Delta14C, per mil",
        "sources": [{"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                     "url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for path, url in sources],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hua_aggregation": "Mean of available monthly Delta14C in each calendar year per zone; "
                           "unweighted mean of 3 NH or 2 SH zones. No area or day weighting.",
        "hua_partial_years": {column: {str(year): int(count) for year, count in table[column].dropna().items()
                                      if count < 12}
                              for column in table if column.endswith("_months")},
        "graven_alignment": "Original dates YYYY.5 relabeled YYYY for calendar-year comparison; "
                            "original dates retained in CSV.",
        "pipeline_display": "Raw CSV, calendar-year post steps; no model interpolator changes.",
        "differences": "Pipeline minus Hua at matching integer calendar-year labels; no extrapolation.",
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    fig = plot_comparison(table)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(output.with_suffix("." + extension), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {output}.{{png,pdf,svg,csv,json}}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, default=ROOT / "data/14C_atm.csv")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Output path stem (without extension).")
    main(**vars(parser.parse_args()))
