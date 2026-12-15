# Atmospheric radiocarbon figure: sources and reconstruction

This comparison uses the repository's existing `data/14C_atm.csv` and the
published numerical supplements cited in the supplied image. No curve was
digitized from the image. The reconstruction uses the existing Python pipeline.

## Reproduce

From the repository root, run:

```sh
uv run snakemake figures/atmospheric_radiocarbon_comparison.png --cores 1
```

This optional target downloads the two original supplements when absent and
runs `notebooks/plot_atmospheric_radiocarbon_comparison.py`. It does not run any
model fitting. With sources already downloaded, the script also runs directly:

```sh
uv run python -m notebooks.plot_atmospheric_radiocarbon_comparison
```

Outputs share the stem `figures/atmospheric_radiocarbon_comparison`:

- `.png`: 3840 × 2730 pixels, 300 dpi.
- `.pdf` and `.svg`: vector versions.
- `.csv`: every plotted annual value, differences, original Graven dates,
  individual Hua zone means, and monthly observation counts.
- `.json`: input URLs and SHA-256 hashes, aggregation and alignment choices,
  partial-year counts, script hash, and plotting-library versions.

Panel A compares the available records; panel B zooms to 1950–1980; panel C
subtracts Hua from the pipeline at matching calendar-year labels. The black
line uses `where="post"` in calendar time, as in the supplied image. This is
a display convention for the raw CSV, not a change to the model's existing
interpolator in years before 2000. No curve is extrapolated past its source
endpoint. The pipeline inputs and fitted results are unchanged.

The source-data regression check is:

```sh
uv run pytest -q tests/test_atmospheric_radiocarbon_comparison.py
```

It checks directly verified source values, peak years, the early-bomb
differences, endpoint month counts, and the absence of extrapolated values.
The target was run successfully, the figure was visually checked, and the
regression check and Ruff passed.

## Hua et al. (2022)

Hua, Q., et al. (2022), *Atmospheric radiocarbon for the period 1950–2019*,
Radiocarbon 64(4), 723–745, [doi:10.1017/RDC.2021.95](https://doi.org/10.1017/RDC.2021.95).
The publication year is 2022 despite the 2021 DOI identifier.

The [publisher's monthly supplement, Tables S2a–e](https://static.cambridge.org/content/id/urn:cambridge.org:id:article:S0033822221000953/resource/name/S0033822221000953sup002.xls)
is saved unchanged as `data/atmospheric_radiocarbon/hua_2022_monthly.xls`.
It is a legacy Excel workbook, read using `xlrd`. Its five sheets are
`NH zone 1`, `NH zone 2`, `NH zone 3`, `SH zone 3`, and `SH zone 1-2`.
After five heading rows, column B contains decimal year, C contains mean
Δ¹⁴C in ‰, D its uncertainty, and E/F contain F¹⁴C and uncertainty.
Use column C directly; converting F¹⁴C with `(F - 1) * 1000` would not reproduce
the supplied Δ¹⁴C values.

To reproduce the image, group each zone's monthly values by the integer part
of decimal year and average the available months equally. Then average the
three NH zone values equally and the two SH zone values equally. This
reconstruction choice is inferred from the numerical agreement below. It is
**not** the paper's area-weighted hemispheric summer average.

Coverage includes partial endpoint years: 1941 has ten months for each NH
zone and seven for each SH zone; 2019 has five months for every zone. Monthly
coverage ends at 2019.375. Therefore the figure's 1941 and 2019 annual points
are means of the available months, not full-calendar-year means. All other
years have twelve months per zone.

The paper separately publishes summer records in
[Tables S1a–c](https://static.cambridge.org/content/id/urn:cambridge.org:id:article:S0033822221000953/resource/name/S0033822221000953sup003.xls),
saved as `hua_2022_summer.xls` for verification only. The paper uses NH zone
area weights 17%, 46%, 37%, and SH weights 15%, 85%, for its early-period
hemispheric summer products. These products begin in 1950 and are not the
curves shown in the supplied figure. See the paper's
[Compilation Methods](https://www.cambridge.org/core/journals/radiocarbon/article/atmospheric-radiocarbon-for-the-period-19502019/28F8E4DD4BA3F32266541445EC3F64C8)
for the distinction between summer and monthly products.

## Graven et al. (2017)

Graven, H., et al. (2017), *Compiled records of carbon isotopes in atmospheric
CO₂ for historical simulations in CMIP6*, Geoscientific Model Development
10, 4405–4417, [doi:10.5194/gmd-10-4405-2017](https://doi.org/10.5194/gmd-10-4405-2017).
Section 3 defines three latitude bands: NH north of 30°N, tropics
30°S–30°N, and SH south of 30°S. These NH/SH labels therefore do not denote
entire hemispheres.

The [original journal supplement](https://gmd.copernicus.org/articles/10/4405/2017/gmd-10-4405-2017-supplement.zip)
is saved unchanged as `data/atmospheric_radiocarbon/graven_2017_supplement.zip`.
Use `TableS1.csv` within it. After three introductory rows, it contains a
header, one units row, and 166 annual observations from 1850.5 to 2015.5.
Columns `NH Delta14co2`, `Tropics Delta14co2`, and `SH Delta14co2` are in ‰;
the final global δ¹³CO₂ column is irrelevant here. For the screenshot's
calendar-year alignment, plot these annual values at `floor(Date)` and retain
the original decimal dates in exported source data. No interpolation or
extension beyond 2015 is required for these curves.

## Numerical checks

These values are calculated directly from the downloaded supplements and
the existing repository record, using the averaging above:

| Series | Year | Δ¹⁴C or difference (‰) |
| --- | ---: | ---: |
| Pipeline maximum | 1964 | 943.3 |
| Hua NH zone-mean maximum | 1964 | 777.144681 |
| Hua SH zone-mean maximum | 1965 | 648.124676 |
| Pipeline minus Hua NH maximum | 1962 | 529.5052725 |
| Pipeline minus Hua SH maximum | 1962 | 611.7091258 |
| Pipeline minus Hua NH minimum | 1957 | −86.0420159 |
| Pipeline minus Hua SH minimum | 1957 | −70.8893127 |
| Graven NH maximum | 1964 | 835.7 |
| Graven tropics maximum | 1965 | 697.5 |
| Graven SH maximum | 1965 | 637.3 |

The pipeline ends in 2013 at 19.3‰; difference curves must stop there. A
comparison does not establish the original provenance of `14C_atm.csv`:
`notebooks/01_preprocess_14C_history.py` currently marks that provenance as
undocumented. The figure also cannot by itself determine which atmospheric
product is appropriate for any particular soil location or model.

## Download integrity

Retrieved 2026-11-02 from the publishers. SHA-256 hashes of unmodified files:

```text
65c4da01a725376827dde38d2adcbacafa9fe6e15f1b50a61880cd5f5390d5c6  hua_2022_monthly.xls
1865905faf3aac560243114bd697bda4406af9357fe432287cedbf5d82dfec60  graven_2017_supplement.zip
555ef1ebf98db7e7bbf29af913fb166720597d2a01ceb5fb8ac51c248dd1d52d  hua_2022_summer.xls
```
