# Lognormal fits with Hua and Graven atmospheric forcing

The alternate workflow refits the bulk and depth-resolved lognormal models
with the downloaded Hua (2022) and Graven (2017) records. Both give slightly
lower new-carbon prediction RMSE than the existing atmospheric record on the
same Figure 4 observations. This is a sensitivity comparison, not a statistical
test that one atmospheric product is superior.

## Results

![Figure 4 atmospheric comparison](../../../figures/experimental/fig4_atmospheric_forcing.png)

| Atmospheric record | Bulk N | Bulk RMSE | Bulk KGE | Layer N | Layer RMSE | Layer KGE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 99 | 0.106013 | 0.830950 | 635 | 0.130727 | 0.749424 |
| Hua 2022 | 99 | 0.104163 | 0.839585 | 635 | 0.130340 | 0.750780 |
| Graven 2017 | 99 | 0.104244 | 0.839249 | 635 | 0.130361 | 0.750478 |

The original results are the existing Figure 4 prediction tables. All panels
use the same finite observation/prediction pairs within each model, and the
existing `fig4.plot_panel` supplies the error bars and KGE definition. Scores
are shown to four decimal places so the small differences remain visible.
The fitted records include all 99 bulk rows and 754 layer rows: 662 layers
have valid calibration inputs, 635 also have an observed new-carbon fraction,
and the remaining 92 have invalid calibration inputs. No source-specific
fitting failures or approximate fits occurred. The 11 bulk and 47 layer
stock-quantile scenarios were refitted independently for each source.

## Atmospheric assumptions

- **Hua:** the annual NH and SH curves from the reconstructed comparison,
  obtained by averaging available months within each zone and then averaging
  three NH or two SH zones equally. Latitude ≥0 uses NH; latitude <0 uses SH.
  These are unweighted zone averages, not area-weighted hemispheric products
  or assignments to Hua's five individual circulation zones.
- **Graven:** published annual bands; latitude >30° uses NH, latitude <−30°
  uses SH, and the inclusive interval [−30°, 30°] uses the tropics. The current
  sites do not enter Graven's SH band. Annual midyear dates are labeled by
  their integer calendar year, consistently with the reconstructed figure.
- **Ancient history:** neither downloaded product covers the full ancient
  record. The original CSV is preserved before 1941 for Hua and before 1850
  for Graven, back to calendar year −53,050 (approximately 55,000 years before
  1950). The new source replaces the record from its first year onward, with
  no blending or offset adjustment at the splice. The original constant tail
  beyond the earliest knot is unchanged. The original ancient record's
  provenance remains undocumented in script 01; this comparison does not
  establish that it matches IntCal20 or any other calibration release.
- **Units and time:** use the source Δ¹⁴C columns and the existing conversion
  `R_14C = 1 + Delta_14C/1000`. Do not substitute Hua's separately tabulated
  F¹⁴C. The model retains its year-2000 reference and piecewise-constant age
  interpolation. Consequently, post-2000 source values are saved in the
  atmospheric CSVs but do not affect these fits. This run does not change the
  model to sampling-year-specific forcing. Hua's initial 1941 value is a
  partial-year mean; its partial 2019 value does not enter the fits.

See [the source note](../atmospheric_radiocarbon_comparison.md) for the original
publisher downloads, citations, monthly aggregation, and source hashes.
The comparison changes regional atmospheric assignment as well as the modern
curve; the original pipeline uses one atmospheric record for all sites.

All other inputs and methods remain those of Figure 4: the same soil radiocarbon,
stock, NPP, labeling durations, and the saved layered input allocation (100%
soil NPP, half to 0–10 cm and half distributed using Jackson global). Calibration
reuses `03b_lognormal_calibration.fit_observation`, including its three starts,
bounds, tolerances, and preference for the higher-sigma exact solution. Observed
new-carbon fractions are used only for evaluation. Predictions reuse script
04's `generate_predictions` and the lognormal age CDF.

## Reproduce

From the repository root, with the existing Figure 4 site and prediction tables:

```sh
uv run snakemake --snakefile notebooks/experimental/Snakefile.atmospheric --cores 4
```

This separate Snakefile treats the prepared site tables as inputs; it does not
rerun Earth Engine, other model families, or the original calibration workflow.
It downloads either publisher supplement if absent, refits each source in its
own directory, and renders the comparison. To fit the variants directly:

```sh
uv run python -m notebooks.experimental.atmospheric_lognormal_variants fit --source hua_2022 --n-jobs 4
uv run python -m notebooks.experimental.atmospheric_lognormal_variants fit --source graven_2017 --n-jobs 4
uv run python -m notebooks.experimental.atmospheric_lognormal_variants plot --overwrite-figures
```

The plot step replaces the committed `figures/experimental/fig4_atmospheric_forcing.*`
only when given `--overwrite-figures`, as the Snakefile's rule does; without it,
it stops before drawing. To keep the committed figure, fit and plot into another
folder; the figure then goes to `figures/experimental/<that folder's name>/`:

```sh
uv run python -m notebooks.experimental.atmospheric_lognormal_variants fit --source hua_2022 --n-jobs 4 --output-dir results/experimental/atmospheric_lognormal_rerun
uv run python -m notebooks.experimental.atmospheric_lognormal_variants fit --source graven_2017 --n-jobs 4 --output-dir results/experimental/atmospheric_lognormal_rerun
uv run python -m notebooks.experimental.atmospheric_lognormal_variants plot --output-dir results/experimental/atmospheric_lognormal_rerun
```

Each `results/atmospheric_lognormal/{source}/` contains:

- `atmospheres/atmosphere_{region}.csv`: complete annotated forcing histories.
- `bulk_fits.csv` and `layered_fits.csv`: parameters, residuals, fit statuses,
  uncertainty scenarios, source-row identifiers, and assigned regions.
- `bulk_predictions.csv` and `layered_predictions.csv`: all inputs, fit
  diagnostics and predicted new-carbon fractions, with observation metadata.
- `run.json`: source/code hashes, dates, completion status, atmospheric
  conventions, region counts, and numerical validation results.

The figure is `figures/fig4_atmospheric_forcing.{png,pdf,svg}`; its metrics are
in the accompanying CSV. Rerunning the alternate workflow updates only these
alternate outputs. The original inputs, fitted tables and Figure 4 are unchanged.

## Verification

Six focused checks pass:

```sh
uv run pytest -q tests/test_atmospheric_lognormal_variants.py tests/test_atmospheric_radiocarbon_comparison.py
```

They verify source values, latitude boundaries, ancient-history preservation,
the year-2000 reference, missing-year rejection, fitting with the supplied
atmosphere, stock scenarios, row retention and exclusion of observed new-carbon
fractions from calibration. Representative final fits spanning each region's
turnover and sigma extremes were also evaluated using independent adaptive
quadrature. Maximum Fm differences were 2.42×10⁻¹² for Hua and 1.33×10⁻¹² for
Graven. The source tables, original atmospheric files, and original Figure 4
predictions retained their checksums. Ruff and the alternate Snakemake workflow
passed, and the output figure was visually inspected.
