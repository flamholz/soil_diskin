# Layered pipeline: where to start

The layered analysis uses `balesdent_sampled_layers`: reported intervals from the
workbook's **Layers** sheet, with `Cstock` in kg C/m², `ratio_newCtoC` as observed
`f_new`, and mean Shi radiocarbon over the reported `z1–z2` interval. The old reconstructed 10 cm
adapter and its audit scripts have been removed. Historical results remain saved;
this guide describes the current workflow.

## Prepare, fit, predict

```sh
uv run python notebooks/01_preprocess_balesdent_data.py --sampled-layers
uv run python notebooks/02c_get_layer_turnover_14C.py \
  --input results/processed_balesdent_2018_sampled.csv \
  --output results/all_sites_14C_turnover_sampled.csv --input-depth 10
uv run python -m soil_diskin.layered_workflow --allow-partial --max-nfev 1000 \
  --input-table results/all_sites_14C_turnover_sampled.csv \
  --output-dir results/my_sampled_fit
```

There are 615 usable reported intervals from 101 profiles, with 592 observed
fractions in [0, 1]. Missing/negative fractions do not exclude calibration rows;
the 23 negative observations are retained in `fnew_reported` for sensitivity checks.
Intervals must lie wholly within 0–100 cm, and `zmid` must lie inside both the
interval and Shi's 0–99 cm coordinates. Unsupported intervals are logged, never
clipped or assigned extrapolated radiocarbon. Layers retain their sheet order and
Excel row number. No stock values are backfilled.

Pass the same `--input-table` to `notebooks.compare_jackson_inputs` to compare
input allocations. See the [results versus the 10 cm analysis](layered_sampled_intervals.md).
Existing 10 cm files and defaults remain available for reproducing the earlier analysis.

To include the 11 profiles lacking stocks, add `--backfill` to preprocessing:

```sh
uv run python notebooks/01_preprocess_balesdent_data.py --sampled-layers --backfill
uv run python notebooks/02c_get_layer_turnover_14C.py \
  --input results/processed_balesdent_2018_sampled_soilgrids.csv \
  --output results/all_sites_14C_turnover_sampled_soilgrids.csv --input-depth 10
uv run python -m soil_diskin.layered_workflow --allow-partial --max-nfev 1000 \
  --input-table results/all_sites_14C_turnover_sampled_soilgrids.csv \
  --output-dir results/my_sampled_soilgrids_fit
```

This fills 46 eligible missing layer stocks, restoring all 112 profiles and 74
locations (661 fitted layers; 634 valid f_new observations). `stock_source` marks
SoilGrids estimates, and `stock_kg_m2_reported` preserves the original values.
WCS means are cached in `results/soilgrids_layer_cache.json` and reused on later
runs. No measured stocks or f_new values are replaced. See the
[SoilGrids comparison](layered_sampled_soilgrids.md) for results and assumptions.

## Previous 10 cm workflow

The pipeline now has three separate steps:

1. `01_preprocess_balesdent_data.py --depth-resolved` creates one row per original
   profile and 10 cm layer, including stock, `f_new`, coordinates, land use, and vegetation.
2. `02c_get_layer_turnover_14C.py` attaches site NPP (from script 02a) and layer
   radiocarbon, allocates NPP, and saves stock/input turnover in a reusable CSV.
3. [`run_profiles`](../../../soil_diskin/layered_workflow.py) fits those prepared
   inputs, predicts `f_new`, checks numerical accuracy, and saves/evaluates results.

Without `--depth-resolved`, script 01 keeps its bulk calculation, and
`02_get_turnover_14C.py` is the bulk counterpart of 02c. Both read NPP from the
table written by `02a_fetch_npp.py` (`results/02_npp/site_npp.csv`), so only 02a
needs an Earth Engine connection. It retains missing observations; the CSV reader selects either
complete profiles or usable layers from partial profiles.

For the fitting equations, read `fit_layer` in
[`layered_lognormal.py`](../../../soil_diskin/layered_lognormal.py).
(Superseded: layers are now fit by `notebooks/03b_lognormal_calibration.py` with
`soil_diskin/calibration.py`; see [calibration.md](calibration.md).)
`layer_model(atmosphere)` configures the existing `LognormalDisKinFast`; its `predict`
method in [`continuum_models.py`](../../../soil_diskin/continuum_models.py)
calculates stock, radiocarbon, and new carbon. The
[design note](layered_lognormal_design.md) contains the equations and assumptions.

## Run the pipeline

From the repository root (use new output paths if these already exist):

```sh
uv run python notebooks/01_preprocess_balesdent_data.py --depth-resolved
uv run python notebooks/02c_get_layer_turnover_14C.py -i results/processed_balesdent_2018_sampled.csv \
  -o results/all_sites_14C_turnover_sampled.csv
uv run python -m soil_diskin.layered_workflow --allow-partial --max-nfev 1000 \
  --output-dir results/my_layered_run
```

The default prepared file is `results/all_sites_14C_turnover_depth.csv`, with
`h=30 cm`, no direct surface input, and all NPP entering soil. Set `--input-depth`,
`--surface-fraction`, and `--soil-npp-fraction` on **script 02c**, not the fitter.
For example:

```sh
uv run python notebooks/02c_get_layer_turnover_14C.py -i results/processed_balesdent_2018_sampled.csv --input-depth 10 \
  --output results/my_turnover_h10.csv
uv run python -m soil_diskin.layered_workflow --input-table results/my_turnover_h10.csv \
  --allow-partial --output-dir results/my_fit_h10
```

It uses `turnover` and `fm`, preserves profile IDs and depth columns, and writes
fitted `mu`, `sigma`, and mean age (`pred`), with `_05`/`_95` stock scenarios, to
`results/03_calibrate_models/depth_resolved/03b_lognormal_predictions_calcurve_python.csv`.
Use `--output-dir` to choose another destination. Each available stock scenario
is fitted independently; missing inputs retain their rows with NaN parameters.
The fitter uses three starts, 1e-13 optimizer stopping tolerances, mu bounds
[-15, 10], and sigma bounds [0.01, 5]. Among exact solutions it selects the
highest sigma; otherwise it minimizes the sum of squared relative turnover and
Fm errors: `((T_pred-T_obs)/T_obs)**2 + ((Fm_pred-Fm_obs)/Fm_obs)**2`.
Observed f_new is never used for calibration. The age scan and LOWESS inversion
are no longer used, and no age-scan CSVs are generated.

`calibration_status` is `calibrated` when relative stock error and absolute Fm
error are both below 1e-10, `approximate_fit` for converged compromises,
`fit_failed` when optimization fails, and `invalid_input` for unusable inputs.
The CSV includes fitted `model_turnover_years`, `fm_pred`, and residuals for
each scenario. The observed `turnover` is preserved. Internally, it compares
`model.T` with observed turnover, giving the same relative residual as stock
fitting at the observed input rate. `model.A` supplies the fitted mean age.

Run `uv run python notebooks/04_collect_continuum_model_predictions.py` to predict
f_new directly from the fitted mu/sigma. Its shared `generate_predictions` function reads both the bulk calibration
CSV and, when present, the `depth_resolved` calibration CSV above. Layer results
retain the depth columns and are saved to
`results/04_model_predictions/depth_resolved/lognormal_model_predictions.csv`.
Both bulk and layer tables keep the workbook's `Duration_labeling` column in years.
The `_05` and `_95` predictions use the corresponding stock scenarios; they are
not necessarily ordered confidence bounds on f_new.

`uv run python -m notebooks.fig3` saves a two-panel bulk/layer comparison
to `figures/fig3.png`, with its metrics in `figures/fig3.csv`. Each panel reports the number
of finite observation/prediction pairs, RMSE and KGE. SoilGrids error bars enclose
the central prediction and available stock uncertainty scenarios.

For Figure S7, showing input-allocation sensitivity of Fig. 3's right panel, run:

```sh
uv run python -m notebooks.figS7 --n-jobs 4
```

The script compares five fixed depth allocations (h = 10 cm exponential,
Jackson global, Jackson vegetation, and the two 50% surface/Jackson mixtures)
at both 100% and 50% of site NPP entering soil. The surface share is a fraction
of soil input: the half-NPP mixtures send 25% of original NPP directly to the
surface and 25% through Jackson over the full 0–100 cm column. The sensitivity
script defines the published Jackson coefficients and metadata-based vegetation
mapping locally, preserving the earlier analysis's assignments.

The single input is the saved Fig. 4B prediction table,
`results/04_model_predictions/depth_resolved/lognormal_model_predictions.csv`,
which already includes all stocks, radiocarbon targets, NPP, and observations.
Its full-NPP 50% surface + 50% Jackson global predictions supply the baseline.
For each alternative, the script calls 03b's per-observation fitter and 04's
prediction function directly, holding all fits and stock scenarios in memory.
There are no configuration files, run records, or intermediate CSVs.

The only output is `figures/figS7.png`, overwritten on
reruns. Use `--input` for another matching Fig. 4B table, `--output figure.pdf`
for another filename or format, and `--exclude-layered-soilgrids` for the
Balesdent-only comparison. All panels use the same finite Fig. 4B pairs;
missing predictions exclude a pair from every panel, with the retained count
shown on the figure. KGE uses Fig. 4's existing calculation (KGE 2012).
These are descriptive development-data comparisons.

`--allow-partial` retains usable intervals even when other rows from that profile
are unusable. Omit it to require every reported row in a profile to be usable.
Add `--limit 2` for a small fit or `--times 1 10 100` for extra prediction times.

The saved midpoint-based analysis used 615 measured intervals from 101 profiles,
including 592 observed fractions in [0, 1]. Regenerate the turnover tables and
refit to use interval-mean radiocarbon. Missing/out-of-range fractions never exclude
calibration rows; original observations remain in `fnew_reported`. Each fitted
interval needs positive stock and NPP, finite radiocarbon, and valid depths.
Intervals must lie wholly within 0–100 cm. Shi level `z` represents the one-cm bin
`[z, z+1)`, matching the original bulk means: 0–10 cm averages levels 0 through 9.
Partial bins are weighted by their overlap with the reported interval, after
the original nearest-neighbor spatial filling. A missing contributing depth
invalidates the layer mean. Unsupported intervals are logged, never clipped or
extrapolated. `zmid` is retained only as metadata.

## Fill missing stocks with SoilGrids

```sh
uv run python notebooks/01_preprocess_balesdent_data.py --depth-resolved --backfill
uv run python notebooks/02_get_turnover_14C.py --depth-resolved \
  --input results/processed_balesdent_2018_sampled_soilgrids.csv \
  --output results/all_sites_14C_turnover_sampled_soilgrids.csv
uv run python -m soil_diskin.layered_workflow --allow-partial \
  --input-table results/all_sites_14C_turnover_sampled_soilgrids.csv \
  --output-dir results/my_sampled_soilgrids_fit
```

In the saved midpoint-based analysis, this filled 46 missing stocks, restoring all 112 profiles and 74 locations:
661 fitted intervals and 634 valid `f_new` observations. `stock_source` identifies
SoilGrids estimates; `stock_kg_m2_reported` preserves the original values.
WCS SOC/bulk-density means and 0–30 cm OCS quantiles are cached in
`results/soilgrids_layer_cache.json`; existing mean-only caches are upgraded.
Both bulk and layered preprocessing call `backfill_missing_soc(data, cache_path)`.
The function recognizes layer tables by their depth columns and treats each bulk
row as one 0–100 cm interval. Retrieval, caching, integration, and filling are
shared. Both uncertainty calculations use the original 0–30 cm OCS ratios; bulk rows
with unavailable stocks are dropped, while layer rows are retained for logging.
`soilgrids_utils_w_unc.backfill_missing_soc` calculates `stock_kg_m2_q05` and
`stock_kg_m2_q95` using the site's relative OCS uncertainty:

```text
stock_q = mean_layer_stock * OCS_0_30cm_q / OCS_0_30cm_mean
```

This assumes that relative stock uncertainty is constant with depth and matches
the bulk method. It replaces the previous aligned SOC/density quantiles and
refreshes existing SoilGrids bounds while preserving historical mean stocks.
The results are uncertainty scenarios, not independently validated 90% layer-stock
intervals. The source property quantiles
and standard depth bands are described in the [SoilGrids FAQ](https://docs.isric.org/globaldata/soilgrids/SoilGrids_faqs_01.html).
Missing quantiles leave bounds blank without discarding valid mean stocks;
measured stocks and `f_new` are preserved. Script 02 divides both stock bounds
by the layer input to produce `turnover_q05` and `turnover_q95`, which script
03b can calibrate directly. These account for SoilGrids stock uncertainty only;
NPP allocation and radiocarbon are held fixed. The separate layered fitting
workflow retains the turnover bounds but fits its parameters to the mean inputs.
See the [original stock-fill comparison](layered_sampled_soilgrids.md).

## Change the NPP distribution

Set `--input-depth`, `--surface-fraction`, and `--soil-npp-fraction` on script 02.
`InputAllocation(h, s, q)` specifies exponential e-folding depth, surface share,
and fraction of site NPP entering soil. Script 02 and `prepare_turnover` use
`DEFAULT_ALLOCATION`: h = -1/log(0.966) = 28.91 cm, s = 0.5, q = 1. This sends
50% of NPP directly to the surface and 50% through Jackson global. The generic
`InputAllocation()` constructor retains its plain exponential defaults (30, 0, 1).
Use `--input-depth 10 --surface-fraction 0` to reproduce the earlier baseline.
The surface share is uniform over 0–10 cm; the remainder follows an exponential
normalized over 0–100 cm. Both are integrated over each actual sampling interval,
never renormalized over available rows. With `s=q=0.5`, 25% of original NPP goes
directly to 0–10 cm and 25% follows the exponential.

The allocation method lives directly in script 02. It takes site NPP in
kg C/m²/year and the layer's top and bottom depths in cm:

```python
allocation = InputAllocation(10, .5, .5)
layer_npp = allocation.layer_input(npp=0.5, z_top_cm=4, z_bottom_cm=13)
```

The same method accepts arrays or DataFrame columns:

```python
layers['input_kg_m2_yr'] = allocation.layer_input(
    layers.npp_kg_m2_yr, layers.z_top_cm, layers.z_bottom_cm)
```

Invalid intervals or missing/nonpositive NPP return `NaN` for the exclusion log.
There is no generic distribution callback or separate `allocate_inputs` helper.
Script 02 calculates stock/input turnover; the fitter refreshes it when inputs
are changed by a comparison or tuning run. Reference allocation plots also call
this method, using 10 cm bins only for visualization.

Compare Jackson allocations with `python -m notebooks.compare_jackson_inputs`.
Add `--surface-fraction 0.5` for surface mixtures and `--soil-npp-fraction 0.5`
for half-NPP input. Tune exponential h with
`python notebooks/tune_layered_input_depth.py`, which selects h on validation
locations before evaluating test locations. Both commands default to the sampled
table and accept `--input-table` and `--output-dir`.

## Read the code and results

`implied_turnover_years` is observed stock divided by modeled input.
`model_T` is `exp(-mu + sigma²/2)`. The saved
`observed_turnover_years` column remains an alias for implied turnover.

| Output | Contains |
| --- | --- |
| `prepared_inputs.csv` | Exact observations and inputs used by the fit |
| `layers.csv` | Best parameters, predictions, and diagnostics per interval |
| `fits.csv` | All three starts, including unsuccessful fits |
| `predictions.csv` | Each start's predictions at requested and labeling times |
| `prediction_spread.csv` | Range across near-best checked fits; not a confidence interval |
| `metrics.csv`, `fnew_scatter.png` / `.pdf` | RMSE, KGE (2012), and observed versus predicted `f_new` |
| `exclusions.csv` | Unusable profiles/layers and reasons |
| `run.json` | Settings, counts, source hashes, and completion status |

Check `success` and `quadrature_ok`; convergence alone does not establish a good
scientific fit. Both bulk and layered tables use `turnover` for stock/input in years;
`model_turnover_years` is `exp(-mu + sigma²/2)`. Missing evaluation observations
are omitted from scores, but failed predictions remain visible and invalidate
selection. Completed layers are saved on handled interruption, and existing fit
output directories are protected.
