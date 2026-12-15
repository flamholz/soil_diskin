# Layer-mean radiocarbon refits

The refit replaces Shi radiocarbon at `zmid` with its thickness-weighted mean
over each reported layer. Shi level `z` represents `[z, z+1)` cm; fractional
overlaps receive proportional weight. Spatial filling is unchanged.

Stocks, saved site NPP, labeling durations, observed `f_new`, fitting settings
and evaluation rows were held fixed relative to
`results/layered_sampled_soilgrids`. NPP was reused from that run, rather than
retrieved again, to isolate the radiocarbon change. Existing results were preserved.

All ten variants fit the same **661 layers from 112 profiles at 74 locations**.
Of these, 615 have reported stocks and 46 have SoilGrids stocks. Evaluation uses
**634 observations**: 592 with reported stocks and 42 with SoilGrids stocks.
The mean absolute change in the radiocarbon target is 11.88‰ across fitted
layers, with a maximum absolute change of 78.80‰.

## Observed versus predicted `f_new`

Each table entry shows **previous midpoint → new interval mean**. KGE is the
2012 definition. These are pooled descriptive scores, not a held-out test.

| Input distribution | Full NPP RMSE | Full NPP KGE | Half NPP RMSE | Half NPP KGE |
| --- | --- | --- | --- | --- |
| Exponential h = 10 cm | 0.1392 → 0.1393 | 0.804 → 0.800 | 0.1443 → 0.1432 | 0.740 → 0.736 |
| Jackson global | 0.1398 → 0.1377 | 0.693 → 0.683 | 0.1428 → 0.1424 | 0.740 → 0.730 |
| Jackson vegetation | 0.1391 → 0.1372 | 0.698 → 0.696 | 0.1418 → 0.1412 | 0.748 → 0.739 |
| 50% surface + 50% Jackson global | 0.1363 → **0.1318** | 0.760 → 0.753 | 0.1375 → 0.1365 | 0.786 → 0.775 |
| 50% surface + 50% Jackson vegetation | 0.1339 → 0.1329 | 0.769 → 0.765 | 0.1369 → **0.1362** | 0.789 → **0.778** |

Full NPP with the global Jackson surface mixture now gives the lowest RMSE.
The vegetation surface mixture remains lowest-RMSE for half NPP. RMSE improves
in nine of ten variants; KGE decreases slightly in all ten. Full-NPP h = 10 cm
has the highest KGE, but has nonzero calibration residuals as described below.
Surface fractions refer to soil input: half NPP with a 50% surface share sends
25% of original NPP directly to 0–10 cm and 25% through the Jackson distribution.

![Observed versus predicted layer fractions](../../../results/layered_interval_radiocarbon/comparison.png)

[PDF figure](../../../results/layered_interval_radiocarbon/comparison.pdf) ·
[All scores](../../../results/layered_interval_radiocarbon/comparison_metrics.csv) ·
[Per-layer prediction changes](../../../results/layered_interval_radiocarbon/layer_changes.csv)

## Fit checks

All 6,610 layer fits converged and passed the finer-quadrature check. Every
Jackson variant matches stock and radiocarbon to numerical precision, with no
parameters at their bounds. The h = 10 cm runs have 28 bound-constrained layers
with full NPP and 49 with half NPP. Across all 661 fitted layers, their relative
stock RMSE is 8.63% and 14.31%, and radiocarbon RMSE is 6.98‰ and 10.03‰,
respectively. Convergence therefore does not mean exact calibration for h = 10 cm.

`f_new` was used only for evaluation. SoilGrids uncertainty was not propagated.
The comparison script checks identical layer keys and unchanged stocks, NPP,
inputs, durations and observed fractions before calculating scores.

## Reproduction

Run from the repository root. The preparation and fitting commands protect
existing outputs; use a fresh output directory for another run.

```sh
.venv/bin/python -m results.layered_interval_radiocarbon.prepare
.venv/bin/python -m notebooks.compare_jackson_inputs \
  --input-table results/layered_interval_radiocarbon/all_sites_14C_turnover.csv \
  --output-dir results/layered_interval_radiocarbon/npp100 \
  --surface-fraction 0.5 --soil-npp-fraction 1 --max-nfev 1000
.venv/bin/python -m notebooks.compare_jackson_inputs \
  --input-table results/layered_interval_radiocarbon/all_sites_14C_turnover.csv \
  --output-dir results/layered_interval_radiocarbon/npp50 \
  --surface-fraction 0.5 --soil-npp-fraction 0.5 --max-nfev 1000
.venv/bin/python -m results.layered_interval_radiocarbon.summarize
```

Prepared inputs, all starts, fitted parameters, predictions and run metadata are
under `results/layered_interval_radiocarbon`. Its JSON records include source
hashes and the previous table used for NPP. `fit_diagnostics.csv` covers all
fitted layers; `comparison_metrics.csv` also separates the two stock sources.
