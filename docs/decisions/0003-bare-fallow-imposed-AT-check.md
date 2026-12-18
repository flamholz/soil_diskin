# 0003: Bare-fallow errors with imposed turnover and radiocarbon (Dan's check)

Date: 2026-12-17. Branch: `yinonbaron/bare-fallow-imposed-AT-check`, from `bb5b2a6` (`yinonbaron/Bare-fallow-grassland-fit-figures`). Item 45. Wave 1: a first pass of the numbers from outputs that already exist. Wave 2 (same day): the full check, split by the land use before the fallow.

## Goal

Yinon, 2026-12-17: "Please accomplish this requested analysis", quoting Dan:

> I haven't tried to evaluate it carefully, but I have the impression that the systematic errors made by imposing the measured values of A and T are not so different than what we saw with the reverse process using the Balesdent dataset, ie an rmse of about 0.1 with respect to the stock fraction. That would seem to suggest that the main, or one of the main, sources of error lie in the applicability of Ar and T to the problem(s)---because, otherwise, the logarithmic trend is well captured, including its slope.

Dan's three claims, to test:

1. With imposed A and T, the RMSE of the stock fraction C(t)/C(0) at the bare fallows is about 0.1, like the 101-site Balesdent check (bulk RMSE 0.106 in Avi's Figure 3, panel A; 0.131 for 635 layers; numbers from the item's brief, not re-checked in wave 1; wave 2 recomputed the bulk RMSE from the 101-site run's predictions: lognormal 0.106, power law 0.117).
2. The imposed prediction gets the log-time trend right, slope included.
3. So most of the error is in the level, and lies in how well the measured A_r and T apply (wrong inputs, a depth or pool mismatch, radiocarbon age not being the model's age, the land use before the fallow).

## What the code does (the reading, corrected)

- **"Imposing A and T" is imposing T and Fm.** No script imposes a radiocarbon age. Each model is calibrated to a turnover T (stock ÷ input) and a fraction modern Fm in 2000, with the calibration used for the Balesdent sites (`soil_diskin.powerlaw_calibration.fit_observation` for the power law with α = 1, "FL"; `soil_diskin.experimental.lognormal.fit_observation` for the lognormal), and the pre-fallow steady state then predicts C(t)/C(0) = 1 − cdfA(t). The mean age A is an output of that calibration, not an input: it comes out at 900 to 16,500 years.
- **It is the same function as Balesdent's.** At steady input, the share of carbon younger than t is cdfA(t), which is what F_new measures after a C3/C4 switch; the fallow keeps 1 − cdfA(t). So Balesdent's error in F_new and the fallow's error in C(t)/C(0) are errors in the same curve, in the same units. Balesdent gives one point per site (its duration); a fallow gives a whole series at one site.
- **Data.** Fujisaki et al. (2026) stocks (`data/fujisaki2026/soc.csv`), divided by the first measurement, at every sampling time after year zero. The imposed curve has no free parameter: it passes through 1 at year zero.
- **Already computed.** `bare_fallow_lognormal_collapse.py` saves the imposed lognormal survival and its exact RMSE per series (`rmse_exact`). `bare_fallow_fl_collapse.py` saves the imposed FL parameters, but its RMSE is about the approximation 1 − τ (within 0.001 of the exact one for the imposed fits, up to 0.03 off for the fits to the decline). `bare_fallow_age_turnover.py` saves the observed and imposed slopes against log10(years) for 8 series (it drops Bad Lauchstädt). `bare_fallow_rate_fits.py` saves the free fits (C0 and two rate parameters fitted). `bare_fallow_prediction_{scatter,tests}.py` go the other way: they compare the T and Fm the free fits imply with the measured ones.

## Sites, inputs, models and metrics

Nine series at eight sites: the unamended, tilled bare fallows of `bare_fallow_log_time.py` (Askov has two treatments).

| Series | Prior use, layer | Years after start (points) | T (years): indirect estimates / site | Fm in 2000: indirect estimates / site |
|---|---|---|---|---|
| Rothamsted | grass, 0–23 cm, ESM | 4–64 (8) | 15.2 / 23.9 | 1.002 / 0.977 |
| Versailles | grass, 0–25 cm, ESM | 11–80 (8) | 12.0 / none | 0.988 / none |
| Grignon | grass, 0–25 cm | 3–48 (10) | 8.2 / none | 1.011 / none |
| Fagnières | grass, 0–20 cm | 5–45 (10) | 9.7 / none | 0.994 / none |
| Ultuna | arable, 0–20 cm, ESM | 11–63 (23) | 9.2 / 89.3 | 0.924 / none |
| Askov B3 | arable, 0–20 cm | 1–29 (29) | 10.1 / none | 0.988 / 0.989 |
| Askov B4 | arable, 0–20 cm | 1–29 (28) | 9.3 / none | 0.988 / 0.989 |
| Bad Lauchstädt | arable, 0–30 cm | 1–32 (29) | 18.9 / 62.2 | 0.941 / 0.811 |
| Colmar | arable, 0–28 cm, ESM | 4–18 (8) | 9.9 / 11.5 | 0.999 / none |

Where T and Fm come from (`bare_fallow_site_products.py`, `bare_fallow_grassland_inputs.py`, `data/bare_fallow_literature/site_measurements.csv`, joined in `bare_fallow_fl_collapse.sources_of_t_and_fm`):

- **Indirect estimates of NPP (MODIS) and radiocarbon (global map)**, "indirect estimates" for short (every series; `products` in the code and tables). T = first fallow stock ÷ (MODIS NPP, 2001 onward at 10 km, × the pipeline's default share for the layer). This is today's vegetation and total NPP: no harvest is removed, so on arable land it overstates the input and understates T. Fm = Shi et al. (2020) Δ14C averaged over the layer.
- **Site data** (median of the site's values; indirect estimates where a site has none). So the site-data rows are not site data for both inputs everywhere: Askov B3 and B4 use indirect-estimate T, Ultuna and Colmar use indirect-estimate Fm, and Versailles, Grignon and Fagnières use indirect estimates for both. T: Rothamsted, the median of 17.8 and 27.6 (Highfield herbage yields under grazing, through Fujisaki's grass allometry) and 23.9 (Park Grass input of Jenkinson et al. 1992, 1 km away); Ultuna, four cropped unamended plots (76–127); Colmar, one cropped plot; Bad Lauchstädt, a neighbouring cropped plot (Ludwig et al. 2007; 44 and 81 from two input estimates). Fm: Rothamsted, Park Grass 1999, coal-corrected; Askov, three cropped plots in 2000; Bad Lauchstädt, a cropped plot in 2005. None of these is the fallow plot itself before the fallow, and none is pre-bomb. Earlier radiocarbon exists in the literature file but wave 1 does not use it (Rothamsted 1870–1906, pre-bomb; Askov fallow 1957 and Bad Lauchstädt 1956, before the rise in this atmospheric series).

Models: lognormal (`LognormalDisKin`) and FL (`PowerLawDisKin`), each from the indirect estimates and from the site data. Metrics: RMSE of C(t)/C(0) about the imposed curve; the mean residual (data minus model); the RMSE left after one additive shift (√(RMSE² − mean residual²)); the OLS slope against log10(years) of the data and of the imposed curve at the same times (per tenfold increase in time; divide by ln 10 = 2.30 for per unit of ln t); the RMSE of the free fit.

## Wave 1: first pass

Made by `docs/decisions/0003-bare-fallow-imposed-AT-check.py` from the saved outputs of the 101-site run on oort (`/home/yinonmb/projects/soil_diskin_rerun_101_20261216/repo-exp`, commit `1bfd1e6`, outputs of 16 December, steps `bare_fallow_lognormal_collapse`, `bare_fallow_fl_collapse`, `bare_fallow_age_turnover` and `bare_fallow_rate_fits` all ok in `logs/experiments/summary.tsv`). Command, run on oort in that folder with its `.venv` (about one second, so not as a queued job):

```
.venv/bin/python /home/yinonmb/projects/item45_wave1/0003-bare-fallow-imposed-AT-check.py results/experimental /home/yinonmb/projects/item45_wave1/wave1_table.csv
```

Nothing is refitted. The script rebuilds each imposed model from its saved parameters and evaluates the exact survival; it stops unless its lognormal survival matches the saved one (to 1e-6) and its 32 slopes match `bare_fallow_age_turnover.csv` (they match to 3e-16). The FL RMSE is therefore exact here, not the 1 − τ approximation the FL script prints.

RMSE of C(t)/C(0) with imposed T and Fm, and the free fit's residual SE:

| Series | Lognormal: indirect estimates | Lognormal: site | FL: indirect estimates | FL: site | Free fit residual SE: lognormal / FL |
|---|---|---|---|---|---|
| Rothamsted | 0.163 | 0.210 | 0.124 | 0.169 | 0.034 / 0.034 |
| Versailles | 0.150 | = indirect estimates | 0.112 | = indirect estimates | 0.018 / 0.018 |
| Grignon | 0.066 | = indirect estimates | 0.124 | = indirect estimates | 0.014 / 0.013 |
| Fagnières | 0.085 | = indirect estimates | 0.140 | = indirect estimates | 0.041 / 0.041 |
| Ultuna | 0.043 | 0.136 | 0.079 | 0.111 | 0.022 / 0.022 |
| Askov B3 | 0.067 | 0.068 | 0.125 | 0.126 | 0.024 / 0.024 |
| Askov B4 | 0.057 | 0.057 | 0.114 | 0.115 | 0.025 / 0.025 |
| Bad Lauchstädt | 0.060 | 0.063 | 0.111 | 0.041 | 0.041 / 0.041 |
| Colmar | 0.042 | 0.046 | 0.058 | 0.049 | 0.032 / 0.031 |

The free fit's residual SE is `rmse` in `bare_fallow_rate_fits.csv`: it fits C0 and includes year zero (one more point than the columns before it). (Wave 2 corrections: wave 1 called that column the RMSE, but it is the residual standard error, √(SSE/(n − 3)); the RMSE over the same n dates is 0.011–0.039. Three of its cells were also rounded wrongly from the saved table and are corrected above: Grignon FL 0.013, Ultuna lognormal 0.022, Colmar FL 0.031. So is Askov B3's indirect-estimate lognormal RMSE, 0.067.) Wave 1's "fallow fit" rows are a diagnostic, not fits to those points: the free-fit shape reset to 1 without refitting (its fitted C0 dropped, its other parameters kept), at the same dates as the imposed curves. They give 0.013–0.041 (lognormal) and 0.013–0.040 (FL).

Slopes against log10(years), observed (± its OLS standard error) and imposed:

| Series | Observed | Lognormal: indirect estimates | Lognormal: site | FL: indirect estimates | FL: site |
|---|---|---|---|---|---|
| Rothamsted | −0.337 ± 0.030 | −0.271 | −0.246 | −0.262 | −0.251 |
| Versailles | −0.476 ± 0.025 | −0.302 | = indirect estimates | −0.263 | = indirect estimates |
| Grignon | −0.287 ± 0.022 | −0.260 | = indirect estimates | −0.250 | = indirect estimates |
| Fagnières | −0.292 ± 0.040 | −0.267 | = indirect estimates | −0.251 | = indirect estimates |
| Ultuna | −0.430 ± 0.023 | −0.255 | −0.234 | −0.227 | −0.251 |
| Askov B3 | −0.225 ± 0.024 | −0.203 | −0.204 | −0.223 | −0.224 |
| Askov B4 | −0.263 ± 0.019 | −0.203 | −0.204 | −0.222 | −0.223 |
| Bad Lauchstädt | −0.122 ± 0.024 | −0.171 | −0.098 | −0.203 | −0.140 |
| Colmar | −0.371 ± 0.041 | −0.226 | −0.223 | −0.240 | −0.241 |

Pooled over the nine series:

| Model, inputs | RMSE, series equally | RMSE, points equally | RMSE after one shift | Imposed slope shallower than observed | Slope gap > 2 SE, either sign | Median gap (observed − imposed) |
|---|---|---|---|---|---|---|
| Lognormal, indirect estimates | 0.092 | 0.076 | 0.038 | 8 of 9 | 6 of 9 | −0.059 |
| Lognormal, site data | 0.111 | 0.097 | 0.039 | 9 of 9 | 5 of 9 | −0.059 |
| FL, indirect estimates | 0.112 | 0.112 | 0.041 | 8 of 9 | 6 of 9 | −0.041 |
| FL, site data | 0.116 | 0.110 | 0.041 | 8 of 9 | 5 of 9 | −0.041 |
| Free-fit shape reset to 1 without refitting (lognormal / FL) | 0.028 / 0.029 | 0.030 / 0.031 | 0.027 / 0.027 | | 0 of 9 / 0 of 8 | |

Wave 1 left the FL free fit of Askov B3 out of its row. The exclusion is historical, inherited from the collapse script, and wrongly called a single pool here before: that fit sits at the shape bound (t_max/t_min = 1.001), but it is not a single exponential (T 76.0 and A 86.3 years; at year 29 it keeps 0.691, against exp(−29/T) = 0.683). The collapse's approximate time coordinate needs log(t_max/t_min) > Euler's constant, which this fit misses. Wave 2 keeps all nine series in its exact calculation, so its FL row is 0.028 where this one is 0.029 over eight.

What the first pass says about the three claims (to be firmed up in wave 2):

1. **Holds.** The pooled RMSE is 0.09–0.12 (series equally; both models, indirect estimates and site data), beside Balesdent's 0.106. Per series it runs from 0.04 to 0.21, 1.04–9.92 times the free-fit shape reset to 1 without refitting (wave 2's ratio over every series, both models, indirect estimates and site data).
2. **Partly.** The imposed slopes have the right sign and order (−0.10 to −0.30 per decade against −0.12 to −0.48 observed), but they are shallower than observed in 8 or 9 of the 9 series, by a median 0.04–0.06 per decade (15–20% of the median observed slope), and the gap exceeds twice the observed slope's standard error in 5 or 6 of 9 by either sign, and in 5 of 9 with the observed slope the steeper (wave 2's count). Bad Lauchstädt is the exception: it declines more slowly than its imposed curves from the indirect estimates. The worst are Versailles, Ultuna and Colmar (imposed slopes 55–65% of observed).
3. **Mostly.** One additive shift takes the pooled RMSE from 0.09–0.12 to about 0.04, so the level is most of the error. What is left, 0.04 against 0.027 for the free-fit shape reset to 1 without refitting, is partly the slope gap above: wave 2's projection gives the slope 45–51% of the mean square left after the shift (all nine, both models, both inputs). The level errors have both signs: Rothamsted and Versailles keep less carbon than imposed, Grignon, Fagnières and the Askov plots more; with the site T (89 years) Ultuna's imposed curve keeps too much carbon, where the indirect-estimate T (9 years) was about right for the lognormal.

A note on A: the imposed models' mean ages are 900–16,500 years (median A/T 110–270 across the four model and input pairs), the free fits' 80–700 years (median A/T 5–6; Bad Lauchstädt's free fits reach 500,000 years and are unconstrained). Over the 18–80 years of the series, 1 − cdfA(t) depends little on the old tail, so the RMSE says little about whether A is right; wave 2's item 3 asks it directly.

## Rulings for wave 2

Yinon, 2026-12-17, on whether to run wave 2: "You can run it but I also want you to split the data into the grassland and arable sites so we can see them separately."

Lead's rulings on wave 1's open questions, 2026-12-17:

- **"A":** "impose radiocarbon as Fm in 2000, as now and as in the Balesdent check. Add the pre-bomb radiocarbon at Rothamsted, Askov and Bad Lauchstädt as a side test. Report radiocarbon age where it is defined, beside the model's mean age."
- **T:** "products is the headline, since the Balesdent check used it. Site data goes beside it in every table."
- **Sites and weights:** "keep all nine series, Bad Lauchstädt included and the two Askov plots as two series. The headline pools series equally; points equally goes beside it."
- **Level:** "one additive shift is the headline. A multiplicative starting stock goes beside it."
- **Arable draws:** "run them. Use item 36's ensemble script and settings (2,000 draws per series and model) on oort."

The split uses the site metadata's `previous_lu`, as `bare_fallow_prediction_scatter.py --prior` does (d80a0a0): grassland-prior Rothamsted, Versailles, Grignon, Fagnières; arable-prior Ultuna, Askov B3, Askov B4, Bad Lauchstädt, Colmar.

## Wave 2: the full check

**Code.** `notebooks/experimental/bare_fallow_imposed_check.py` (13f7e5f) does items 1–4 of the plan for every series, model and source, and pools them per group. `bare_fallow_grassland_ensembles.py` takes `--prior grassland|arable` (58208b4); the grassland outputs keep their names.

**Runs, on oort** in `/home/yinonmb/projects/item45_wave2/repo` (the branch from a bundle; the 101-site run's `.venv`; `PROVENANCE.txt` beside it):

- Job `j_kffetx` (58208b4): `python -m notebooks.experimental.bare_fallow_grassland_ensembles --prior arable --n-jobs 10`. It wrote 2,000 posterior draws per arable series and model, and `figures/experimental/bare_fallow_arable.{png,svg}`. The grassland draws are item 36's (`item36_grassland_fits`), made from a byte-identical rate-fit table.
- Job `j_phuefw` (13f7e5f), and again as job `j_ambvbe` (914b78b) after review round 1: `python -m notebooks.experimental.bare_fallow_imposed_check --n-jobs 12 --wave1 /home/yinonmb/projects/item45_wave1/wave1_table.csv --balesdent /home/yinonmb/projects/soil_diskin_rerun_101_20261216/repo/results`, about 30 seconds. It wrote `results/experimental/bare_fallow_imposed_check_{series,pooled,factors,posterior,radiocarbon,balesdent}.csv` and one figure per series, `figures/experimental/bare_fallow_imposed_check_<series>.{png,svg}`. The second run only added columns: the RMSE after the shift and the slope (`series.csv`), the slope share and the directional slope counts (`pooled.csv`), and F14C and A_r (`radiocarbon.csv`). Every column the first run saved came back identical. After review round 2 the figures were remade, the 1956–57 radiocarbon labelled before the rise in this atmospheric series and the legend moved below the axes: jobs `j_h9jvbk` (a2fd72e) and `j_ismion` (f0f7e5a), the same command; every CSV came back byte-identical, and all nine figures were opened and checked again. Its inputs are the 101-site run's bare-fallow tables (`repo-exp`, 1bfd1e6), copied into the folder.

**Exit check, passed.**

- The 53 saved rows of wave 1's table matched the wave 2 code within the check's tolerance (1e-6) over its checked fields: T, Fm, n, RMSE, mean residual, RMSE after the shift, both slopes, the slope's SE and the free fit's saved residual SE. The largest absolute difference was 1.186e-14. Mean age was checked on the imposed rows only, to 2e-15 relative. This checks the saved table, not wave 1's printed text: the printed values that were rounded wrongly are corrected below.
- All 18 free fits give back their saved `rmse` to 1e-6 from their saved parameters and C0.
- All nine series figures and the arable draws figure were opened and checked: axes, legend against the table, ranges.
- On the same job, the experiment test files `test_experiment_figure_paths`, `test_experiment_module_attributes`, `test_experiment_run`, `test_bare_fallow_caching` and `test_pipeline_tables`: 106 passed.

**Wave 1 numbers that changed.**

- The free fit's "RMSE" in wave 1 is `bare_fallow_rate_fits.csv`'s `rmse`, which is the residual standard error √(SSE/(n − 3)). The RMSE over the same dates is lower: 0.011–0.039, not 0.013–0.041.
- Wave 1's "free fits, same points" are the free-fit shape reset to 1 without refitting, not fits to those points (review round 1). The full fits, with their C0, are the per-series table's.
- Balesdent's 0.106 is now checked on the 101-site run: lognormal 0.1056, and power law 0.117.
- Printed values rounded wrongly from the saved table (review round 1; the saved values are unchanged): Askov B3's indirect-estimate lognormal RMSE 0.068 → 0.067; Bad Lauchstädt's site lognormal slope −0.099 → −0.098; the residual SEs of Grignon FL 0.014 → 0.013, Ultuna lognormal 0.023 → 0.022 and Colmar FL 0.032 → 0.031.
- Claim 1's "three to ten times the free fits'" is 1.04–9.92 times the reset free-fit shape (Bad Lauchstädt's site power law is only 1.04 times).
- The Askov B3 FL exclusion is historical, not a single pool; wave 2 keeps all nine, so the FL reset-shape row is 0.028, not wave 1's 0.029 over eight.

Every other wave 1 number stands.

**Choices made here, not ruled.**

- **Uncertainty of the indirect estimates.** They carry no stated error, so their band is T ×/÷ 2 and Fm ± 0.05. The site band is the site values' range for T, and for Fm the 95% intervals of `bare_fallow_prediction_tests.py`.
- **Early radiocarbon measurements** (the code's `pre-bomb` source). Rothamsted's (1888) is pre-bomb. Askov's (1957) and Bad Lauchstädt's (1956) are before the rise in this atmospheric series: `data/14C_atm_annot.csv` steps up in 1958, but [Hua et al. (2022)](https://doi.org/10.1017/RDC.2021.95) date the atmospheric rise to 1955, so these samples alone cannot rule out some bomb carbon.
  - Rothamsted: Park Grass 1870–1906, the authors' coal-corrected 0.945, at the span's middle year, 1888. The uncorrected 0.799 is kept as a variant.
  - Askov: the B3 fallow plot itself in 1957, for both Askov series. That is one year into the fallow. The 1954 cropped B2 plots are kept as variants.
  - Bad Lauchstädt: a neighbouring cropped plot in 1956.
  - Years are rounded to whole years, since the atmosphere record is annual.
- **Bad Lauchstädt's site Fm** (0.811) was measured in 2005. It is calibrated as if in 2000, as in wave 1 and the existing scripts.
- **Radiocarbon age** is the positive conventional age BP, −8033 ln F14C with F14C = Fm · exp((year − 1950)/8267), given only where F14C < 1, that is where it is positive. The threshold is on F14C, not Fm: Colmar's Fm of 0.999 is F14C 1.005, so it has none. It is not the project's A_r = −8267 ln Fm (`notebooks/04_export_calibration_results.py`), which the table gives beside it: A_r is +9.6 years at Colmar, and 468 at Rothamsted in 1888 against a conventional 515. A post-bomb age is too young, because it includes bomb carbon.
- **Factor scans** run up to 1,000-fold either way.
- **The 95% region** is item 36's normal ellipse of the draws in (log T, log A).
- **The Balesdent-matched sets** are the Balesdent sites labelled for at most 80 years (the longest fallow) and the fallow dates of at least 8 years, the fifth percentile of the Balesdent labelling durations (the shortest is 4 years; five sites are below 8: 4, 5, 5, 5 and 7).

### Pooled, per group

"Reset free-fit shape" is a diagnostic, not a fit: the free-fit shape reset to 1 without refitting (its fitted C0 dropped, its other parameters kept), at the same dates. The full fits, with C0, are in the per-series table. "Slope share of the remaining mean square" is the share of the mean square left after one shift that the slope explains: each series' residual, less its mean, projected on centred log10(years), with the mean squares averaged over series equally. The slope gaps are counted by either sign and in one direction, observed steeper than imposed. "Gap beyond 2 SE and input range" counts series whose observed slope ± 2 SE misses the whole range the imposed slope takes over the inputs' uncertainty.

Grassland-prior (4 series):

| Model, inputs | RMSE, series equally | RMSE, points equally | After one shift | Slope share of the remaining mean square | After one factor | Reset free-fit shape | Slope shallower | Gap > 2 SE: either sign / observed steeper | Gap beyond 2 SE and input range: either sign / observed steeper | Median gap |
|---|---|---|---|---|---|---|---|---|---|---|
| Lognormal, indirect estimates | 0.123 | 0.119 | 0.038 | 53% | 0.048 | 0.026 | 4 of 4 | 2 / 2 of 4 | 1 / 1 of 4 | −0.046 |
| Lognormal, site data | 0.140 | 0.134 | 0.040 | 57% | 0.052 | 0.026 | 4 of 4 | 2 / 2 of 4 | 1 / 1 of 4 | −0.059 |
| Power law, indirect estimates | 0.125 | 0.126 | 0.043 | 64% | 0.049 | 0.026 | 4 of 4 | 2 / 2 of 4 | 1 / 1 of 4 | −0.058 |
| Power law, site data | 0.138 | 0.137 | 0.044 | 64% | 0.051 | 0.026 | 4 of 4 | 2 / 2 of 4 | 2 / 2 of 4 | −0.063 |

Arable-prior (5 series):

| Model, inputs | RMSE, series equally | RMSE, points equally | After one shift | Slope share of the remaining mean square | After one factor | Reset free-fit shape | Slope shallower | Gap > 2 SE: either sign / observed steeper | Gap beyond 2 SE and input range: either sign / observed steeper | Median gap |
|---|---|---|---|---|---|---|---|---|---|---|
| Lognormal, indirect estimates | 0.055 | 0.057 | 0.038 | 39% | 0.038 | 0.030 | 4 of 5 | 4 / 3 of 5 | 2 / 2 of 5 | −0.059 |
| Lognormal, site data | 0.080 | 0.082 | 0.039 | 40% | 0.040 | 0.030 | 5 of 5 | 3 / 3 of 5 | 2 / 2 of 5 | −0.059 |
| Power law, indirect estimates | 0.101 | 0.107 | 0.040 | 39% | 0.040 | 0.030 | 4 of 5 | 4 / 3 of 5 | 3 / 2 of 5 | −0.040 |
| Power law, site data | 0.095 | 0.100 | 0.038 | 31% | 0.039 | 0.030 | 4 of 5 | 3 / 3 of 5 | 2 / 2 of 5 | −0.040 |

All nine:

| Model, inputs | RMSE, series equally | RMSE, points equally | After one shift | Slope share of the remaining mean square | After one factor | Reset free-fit shape | Slope shallower | Gap > 2 SE: either sign / observed steeper | Gap beyond 2 SE and input range: either sign / observed steeper | Median gap |
|---|---|---|---|---|---|---|---|---|---|---|
| Lognormal, indirect estimates | 0.092 | 0.076 | 0.038 | 45% | 0.043 | 0.028 | 8 of 9 | 6 / 5 of 9 | 3 / 3 of 9 | −0.059 |
| Lognormal, site data | 0.111 | 0.097 | 0.039 | 48% | 0.045 | 0.028 | 9 of 9 | 5 / 5 of 9 | 3 / 3 of 9 | −0.059 |
| Power law, indirect estimates | 0.112 | 0.112 | 0.041 | 51% | 0.044 | 0.028 | 8 of 9 | 6 / 5 of 9 | 4 / 3 of 9 | −0.041 |
| Power law, site data | 0.116 | 0.110 | 0.041 | 48% | 0.045 | 0.028 | 8 of 9 | 5 / 5 of 9 | 4 / 4 of 9 | −0.041 |

Balesdent beside the fallow (lognormal, then power law):

| Model | Set | n | RMSE |
|---|---|---|---|
| Lognormal | Balesdent, all sites | 101 | 0.106 |
| Lognormal | Balesdent, labelled <= 80 years | 79 | 0.103 |
| Lognormal | fallow grassland-prior, indirect estimates, t >= 8 years | 32 | 0.125 |
| Lognormal | fallow arable-prior, indirect estimates, t >= 8 years | 97 | 0.053 |
| Lognormal | fallow all nine, indirect estimates, t >= 8 years | 129 | 0.092 |
| Lognormal | fallow grassland-prior, site data, t >= 8 years | 32 | 0.143 |
| Lognormal | fallow arable-prior, site data, t >= 8 years | 97 | 0.080 |
| Lognormal | fallow all nine, site data, t >= 8 years | 129 | 0.113 |
| Power law | Balesdent, all sites | 101 | 0.117 |
| Power law | Balesdent, labelled <= 80 years | 79 | 0.114 |
| Power law | fallow grassland-prior, indirect estimates, t >= 8 years | 32 | 0.126 |
| Power law | fallow arable-prior, indirect estimates, t >= 8 years | 97 | 0.099 |
| Power law | fallow all nine, indirect estimates, t >= 8 years | 129 | 0.112 |
| Power law | fallow grassland-prior, site data, t >= 8 years | 32 | 0.140 |
| Power law | fallow arable-prior, site data, t >= 8 years | 97 | 0.093 |
| Power law | fallow all nine, site data, t >= 8 years | 129 | 0.116 |

### Per series

RMSE of C(t)/C(0) with imposed T and Fm, and the full free fit's RMSE (with its fitted C0) over all its dates:

| Series | Dates | Lognormal, indirect estimates | Lognormal, site | Power law, indirect estimates | Power law, site | Free fit (LN / PL) |
|---|---|---|---|---|---|---|
| Rothamsted | 8 | 0.163 | 0.210 | 0.124 | 0.169 | 0.028 / 0.028 |
| Versailles | 8 | 0.150 | = indirect estimates | 0.112 | = indirect estimates | 0.015 / 0.015 |
| Grignon | 10 | 0.066 | = indirect estimates | 0.124 | = indirect estimates | 0.012 / 0.011 |
| Fagnières | 10 | 0.085 | = indirect estimates | 0.140 | = indirect estimates | 0.035 / 0.035 |

| Series | Dates | Lognormal, indirect estimates | Lognormal, site | Power law, indirect estimates | Power law, site | Free fit (LN / PL) |
|---|---|---|---|---|---|---|
| Ultuna | 23 | 0.043 | 0.136 | 0.079 | 0.111 | 0.021 / 0.021 |
| Askov B3 | 29 | 0.067 | 0.068 | 0.125 | 0.126 | 0.023 / 0.023 |
| Askov B4 | 28 | 0.057 | 0.057 | 0.114 | 0.115 | 0.023 / 0.023 |
| Bad Lauchstädt | 29 | 0.060 | 0.063 | 0.111 | 0.041 | 0.039 / 0.039 |
| Colmar | 8 | 0.042 | 0.046 | 0.058 | 0.049 | 0.026 / 0.026 |

Mean residual (data minus imposed curve, indirect estimates) and the RMSE after removing it:

| Series | LN mean residual | LN after shift | PL mean residual | PL after shift |
|---|---|---|---|---|
| Rothamsted | -0.158 | 0.042 | -0.117 | 0.041 |
| Versailles | -0.141 | 0.051 | -0.094 | 0.061 |
| Grignon | +0.064 | 0.017 | +0.122 | 0.022 |
| Fagnières | +0.077 | 0.036 | +0.135 | 0.037 |

| Series | LN mean residual | LN after shift | PL mean residual | PL after shift |
|---|---|---|---|---|
| Ultuna | -0.015 | 0.040 | +0.066 | 0.045 |
| Askov B3 | +0.057 | 0.036 | +0.119 | 0.040 |
| Askov B4 | +0.045 | 0.034 | +0.109 | 0.033 |
| Bad Lauchstädt | +0.041 | 0.044 | +0.100 | 0.047 |
| Colmar | -0.016 | 0.038 | +0.046 | 0.035 |

Slopes against log10(years), indirect estimates. The observed slope is OLS; the weighted one uses 1/SE² where every date reports a spread. The range is the imposed slope's over the inputs' uncertainty, a 3 × 3 grid in which every point calibrated.

| Series | Observed ± SE | Weighted ± SE | Lognormal (range) | Power law (range) |
|---|---|---|---|---|
| Rothamsted | -0.34 ± 0.03 | -0.35 ± 0.01 | -0.27 (-0.32 to -0.23) | -0.26 (-0.31 to -0.23) |
| Versailles | -0.48 ± 0.02 | -0.47 ± 0.03 | -0.30 (-0.36 to -0.26) | -0.26 (-0.32 to -0.22) |
| Grignon | -0.29 ± 0.02 | -0.31 ± 0.02 | -0.26 (-0.31 to -0.22) | -0.25 (-0.30 to -0.21) |
| Fagnières | -0.29 ± 0.04 | no spread | -0.27 (-0.31 to -0.22) | -0.25 (-0.30 to -0.22) |

| Series | Observed ± SE | Weighted ± SE | Lognormal (range) | Power law (range) |
|---|---|---|---|---|
| Ultuna | -0.43 ± 0.02 | no spread | -0.26 (-0.29 to -0.23) | -0.23 (-0.27 to -0.20) |
| Askov B3 | -0.23 ± 0.02 | -0.26 ± 0.02 | -0.20 (-0.25 to -0.16) | -0.22 (-0.25 to -0.20) |
| Askov B4 | -0.26 ± 0.02 | -0.23 ± 0.01 | -0.20 (-0.25 to -0.16) | -0.22 (-0.25 to -0.20) |
| Bad Lauchstädt | -0.12 ± 0.02 | no spread | -0.17 (-0.21 to -0.13) | -0.20 (-0.23 to -0.17) |
| Colmar | -0.37 ± 0.04 | no spread | -0.23 (-0.28 to -0.18) | -0.24 (-0.27 to -0.21) |

Slopes with site data, where they differ from the indirect estimates:

| Series | Lognormal (range) | Power law (range) |
|---|---|---|
| Rothamsted | -0.25 (-0.28 to -0.22) | -0.25 (-0.28 to -0.23) |
| Versailles | = indirect estimates | = indirect estimates |
| Grignon | = indirect estimates | = indirect estimates |
| Fagnières | = indirect estimates | = indirect estimates |

| Series | Lognormal (range) | Power law (range) |
|---|---|---|
| Ultuna | -0.23 (-0.28 to -0.19) | -0.25 (-0.28 to -0.22) |
| Askov B3 | -0.20 (-0.23 to -0.19) | -0.22 (-0.23 to -0.21) |
| Askov B4 | -0.20 (-0.23 to -0.19) | -0.22 (-0.23 to -0.21) |
| Bad Lauchstädt | -0.10 (-0.11 to -0.09) | -0.14 (-0.15 to -0.13) |
| Colmar | -0.22 (-0.27 to -0.19) | -0.24 (-0.27 to -0.22) |

### Where the measured inputs sit (item 3)

Each cell gives the free fit's T over the imposed T, the free fit's mean age A over the imposed A, and whether the imposed (T, A) lies inside the free fit's 95% posterior region ("in" or "out"). Each row names its turnover and radiocarbon source. The (T, Fm) test gives the same answer in every case (`posterior.csv`).

| Series | Lognormal: free T ÷ imposed, free A ÷ imposed, 95% region | Power law: same |
|---|---|---|
| Rothamsted, indirect estimates | 0.28 / 0.36 / out | 0.63 / 0.21 / out |
| Rothamsted, site | 0.18 / 0.29 / out | 0.4 / 0.15 / out |
| Versailles, indirect estimates | 2.2 / 0.06 / out | 2.4 / 0.093 / out |
| Grignon, indirect estimates | 5.2 / 0.18 / out | 5.9 / 0.3 / out |
| Fagnières, indirect estimates | 5.1 / 0.25 / in | 5.8 / 0.43 / out |

| Series | Lognormal: free T ÷ imposed, free A ÷ imposed, 95% region | Power law: same |
|---|---|---|
| Ultuna, indirect estimates | 7.1 / 0.028 / out | 7.4 / 0.071 / out |
| Ultuna, site | 0.73 / 0.1 / out | 0.76 / 0.11 / out |
| Askov B3, indirect estimates | 7.7 / 0.026 / out | 7.5 / 0.069 / out |
| Askov B3, site | 7.7 / 0.026 / out | 7.5 / 0.07 / out |
| Askov B4, indirect estimates | 5.6 / 0.047 / out | 5.7 / 0.098 / out |
| Askov B4, site | 5.6 / 0.048 / out | 5.7 / 0.099 / out |
| Bad Lauchstädt, indirect estimates | 0.14 / 1.3e+02 / in | 1.6 / 2.2e+02 / out |
| Bad Lauchstädt, site | 0.043 / 40 / in | 0.49 / 66 / in |
| Colmar, indirect estimates | 2.8 / 0.057 / in | 2.9 / 0.11 / in |
| Colmar, site | 2.4 / 0.062 / in | 2.5 / 0.11 / in |

The factor that moves T (A held) or A (T held) so that the imposed curve fits the data best, and the RMSE it then reaches. "≥" marks a factor at the 1,000-fold search bound: there A barely changes the curve.

| Series | Lognormal: best T factor, A held (RMSE); best A factor, T held (RMSE) | Power law: same |
|---|---|---|
| Rothamsted, indirect estimates | T × 0.12 (0.033); A × 0.1 (0.041) | T × 0.19 (0.050); A × 0.14 (0.035) |
| Rothamsted, site | T × 0.059 (0.034); A × 0.053 (0.055) | T × 0.094 (0.055); A × 0.076 (0.051) |
| Versailles, indirect estimates | T × 0.15 (0.051); A × 0.13 (0.027) | T × 0.24 (0.072); A × 0.18 (0.039) |
| Grignon, indirect estimates | T × 2.3 (0.023); A × 4 (0.031) | T × 4.3 (0.021); A × 2e+02 (0.053) |
| Fagnières, indirect estimates | T × 2.7 (0.039); A × 5.2 (0.044) | T × 4.9 (0.038); A × 3.2e+02 (0.058) |

| Series | Lognormal: best T factor, A held (RMSE); best A factor, T held (RMSE) | Power law: same |
|---|---|---|
| Ultuna, indirect estimates | T × 0.79 (0.039); A × 0.67 (0.038) | T × 2.6 (0.042); A × 7.9 (0.053) |
| Ultuna, site | T × 0.2 (0.033); A × 0.061 (0.024) | T × 0.32 (0.038); A × 0.078 (0.024) |
| Askov B3, indirect estimates | T × 2.3 (0.039); A × 4.3 (0.044) | T × 4.3 (0.037); A × ≥1e+03 (0.059) |
| Askov B3, site | T × 2.3 (0.039); A × 4.4 (0.044) | T × 4.3 (0.037); A × ≥1e+03 (0.059) |
| Askov B4, indirect estimates | T × 1.8 (0.039); A × 2.7 (0.043) | T × 3.7 (0.037); A × 2.7e+02 (0.058) |
| Askov B4, site | T × 1.8 (0.039); A × 2.7 (0.043) | T × 3.7 (0.037); A × 2.7e+02 (0.058) |
| Bad Lauchstädt, indirect estimates | T × 2 (0.042); A × 4.9 (0.040) | T × 3.6 (0.042); A × ≥1e+03 (0.043) |
| Bad Lauchstädt, site | T × 0.36 (0.041); A × 0.1 (0.043) | T × 0.92 (0.041); A × 0.87 (0.041) |
| Colmar, indirect estimates | T × 0.75 (0.037); A × 0.55 (0.035) | T × 1.7 (0.036); A × 5.9 (0.044) |
| Colmar, site | T × 0.67 (0.037); A × 0.45 (0.034) | T × 1.5 (0.036); A × 3.3 (0.042) |

### Radiocarbon age beside mean age (item 4) and the early-radiocarbon side test

| Series | Inputs: Fm, T | Fm (year) → F14C | Positive conventional age BP (F14C < 1) | A_r = −8267 ln Fm | Imposed mean age, LN / PL | Free fit mean age, LN / PL |
|---|---|---|---|---|---|---|
| Rothamsted | indirect estimates | 1.002 (2000) → 1.009 | none (F14C ≥ 1) | −20.3 | 1,932 / 978 | 704 / 204 |
| Rothamsted | site | 0.977 (2000) → 0.983 | 138 (post-bomb) | 192 | 2,443 / 1,321 | 704 / 204 |
| Rothamsted | pre-bomb Fm, indirect-estimate T | 0.945 (1888) → 0.938 | 515 | 468 | 792 / 522 | 704 / 204 |
| Versailles | indirect estimates | 0.988 (2000) → 0.994 | 45.5 (post-bomb) | 96.9 | 2,806 / 1,229 | 168 / 115 |
| Grignon | indirect estimates | 1.011 (2000) → 1.017 | none (F14C ≥ 1) | −90.5 | 2,168 / 901 | 394 / 267 |
| Fagnières | indirect estimates | 0.994 (2000) → 0.9999 | 0.937 (post-bomb) | 51 | 2,802 / 1,157 | 698 / 502 |

| Series | Inputs: Fm, T | Fm (year) → F14C | Positive conventional age BP (F14C < 1) | A_r = −8267 ln Fm | Imposed mean age, LN / PL | Free fit mean age, LN / PL |
|---|---|---|---|---|---|---|
| Ultuna | indirect estimates | 0.924 (2000) → 0.930 | 587 (post-bomb) | 654 | 10,206 / 3,017 | 284 / 214 |
| Ultuna | site T, indirect-estimate Fm | 0.924 (2000) → 0.930 | 587 (post-bomb) | 654 | 2,717 / 1,858 | 284 / 214 |
| Askov B3 | indirect estimates | 0.988 (2000) → 0.994 | 47.2 (post-bomb) | 98.6 | 3,066 / 1,253 | 78.5 / 86.3 |
| Askov B3 | site Fm, indirect-estimate T | 0.989 (2000) → 0.995 | 40.3 (post-bomb) | 91.4 | 3,017 / 1,237 | 78.5 / 86.3 |
| Askov B3 | before-the-rise Fm, indirect-estimate T | 0.918 (1957) → 0.919 | 682 | 709 | 1,625 / 814 | 78.5 / 86.3 |
| Askov B4 | indirect estimates | 0.988 (2000) → 0.994 | 47.2 (post-bomb) | 98.6 | 3,197 / 1,262 | 151 / 123 |
| Askov B4 | site Fm, indirect-estimate T | 0.989 (2000) → 0.995 | 40.3 (post-bomb) | 91.4 | 3,145 / 1,247 | 151 / 123 |
| Askov B4 | before-the-rise Fm, indirect-estimate T | 0.918 (1957) → 0.919 | 682 | 709 | 1,665 / 816 | 151 / 123 |
| Bad Lauchstädt | indirect estimates | 0.941 (2000) → 0.946 | 443 (post-bomb) | 506 | 5,099 / 2,184 | 666,041 / 475,876 |
| Bad Lauchstädt | site | 0.811 (2000) → 0.816 | 1,629 (post-bomb) | 1,727 | 16,470 / 7,256 | 666,041 / 475,876 |
| Bad Lauchstädt | before-the-rise Fm, indirect-estimate T | 0.719 (1956) → 0.719 | 2,650 | 2,733 | 74,328 / 15,286 | 666,041 / 475,876 |
| Colmar | indirect estimates | 0.999 (2000) → 1.005 | none (F14C ≥ 1) | 9.56 | 2,523 / 1,072 | 145 / 116 |
| Colmar | site T, indirect-estimate Fm | 0.999 (2000) → 1.005 | none (F14C ≥ 1) | 9.56 | 2,352 / 1,059 | 145 / 116 |

Indirect-estimate rows take both Fm and T from the indirect estimates. "Site" rows take the site's own values where it has them and indirect estimates otherwise, as the cells say (Askov: indirect-estimate T; Ultuna and Colmar: indirect-estimate Fm). The early rows take indirect-estimate T. "Before the rise" marks a sample from before the rise in this atmospheric series (1956, 1957), which alone does not rule out some bomb carbon; Rothamsted's 1888 sample is pre-bomb. Imposing the early radiocarbon instead of Fm in 2000, with indirect-estimate T (each row names its model and turnover):

| Series | Model, turnover | Early Fm (year) | RMSE (with 2000 Fm) | Imposed slope (with 2000 Fm) | Observed slope |
|---|---|---|---|---|---|
| Rothamsted | Lognormal, indirect-estimate T | 0.945 (1888) | 0.112 (0.163) | -0.32 (-0.27) | -0.34 |
| Rothamsted | Power law, indirect-estimate T | 0.945 (1888) | 0.096 (0.124) | -0.29 (-0.26) | -0.34 |
| Askov B3 | Lognormal, indirect-estimate T | 0.918 (1957) | 0.089 (0.067) | -0.23 (-0.20) | -0.23 |
| Askov B3 | Power law, indirect-estimate T | 0.918 (1957) | 0.137 (0.125) | -0.24 (-0.22) | -0.23 |
| Askov B4 | Lognormal, indirect-estimate T | 0.918 (1957) | 0.078 (0.057) | -0.23 (-0.20) | -0.26 |
| Askov B4 | Power law, indirect-estimate T | 0.918 (1957) | 0.127 (0.114) | -0.24 (-0.22) | -0.26 |
| Bad Lauchstädt | Lognormal, indirect-estimate T | 0.719 (1956) | 0.047 (0.060) | -0.11 (-0.17) | -0.12 |
| Bad Lauchstädt | Power law, indirect-estimate T | 0.719 (1956) | 0.078 (0.111) | -0.17 (-0.20) | -0.12 |

### Dan's three claims, per group

Indirect estimates and site data, both models, series weighted equally, unless a line names its subset. Site data means the site's own values with indirect estimates where it has none (Askov's T, Ultuna's and Colmar's Fm, and both at Versailles, Grignon and Fagnières).

**1. The error is about 0.1, like Balesdent's.**

- **Grassland-prior: holds, and is a little larger.** It is 0.12–0.14 for both models and both inputs, against Balesdent's 0.106 (lognormal) and 0.117 (power law), and 0.125–0.143 on dates of 8 years or more.
- **Arable-prior: holds for the power law, not for the lognormal.** The power law gives 0.095–0.101. The lognormal gives 0.055 with indirect estimates and 0.080 with site data.
- **All nine: holds.** The RMSE is 0.09–0.12.

**2. The log-time slope is well captured.**

- **Grassland-prior: partly.** The imposed slope is shallower at all four series, by a median 0.05–0.06 per decade. The observed slope is steeper by more than 2 SE at two of them, Rothamsted and Versailles (by either sign, the same two). Allowing for the inputs' uncertainty too, only Versailles misses, and Rothamsted with the site data's power law; both are steeper observed.
- **Arable-prior: less.** The imposed slope is shallower at 4–5 of 5. The observed slope is steeper by more than 2 SE at 3 of 5 (Ultuna, Askov B4, Colmar) for every model and input; by either sign, 3–4 of 5, the fourth being Bad Lauchstädt with indirect estimates, which declines more slowly than imposed (−0.12 ± 0.02 against −0.17 and −0.20). Beyond the inputs' uncertainty too, the observed slope is steeper at 2 of 5 (Ultuna and Colmar) in every case; by either sign, 2–3 of 5, the third being Bad Lauchstädt with the indirect estimates' power law.
- **All nine: partly.** The imposed slope is shallower at 8–9 of 9. The observed slope is steeper by more than 2 SE at 5 of 9 (by either sign, 5–6). Beyond the inputs' uncertainty too, it is steeper at 3–4 of 9 (by either sign, 3–4).

**3. So the error is mostly in the level, and in how well A and T apply.**

The data show that the measured turnover and radiocarbon are inconsistent with the fallow fits: outside the fits' 95% regions where those regions are constrained, at 6–8 of the 9 series (inside at Colmar, at Fagnières for the lognormal, and mostly at Bad Lauchstädt, whose fits constrain little). They cannot tell whether the cause is the inputs or the model's shape. So for both groups the data are consistent with the second half of this claim, not proof of it.

- **Grassland-prior: the level, mostly; the cause is not isolated.**
  - One shift takes the RMSE from 0.12–0.14 to 0.038–0.044. Of the remaining mean square, the slope explains 53% (lognormal) and 64% (power law) with indirect estimates, 57% and 64% with site data (the RMSE goes to 0.026–0.027 once the slope also matches). The reset free-fit shape reaches 0.026.
  - The level errors split. With indirect estimates, Rothamsted and Versailles keep 0.09–0.16 less carbon than imposed (Rothamsted with site data: 0.16–0.20 less), and Grignon and Fagnières keep 0.06–0.13 more.
  - The imposed (T, A) is outside the free fit's 95% region at all four series for the power law, and at three for the lognormal (Fagnières is inside), with indirect estimates and with site data.
  - The free fits' mean age is 0.06–0.43 of the imposed one. Their T is 0.2–0.6 of it at Rothamsted and 2–6 times it elsewhere.
- **Arable-prior: partly; the cause is not isolated.**
  - Lognormal: one shift takes the RMSE from 0.055 to 0.038 with indirect estimates, about half the mean square (0.080 to 0.039 with site data). Of the remaining mean square, the slope explains 39% with indirect estimates and 40% with site data (with indirect estimates, the RMSE goes from 0.038 to 0.030 once the slope also matches).
  - Power law: the level is most of the error, 0.101 to 0.040 with indirect estimates (0.095 to 0.038 with site data). The slope explains 39% of the remaining mean square with indirect estimates and 31% with site data. With indirect estimates, all five series keep more carbon than imposed.
  - The imposed (T, A) is outside the 95% region at Ultuna and both Askov plots, for both models and both inputs. It is inside at Colmar, and at Bad Lauchstädt in three of four cases (the indirect-estimate power law is outside), where the free fits constrain little.
  - Leaving Bad Lauchstädt aside, the free fits' mean age is 0.03–0.11 of the imposed one, and their T is about 3–8 times it with indirect estimates.
- **All nine: the level, mostly; the cause is not isolated.** One shift takes the RMSE from 0.09–0.12 to 0.038–0.041. Of the remaining mean square, the slope explains 45% (lognormal) and 51% (power law) with indirect estimates, 48% and 48% with site data (the RMSE goes to 0.028–0.029 once the slope also matches). The reset free-fit shape reaches 0.028. The imposed (T, A) is outside the 95% region at 6–8 of 9.

**What the radiocarbon side test shows.** It cannot separate the inputs from the model's shape either.

- The radiocarbon in 2000 imposes mean ages of 900–16,500 years. Leaving out Bad Lauchstädt, the free fits' mean ages are 2 to 40 times younger. At Bad Lauchstädt they are 40–220 times older (130 and 220 with indirect estimates), and the decline constrains them little.
- The pre-bomb radiocarbon at Rothamsted (1888) changes that most. With indirect-estimate T it imposes mean ages of 792 (lognormal) and 522 years (power law), beside a conventional radiocarbon age of 515 and free-fit mean ages of 704 and 204. With indirect-estimate T the slope comes to −0.32 (lognormal) and −0.29 (power law) against −0.34 observed, and the RMSE falls from 0.163 and 0.124 to 0.112 and 0.096. With site T the RMSE is 0.145 (lognormal) and 0.132 (power law).
- At Askov the 1957 radiocarbon, before the rise in this atmospheric series, brings the slope to the observed one for the B3 lognormal only (−0.23 against −0.23; indirect-estimate T, which Askov's site data shares), and it moves the level further off. For the B3 power law the slope gap grows, from 0.002 to 0.011 per decade, and at B4 both models stay too shallow (−0.23 and −0.24 against −0.26).
- At Bad Lauchstädt the 1956 radiocarbon improves both models with indirect-estimate T only: the lognormal RMSE goes from 0.060 to 0.047 and the power law's from 0.111 to 0.078. With site T it does not: the lognormal RMSE rises from 0.063 to 0.071, and the power law's from 0.041 to 0.042.
- With these early samples and indirect-estimate T, for both models, the conventional radiocarbon age and the imposed mean age are 1.0–1.5 times apart at Rothamsted and 1.2–2.4 at Askov. At Bad Lauchstädt they are 6–28 times apart.

**Not computed.**

- The imposed RMSE's own uncertainty band. Only the slope's was propagated.
- The weighted slope where some date reports no spread: Fagnières, Ultuna, Bad Lauchstädt and Colmar.
- The posterior test for the early-radiocarbon inputs.

## Additions after Yinon's review

Yinon, 2026-12-17, after reading the page: "Do you have any figures to supplement the analysis?", and chose to add a turnover from rainfall-based input at the two French grassland sites that have no site input.

**Code.** `bare_fallow_imposed_check.py`, commits 08e30ec (the rainfall side test and three summary figures) and 49dd9a6 (the slope panel redrawn as one row per series; site marks hollow so the indirect-estimate marks stay visible). A new flag, `--summary-only`, redraws the summary figures from the saved CSVs.

**Runs, on oort** in `/home/yinonmb/projects/item45_wave2/repo`:

- Job `j_ia20tf` (08e30ec): the wave 2 command. ruff clean; all 18 free fits give back their saved RMSE; wave 1's 53 rows reproduced; the five experiment test files, 106 passed. Against the round 2 CSVs, every existing row of all six CSVs came back identical. New rows only: 4 in `series.csv` and `posterior.csv`, 2 in `radiocarbon.csv`; `pooled.csv`, `factors.csv` and `balesdent.csv` unchanged.
- Job `j_kfrqgk` (49dd9a6): `--summary-only`, the three summary figures redrawn. All three figures and the two changed series figures (Versailles, Grignon) were opened and checked.
- After review (the run without `--balesdent` read a `balesdent.csv` it had not written), the reference lines come only from `--balesdent`'s folder (the commit after f770c1f; new test file `tests/test_bare_fallow_imposed_check_reference.py`, 4 tests: clean folder, stale table left on disk, folder supplied, and saved tables from a `--only` run refused). Job `j_lpkmzw`: the wave 2 command without `--balesdent`, with `balesdent.csv` moved aside first; it finished, wrote no `balesdent.csv`, and its other five CSVs are byte-identical to before; the RMSE figure has no reference lines and says so in its legend. Job `j_prwg5n`: the wave 2 command with `--balesdent`, then ruff (clean) and the five test files plus the new one (110 passed); all six CSVs byte-identical and all twelve figures pixel-identical to before.

### Rainfall turnover at Versailles and Grignon (side test)

**Input.** Plant growth from rainfall, Farina et al. (2021, Global Change Biology, [doi:10.1111/gcb.15441](https://doi.org/10.1111/gcb.15441)), Table 2 (item 47), recomputed with Del Grosso's non-tree equation from the table's 608 and 584 mm/yr: 2.21 Mg C/ha/yr at Versailles and 2.12 at Grignon. All of it is taken to enter the sampled layer, so the input is an upper bound and T a lower bound.

**Turnover.** T_rain = the first fallow stock, the one the indirect-estimate T already divides (`layer_stock_t_ha` of `bare_fallow_site_products`), ÷ that input:

| Series | First stock, layer | T_rain | Indirect-estimate T | Free fit T, draws 2.5–97.5% (lognormal / power law) |
|---|---|---|---|---|
| Versailles | 65.5 Mg C/ha, 0–25 cm, ESM | 29.6 y | 12.0 y | 14–40 / 19–41 |
| Grignon | 41.7 Mg C/ha, 0–25 cm | 19.7 y | 8.2 y | 23–65 / 33–66 |

Imposed as (T_rain, indirect-estimate Fm), both models, saved with the source value "rainfall T, products Fm". A side test, like the early radiocarbon: these rows are in `series.csv`, `posterior.csv` and `radiocarbon.csv` and on the two series figures (purple), not in the pooled or claim numbers.

| Series, model | RMSE (indirect estimates) | Mean residual (indirect estimates) | After one shift | Imposed slope (indirect estimates); observed ± SE | Slope gap | Imposed mean age (free fit) | Inside the 95% region? |
|---|---|---|---|---|---|---|---|
| Versailles, lognormal | 0.196 (0.150) | −0.190 (−0.141) | 0.050 | −0.305 (−0.302); −0.476 ± 0.025 | −0.171 | 1,807 (168) | no, Mahalanobis² 587 |
| Versailles, power law | 0.168 (0.112) | −0.159 (−0.094) | 0.055 | −0.287 (−0.263); −0.476 ± 0.025 | −0.189 | 1,096 (115) | no, 728 |
| Grignon, lognormal | 0.024 (0.066) | +0.016 (+0.064) | 0.018 | −0.249 (−0.260); −0.287 ± 0.022 | −0.038 | 1,466 (394) | no, 8.6 (threshold 5.99) |
| Grignon, power law | 0.057 (0.124) | +0.054 (+0.122) | 0.019 | −0.256 (−0.250); −0.287 ± 0.022 | −0.031 | 838 (267) | no, 29.9 |

- **Versailles: the miss grows.** T_rain is inside the fits' turnover range (75th and 58th percentiles), but the mean age the radiocarbon then imposes is 9.5–11 times the fits', far outside their range. The site keeps even less carbon than imposed, so the RMSE goes from 0.150 and 0.112 to 0.196 and 0.168. The slope barely moves and stays too shallow.
- **Grignon: the miss shrinks.** The RMSE falls from 0.066 and 0.124 to 0.024 and 0.057, and one shift leaves 0.018–0.019. T_rain is still below the fits' 95% turnover range (1st and 0.05th percentile) and the mean age above it, so (T_rain, A) stays just outside the region for the lognormal and well outside for the power law.
- So a longer, site-based T helps one site and hurts the other. At both, A stays older than the fallows allow.

### Summary figures

Made from the saved CSVs at the end of a full run, or alone with `--summary-only`; `figures/experimental/bare_fallow_imposed_check_summary_{rmse,slopes,level,inputs,regime,grassland,slope_range,slope_scatter}.{png,svg}`. Since item 63 the slopes, slope range and scatter figures show the slopes near C(t)/C(0) = 1/2 (below, "Slopes near C(t)/C(0) = 1/2"); the text on them here describes the whole-span version. Until 2026-12-18 the slopes and the level were one figure, `summary_level_slope`; Yinon asked for them apart.

- **`summary_rmse`: the size of the miss.** RMSE per series, grouped by prior use, both models, indirect estimates (filled) and site data (hollow), with Balesdent's 0.106 (lognormal) and 0.117 (power law) as lines, drawn only with `--balesdent` (from that folder's predictions; without it the legend says none is drawn).
- **`summary_slopes`: the slopes.** Per series, the observed slope ± 2 SE against the imposed one for each model and input, over the sampling window. A slope is in fraction of the starting stock per tenfold time: the change in C(t)/C(0) per unit of log10(years).
- **`summary_level`: level against slope.** Per group and model, indirect estimates, the RMSE imposed, after one shift, after the slope also matches, and of the reset free-fit shape.
- **`summary_inputs`: do the measured inputs apply?** Item 36's layout: per series, the free fits' draws and 95% ellipse in (T, mean age), log axes 10⁻²–300 years and 30–10⁸ years, with the imposed (T, A) for indirect estimates (filled circle), site data (hollow square) and the rainfall T (diamond).
- **`summary_regime`: where the slopes are taken.** Below.
- **`summary_grassland`: the four grassland-prior series, data against prediction.** Below, under "Three figures".
- **`summary_slope_range`: the slope's range, drawn on the data.** Below.
- **`summary_slope_scatter`: observed against predicted slope, grassland-prior and arable-prior sites apart.** Below.

**`summary_slope_range` (Yinon, 2026-12-18).** Yinon asked how the slopes are calculated, said of the ± 2 SE bars in `summary_slopes` "The range seems wide no?", and then asked: "Can you show me the range of the slopes for each site on the fitted time series data". Per series, 3 × 3 in the slopes figure's order, each panel named with its group: the measured C(t)/C(0) ± 1.96 SE against years since the fallow start (log axis, zoomed to the sampling window), the observed OLS line (black), and the slope's range as a grey fan: every line through the data's centre (mean log10 t, mean C/C0) with a slope from `obs_slope − 2·obs_slope_se` to `obs_slope + 2·obs_slope_se`, exactly the bar of `summary_slopes`. The OLS line passes through that centre, and with centred x its slope and intercept are uncorrelated, so the fan pivots there. The predicted slopes (`imposed_slope`; indirect estimates blue, site data red where it differs; lognormal solid, power law dashed) are drawn through the same centre, so only their angle is compared with the fan; the predicted curves' level miss is in `summary_grassland`. The corner gives the observed slope ± 2 SE, n, the window and each predicted slope. The figure refuses to draw if its observed slope or SE differs from `series.csv` by more than 1e-9; the fan's edges and the predicted lines match `series.csv` to 1e-15. Inside the fan: Grignon, Fagnières and Askov B3 (every predicted slope), and Bad Lauchstädt's site-data slopes; every other predicted slope is outside it, too shallow everywhere except Bad Lauchstädt's indirect estimates, which are too steep. Job `j_raecww`, then `j_jnchwq` (the legend in one column, ticks at 1, 2, 5): ruff clean, `--summary-only --balesdent`, `tests/test_bare_fallow_imposed_check_regime.py` 13 passed (a new test of the fan); all seven CSVs byte-identical and all fifteen earlier figures pixel-identical to `wave2_round8/`.

**`summary_slope_scatter` (Yinon, 2026-12-18).** Yinon asked: "Can you plot a scatter of the observed va predicted slopes?" ("va" is "vs"). Two panels, lognormal and power law, on one equal-aspect range: x the predicted slope (`imposed_slope`), y the observed (`obs_slope`), both in fraction of the starting stock per tenfold time, with the 1:1 line. One point per series for the indirect estimates (filled) and one per series with its own site data (open: Rothamsted, Ultuna, Askov B3, Askov B4, Bad Lauchstädt, Colmar); the pre-bomb and rainfall side rows are left out. Colour is prior use (grassland green, arable orange). The vertical bar is the observed ± 2 SE, the horizontal one `imposed_slope_lo` to `imposed_slope_hi`, the predicted slope over the inputs' 3 × 3 uncertainty grid. Below the 1:1 line (shaded) the observed slope is more negative than predicted: the prediction is too shallow (Versailles, lognormal: predicted −0.30, observed −0.48, below the line). The corner gives, for the indirect estimates, the count too shallow out of 9 and Pearson's r of observed against predicted across the nine series: lognormal 8 of 9, r = 0.81; power law 8 of 9, r = 0.68 (Bad Lauchstädt is the one too steep in both). With site data where it exists (printed, not drawn): lognormal 9 of 9, r = 0.80; power law 8 of 9, r = 0.82. Job `j_msys0k`: ruff clean, `--summary-only --balesdent`, the regime and reference test files 18 passed (a new test that the drawn points are the headline rows' values and the side rows are not drawn); all seven CSVs byte-identical and all sixteen earlier figures pixel-identical to `wave2_round9/`. The reference tests' fixture now stubs every summary figure but the RMSE one: since `summary_slope_range` it had failed three of its four tests, which stubbed a fixed list. Then asked which slope figure goes to Dan as Fig. 2, Yinon answered (2026-12-18): "Scatter for grassland site and arable sites separately". The figure is now a 2 × 2 grid: grassland-prior (Rothamsted, Versailles, Grignon, Fagnières) above, arable-prior (Ultuna, Askov B3, Askov B4, Bad Lauchstädt, Colmar) below, lognormal left and power law right, each panel titled with its group and model, all four on the same equal-aspect range with the 1:1 line. Colour is now the source, as in the other figures: indirect estimates blue and filled, site data red and open; the rows carry the group. The bars, the shading below the 1:1 line and the "too steep" label are as before; each series is named beside its filled point. The corner gives the indirect estimates' count too shallow per panel; Pearson's r is dropped (with 4 or 5 points it says little) and only printed. Indirect estimates: grassland 4 of 4 (lognormal r = 0.99, power law 0.81); arable 4 of 5 (lognormal r = 0.98, power law 0.83; Bad Lauchstädt too steep). With site data where it exists (printed): grassland 4 of 4 in both models; arable 5 of 5 lognormal, 4 of 5 power law. Jobs `j_2pvqeg`, then `j_qcepco` (labels moved clear of the corner note and of one another): ruff clean, `--summary-only --balesdent`, the regime and reference test files 18 passed (the scatter's test now checks each panel's group, model, shared range, points and corner); all seven CSVs byte-identical and all sixteen other figures pixel-identical to `wave2_round10/`.

### Where the slopes are taken, and slopes inside the uniform regime (side check)

Yinon, 2026-12-18: "Can you also add a figure which shows over which slopes you calculate the expected and observed ones? I think it's supposed to be in the regime where the slope is uniform, right? In the beginning it curves and at the end it will curve and in the middle it has a constant slope with lag with land time. Please show me how you do that."

**What the slopes are.** Both `obs_slope` and `imposed_slope` are OLS slopes of C(t)/C(0) against log10(years) over every sampling time after year zero: the sampling window, not a chosen uniform regime. Where the imposed curve bends inside the window, its slope is an average over the bend. These stay the headline slopes, since the data exist only in the window.

**The uniform regime.** The imposed curve's local slope is d(C/C0)/d log10(t) = −ln(10) t pA(t), from the model's own age density (`local_slope`; a test checks it against the numerical derivative of 1 − cdfA). Its uniform regime is the run of years around the steepest local slope where it stays within 10% of the steepest value (Lead's choice; `uniform_regime`, on a grid 0.005 decades apart, none of the runs reaching the grid's ends). The steepest point is at 85–670 years for every series and model. The lognormal's local slope is steeper at its steepest (−0.31 to −0.42 per decade) than the power law's (−0.23 to −0.35). With indirect estimates, the lognormal's regime is about one decade wide (1.0–1.2) and the power law's 1.9–2.7 decades.

**Where the windows lie** (indirect estimates, 10%; table below). The lognormal's regime starts at 25–59 years, so every window lies before it (Askov B3 and B4, Bad Lauchstädt, Colmar) or crosses its early bend, with three to seven of the last dates inside (the other five series). The power law's regime starts at 7–17 years, so its window lies inside at Versailles and Ultuna and crosses its early bend elsewhere, with most dates inside. So the imposed window slopes average over the early bend for the lognormal, and mostly lie on the uniform part for the power law.

**At 20% instead of 10%** the regime starts about half as early (×0.47–0.59) and ends about 1.7–2 times later: the lognormal's widens from about 1.0–1.2 decades to 1.4–1.7, the power law's from 1.9–2.7 to 2.4–3.3.

| Series | Model | 10% | 20% |
|---|---|---|---|
| Rothamsted | lognormal | 35–347 | 21–575 |
| Rothamsted | power law | 13.8–1,012 | 6.9–1,905 |
| Versailles | lognormal | 35–389 | 20–661 |
| Versailles | power law | 10.7–1,303 | 5.2–2,483 |
| Grignon | lognormal | 25–282 | 14.5–484 |
| Grignon | power law | 7.2–955 | 3.5–1,841 |
| Fagnières | lognormal | 31–355 | 17.8–610 |
| Fagnières | power law | 8.6–1,230 | 4.2–2,371 |
| Ultuna | lognormal | 51–724 | 28–1,318 |
| Ultuna | power law | 7.7–3,428 | 3.6–6,839 |
| Askov B3 | lognormal | 33–376 | 18.8–653 |
| Askov B3 | power law | 8.9–1,334 | 4.3–2,600 |
| Askov B4 | lognormal | 32–372 | 18.0–646 |
| Askov B4 | power law | 8.1–1,349 | 3.9–2,630 |
| Bad Lauchstädt | lognormal | 59–661 | 34–1,135 |
| Bad Lauchstädt | power law | 16.6–2,317 | 8.1–4,467 |
| Colmar | lognormal | 30–335 | 17.4–575 |
| Colmar | power law | 8.8–1,135 | 4.3–2,188 |

**Side check** (`results/experimental/bare_fallow_imposed_check_regime.csv`; not in any headline or pooled number). Per series and model, where at least three sampling times fall inside the imposed curve's 10% regime, the observed and imposed OLS slopes over those times only. Indirect estimates:

| Series | Model | Uniform regime, 10% (years) | Window (years) | Window against regime | Dates inside the regime | Observed ± SE inside | Imposed inside | Window: observed / imposed |
|---|---|---|---|---|---|---|---|---|
| Rothamsted | lognormal | 35–347 | 4–64 | across the early bend | 41, 49, 55, 64 | +0.14 ± 0.18 | −0.35 | −0.34 / −0.27 |
| Rothamsted | power law | 13.8–1,012 | 4–64 | across the early bend | 19, 28, 41, 49, 55, 64 | −0.33 ± 0.09 | −0.28 | −0.34 / −0.26 |
| Versailles | lognormal | 35–389 | 11–80 | across the early bend | 44, 53, 63, 74, 80 | −0.57 ± 0.07 | −0.34 | −0.48 / −0.30 |
| Versailles | power law | 10.7–1,303 | 11–80 | inside | 8: 11–80 | −0.48 ± 0.02 | −0.26 | −0.48 / −0.26 |
| Grignon | lognormal | 25–282 | 3–48 | across the early bend | 27, 30, 48 | −0.44 ± 0.05 | −0.33 | −0.29 / −0.26 |
| Grignon | power law | 7.2–955 | 3–48 | across the early bend | 8: 9–48 | −0.36 ± 0.03 | −0.26 | −0.29 / −0.25 |
| Fagnières | lognormal | 31–355 | 5–45 | across the early bend | 33, 37, 39, 42, 45 | −0.64 ± 0.51 | −0.32 | −0.29 / −0.27 |
| Fagnières | power law | 8.6–1,230 | 5–45 | across the early bend | 9: 10–45 | −0.27 ± 0.06 | −0.26 | −0.29 / −0.25 |
| Ultuna | lognormal | 51–724 | 11–63 | across the early bend | 7: 51–63 | −0.37 ± 0.16 | −0.29 | −0.43 / −0.26 |
| Ultuna | power law | 7.7–3,428 | 11–63 | inside | 23: 11–63 | −0.43 ± 0.02 | −0.23 | −0.43 / −0.23 |
| Askov B3 | lognormal | 33–376 | 1–29 | before | none | — | — | −0.23 / −0.20 |
| Askov B3 | power law | 8.9–1,334 | 1–29 | across the early bend | 21: 9–29 | −0.47 ± 0.04 | −0.25 | −0.23 / −0.22 |
| Askov B4 | lognormal | 32–372 | 1–29 | before | none | — | — | −0.26 / −0.20 |
| Askov B4 | power law | 8.1–1,349 | 1–29 | across the early bend | 21: 9–29 | −0.37 ± 0.04 | −0.25 | −0.26 / −0.22 |
| Bad Lauchstädt | lognormal | 59–661 | 1–32 | before | none | — | — | −0.12 / −0.17 |
| Bad Lauchstädt | power law | 16.6–2,317 | 1–32 | across the early bend | 15: 17–32 | +0.01 ± 0.10 | −0.25 | −0.12 / −0.20 |
| Colmar | lognormal | 30–335 | 4–18 | before | none | — | — | −0.37 / −0.23 |
| Colmar | power law | 8.8–1,135 | 4–18 | across the early bend | 10, 12, 14, 16, 18 | −0.20 ± 0.12 | −0.25 | −0.37 / −0.24 |

- **The verdict "the imposed slope is mostly too shallow" holds inside the regime.** With indirect estimates, 14 series-model pairs have three or more dates inside; the imposed slope is shallower than observed at 11 of them, by more than 2 SE at 7.
- The three exceptions rest on short spans: Rothamsted's lognormal (its last four dates, 41–64 years, observed +0.14 ± 0.18), Bad Lauchstädt's power law (+0.01 ± 0.10 over 17–32 years; over the window too, the observed slope was the shallower one) and Colmar's power law (−0.20 ± 0.12 over 10–18 years, not beyond 2 SE). At two of them the imposed slope is the steeper one, beyond 2 SE: Rothamsted's lognormal (by 2.69 SE) and Bad Lauchstädt's power law (by 2.66 SE).
- The lognormal gives no side-check slope at Askov B3 and B4, Bad Lauchstädt and Colmar: no date falls inside its regime.
- For the lognormal, at the five series with a side-check slope, the imposed slope is steeper inside the regime than over the window (−0.29 to −0.35 against −0.26 to −0.30), since the window's slope includes the early bend. The observed slope over the later dates steepens at Versailles, Grignon and Fagnières and flattens at Ultuna and Rothamsted; the imposed one stays the shallower at four of the five.
- With site data where it differs, four pairs have three or more dates inside at 10% (Rothamsted, Askov B3 and B4, Colmar, power law): the imposed slope is shallower than observed at the two Askov plots (observed −0.47 ± 0.04 and −0.37 ± 0.04 against imposed −0.25) and steeper than observed at Rothamsted (−0.24 ± 0.15 against −0.29) and Colmar (+0.04 ± 0.06 against −0.26).
- At 20% more dates fall inside: 16 indirect estimates pairs, the imposed slope shallower at 14 (9 beyond 2 SE).

**Figure `summary_regime`.** Per series: the data (± 1.96 SE), the imposed curves (indirect estimates blue, site data red where it differs; lognormal solid, power law dashed), the sampling window shaded, the OLS line of the data over the window (black) and of each imposed curve (pale, thick); below, the imposed curves' local slope (fraction of the starting stock per tenfold time), bold over its 10% regime.

**Runs.** Job `j_dn2wl0`: the wave 2 command with `--balesdent`, then ruff (clean) and the five experiment test files plus `tests/test_bare_fallow_imposed_check_reference.py` and the new `tests/test_bare_fallow_imposed_check_regime.py` (12 tests: the span around a known inflection at 10% and 20%, a run that stops at a gap, fewer than three dates inside, the slopes over the dates inside only, the window position, and the local slope against the derivative): 122 passed. All six earlier CSVs byte-identical, the nine series figures and the RMSE and inputs figures pixel-identical; new: `regime.csv`, `summary_{slopes,level,regime}`. Job `j_bya8db`: `--summary-only --balesdent`, after the regime figure's bold segments took each model's line style; the RMSE and inputs figures pixel-identical again. All three new figures were opened and checked. Job `j_usdtsd`: `--summary-only --balesdent` after the slope's unit went onto the slopes figure's axis and the regime figure's local-slope strips; all seven CSVs byte-identical, and every figure but `summary_{slopes,regime}` pixel-identical.

### Three figures, and "indirect estimates" (Yinon, 2026-12-18)

Yinon: "I want 3 figures. One is the first figure with the RMSE. I want you to make the legend a bit more legible. the what you call products are indirect measure estimates, let's say, and side data is still side data. The second figure is the slopes figure that you had, and the third figure that I want is the a comparison of the time series data for the data and the predictions for the four grassland sites. I wanted to show that the AO is of the same magnitude, but it seems like it's very systematic in one way." ("Side data" is site data; "AO" is most likely "error", by dictation.)

- **The name.** Every figure label and legend calls the input saved as `products` "indirect estimates of NPP and radiocarbon" (`SOURCE_LABELS`), or "indirect NPP and radiocarbon estimates" where a legend has little room (`SHORT_SOURCE_LABELS`): T comes from the NPP estimate (MODIS) and Fm from the radiocarbon estimate (global map). Yinon, later the same day: "The the the indirect estimates are for NPP and radiocarbon." Site data keeps its name. The tables keep the value `products`, so every CSV is byte-identical; this note says "indirect estimates".
- **`summary_rmse` and `summary_slopes`.** The legend is 10.5 pt, outside the axes, and reads by pairs: marker shape for the model, filled for indirect estimates, open for site data, then Balesdent's two lines (RMSE) or the observed slope (slopes). The RMSE figure's series names are angled so they don't collide.
- **`summary_grassland` (new).** The four grassland-prior series, 2 × 2 with shared axes: the data ± 1.96 SE against years since the fallow start (log axis) and the curves predicted from the imposed T and Fm, indirect estimates and, at Rothamsted (the only grassland series where it differs), site data. No free fits and no rainfall curves. Under each panel the residual, data minus prediction, at each date, with a zero line (Lead's choice); in the corner each curve's RMSE and how many dates share the majority sign. The curves are rebuilt from `regime.csv`'s saved parameters, and each RMSE must match `series.csv` or the figure is refused.

The residuals, per series and curve (the script prints them):

| Series | Curve | RMSE | Data against the prediction | Mean residual |
|---|---|---|---|---|
| Rothamsted | lognormal, indirect estimates | 0.163 | below at 8 of 8 dates | −0.158 |
| Rothamsted | lognormal, site data | 0.210 | below at 8 of 8 | −0.204 |
| Rothamsted | power law, indirect estimates | 0.124 | below at 8 of 8 | −0.117 |
| Rothamsted | power law, site data | 0.169 | below at 8 of 8 | −0.164 |
| Versailles | lognormal | 0.150 | below at 8 of 8 | −0.141 |
| Versailles | power law | 0.112 | below at 7 of 8 (the first date, 11 years, is 0.015 above) | −0.094 |
| Grignon | lognormal | 0.066 | above at 10 of 10 | +0.064 |
| Grignon | power law | 0.124 | above at 10 of 10 | +0.122 |
| Fagnières | lognormal | 0.085 | above at 10 of 10 | +0.077 |
| Fagnières | power law | 0.140 | above at 10 of 10 | +0.135 |

- **The miss has Balesdent's size but is not scatter.** The grassland RMSE is 0.07–0.21 against Balesdent's 0.106 and 0.117, and 87 of the 88 residuals (dates times curves) share their curve's sign.
- **Its direction depends on the site.** The predictions sit above the data at Rothamsted and Versailles, where the stock fell faster than predicted, and below it at Grignon and Fagnières, where it fell slower. So it is one-sided within each site, not one-sided across sites, and the slope is too shallow at all four (above).

**Runs.** Job `j_skx1rv`: ruff (clean), the wave 2 command with `--balesdent` and `--wave1` (all 53 wave 1 rows back), and the same seven test files: 122 passed. All seven CSVs byte-identical to the copy taken before the run (`wave2_round6/` on oort); every figure changed, by its new label. Job `j_g65lr8`: `--summary-only --balesdent` after the legends were set to read by pairs and the series names angled; the reference and regime tests, 16 passed. The three figures were opened and checked full size and at phone width.

Job `j_hwuh71`: the full run again after the labels said what is estimated indirectly (NPP and radiocarbon); all 53 wave 1 rows back, 122 passed, all seven CSVs byte-identical to the copy taken before it (`wave2_round7/`), every figure changed by its labels. Job `j_keaacj`: `--summary-only --balesdent` after two legends were narrowed to fit (the RMSE figure's second Balesdent entry reads "Balesdent, power law: 0.117"; the inputs legend in two columns); 16 passed, CSVs unchanged.

### Slopes near C(t)/C(0) = 1/2 (Dan, via Yinon, 2026-12-18; item 63)

Yinon, 2026-12-18: "Also, can you please modify the slope analysis according to this:", quoting Dan:

> I'd be a bit careful about where the slopes are measured. To the extent possible, it'd be best to compute them near C(t)/C(0) = 1/2, where the slope, if the model correct, is given only by A/T.

**Why the level.** Both models are C(t)/C(0) = F(t/T; A/T), so a joint scaling of A and T moves the curve in log time and leaves its slope at a fixed level of C(t)/C(0) unchanged. Checked on the imposed models of all nine series (job `j_tpdoyv`, indirect estimates): multiplying A and T together by 0.01, 0.1, 10 and 1000 changes the window fit over two bands (each series' own band and 0.35–0.65) and the local slope at 1/2 by at most 7.2e-9 for the lognormal (its age distribution is a quadrature at relative tolerance 1e-10) and 2.2e-15 for the power law. That run did not check the level-sampled fit. A test checks all three, the level-sampled fit included, at factors 0.01 and 100 on one lognormal and one power-law model (to 1e-8), and that doubling A/T does change the local slope.

**The rule** (Lead, 2026-12-18, after two rounds; `half_window`, `local_slope_at`):

1. **Dates by time, not by their own level.** A first version took the dates whose observed C(t)/C(0) lay in 0.35–0.65, or else the 4 nearest 1/2. That selects on the response and flattens the OLS slope: at Colmar the 4 nearest 1/2 were years 12–18 at 0.71, 0.71, 0.72, 0.71. Instead, a smooth curve through the data (the series' lognormal free fit, its C0 included) sets the time window: where the curve lies in 0.35–0.65, within the data's span.
2. **Short series.** If the curve stays above 0.65 to the last date, the band slides down to [its lowest level, that + 0.30], and the time window is where the curve lies in that band.
3. **Observed slope.** OLS of C(t)/C(0) on log10(t) over every date in the window. With fewer than 4 dates inside, the window widens by the same factor on both sides in log time until it holds 4.
4. **Predicted slope.** The imposed curve's local slope, d(C/C0)/d log10 t = −ln(10) t pA(t), where it reaches the mean observed C(t)/C(0) of the dates used: one rule for all nine series. Its range is the same over the 3 × 3 grid of (T, Fm). Two other fits are kept beside it in `series.csv`. `imposed_slope_half_window` is the first design: the imposed curve sampled evenly in log time over the stretch where it lies in the band. `imposed_slope_half_sampled` is the imposed curve at the levels of the dates used, each date's level on the smooth curve placed at the year the imposed curve reaches it.

Taking the power law's free fit as the smooth curve instead picks the same dates at all 9 series.

**Only Rothamsted and Versailles reach 1/2.** Grignon and Ultuna reach the band but not 1/2: their smooth curves end at 0.606 and 0.575. Grignon has one date in the band, so its window widened to 4 dates (21–48 years) and its band is 0.606–0.754, with a mean level of 0.693. At the other 5 the band slid far above 1/2. These four (Rothamsted, Versailles, Grignon, Ultuna) are the series where Dan's test really applies. The figures mark the three kinds: filled (reaches 1/2), half-filled (band only) and open (band far above 1/2) in `summary_slopes`; italic and grey italic names in `summary_slope_scatter`; a line per panel in `summary_slope_range`. Every series' name gives the band it is measured over, and the caption says where the band slid and which window widened.

| Series | Kind | Window (years) | Dates | Band of C(t)/C(0) | Mean level | Observed ± SE near 1/2 | Whole span ± SE |
|---|---|---|---|---|---|---|---|
| Rothamsted | reaches 1/2 | 12.3–64 | 6 | 0.398–0.650 | 0.473 | −0.33 ± 0.09 | −0.34 ± 0.03 |
| Versailles | reaches 1/2 | 20.2–80 | 7 | 0.353–0.650 | 0.463 | −0.51 ± 0.04 | −0.48 ± 0.02 |
| Grignon | band only | 21–48 (widened) | 4 | 0.606–0.754 | 0.693 | −0.40 ± 0.04 | −0.29 ± 0.02 |
| Fagnières | far above | 5–45 | 10 | 0.680–0.935 | 0.777 | −0.29 ± 0.04 | −0.29 ± 0.04 |
| Ultuna | band only | 45.1–63 | 8 | 0.575–0.650 | 0.610 | −0.24 ± 0.14 | −0.43 ± 0.02 |
| Askov B3 | far above | 1–29 | 29 | 0.694–0.993 | 0.835 | −0.23 ± 0.02 | −0.23 ± 0.02 |
| Askov B4 | far above | 2.63–29 | 26 | 0.677–0.977 | 0.800 | −0.32 ± 0.02 | −0.26 ± 0.02 |
| Bad Lauchstädt | far above | 1–32 | 29 | 0.809–0.970 | 0.861 | −0.12 ± 0.02 | −0.12 ± 0.02 |
| Colmar | far above | 4–18 | 8 | 0.677–0.897 | 0.777 | −0.37 ± 0.04 | −0.37 ± 0.04 |

Predicted, local slope at the mean level, indirect estimates (range over the inputs' grid), against the window fit and the whole-span slope:

| Series | Lognormal | Window fit | Whole span | Power law | Window fit | Whole span |
|---|---|---|---|---|---|---|
| Rothamsted | −0.37 (−0.44 to −0.32) | −0.36 | −0.27 | −0.29 (−0.39 to −0.24) | −0.29 | −0.26 |
| Versailles | −0.35 (−0.41 to −0.31) | −0.34 | −0.30 | −0.27 (−0.35 to −0.23) | −0.27 | −0.26 |
| Grignon | −0.30 (−0.35 to −0.26) | −0.30 | −0.26 | −0.25 (−0.32 to −0.21) | −0.25 | −0.25 |
| Fagnières | −0.25 (−0.29 to −0.22) | −0.20 | −0.27 | −0.23 (−0.27 to −0.20) | −0.20 | −0.25 |
| Ultuna | −0.30 (−0.34 to −0.27) | −0.30 | −0.26 | −0.23 (−0.28 to −0.20) | −0.23 | −0.23 |
| Askov B3 | −0.20 (−0.23 to −0.18) | −0.11 | −0.20 | −0.20 (−0.23 to −0.18) | −0.13 | −0.22 |
| Askov B4 | −0.23 (−0.27 to −0.21) | −0.15 | −0.20 | −0.22 (−0.26 to −0.19) | −0.17 | −0.22 |
| Bad Lauchstädt | −0.18 (−0.21 to −0.16) | −0.13 | −0.17 | −0.19 (−0.21 to −0.17) | −0.14 | −0.20 |
| Colmar | −0.25 (−0.29 to −0.22) | −0.23 | −0.23 | −0.23 (−0.28 to −0.20) | −0.22 | −0.24 |

Site data, where it differs, gives the same local slopes within 0.01, except at Ultuna (site T: lognormal −0.39, power law −0.34); all rows are in `series.csv`.

**Window fit against local slope.** Where the band did not slide (Rothamsted, Versailles and Ultuna inside 0.35–0.65; Grignon's widened 0.606–0.754), the window fit agrees with the local slope within 0.006. At the 5 slid series it differs by 0.012–0.09: Askov B3 −0.115 against −0.204 (lognormal), Askov B4 −0.153 against −0.230, Bad Lauchstädt −0.127 against −0.183, Fagnières −0.201 against −0.249, Colmar −0.229 against −0.251. Their bands reach up to 0.897–0.993. Up there, an observed level that sits within noise of 1 maps to a predicted time anywhere in the curve's flat start, so any comparison by level averaged over such a band is ill-conditioned (Lead, 2026-12-18). The imposed curve falls through Askov B3's band over 0.09–26 years, where the data cross it over 1–29 years. The level-sampled fit narrows the gap only partly (Askov B3 −0.141).

**Verdicts.** Too shallow beyond 2 SE (observed more negative than predicted by more than 2 SE), indirect estimates:

| Group | Model | Near 1/2, local slope | Near 1/2, window fit | Whole span |
|---|---|---|---|---|
| grassland-prior | lognormal | 2 of 4 | 3 of 4 | 2 of 4 |
| grassland-prior | power law | 2 of 4 | 3 of 4 | 2 of 4 |
| arable-prior | lognormal | 2 of 5 | 3 of 5 | 3 of 5 |
| arable-prior | power law | 2 of 5 | 3 of 5 | 3 of 5 |

- **At the slid series the verdict depends on the method.** Askov B3 and Fagnières are too shallow beyond 2 SE under the window fit and not under the local slope, in both models (Askov B3 with site data too).
- **Against the whole span:** Rothamsted and Ultuna are too shallow beyond 2 SE over the whole span, but not near 1/2. Their windows hold fewer dates over a shorter log span, so the SE grows (Rothamsted 0.03 to 0.09, Ultuna 0.02 to 0.14). Grignon becomes too shallow beyond 2 SE near 1/2: −0.40 ± 0.04 over 21–48 years, against −0.30 (lognormal) and −0.25 (power law).
- **Steady under every method:** Versailles, Askov B4 and Colmar are too shallow beyond 2 SE in both models.
- **Too shallow at all** (any margin), local slope: grassland 3 of 4 (lognormal) and 4 of 4 (power law); arable 3 of 5 and 4 of 5. Bad Lauchstädt's prediction is too steep, as before.

The pooled table keeps the whole-span counts and adds the counts near 1/2 (`*_half`, local slope), the window fit's (`*_half_window`), `n_half_flag` (never reach 1/2) and `n_half_slid`.

**Figures.** `summary_slopes`, `summary_slope_range` and `summary_slope_scatter` now show the slopes near 1/2, with the rule in the caption. `summary_slope_range` shades the time window on each series' data, draws the smooth curve that sets it, grey dots for the dates outside it, and the fan and the predicted local slopes through the centre of the dates used. The scatter keeps its 2 × 2 layout; each corner gives both counts for the indirect estimates, below the 1:1 line (any margin) and beyond 2 SE (as the table above), and each name is joined to its point by a thin line. `summary_regime` is unchanged, as are all other figures.

**Runs** (oort, `/home/yinonmb/projects/item63_slope_half/`, inputs from item 45's `repo/`):

- Job `j_jvufp8`: baseline at 54630c9, the wave 2 command; every output identical to `wave2_round11/`.
- Job `j_tpdoyv`: the scaling check and the windows.
- Job `j_duh2co`: the first rule, with the window fit in the figures.
- Job `j_kn4opd`: the level-sampled side computation.
- Job `j_mqkqr9`: the full wave 2 command, the 53 wave 1 rows back, then ruff and eight test files (138 passed).
- Job `j_nwtetf`: `--summary-only` after the label placement.
- Job `j_0i761p`: the same as `j_mqkqr9` at the final commit (its note text only differs), recorded in `PROVENANCE.txt` there; the three figures are byte-identical to `j_nwtetf`'s.

Every CSV column of the baseline is back, identical as text, with columns added to `series.csv` and `pooled.csv` only. The other five CSVs are byte-identical, and every figure except the three is pixel-identical.

## Waves

**Wave 2: done** (above). Its exit check passed.

**Error maps over scaled A_r and T (item 62, Dan's scan, 2026-12-18):** note 0004.

**Wave 3: what goes to Dan.** Lead and Yinon decide its form and whether to send it. Exit check: Yinon approves the text and figures.

## Open questions

Wave 1's questions are settled by the rulings above. Left for Lead or Yinon:

- **Pre-bomb radiocarbon at Rothamsted.** With indirect-estimate T it brings both slope and level closer, and its conventional radiocarbon age sits near the imposed mean ages. It is consistent with the post-bomb Fm being an input that does not apply, but it cannot separate that from the model's shape. Should Dan see it, and framed that way?
- **The headline for Dan.** Show him the split by prior use, where grassland-prior series miss by 0.12–0.14 and arable-prior by 0.055–0.101 (both models, indirect estimates and site data), or the all-nine pool?
