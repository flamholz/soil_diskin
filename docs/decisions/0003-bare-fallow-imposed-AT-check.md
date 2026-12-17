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

| Series | Prior use, layer | Years after start (points) | T (years): products / site | Fm in 2000: products / site |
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

- **Products** (every series). T = first fallow stock ÷ (MODIS NPP, 2001 onward at 10 km, × the pipeline's default share for the layer). This is today's vegetation and total NPP: no harvest is removed, so on arable land it overstates the input and understates T. Fm = Shi et al. (2020) Δ14C averaged over the layer.
- **Site data** (median of the site's values; products where a site has none). T: Rothamsted, the median of 17.8 and 27.6 (Highfield herbage yields under grazing, through Fujisaki's grass allometry) and 23.9 (Park Grass input of Jenkinson et al. 1992, 1 km away); Ultuna, four cropped unamended plots (76–127); Colmar, one cropped plot; Bad Lauchstädt, a neighbouring cropped plot (Ludwig et al. 2007; 44 and 81 from two input estimates). Fm: Rothamsted, Park Grass 1999, coal-corrected; Askov, three cropped plots in 2000; Bad Lauchstädt, a cropped plot in 2005. None of these is the fallow plot itself before the fallow, and none is pre-bomb. Pre-bomb radiocarbon exists in the literature file but is not used (Rothamsted 1870–1906, Askov fallow 1957, Bad Lauchstädt 1956).

Models: lognormal (`LognormalDisKin`) and FL (`PowerLawDisKin`), each from the products and from the site data. Metrics: RMSE of C(t)/C(0) about the imposed curve; the mean residual (data minus model); the RMSE left after one additive shift (√(RMSE² − mean residual²)); the OLS slope against log10(years) of the data and of the imposed curve at the same times (per tenfold increase in time; divide by ln 10 = 2.30 for per unit of ln t); the RMSE of the free fit.

## Wave 1: first pass

Made by `docs/decisions/0003-bare-fallow-imposed-AT-check.py` from the saved outputs of the 101-site run on oort (`/home/yinonmb/projects/soil_diskin_rerun_101_20261216/repo-exp`, commit `1bfd1e6`, outputs of 16 December, steps `bare_fallow_lognormal_collapse`, `bare_fallow_fl_collapse`, `bare_fallow_age_turnover` and `bare_fallow_rate_fits` all ok in `logs/experiments/summary.tsv`). Command, run on oort in that folder with its `.venv` (about one second, so not as a queued job):

```
.venv/bin/python /home/yinonmb/projects/item45_wave1/0003-bare-fallow-imposed-AT-check.py results/experimental /home/yinonmb/projects/item45_wave1/wave1_table.csv
```

Nothing is refitted. The script rebuilds each imposed model from its saved parameters and evaluates the exact survival; it stops unless its lognormal survival matches the saved one (to 1e-6) and its 32 slopes match `bare_fallow_age_turnover.csv` (they match to 3e-16). The FL RMSE is therefore exact here, not the 1 − τ approximation the FL script prints.

RMSE of C(t)/C(0) with imposed T and Fm, and the free fit's:

| Series | Lognormal: products | Lognormal: site | FL: products | FL: site | Free fit: lognormal / FL |
|---|---|---|---|---|---|
| Rothamsted | 0.163 | 0.210 | 0.124 | 0.169 | 0.034 / 0.034 |
| Versailles | 0.150 | = products | 0.112 | = products | 0.018 / 0.018 |
| Grignon | 0.066 | = products | 0.124 | = products | 0.014 / 0.014 |
| Fagnières | 0.085 | = products | 0.140 | = products | 0.041 / 0.041 |
| Ultuna | 0.043 | 0.136 | 0.079 | 0.111 | 0.023 / 0.022 |
| Askov B3 | 0.068 | 0.068 | 0.125 | 0.126 | 0.024 / 0.024 |
| Askov B4 | 0.057 | 0.057 | 0.114 | 0.115 | 0.025 / 0.025 |
| Bad Lauchstädt | 0.060 | 0.063 | 0.111 | 0.041 | 0.041 / 0.041 |
| Colmar | 0.042 | 0.046 | 0.058 | 0.049 | 0.032 / 0.032 |

The free fit's RMSE is from `bare_fallow_rate_fits.csv`: it fits C0 and includes year zero (one more point than the columns before it). (Wave 2 correction: that column is the residual standard error, √(SSE/(n − 3)), not the RMSE; the RMSE over the same n dates is 0.011–0.039. The numbers are as saved; only their name was wrong.) Fitted to the same points as the imposed curves and anchored at 1, the free fits give 0.013–0.041 (lognormal) and 0.013–0.040 (FL).

Slopes against log10(years), observed (± its OLS standard error) and imposed:

| Series | Observed | Lognormal: products | Lognormal: site | FL: products | FL: site |
|---|---|---|---|---|---|
| Rothamsted | −0.337 ± 0.030 | −0.271 | −0.246 | −0.262 | −0.251 |
| Versailles | −0.476 ± 0.025 | −0.302 | = products | −0.263 | = products |
| Grignon | −0.287 ± 0.022 | −0.260 | = products | −0.250 | = products |
| Fagnières | −0.292 ± 0.040 | −0.267 | = products | −0.251 | = products |
| Ultuna | −0.430 ± 0.023 | −0.255 | −0.234 | −0.227 | −0.251 |
| Askov B3 | −0.225 ± 0.024 | −0.203 | −0.204 | −0.223 | −0.224 |
| Askov B4 | −0.263 ± 0.019 | −0.203 | −0.204 | −0.222 | −0.223 |
| Bad Lauchstädt | −0.122 ± 0.024 | −0.171 | −0.099 | −0.203 | −0.140 |
| Colmar | −0.371 ± 0.041 | −0.226 | −0.223 | −0.240 | −0.241 |

Pooled over the nine series:

| Model, inputs | RMSE, series equally | RMSE, points equally | RMSE after one shift | Imposed slope shallower than observed | Slope gap > 2 SE | Median gap (observed − imposed) |
|---|---|---|---|---|---|---|
| Lognormal, products | 0.092 | 0.076 | 0.038 | 8 of 9 | 6 of 9 | −0.059 |
| Lognormal, site data | 0.111 | 0.097 | 0.039 | 9 of 9 | 5 of 9 | −0.059 |
| FL, products | 0.112 | 0.112 | 0.041 | 8 of 9 | 6 of 9 | −0.041 |
| FL, site data | 0.116 | 0.110 | 0.041 | 8 of 9 | 5 of 9 | −0.041 |
| Free fits, same points (lognormal / FL) | 0.028 / 0.029 | 0.030 / 0.031 | 0.027 / 0.027 | | 0 of 9 / 0 of 8 | |

The FL free fit of Askov B3 is a single pool (t_max/t_min = 1.001) and is left out of its row.

What the first pass says about the three claims (to be firmed up in wave 2):

1. **Holds.** The pooled RMSE is 0.09–0.12, beside Balesdent's 0.106. Per series it runs from 0.04 to 0.21, three to ten times the free fits'.
2. **Partly.** The imposed slopes have the right sign and order (−0.10 to −0.30 per decade against −0.12 to −0.48 observed), but they are shallower than observed in 8 or 9 of the 9 series, by a median 0.04–0.06 per decade (15–20% of the median observed slope), and the gap exceeds twice the observed slope's standard error in 5 or 6 of 9. Bad Lauchstädt is the exception: it declines more slowly than its imposed curves from the products. The worst are Versailles, Ultuna and Colmar (imposed slopes 55–65% of observed).
3. **Mostly.** One additive shift takes the pooled RMSE from 0.09–0.12 to about 0.04, so the level is most of the error. What is left, 0.04 against the free fits' 0.027, is about the slope gap above. The level errors have both signs: Rothamsted and Versailles keep less carbon than imposed, Grignon, Fagnières and the Askov plots more; with the site T (89 years) Ultuna's imposed curve keeps too much carbon, where the products' T (9 years) was about right for the lognormal.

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
- Job `j_phuefw` (13f7e5f): `python -m notebooks.experimental.bare_fallow_imposed_check --n-jobs 12 --wave1 /home/yinonmb/projects/item45_wave1/wave1_table.csv --balesdent /home/yinonmb/projects/soil_diskin_rerun_101_20261216/repo/results`, about 30 seconds. It wrote `results/experimental/bare_fallow_imposed_check_{series,pooled,factors,posterior,radiocarbon,balesdent}.csv` and one figure per series, `figures/experimental/bare_fallow_imposed_check_<series>.{png,svg}`. Its inputs are the 101-site run's bare-fallow tables (`repo-exp`, 1bfd1e6), copied into the folder.

**Exit check, passed.**

- All 53 rows of wave 1's table come back from the wave 2 code: T, Fm, n, RMSE, mean residual, RMSE after the shift, both slopes and the slope's SE. The largest difference is 1.2e-14; mean age agrees to 2e-15 relative.
- All 18 free fits give back their saved `rmse` to 1e-6 from their saved parameters and C0.
- All nine series figures and the arable draws figure were opened and checked: axes, legend against the table, ranges.
- On the same job, the experiment test files `test_experiment_figure_paths`, `test_experiment_module_attributes`, `test_experiment_run`, `test_bare_fallow_caching` and `test_pipeline_tables`: 106 passed.

**Wave 1 numbers that changed.** Two did.

- The free fit's "RMSE" in wave 1 is `bare_fallow_rate_fits.csv`'s `rmse`, which is the residual standard error √(SSE/(n − 3)). The RMSE over the same dates is lower: 0.011–0.039, not 0.014–0.041.
- Balesdent's 0.106 is now checked on the 101-site run: lognormal 0.1056, and power law 0.117.

Every other wave 1 number stands.

**Choices made here, not ruled.**

- **Product uncertainty.** The products carry no stated error, so their band is T ×/÷ 2 and Fm ± 0.05. The site band is the site values' range for T, and for Fm the 95% intervals of `bare_fallow_prediction_tests.py`.
- **Pre-bomb measurements.**
  - Rothamsted: Park Grass 1870–1906, the authors' coal-corrected 0.945, at the span's middle year, 1888. The uncorrected 0.799 is kept as a variant.
  - Askov: the B3 fallow plot itself in 1957, for both Askov series. That is one year into the fallow. The 1954 cropped B2 plots are kept as variants.
  - Bad Lauchstädt: a neighbouring cropped plot in 1956.
  - Years are rounded to whole years, since the atmosphere record is annual.
- **Bad Lauchstädt's site Fm** (0.811) was measured in 2005. It is calibrated as if in 2000, as in wave 1 and the existing scripts.
- **Radiocarbon age** = −8033 ln F14C, with F14C = Fm · exp((year − 1950)/8267). It is given only where F14C < 1. A post-bomb age is too young, because it includes bomb carbon.
- **Factor scans** run up to 1,000-fold either way.
- **The 95% region** is item 36's normal ellipse of the draws in (log T, log A).
- **The Balesdent-matched sets** are the Balesdent sites labelled for at most 80 years (the longest fallow) and the fallow dates of at least 8 years (Balesdent's 5% quantile).

### Pooled, per group

"Free fit, same points" is the free fit's curve without its C0. "Gap beyond 2 SE and input range" counts series whose observed slope ± 2 SE misses the whole range the imposed slope takes over the inputs' uncertainty.

Grassland-prior (4 series):

| Model, inputs | RMSE, series equally | RMSE, points equally | After one shift | After one factor | Free fit, same points | Slope shallower | Gap > 2 SE | Gap beyond 2 SE and input range | Median gap |
|---|---|---|---|---|---|---|---|---|---|
| Lognormal, products | 0.123 | 0.119 | 0.038 | 0.048 | 0.026 | 4 of 4 | 2 of 4 | 1 of 4 | -0.046 |
| Lognormal, site data | 0.140 | 0.134 | 0.040 | 0.052 | 0.026 | 4 of 4 | 2 of 4 | 1 of 4 | -0.059 |
| Power law, products | 0.125 | 0.126 | 0.043 | 0.049 | 0.026 | 4 of 4 | 2 of 4 | 1 of 4 | -0.058 |
| Power law, site data | 0.138 | 0.137 | 0.044 | 0.051 | 0.026 | 4 of 4 | 2 of 4 | 2 of 4 | -0.063 |

Arable-prior (5 series):

| Model, inputs | RMSE, series equally | RMSE, points equally | After one shift | After one factor | Free fit, same points | Slope shallower | Gap > 2 SE | Gap beyond 2 SE and input range | Median gap |
|---|---|---|---|---|---|---|---|---|---|
| Lognormal, products | 0.055 | 0.057 | 0.038 | 0.038 | 0.030 | 4 of 5 | 4 of 5 | 2 of 5 | -0.059 |
| Lognormal, site data | 0.080 | 0.082 | 0.039 | 0.040 | 0.030 | 5 of 5 | 3 of 5 | 2 of 5 | -0.059 |
| Power law, products | 0.101 | 0.107 | 0.040 | 0.040 | 0.030 | 4 of 5 | 4 of 5 | 3 of 5 | -0.040 |
| Power law, site data | 0.095 | 0.100 | 0.038 | 0.039 | 0.030 | 4 of 5 | 3 of 5 | 2 of 5 | -0.040 |

All nine:

| Model, inputs | RMSE, series equally | RMSE, points equally | After one shift | After one factor | Free fit, same points | Slope shallower | Gap > 2 SE | Gap beyond 2 SE and input range | Median gap |
|---|---|---|---|---|---|---|---|---|---|
| Lognormal, products | 0.092 | 0.076 | 0.038 | 0.043 | 0.028 | 8 of 9 | 6 of 9 | 3 of 9 | -0.059 |
| Lognormal, site data | 0.111 | 0.097 | 0.039 | 0.045 | 0.028 | 9 of 9 | 5 of 9 | 3 of 9 | -0.059 |
| Power law, products | 0.112 | 0.112 | 0.041 | 0.044 | 0.028 | 8 of 9 | 6 of 9 | 4 of 9 | -0.041 |
| Power law, site data | 0.116 | 0.110 | 0.041 | 0.045 | 0.028 | 8 of 9 | 5 of 9 | 4 of 9 | -0.041 |

Balesdent beside the fallow (lognormal, then power law):

| Model | Set | n | RMSE |
|---|---|---|---|
| Lognormal | Balesdent, all sites | 101 | 0.106 |
| Lognormal | Balesdent, labelled <= 80 years | 79 | 0.103 |
| Lognormal | fallow grassland-prior, products, t >= 8 years | 32 | 0.125 |
| Lognormal | fallow arable-prior, products, t >= 8 years | 97 | 0.053 |
| Lognormal | fallow all nine, products, t >= 8 years | 129 | 0.092 |
| Lognormal | fallow grassland-prior, site data, t >= 8 years | 32 | 0.143 |
| Lognormal | fallow arable-prior, site data, t >= 8 years | 97 | 0.080 |
| Lognormal | fallow all nine, site data, t >= 8 years | 129 | 0.113 |
| Power law | Balesdent, all sites | 101 | 0.117 |
| Power law | Balesdent, labelled <= 80 years | 79 | 0.114 |
| Power law | fallow grassland-prior, products, t >= 8 years | 32 | 0.126 |
| Power law | fallow arable-prior, products, t >= 8 years | 97 | 0.099 |
| Power law | fallow all nine, products, t >= 8 years | 129 | 0.112 |
| Power law | fallow grassland-prior, site data, t >= 8 years | 32 | 0.140 |
| Power law | fallow arable-prior, site data, t >= 8 years | 97 | 0.093 |
| Power law | fallow all nine, site data, t >= 8 years | 129 | 0.116 |

### Per series

RMSE of C(t)/C(0) with imposed T and Fm, and the free fit's RMSE over all its dates:

| Series | Dates | Lognormal, products | Lognormal, site | Power law, products | Power law, site | Free fit (LN / PL) |
|---|---|---|---|---|---|---|
| Rothamsted | 8 | 0.163 | 0.210 | 0.124 | 0.169 | 0.028 / 0.028 |
| Versailles | 8 | 0.150 | = products | 0.112 | = products | 0.015 / 0.015 |
| Grignon | 10 | 0.066 | = products | 0.124 | = products | 0.012 / 0.011 |
| Fagnières | 10 | 0.085 | = products | 0.140 | = products | 0.035 / 0.035 |

| Series | Dates | Lognormal, products | Lognormal, site | Power law, products | Power law, site | Free fit (LN / PL) |
|---|---|---|---|---|---|---|
| Ultuna | 23 | 0.043 | 0.136 | 0.079 | 0.111 | 0.021 / 0.021 |
| Askov B3 | 29 | 0.067 | 0.068 | 0.125 | 0.126 | 0.023 / 0.023 |
| Askov B4 | 28 | 0.057 | 0.057 | 0.114 | 0.115 | 0.023 / 0.023 |
| Bad Lauchstädt | 29 | 0.060 | 0.063 | 0.111 | 0.041 | 0.039 / 0.039 |
| Colmar | 8 | 0.042 | 0.046 | 0.058 | 0.049 | 0.026 / 0.026 |

Mean residual (data minus imposed curve, products) and the RMSE after removing it:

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

Slopes against log10(years), products. The observed slope is OLS; the weighted one uses 1/SE² where every date reports a spread. The range is the imposed slope's over the inputs' uncertainty, a 3 × 3 grid in which every point calibrated.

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

Slopes with site data, where they differ from the products:

| Series | Lognormal (range) | Power law (range) |
|---|---|---|
| Rothamsted | -0.25 (-0.28 to -0.22) | -0.25 (-0.28 to -0.23) |
| Versailles | = products | = products |
| Grignon | = products | = products |
| Fagnières | = products | = products |

| Series | Lognormal (range) | Power law (range) |
|---|---|---|
| Ultuna | -0.23 (-0.28 to -0.19) | -0.25 (-0.28 to -0.22) |
| Askov B3 | -0.20 (-0.23 to -0.19) | -0.22 (-0.23 to -0.21) |
| Askov B4 | -0.20 (-0.23 to -0.19) | -0.22 (-0.23 to -0.21) |
| Bad Lauchstädt | -0.10 (-0.11 to -0.09) | -0.14 (-0.15 to -0.13) |
| Colmar | -0.22 (-0.27 to -0.19) | -0.24 (-0.27 to -0.22) |

### Where the measured inputs sit (item 3)

Each cell gives the free fit's T over the imposed T, the free fit's mean age A over the imposed A, and whether the imposed (T, A) lies inside the free fit's 95% posterior region ("in" or "out"). The (T, Fm) test gives the same answer in every case (`posterior.csv`).

| Series | Lognormal: free T ÷ imposed, free A ÷ imposed, 95% region | Power law: same |
|---|---|---|
| Rothamsted | 0.28 / 0.36 / out | 0.63 / 0.21 / out |
| Rothamsted, site | 0.18 / 0.29 / out | 0.4 / 0.15 / out |
| Versailles | 2.2 / 0.06 / out | 2.4 / 0.093 / out |
| Grignon | 5.2 / 0.18 / out | 5.9 / 0.3 / out |
| Fagnières | 5.1 / 0.25 / in | 5.8 / 0.43 / out |

| Series | Lognormal: free T ÷ imposed, free A ÷ imposed, 95% region | Power law: same |
|---|---|---|
| Ultuna | 7.1 / 0.028 / out | 7.4 / 0.071 / out |
| Ultuna, site | 0.73 / 0.1 / out | 0.76 / 0.11 / out |
| Askov B3 | 7.7 / 0.026 / out | 7.5 / 0.069 / out |
| Askov B3, site | 7.7 / 0.026 / out | 7.5 / 0.07 / out |
| Askov B4 | 5.6 / 0.047 / out | 5.7 / 0.098 / out |
| Askov B4, site | 5.6 / 0.048 / out | 5.7 / 0.099 / out |
| Bad Lauchstädt | 0.14 / 1.3e+02 / in | 1.6 / 2.2e+02 / out |
| Bad Lauchstädt, site | 0.043 / 40 / in | 0.49 / 66 / in |
| Colmar | 2.8 / 0.057 / in | 2.9 / 0.11 / in |
| Colmar, site | 2.4 / 0.062 / in | 2.5 / 0.11 / in |

The factor that moves T (A held) or A (T held) so that the imposed curve fits the data best, and the RMSE it then reaches. "≥" marks a factor at the 1,000-fold search bound: there A barely changes the curve.

| Series | Lognormal: best T factor, A held (RMSE); best A factor, T held (RMSE) | Power law: same |
|---|---|---|
| Rothamsted | T × 0.12 (0.033); A × 0.1 (0.041) | T × 0.19 (0.050); A × 0.14 (0.035) |
| Rothamsted, site | T × 0.059 (0.034); A × 0.053 (0.055) | T × 0.094 (0.055); A × 0.076 (0.051) |
| Versailles | T × 0.15 (0.051); A × 0.13 (0.027) | T × 0.24 (0.072); A × 0.18 (0.039) |
| Grignon | T × 2.3 (0.023); A × 4 (0.031) | T × 4.3 (0.021); A × 2e+02 (0.053) |
| Fagnières | T × 2.7 (0.039); A × 5.2 (0.044) | T × 4.9 (0.038); A × 3.2e+02 (0.058) |

| Series | Lognormal: best T factor, A held (RMSE); best A factor, T held (RMSE) | Power law: same |
|---|---|---|
| Ultuna | T × 0.79 (0.039); A × 0.67 (0.038) | T × 2.6 (0.042); A × 7.9 (0.053) |
| Ultuna, site | T × 0.2 (0.033); A × 0.061 (0.024) | T × 0.32 (0.038); A × 0.078 (0.024) |
| Askov B3 | T × 2.3 (0.039); A × 4.3 (0.044) | T × 4.3 (0.037); A × ≥1e+03 (0.059) |
| Askov B3, site | T × 2.3 (0.039); A × 4.4 (0.044) | T × 4.3 (0.037); A × ≥1e+03 (0.059) |
| Askov B4 | T × 1.8 (0.039); A × 2.7 (0.043) | T × 3.7 (0.037); A × 2.7e+02 (0.058) |
| Askov B4, site | T × 1.8 (0.039); A × 2.7 (0.043) | T × 3.7 (0.037); A × 2.7e+02 (0.058) |
| Bad Lauchstädt | T × 2 (0.042); A × 4.9 (0.040) | T × 3.6 (0.042); A × ≥1e+03 (0.043) |
| Bad Lauchstädt, site | T × 0.36 (0.041); A × 0.1 (0.043) | T × 0.92 (0.041); A × 0.87 (0.041) |
| Colmar | T × 0.75 (0.037); A × 0.55 (0.035) | T × 1.7 (0.036); A × 5.9 (0.044) |
| Colmar, site | T × 0.67 (0.037); A × 0.45 (0.034) | T × 1.5 (0.036); A × 3.3 (0.042) |

### Radiocarbon age beside mean age (item 4) and the pre-bomb side test

| Series | Fm source | Fm (year) | Radiocarbon age | Imposed mean age, LN / PL | Free fit mean age, LN / PL |
|---|---|---|---|---|---|
| Rothamsted | products | 1.002 (2000) | undefined (Fm ≥ 1) | 1,932 / 978 | 704 / 204 |
| Rothamsted | site | 0.977 (2000) | 138 (post-bomb) | 2,443 / 1,321 | 704 / 204 |
| Rothamsted | pre-bomb | 0.945 (1888) | 515 | 792 / 522 | 704 / 204 |
| Versailles | products | 0.988 (2000) | 45.5 (post-bomb) | 2,806 / 1,229 | 168 / 115 |
| Grignon | products | 1.011 (2000) | undefined (Fm ≥ 1) | 2,168 / 901 | 394 / 267 |
| Fagnières | products | 0.994 (2000) | 0.937 (post-bomb) | 2,802 / 1,157 | 698 / 502 |

| Series | Fm source | Fm (year) | Radiocarbon age | Imposed mean age, LN / PL | Free fit mean age, LN / PL |
|---|---|---|---|---|---|
| Ultuna | products | 0.924 (2000) | 587 (post-bomb) | 10,206 / 3,017 | 284 / 214 |
| Ultuna | site | 0.924 (2000) | 587 (post-bomb) | 2,717 / 1,858 | 284 / 214 |
| Askov B3 | products | 0.988 (2000) | 47.2 (post-bomb) | 3,066 / 1,253 | 78.5 / 86.3 |
| Askov B3 | site | 0.989 (2000) | 40.3 (post-bomb) | 3,017 / 1,237 | 78.5 / 86.3 |
| Askov B3 | pre-bomb | 0.918 (1957) | 682 | 1,625 / 814 | 78.5 / 86.3 |
| Askov B4 | products | 0.988 (2000) | 47.2 (post-bomb) | 3,197 / 1,262 | 151 / 123 |
| Askov B4 | site | 0.989 (2000) | 40.3 (post-bomb) | 3,145 / 1,247 | 151 / 123 |
| Askov B4 | pre-bomb | 0.918 (1957) | 682 | 1,665 / 816 | 151 / 123 |
| Bad Lauchstädt | products | 0.941 (2000) | 443 (post-bomb) | 5,099 / 2,184 | 666,041 / 475,876 |
| Bad Lauchstädt | site | 0.811 (2000) | 1,629 (post-bomb) | 16,470 / 7,256 | 666,041 / 475,876 |
| Bad Lauchstädt | pre-bomb | 0.719 (1956) | 2,650 | 74,328 / 15,286 | 666,041 / 475,876 |
| Colmar | products | 0.999 (2000) | undefined (Fm ≥ 1) | 2,523 / 1,072 | 145 / 116 |
| Colmar | site | 0.999 (2000) | undefined (Fm ≥ 1) | 2,352 / 1,059 | 145 / 116 |

Imposing the pre-bomb radiocarbon instead of Fm in 2000 (products T):

| Series | Model | Pre-bomb Fm (year) | RMSE (with 2000 Fm) | Imposed slope (with 2000 Fm) | Observed slope |
|---|---|---|---|---|---|
| Rothamsted | Lognormal | 0.945 (1888) | 0.112 (0.163) | -0.32 (-0.27) | -0.34 |
| Rothamsted | Power law | 0.945 (1888) | 0.096 (0.124) | -0.29 (-0.26) | -0.34 |
| Askov B3 | Lognormal | 0.918 (1957) | 0.089 (0.067) | -0.23 (-0.20) | -0.23 |
| Askov B3 | Power law | 0.918 (1957) | 0.137 (0.125) | -0.24 (-0.22) | -0.23 |
| Askov B4 | Lognormal | 0.918 (1957) | 0.078 (0.057) | -0.23 (-0.20) | -0.26 |
| Askov B4 | Power law | 0.918 (1957) | 0.127 (0.114) | -0.24 (-0.22) | -0.26 |
| Bad Lauchstädt | Lognormal | 0.719 (1956) | 0.047 (0.060) | -0.11 (-0.17) | -0.12 |
| Bad Lauchstädt | Power law | 0.719 (1956) | 0.078 (0.111) | -0.17 (-0.20) | -0.12 |

### Dan's three claims, per group

**1. The error is about 0.1, like Balesdent's.**

- **Grassland-prior: holds, and is a little larger.** It is 0.12–0.14 for both models and both inputs, against Balesdent's 0.106 (lognormal) and 0.117 (power law), and 0.125–0.143 on dates of 8 years or more.
- **Arable-prior: holds for the power law, not for the lognormal.** The power law gives 0.095–0.101. The lognormal gives 0.055 with products and 0.080 with site data.
- **All nine: holds.** The RMSE is 0.09–0.12.

**2. The log-time slope is well captured.**

- **Grassland-prior: partly.** The imposed slope is shallower at all four series, by a median 0.05–0.06 per decade. The gap is beyond 2 SE at two of them, Rothamsted and Versailles. Allowing for the inputs' uncertainty too, only Versailles misses (and Rothamsted with the site data's power law).
- **Arable-prior: less.** The imposed slope is shallower at 4–5 of 5, beyond 2 SE at 3–4. It misses even with the inputs' uncertainty at Ultuna and Colmar, and with the products' power law at Bad Lauchstädt, whose imposed slope is the steeper one.
- **All nine: partly.** The imposed slope is shallower at 8–9 of 9 and beyond 2 SE at 5–6. With the inputs' uncertainty, 3–4 of 9 still miss.

**3. So the error is mostly in the level, and in how well A and T apply.**

- **Grassland-prior: mostly holds.**
  - One shift takes the RMSE from 0.12–0.14 to 0.038–0.044, against the free fits' 0.026 on the same points.
  - The level errors split. Rothamsted and Versailles keep 0.09–0.16 less carbon than imposed; Grignon and Fagnières keep 0.06–0.14 more.
  - The measured inputs do not fit the decline. The imposed (T, A) is outside the free fit's 95% region at all four series for the power law, and at three for the lognormal (Fagnières is inside).
  - The free fits' mean age is 0.06–0.43 of the imposed one. Their T is 0.2–0.6 of it at Rothamsted and 2–6 times it elsewhere.
- **Arable-prior: partly.**
  - With the lognormal and products, the level error is small (0.055 → 0.038), and most of what is left is the slope.
  - With the power law, the level is most of the error (0.10 → 0.04). With products, all five series keep more carbon than imposed.
  - The imposed (T, A) is outside the 95% region at Ultuna and both Askov plots, for both models and both inputs. It is inside at Colmar, and mostly at Bad Lauchstädt, whose free fits constrain little.
  - Leaving Bad Lauchstädt aside, the free fits' mean age is 0.03–0.11 of the imposed one, and their T is about 3–8 times it with products.
- **All nine: mostly.** One shift takes the RMSE from 0.09–0.12 to 0.038–0.041; the free fits reach 0.028.

**What makes the inputs not apply, as far as wave 2 shows.**

- The radiocarbon in 2000 imposes mean ages of 900–16,500 years, 2 to 40 times the free fits' wherever the decline constrains them.
- The pre-bomb radiocarbon, older and free of bomb carbon, changes that most at Rothamsted. It imposes mean ages of 515–790 years there, beside a radiocarbon age of 515 and free-fit mean ages of 200–700. The slope comes to −0.29 to −0.32 against −0.34 observed, and the RMSE falls from 0.12–0.16 to 0.10–0.11.
- At Askov the pre-bomb radiocarbon brings the slope to the observed one (B3: −0.23 against −0.23), but it moves the level further off.
- At Bad Lauchstädt the lognormal improves (0.060 → 0.047).
- So radiocarbon age and model mean age are close where both are defined: 1–1.5 times at Rothamsted, 1.2–2.4 at Askov. At Bad Lauchstädt they are 6–28 times apart (products T).

**Not computed.**

- The imposed RMSE's own uncertainty band. Only the slope's was propagated.
- The weighted slope where some date reports no spread: Fagnières, Ultuna, Bad Lauchstädt and Colmar.
- The posterior test for the pre-bomb inputs.

## Waves

**Wave 2: done** (above). Its exit check passed.

**Wave 3: what goes to Dan.** Lead and Yinon decide its form and whether to send it. Exit check: Yinon approves the text and figures.

## Open questions

Wave 1's questions are settled by the rulings above. Left for Lead or Yinon:

- **Pre-bomb radiocarbon at Rothamsted.** It brings both slope and level closer, and its radiocarbon age sits near the fitted mean ages. Should Dan see it as evidence that the post-bomb Fm is the input that does not apply?
- **The headline for Dan.** Show him the split by prior use, where grassland misses by 0.12–0.14 and arable by 0.06–0.10, or the all-nine pool?
