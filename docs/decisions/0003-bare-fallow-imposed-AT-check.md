# 0003: Bare-fallow errors with imposed turnover and radiocarbon (Dan's check)

Date: 2026-12-17. Branch: `yinonbaron/bare-fallow-imposed-AT-check`, from `bb5b2a6` (`yinonbaron/Bare-fallow-grassland-fit-figures`). Item 45. Wave 1 only: this note, and a first pass of the numbers from outputs that already exist.

## Goal

Yinon, 2026-12-17: "Please accomplish this requested analysis", quoting Dan:

> I haven't tried to evaluate it carefully, but I have the impression that the systematic errors made by imposing the measured values of A and T are not so different than what we saw with the reverse process using the Balesdent dataset, ie an rmse of about 0.1 with respect to the stock fraction. That would seem to suggest that the main, or one of the main, sources of error lie in the applicability of Ar and T to the problem(s)---because, otherwise, the logarithmic trend is well captured, including its slope.

Dan's three claims, to test:

1. With imposed A and T, the RMSE of the stock fraction C(t)/C(0) at the bare fallows is about 0.1, like the 101-site Balesdent check (bulk RMSE 0.106 in Avi's Figure 3, panel A; 0.131 for 635 layers; numbers from the item's brief, not re-checked here).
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

The free fit's RMSE is from `bare_fallow_rate_fits.csv`: it fits C0 and includes year zero (one more point than the columns before it). Fitted to the same points as the imposed curves and anchored at 1, the free fits give 0.013–0.041 (lognormal) and 0.013–0.040 (FL).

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

## Planned waves

**Wave 2: the full check** (to be agreed with Yinon before it starts). Proposed, each per site and model, products and site data:

1. RMSE of C(t)/C(0) with imposed T and Fm; of the best free fit on the same points; after fitting only a level to the imposed curve (an additive shift, and a multiplicative C0 as the free fits use). Pooled RMSE beside Balesdent's 0.106, also at the times Balesdent's sites span, since both measure cdfA(t).
2. Observed log-time slope with its uncertainty, OLS and weighted by the measured stock errors where given; the imposed slope with the range the T and Fm uncertainty gives (site ranges; a stated factor for the products); the free fits' slopes.
3. How far T or Fm (and with it A) must move, as a factor, for the imposed curve to match the free fit; whether the measured (T, A) lies inside the free fit's 95% posterior region: item 36's draws for the four grassland sites (`/home/yinonmb/projects/item36_grassland_fits/repo/results/experimental/bare_fallow_grassland_ensemble.csv`), new draws for the five arable series (the same script, run on oort).
4. At each site, the radiocarbon age A_r (from Fm, and from the pre-bomb measurements where there are any) beside the model's mean age A.

Exit check: every number in the tables above reproduced by the wave 2 code from the run's tables (this note's script as the reference); the free fits reproduce their saved RMSE; a figure per site of data, imposed curves and free fits, inspected; the answers to the three claims restated with their numbers.

**Wave 3: what goes to Dan** (Lead and Yinon decide its form and whether to send). Exit check: Yinon approves the text and figures.

## Open questions for Lead or Yinon

- **What is "A".** The code imposes Fm in 2000 and derives A. Should wave 2 also impose a radiocarbon age, or the pre-bomb Fm where measured? Post-bomb Fm near 1 gives a radiocarbon age near zero, so "A_r" is not defined there.
- **Which T.** Products T (today's total NPP, no harvest removed) is 8–19 years everywhere; site T differs by up to tenfold (Ultuna 89). Which should be the headline: products, site data, or both?
- **Which sites and weights.** Keep Bad Lauchstädt (`bare_fallow_age_turnover.py` drops it)? Count the two Askov treatments as two series? Weight series equally or points equally, and which matches how Balesdent's 0.106 was pooled (one point per site)?
- **The level.** The imposed curve is anchored at the first measurement. Is fitting C0 to it fair, or does it hide part of what Dan calls the level error?
- **Arable draws.** Item 3 needs posterior draws for the five arable series, a new run on oort (item 36's took 2,000 draws per site and model).
