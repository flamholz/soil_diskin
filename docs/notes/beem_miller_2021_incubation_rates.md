# Beem-Miller et al. (2021): incubation rates and SCAR sample collection

Checked 24 September 2026. Numerical rates below were calculated from the authors' archived data, not read from a plotted curve.

## Experimental context

The relevant controls were never air-dried. They were sieved to <2 mm, refrigerated at 4°C, adjusted from field moisture to 60% water-holding capacity, and incubated at 20°C. Experiment 1 controls were collected/incubated in 2011; Experiment 2 controls were freshly collected in 2019. A roughly four-day first enclosure was followed by flushing and a second enclosure. Nominal soil masses were 45–75 g and 20 g, respectively, expressed as air-dry equivalents. These are processed topsoil samples, not intact cores. [Paper, sections 2.1–2.2](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2020JG006119)

## Source data and calculation

The reproducible source is [the authors' v2.0 dataset/code archive, DOI 10.5281/zenodo.4959705](https://doi.org/10.5281/zenodo.4959705), GitHub release commit `e83ef200622610df21813e4ef3703c41a6ae95b2`. Relevant files inside that archive:

- `data/derived/arc-storage-t1-flux/arc-inc_xplr_arc-storage-t1-flux_2020-07-03.csv`: 2011 control CO₂ masses, times, and corrected dry-soil masses; retain `Experiment == "arc"`.
- `data/derived/fresh-2019-flux/fresh-2019-flux_2020-04-24.csv`: 2019 field-moist control CO₂ masses and times.
- `data/derived/air-dry-2019-whc/air-dry-2019-whc_2020-07-03.csv`: 2019 corrected dry masses; retain `Treatment == "control"`.
- `data/external/exploratories_ischoening_soilcn_2011/170407_CN_concentrations_Exploratories_EP_Plots_2011.csv`: organic-C concentrations.
- `src/arc-inc_ms-code_2021-06-15.Rmd`: the authors' transformations and figure calculation.

Their rate calculation divides accumulated CO₂–C by elapsed enclosure time. These are **interval-average rates**, not instantaneous slopes. I used the same conversion, with a dry-soil denominator:

\[
r\,[\mu\mathrm{g\ C\ g^{-1}_{soil}\ d^{-1}}]
=\frac{m_{CO_2}\,[\mathrm{mg}]\,(12/44)\,1000}
{M_{soil}\,[\mathrm{g}]\,\Delta t\,[\mathrm{d}]}.
\]

For 2011 I used the fourth/final second-enclosure measurement, approximately 14 days after flushing. For 2019 I used `Period == "inc"`, `timepoint_cmtv == 7`, which is 7.02 days after flushing and 11.02 days after initial moisture adjustment, averaging the two laboratory replicates at each site. Thus the two years have different averaging windows and are not a controlled year-to-year comparison. [Archived data and analysis](https://doi.org/10.5281/zenodo.4959705)

## Rates and the time needed for 2 mg C

Collection times below are **calculated planning estimates** assuming the indicated rate remains constant and 100% of the produced carbon is recovered. They are not observed SCAR sampling durations. At recovery fraction η, divide each time by η. The formula is `t_days = 2000 / (r × M_soil_g × η)`.

| Controls and averaging window | Sites | Observed rate range, µg CO₂–C g⁻¹ dry soil d⁻¹ | Calculated days for 20 g soil | Calculated days for 100 g soil |
|---|---:|---:|---:|---:|
| 2011 forest, second enclosure ≈14 d | 6 | 1.39–9.11 | 11.0–71.9 | 2.20–14.4 |
| 2011 grassland, second enclosure ≈14 d | 6 | 12.21–33.17 | 3.01–8.19 | 0.60–1.64 |
| 2019 forest, day 4–11.02 | 3 | 10.27–28.28 | 3.54–9.74 | 0.71–1.95 |
| 2019 grassland, day 4–11.02 | 3 | 37.42–40.61 | 2.46–2.67 | 0.49–0.53 |

Rates, site ranges, and calculations: [authors' archived data](https://doi.org/10.5281/zenodo.4959705). For a slow sample, projecting a two-week mean over 72 days is particularly uncertain. Increasing soil mass is a practical way to shorten collection, subject to appropriate chamber volume, aeration, and gas recovery.

The early 2019 first-enclosure means over 3.96 days were 13.91–43.55 µg C g⁻¹ d⁻¹ for forest and 52.73–58.18 for grassland. The later averages in the table were lower. Consequently, a single constant rate should not be assumed throughout an incubation. These controls had moisture adjusted even though they were never air-dried. [Archived data](https://doi.org/10.5281/zenodo.4959705)

| Dataset group | Actual corrected dry mass per jar, g | Organic C, g kg⁻¹ dry soil |
|---|---:|---:|
| 2011 forest | 63.70–73.13 | 16.44–31.32 |
| 2011 grassland | 45.22–56.14 | 21.30–43.74 |
| 2019 forest | 20.11–20.41 | 23.33–24.25* |
| 2019 grassland | 19.94–20.13 | 39.97–43.74* |

*The authors' code reuses the 2011 site C concentrations for 2019 normalization; these are not independently measured 2019 concentrations in that analysis. The dry-soil-based rates above do not depend on this reuse. For reference, the 2019 second-enclosure rates normalized using those C concentrations are 0.439–1.212 mg CO₂–C g⁻¹ soil C d⁻¹ for forest and 0.928–0.947 for grassland. [Archived data and code](https://doi.org/10.5281/zenodo.4959705)

## Implications for an incubation model

The paper found drying/rewetting-induced radiocarbon shifts that persisted beyond the initial pulse; omitting that pulse did not remove the treatment bias. Therefore, sample handling may change source accessibility as well as stop new carbon inputs. [Paper, discussion/conclusions](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2020JG006119)

First-versus-second enclosure Δ¹⁴C differences were generally nonsignificant. The exception was 2019 grassland controls: +10.4‰ in the second enclosure (95% CI 6.0–14.8‰). The pooled difference, excluding one forest outlier, was 2.0‰ (95% CI −1.0–5.0‰), against AMS precision of 1.7–2.7‰. [Paper, section 3.2](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2020JG006119)

**Modeling inference:** an initially steady soil followed by zero input is a useful null model. It does not, by itself, establish that the field decomposition-rate distribution remains unchanged at laboratory temperature/moisture or after coring/sieving. A shared laboratory rate multiplier is a testable simplification; pool-specific accessibility changes could require more. Joint flux and radiocarbon can test the null, especially with several collection intervals, but cannot guarantee unique parameters merely because both observables exist.

Match a pooled gas sample to the flux-weighted radiocarbon prediction over its entire collection interval, not the prediction at the midpoint. Use measured carbon yield/recovery to design those intervals. Rates above demonstrate that temporal resolution can range from less than a day to weeks, depending on soil mass and activity, even before instrument integration time is considered.

## Minimal reproduction of the 2011 rate and sampling-time ranges

Download the [archived release ZIP](https://zenodo.org/api/records/4959705/files/jb388/arc-inc-v2.0.zip/content) to `/tmp/beem_miller_arc_inc_v2.zip`, then run this standard-library Python snippet. It reads the ZIP directly; no published code is executed. It reproduces the first two rows of the collection table. The `100/r` and `20/r` expressions are the full `2000/(r × M)` formula for 20 g and 100 g, respectively.

```python
import csv
import io
import zipfile

with zipfile.ZipFile('/tmp/beem_miller_arc_inc_v2.zip') as archive:
    suffix = ('data/derived/arc-storage-t1-flux/'
              'arc-inc_xplr_arc-storage-t1-flux_2020-07-03.csv')
    name = next(n for n in archive.namelist() if n.endswith(suffix))
    rows = list(csv.DictReader(io.StringIO(archive.read(name).decode())))

for ecosystem, marker in [('forest', 'W'), ('grassland', 'G')]:
    rates = []
    for row in rows:
        if row['Experiment'] != 'arc' or row['ID'][2] != marker:
            continue
        rate = (float(row['inc_mgCO2_jar_4']) * (12 / 44) * 1000
                / float(row['dry_soil_wt_corrected_g'])
                / float(row['inc_time_d_4']))
        rates.append(rate)
    print(ecosystem, 'n =', len(rates),
          'rate range =', (min(rates), max(rates)),
          '20 g days =', (100 / max(rates), 100 / min(rates)),
          '100 g days =', (20 / max(rates), 20 / min(rates)))
```
