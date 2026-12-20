# 0004: Error maps over scaled radiocarbon age and turnover, bare fallows (Dan's scan)

Date: 2026-12-18 (caps raised and reviewed 2026-12-19). Branch: `yinonbaron/bare-fallow-imposed-AT-check`, after `4a9acfa`. Item 62. Follows note 0003 (the imposed check).

## Goal

Yinon, 2026-12-18: "Can you please do this analysis:", quoting Dan:

> I'd still suggest systematically modifying the observed Ar (Fm) and T by some multiplicative or additive factor, and plotting the rmse as a function of both, pretty much as we did with Balesdent. That'd give some indication of whether a) our models are correct but A and T are wrong; or b) vice versa. Recall that when we did this with Balesdent's dataset things basically looked ok: T may have been a bit too small, but Ar was basically correct. That may not be the case with the fallow dataset.

## The Balesdent scan, and what is mirrored

The Balesdent scan is `notebooks/experimental/ar_turnover_scaling.py` (last changed in `a4a20ae`; its outputs are in `figures/experimental/ar_turnover_scaling/`, committed in `c62e803`). The same files are in Yinon's worktree `yinon-local-edits-20260629` and in the 101-site re-run on oort (`soil_diskin_rerun_101_20261216/repo`, `9074e74`): the script and `summary.csv` are byte-identical in all three.

- **What it scales.** T × c_T, and the radiocarbon age A_r = −ln(Fm)/λ × c_Ar, so Fm becomes Fm^c_Ar (`scaled_fraction_modern`, reference Fm 1). This is the default convention, the one in `rmse_surface.png`. Variants kept beside it are positive ages only and distance from a bomb peak.
- **Grid.** c_T and c_Ar each on 10^−1 to 10^1, 81 log-spaced values (0.025 decades apart).
- **Models.** Lognormal and the power law with α = 1 (FL), each refitted to (c_T T, Fm^c_Ar) at the historical atmosphere, keeping the broadest exact match.
- **Error and pooling.** The RMSE of f_new at each record's labelling duration, with every record weighted equally. The bulk map is grey where any record has no match.
- **Figure.** log10 c_T across and log10 c_Ar up; viridis, reversed. A white circle marks the data, a star the minimum, and a contour 5% above the minimum.
- **Its result** (bulk, 99 records):
  - Lognormal: minimum at T × 0.71, A_r × 0.75, RMSE 0.101 against 0.106 unscaled, a 4% drop.
  - FL: minimum at T × 2.5, A_r × 0.47, RMSE 0.106 against 0.116, a 9% drop.
  - Depth-resolved (635 layers): lognormal (0.89, 1.0), 0.131; FL (2.7, 0.89), 0.138.

Mirrored on the fallows (`notebooks/experimental/bare_fallow_ar_turnover_scan.py`):

- The same convention (Fm^c_Ar) and the same step, 0.025 decades.
- The grid is widened to 10^−2 to 10^2 (161 × 161), because on the Balesdent range most fallow minima sat on its edge (run `j_6opevp`, below). The maps outline the Balesdent range with a dotted square.
- Each model is calibrated with the imposed check's `calibrate()`: Fm in 2000, the same calibrations, the broadest exact match. Each cell is scored as the check scores its one curve, by the RMSE of C(t)/C(0) = 1 − cdfA(t) at the sampling dates after year zero. So at (1, 1) every RMSE is the check's own.
- Pooled maps weight every sampling date equally, as the Balesdent scan weights every record (`rmse_points`). Series weighted equally is saved beside it (`rmse_series`). A pooled cell is blank where any series of the group is blank.

One difference: the scan's calibration caps on the width of the age distribution are its own (σ ≤ 20, power-law width past float range; "The caps raised" below), where the Balesdent scan's lognormal goes to σ = 14 and the check's to σ = 5. The check and every other analysis keep the packages' caps.

**A here is A_r, not the mean age.** As in the Balesdent scan, the scaled age is the radiocarbon age A_r = −8267 ln Fm. The check's `factors.csv` (note 0003) instead moved the models' mean age A, one factor at a time.

## Design (Lead's defaults, where the Balesdent scan does not settle them)

- Two sources: the indirect NPP and radiocarbon estimates (the base set, all nine series) and the site data. The site data are the site's values where it has any, and indirect NPP and radiocarbon estimates elsewhere (Versailles, Grignon and Fagnières copy the grid of the indirect NPP and radiocarbon estimates).
- Maps:
  - Pooled: grassland-prior (4 series), arable-prior (5) and all nine, for both models. One figure per source.
  - Per series: one map per series and model, on the factors of the indirect NPP and radiocarbon estimates. On each, the free fit's best (T, Fm) as a cross, with the check's 95% ellipse of its draws in (log10 T, Fm) dotted, and the site-data (T, Fm) as a red diamond.
- Coordinates of a point: c_T = T/T_measured and c_Ar = ln Fm / ln Fm_measured. When the two Fm lie on opposite sides of 1, no positive c_Ar reaches the point. It is then drawn as a triangle on the bottom edge, since c_Ar → 0 takes Fm to 1 and the point lies beyond. Any other point off the map is a triangle on the nearest edge.
- Marks on every map:
  - (1, 1), the measured values;
  - the minimum (star);
  - the contour 5% above the minimum (Balesdent's);
  - a pink dashed contour at the free fit's RMSE, its curve reset to 1 at the same dates (the check's `free_rmse_anchored`), pooled over the dates as the map is. It appears only where some cell falls below it.
- One colour scale per figure. It is logarithmic where the RMSE spans more than tenfold (the per-series figures) and linear otherwise (the pooled ones).
- **Blank cells (the caption's rule).** A cell is grey where the calibration finds no exact match to (c_T T, Fm^c_Ar), meaning any status other than `calibrated`. Since the caps were raised ("The caps raised" below), that happens only where the Fm lies above the highest Fm any of the model's age distributions holds at that T: no steady state gives that T and Fm. On pooled maps, a cell is grey where any series is. (Before, grey also covered the lognormal's σ > 5 or mean log rate > 10, and the power law's width ln(t_max/t_min) > 600.)

## Runs (oort)

The runs are in `/home/yinonmb/projects/item45_wave2/repo`, with the 101-site run's `.venv`. Code arrives as git bundles (`s1`–`s3.bundle`). `PROVENANCE.txt` beside the repo records each run.

- **`j_iptpge`** (bc99821), timing run: `--only Rothamsted --n-jobs 12`. It took 41 s for 4 × 6,561 cells, so about 5 minutes for the Balesdent grid and about 20 for the widened one, both under the 2-hour stop.
- **`j_6opevp`** (bc99821): the full scan on the Balesdent grid (10^±1), 5.4 min. Its outputs were copied to `../scan62_round0/`. Minima sat on that grid's edge:
  - for each model, at 7 of 9 series: at c_Ar = 0.1 at six of them, and at Rothamsted on c_Ar = 10;
  - at 3 of 6 pooled maps with indirect NPP and radiocarbon estimates, and at 6 of 6 with site data.
- **`j_ycbetr`** (640e0ff), the result: the widened grid (10^±2), 32.5 min on 12 cores. The command was `bash ../run_scan.sh`, which runs:
  - `python -m notebooks.experimental.bare_fallow_ar_turnover_scan --n-jobs 12`;
  - ruff on the script and its test;
  - `pytest tests/test_bare_fallow_ar_turnover_scan.py` (2 passed);
  - `../compare_round9.py ../wave2_round11`.
- **`j_y35w3c`** (ab02ad8): `--figures-only` after the marks were fixed (the star on top of the free fit's cross, and the blank rule in the legend). All three scan CSVs came back byte-identical.

- **`j_ks9o5d`** (a5e386a; the commit that lands differs from it only in this note), the final check:
  - ruff, clean;
  - `--figures-only`: the three CSVs byte-identical and the four PNGs pixel-identical to the run before;
  - pytest of this scan's test, `test_experiment_module_attributes` (it reads the new script's imports) and the check's reference and regime tests: 24 passed.

Outputs:

- `results/experimental/bare_fallow_ar_turnover_scan_{grid,pooled,summary}.csv`;
- `figures/experimental/bare_fallow_ar_turnover_scan_{pooled_products,pooled_site_data,series_lognormal,series_powerlaw}.{png,svg}`.

Inputs are the check's saved tables in the same folder (last written by job `j_hwuh71`, byte-identical since) and the 101-site run's bare-fallow tables, as in note 0003.

**The check's outputs, compared.** Its seven CSVs were copied to `wave2_round11/` before the runs, with its 17 PNGs. After `j_6opevp` and after `j_ycbetr`, all seven CSVs were byte-identical and all 17 PNGs pixel-identical. The files are named under "Files compared" below; the SVGs were not compared.

**Tests.** `tests/test_bare_fallow_ar_turnover_scan.py`:

- The saved (1, 1) cell of all 36 series, model and source rows has the check's T and Fm exactly, and its RMSE to 1e-12. The test reads both saved tables, so it runs where they are, and skips elsewhere.
- Pooling: dates weighted equally (2 and 6 dates, so series-equal pooling would differ), series equally beside it, and a blank cell when one series is blank.

## Result

Each cell below gives the RMSE of C(t)/C(0), "×a, ×b" for c_T and c_Ar, and "edge" for a minimum on the widened grid's edge.

### Pooled (dates weighted equally)

| Group | Model | Source | RMSE at (1, 1) | Minimum at | RMSE there | Free fit (reset to 1) |
|---|---|---|---|---|---|---|
| all nine | lognormal | indirect NPP and radiocarbon estimates | 0.076 | ×1.5, ×0.71 | 0.074 | 0.030 |
| all nine | power law | indirect NPP and radiocarbon estimates | 0.112 | ×2.8, ×0.94 | 0.077 | 0.030 |
| grassland-prior | lognormal | indirect NPP and radiocarbon estimates | 0.119 | ×0.60, ×0.01 (edge) | 0.113 | 0.026 |
| grassland-prior | power law | indirect NPP and radiocarbon estimates | 0.126 | ×1.5, ×0.01 (edge) | 0.121 | 0.026 |
| arable-prior | lognormal | indirect NPP and radiocarbon estimates | 0.057 | ×2.8, ×0.056 | 0.043 | 0.031 |
| arable-prior | power law | indirect NPP and radiocarbon estimates | 0.107 | ×4.0, ×0.040 | 0.042 | 0.031 |
| all nine | lognormal | site data | 0.097 | ×0.89, ×0.01 (edge) | 0.085 | 0.030 |
| all nine | power law | site data | 0.110 | ×1.6, ×0.01 (edge) | 0.101 | 0.030 |
| grassland-prior | lognormal | site data | 0.134 | ×0.50, ×0.01 (edge) | 0.119 | 0.026 |
| grassland-prior | power law | site data | 0.137 | ×1.3, ×0.01 (edge) | 0.132 | 0.026 |
| arable-prior | lognormal | site data | 0.082 | ×1.1, ×0.01 (edge) | 0.068 | 0.031 |
| arable-prior | power law | site data | 0.100 | ×1.8, ×0.01 (edge) | 0.089 | 0.031 |

### Per series (indirect NPP and radiocarbon estimates)

"Within one step" asks whether the minimum lies within one grid step (0.025 decades) of the free fit's best on both axes.

| Series | Model | RMSE at (1, 1) | Minimum at | RMSE there | Free fit (reset to 1) | Free fit at | Within one step |
|---|---|---|---|---|---|---|---|
| Rothamsted | lognormal | 0.163 | ×0.32, ×28 | 0.030 | 0.030 | ×0.28, ×27 | no (2 steps in T) |
| Versailles | lognormal | 0.150 | ×0.05, ×0.01 (edge) | 0.060 | 0.016 | ×2.2; Fm 1.11, other side of 1 | no |
| Grignon | lognormal | 0.066 | ×5.6, ×5.6 | 0.012 | 0.013 | ×5.2, ×5.5 | no (1.3 steps in T) |
| Fagnières | lognormal | 0.085 | ×4.2, ×0.01 (edge) | 0.038 | 0.038 | ×5.1; Fm 1.03, other side of 1 | no |
| Ultuna | lognormal | 0.043 | ×2.8, ×0.01 (edge) | 0.030 | 0.022 | ×7.1; Fm 1.07, other side of 1 | no |
| Askov B3 | lognormal | 0.067 | ×3.3, ×0.01 (edge) | 0.036 | 0.023 | ×7.7; Fm 1.12, other side of 1 | no |
| Askov B4 | lognormal | 0.057 | ×2.5, ×0.01 (edge) | 0.037 | 0.032 | ×5.6; Fm 1.10, other side of 1 | no |
| Bad Lauchstädt | lognormal | 0.060 | ×0.28, ×4.7 | 0.040 | 0.041 | ×0.14, ×5.1 | no (12 steps in T, along a flat valley) |
| Colmar | lognormal | 0.042 | ×0.71, ×0.01 (edge) | 0.037 | 0.029 | ×2.8; Fm 1.12, other side of 1 | no |
| Rothamsted | power law | 0.124 | ×0.63, ×33 | 0.029 | 0.029 | ×0.63, ×34 | yes |
| Versailles | power law | 0.112 | ×0.27, ×0.01 (edge) | 0.071 | 0.016 | ×2.4; Fm 1.11, other side of 1 | no |
| Grignon | power law | 0.124 | ×6.3, ×6.3 | 0.012 | 0.013 | ×5.9, ×6.1 | no (1.2 steps in T) |
| Fagnières | power law | 0.140 | ×5.3, ×0.01 (edge) | 0.037 | 0.038 | ×5.8; Fm 1.03, other side of 1 | no |
| Ultuna | power law | 0.079 | ×4.2, ×0.01 (edge) | 0.033 | 0.023 | ×7.4; Fm 1.07, other side of 1 | no |
| Askov B3 | power law | 0.125 | ×4.7, ×0.01 (edge) | 0.036 | 0.024 | ×7.5; Fm 1.12, other side of 1 | no |
| Askov B4 | power law | 0.114 | ×4.0, ×0.01 (edge) | 0.035 | 0.032 | ×5.7; Fm 1.11, other side of 1 | no |
| Bad Lauchstädt | power law | 0.111 | ×1.8, ×8.9 | 0.039 | 0.040 | ×1.6, ×8.8 | no (2 steps in T, along a flat valley) |
| Colmar | power law | 0.058 | ×1.8, ×0.01 (edge) | 0.036 | 0.029 | ×2.9; Fm 1.11, other side of 1 | no |

The site-data rows are in `summary.csv`. They differ only where the site data differ:

- Rothamsted: lognormal minimum ×0.014, ×0.01 (edge), 0.043; power law ×0.11, ×0.01 (edge), 0.053.
- Ultuna: lognormal ×0.28, ×0.01 (edge), 0.030; power law ×0.42, ×0.01 (edge), 0.033.
- Bad Lauchstädt: lognormal ×0.079, ×1.4, 0.040; power law ×0.56, ×2.5, 0.039.
- Colmar: lognormal ×0.60, ×0.01 (edge), 0.037; power law ×1.5, ×0.01 (edge), 0.036.
- Askov: as with the indirect NPP and radiocarbon estimates, to 0.001.

**Why the minimum misses the free fit.**

- **At 7 of 9 series the free fit is out of reach.** The free fits hold Fm 1.03–1.12 in 2000, which means bomb-enriched carbon. Where the measured Fm is below 1 (Versailles, Fagnières, Ultuna, Askov, Colmar), Fm^c_Ar stays below 1 for every positive c_Ar. The minimum then runs to the bottom edge, where c_Ar → 0 takes Fm to 1. That edge cannot be closed by widening:
  - at c_Ar = 0.01, Fm is already within 0.1% of 1 (Ultuna 0.924^0.01 = 0.9992);
  - from the Balesdent grid's edge (c_Ar = 0.1) to the widened one's (0.01), the lognormal minimum barely moved at the series whose T stayed inside: Fagnières 0.03762 → 0.03759, Askov B3 0.0364 → 0.0363, Colmar 0.0372 → 0.0372, Ultuna 0.0315 → 0.0305.
- **Where the free fit is in reach**, at Rothamsted and Grignon (measured Fm above 1) and Bad Lauchstädt (the free fit's Fm below 1), the minimum's RMSE is 0.96–1.00 times the free fit's reset error (its curve set to C(0) = 1 without refitting). Only Rothamsted with the power law has its minimum within one grid step of the free fit's (T, A_r); the others lie 1.2–12 steps off in T, along valleys in which T and A_r trade off.

### Reading: (a) or (b)?

- **Per series, (a).** Once T and A_r are moved, both models reach about the free fits' reset errors.
  - Rothamsted, Grignon, Fagnières and Bad Lauchstädt reach their free fit's reset error (ratio 0.96–1.00).
  - Askov B4, Colmar and Ultuna come within 1.1–1.45 times it, and Askov B3 within 1.49–1.55. All four of these stop at the Fm = 1 edge.
  - Only Versailles stays far off: 0.060–0.071 against 0.016. It needs Fm 1.11, which the scaling cannot reach from 0.99.
- **The shifts are large and point both ways**, unlike Balesdent's.
  - Balesdent: T × 0.7–2.5 and A_r × 0.5–0.75, for a 4–9% gain.
  - Fallows, T: 2.5–6.3 times longer at five series (Grignon, Fagnières, Ultuna, both Askov plots), 0.7–1.8 times at Colmar, and 0.05–0.63 times at Rothamsted and Versailles.
  - Fallows, A_r: driven to zero or past it, to Fm at or above 1, at seven series. Rothamsted and Grignon, already near Fm 1, want Fm higher still (A_r × 5.6–33 of a small negative age). Bad Lauchstädt alone wants an older A_r (× 4.7–8.9).
- **Pooled, (b).** No common shift fixes the group.
  - All nine: the RMSE goes from 0.076 to 0.074 (lognormal) and from 0.112 to 0.077 (power law), against 0.030 for the free fits' reset error.
  - Grassland-prior: 0.119–0.126 falls only to 0.113–0.121, because Rothamsted and Versailles want T shorter while Grignon and Fagnières want it longer.
  - Arable-prior, the exception: the indirect NPP and radiocarbon estimates go from 0.057 and 0.107 to 0.043 and 0.042 (free fits' reset error 0.031). That takes T × 2.8–4 and A_r × 0.04–0.06, so Fm near 1.
- **So, unlike Balesdent, the measured inputs do not "basically look ok".** The model shapes are flexible enough to fit each fallow. But the T and Fm they need differ from the measured ones:
  - in T, by up to 6 times longer or 20 times shorter, in a direction that changes from site to site;
  - in Fm, more bomb carbon than the radiocarbon map or the site measurements show.
- **The scan cannot say which input is wrong, or whether the model's age structure is.** A two-parameter shape fitted freely to a smooth decline will always find some (T, Fm). The scan shows how far those sit from the measured ones, and that the distance is not common to the sites.

## The bomb-peak variant (`--bomb-reference soil`)

Lead, 2026-12-19, on the first open question: add the Balesdent scan's bomb-peak variant, the one that can cross Fm = 1, so the maps reach the free fits at the 7 series where the default scaling stops at the A_r edge.

**How a factor maps to Fm.** The factor c scales the log-distance from a bomb peak B instead of from Fm 1:

- Fm → B (Fm / B)^c, which is `scaled_fraction_modern(fm, factors, B)`, the Balesdent scan's own function and call.
- c = 1 is the measured Fm. c → 0 takes Fm up to B, through Fm = 1, so more bomb carbon. c > 1 takes it further from B, so older.
- B = 1.2123, the largest Fm a single steady pool holds in 2000 under the check's atmosphere (`single_pool_radiocarbon_peak`; that pool's turnover is 22.2 years). Neither model's mixture of pools can hold more, so every Fm below B is reachable from every measured Fm below B. It is the same B as the Balesdent variant's to all printed digits (its `bomb_peak_soil/summary.csv`).
- A point's coordinate is c_Ar = ln(Fm / B) / ln(Fm_measured / B). The free fits' Fm (0.58 to 1.12) all lie below B, so every free fit now has a coordinate.
- Everything else is as in the default: the grid, the calibration, the scoring, the pooling and the marks. The maps' y-axis is labelled "peak-relative age factor", and each title gives the mapping and B.
- Outputs take the name `bare_fallow_ar_turnover_scan_bomb_peak_soil_*`. The summary adds `reference_fm`, `reference_apparent_age_years` and `reference_pool_turnover_years`, as the Balesdent variant's does. The default's CSVs and PNGs compared identical after every variant run ("Files compared" below).
- The variant's figures are laid out for a phone: two maps across, the colour bar under them, and the series figure's legend in its tenth cell. After the review round they also mark the measured point as an open ring, so a site-data diamond on it (Askov B3 and B4) shows inside it, label the free fit's error "reset free fit" in titles and legend, and say in the legend what grey means (now: Fm above any steady state of the model at that T; on a pooled map, at a series of the group). The default figures keep their layout and wording.

**Runs (oort, same folder and `.venv`).**

- `j_bfq1sw` (e53a5c4): `bash ../run_bomb.sh`, which runs `python -m notebooks.experimental.bare_fallow_ar_turnover_scan --bomb-reference soil --n-jobs 12`, the full 161 × 161 grid. It took 93 minutes on 12 cores (20:09 to 21:42 GMT on 2026-12-18), against 32.5 for the default, not the 35 estimated. Its tables were copied to `../scan62_bomb_round0/`.
- `j_udx2pr` (9e35fbf): `--figures-only` for the variant and for the default.
- `j_uwdmbq` (4dbbad4): the same, after the phone layout's two fixes (end tick labels inside their map, the series legend inside the figure).
- Both of these came back with:
  - the variant's three tables byte-identical to `j_bfq1sw`'s;
  - the default scan's three tables byte-identical and its four PNGs pixel-identical to `scan62_round3/`;
  - the check's seven CSVs byte-identical and its 17 PNGs pixel-identical to `wave2_round11/`.
- The final check is under "Final check of the variant" below.

### Result of the variant

Every minimum now lies inside the widened grid: none of the 36 series rows or 12 pooled rows sits on an edge.

**Pooled (indirect NPP and radiocarbon estimates, dates weighted equally).** "×a, ×b" is c_T, c_Ar. "Free fit, reset" is the free fit's curve set to C(0) = 1 at the same dates, without refitting (the check's `free_rmse_anchored`).

| Group | Model | RMSE at (1, 1) | Minimum at | RMSE there | Free fit, reset |
|---|---|---|---|---|---|
| all nine | lognormal | 0.076 | ×5.3, ×0.50 | 0.065 | 0.030 |
| all nine | power law | 0.112 | ×5.6, ×0.47 | 0.065 | 0.030 |
| grassland-prior | lognormal | 0.119 | ×4.0, ×0.50 | 0.108 | 0.026 |
| grassland-prior | power law | 0.126 | ×5.0, ×0.45 | 0.108 | 0.026 |
| arable-prior | lognormal | 0.057 | ×5.3, ×0.56 | 0.039 | 0.031 |
| arable-prior | power law | 0.107 | ×5.6, ×0.53 | 0.040 | 0.031 |

With site data: all nine 0.097 → 0.094 (lognormal, ×0.53, ×1.06) and 0.110 → 0.106 (power law, ×1.2, ×1.3); grassland-prior 0.134 → 0.126 and 0.137 → 0.128; arable-prior 0.082 → 0.078 and 0.100 → 0.090.

**Per series (indirect NPP and radiocarbon estimates).** "Fm there" is the Fm at the minimum; the measured Fm is in the default's table above.

| Series | Model | RMSE at (1, 1) | Minimum at | Fm there | RMSE there | Free fit, reset | Free fit at |
|---|---|---|---|---|---|---|---|
| Rothamsted | lognormal | 0.163 | ×0.28, ×0.67 | 1.07 | 0.030 | 0.030 | ×0.28, ×0.66 |
| Versailles | lognormal | 0.150 | ×2.2, ×0.42 | 1.11 | 0.016 | 0.016 | ×2.2, ×0.43 |
| Grignon | lognormal | 0.066 | ×5.6, ×0.71 | 1.07 | 0.012 | 0.013 | ×5.2, ×0.73 |
| Fagnières | lognormal | 0.085 | ×6.0, ×0.79 | 1.04 | 0.037 | 0.038 | ×5.1, ×0.83 |
| Ultuna | lognormal | 0.043 | ×7.5, ×0.47 | 1.07 | 0.022 | 0.022 | ×7.1, ×0.47 |
| Askov B3 | lognormal | 0.067 | ×7.9, ×0.40 | 1.12 | 0.023 | 0.023 | ×7.7, ×0.37 |
| Askov B4 | lognormal | 0.057 | ×7.5, ×0.38 | 1.12 | 0.025 | 0.032 | ×5.6, ×0.45 |
| Bad Lauchstädt | lognormal | 0.060 | ×0.30, ×1.9 | 0.75 | 0.040 | 0.041 | ×0.14, ×2.0 |
| Colmar | lognormal | 0.042 | ×3.2, ×0.40 | 1.12 | 0.028 | 0.029 | ×2.8, ×0.43 |
| Rothamsted | power law | 0.124 | ×0.60, ×0.60 | 1.08 | 0.029 | 0.029 | ×0.63, ×0.58 |
| Versailles | power law | 0.112 | ×2.2, ×0.42 | 1.11 | 0.016 | 0.016 | ×2.4, ×0.41 |
| Grignon | power law | 0.124 | ×6.3, ×0.67 | 1.07 | 0.012 | 0.013 | ×5.9, ×0.69 |
| Fagnières | power law | 0.140 | ×6.3, ×0.79 | 1.04 | 0.037 | 0.038 | ×5.8, ×0.81 |
| Ultuna | power law | 0.079 | ×7.9, ×0.45 | 1.07 | 0.022 | 0.023 | ×7.4, ×0.44 |
| Askov B3 | power law | 0.125 | ×7.5, ×0.40 | 1.12 | 0.024 | 0.024 | ×7.5, ×0.39 |
| Askov B4 | power law | 0.114 | ×7.5, ×0.38 | 1.12 | 0.025 | 0.032 | ×5.7, ×0.44 |
| Bad Lauchstädt | power law | 0.111 | ×1.7, ×3.0 | 0.57 | 0.039 | 0.040 | ×1.6, ×2.9 |
| Colmar | power law | 0.058 | ×3.2, ×0.42 | 1.12 | 0.028 | 0.029 | ×2.9, ×0.44 |

- **Where the minimum sits.** It lies within one grid step (0.025 decades) of the free fit's (T, A_r) on both axes at 5 of the 18 rows: Rothamsted, Versailles and Ultuna with the lognormal, Askov B3 and Bad Lauchstädt with the power law. 8 more lie within two steps. The rest lie 2.1–13 steps off: Fagnières and Colmar with the lognormal (2.8 and 2.1 steps in T), Askov B4 with both models (about 5 steps in T and 3 in age) and Bad Lauchstädt with the lognormal (13 steps in T). The maps show long valleys in which T and A_r trade off, and the minimum sits elsewhere along them.
- **What its RMSE is compared against.** The comparison is the free fit's reset error: its curve set to C(0) = 1 at the same dates, without refitting. The minimum's RMSE is 0.79–1.02 times that reset error, at every series and both models. Askov B4 with the lognormal shows how the two free-fit errors differ: 0.02465 as fitted (C(0) = 1.02557), 0.03171 reset without refitting, and 0.02510 at the scan's minimum.
- **Site data** change the factors only at Rothamsted, Ultuna, Bad Lauchstädt and Colmar, where the site's T or Fm differ. The minimum's RMSE stays within 0.001 of the indirect NPP and radiocarbon estimates' at every series.

**Against Balesdent.** The Balesdent scan's bulk minimum (99 records), in its default convention: lognormal T × 0.71, A_r × 0.75, RMSE 0.106 → 0.101; power law T × 2.5, A_r × 0.47, 0.116 → 0.106. Under this same bomb-peak variant (its `bomb_peak_soil/summary.csv`): lognormal T × 1.0, age × 0.84, 0.106 → 0.101; power law T × 2.7, age × 0.75, 0.116 → 0.104. The common shift there gains 5–11%; here, pooled over all nine, 15% (lognormal) and 42% (power law), and still stops at twice the free fits' reset error.

### Reading with the variant: (a) or (b)?

The variant settles what the default left open at 7 series, and does not change the reading.

- **Per series, on the shared grid.** At each series the best scanned point reaches 0.79–1.02 times the free fit's reset error. Only this grid was tested, against those reset errors.
- **Each series' best point has its own inputs.**
  - Fm: 1.04–1.12 at the minimum at eight series, against 0.92–1.01 measured: more bomb carbon than the radiocarbon map shows. Bad Lauchstädt alone has less (0.57–0.75 against 0.94).
  - T: × 0.28–0.60 at Rothamsted, × 2.2–3.2 at Versailles and Colmar, × 5.6–7.9 at the other five arable and grassland series, and × 0.30 or × 1.7 at Bad Lauchstädt.
- **Pooled, no common shift on the grid comes near the reset errors.** All nine: 0.076 → 0.065 (lognormal) and 0.112 → 0.065 (power law), against 0.030 for the free fits' reset error. Grassland-prior stays near 0.108 against 0.026. Per series, Rothamsted's minimum has T shorter than measured and the other three grassland-prior series' minima longer. Arable-prior comes closest: 0.039–0.040 against 0.031, with T × 5.3–5.6 and age × 0.53–0.56.
- **So, against Dan's two cases:** each series reaches about its reset free-fit error only with its own T and A_r; no single shift of A and T on the grid does so for the group, as one did at Balesdent. Whether the site inputs are wrong, or the models' age structure is (b), the scan cannot tell apart.

### Final check of the variant

`j_rrzdmm` (4beb207; the commit that lands differs from it only in this paragraph), `bash ../run_bomb_final.sh` on oort:

- ruff 0.15.17 on the script and its test: all checks passed;
- `--figures-only` for both scalings, then: the variant's three tables byte-identical to `j_bfq1sw`'s and its four PNGs pixel-identical to `j_uwdmbq`'s; the default's three tables byte-identical and four PNGs pixel-identical to `scan62_round3/`; the check's seven CSVs and 17 PNGs identical to `wave2_round11/`;
- pytest of this scan's test (now four tests, the unit cell for both scalings and the variant's mapping), `test_experiment_module_attributes` and the check's reference and regime tests: 26 passed.

### Review round (Astra, 2026-12-19)

The review recovered the pooled RMSE (0.065032 and 0.065094 over 153 dates), the Balesdent scaling and the 26 tests, and held delivery on overclaims. Fixed in this note and on the page: where the minimum sits (5 of 18 within one step), the free fit's error named as the reset error, the inputs named as indirect NPP and radiocarbon estimates, Fm to two decimals, and identity claimed only for the files listed below. The variant's figures were redrawn for the markers and labels above.

- `j_s4hi4z` failed silently: oort lacked the amended base commit, and `git fetch … && git checkout …` does not stop a `set -e` script, so it redrew from 4beb207. Its outputs were overwritten by the next job. The run scripts now fetch and check out on separate lines and stop unless HEAD is the expected commit.
- `j_xnaqw2` (f4b1a80), `bash ../run_bomb_review.sh`: `--figures-only` for both scalings, then: the variant's three CSVs byte-identical to `j_bfq1sw`'s; the default's three CSVs byte-identical and four PNGs pixel-identical to `scan62_round3/`; the check's seven CSVs byte-identical and 17 PNGs pixel-identical to `wave2_round11/`. The variant's four PNGs changed, as intended.
- `j_e41l38` (85b44ca; the commit that lands differs from it only in this line), `bash ../run_bomb_tests.sh`: ruff 0.15.17 on the script and its test, all checks passed; pytest of `tests/test_bare_fallow_ar_turnover_scan.py`, 4 passed (the unit cell for both scalings, the pooling, the variant's mapping).

## The caps raised: the top of the maps fills (2026-12-19)

Yinon, 2026-12-19, asked why so little of each map has values, and chose: "Raise the width cap so the top of the maps fills". The lead then chose (option b) to fill the power law's top too, with a log-width form for the scan only.

**Why the top was grey.** The top of a map is old carbon: Fm^c_Ar (default) or B (Fm/B)^c_Ar (bomb peak) with c_Ar up to 100, down to Fm 8.5e-10 and 4.5e-18. The calibration capped how wide the age distribution may be: lognormal σ ≤ 5 with mean log rate μ ≤ 10, power-law width w = ln(t_max/t_min) ≤ 600. Under those caps the lowest Fm reachable over the maps' T (0.08 to 8,928 years) was 0.0097–0.91 for the lognormal (high at short T, where μ ≤ 10 binds) and 0.010–0.032 for the power law.

**The caps now (scan only; `CAPS` in the scan script).**

- Lognormal: σ ≤ 20, μ from −15 to 210. At σ = 20 the lognormal holds Fm 3.4e-21 at the shortest T on the maps (0.08 years) and less at every longer T (1.2e-23 at 8928 years), all below the lowest target, 4.5e-18 (σ ≈ 18.5 there). The cached radiocarbon grid (`cached_radiocarbon(atm, bounds, tails)`) covers the wider box at the same step, 0.005 in ln k, from −655 to 450. Each evaluation sums only the nodes within 14σ of the stock's centre (`tails`), so a call costs what today's does.
- Power law: widths continue geometrically from 600 to 1e30, a factor of about 2 per step. Past w = 700, t_max = t_min e^w nears float overflow, so the model works from w instead (`WidePowerLaw`, `soil_diskin/powerlaw_calibration.py`); t_max and the mean age A are taken from their logarithms (see the review round below). E1(t_min/t_max) is w − γ to double precision, the radiocarbon decay rate is λ, and the age CDF is ln(1 + a/t_min)/(w − γ), the two E1 differenced in closed form. Up to w = 700 it is `PowerLawDisKin`, number for number. Fm falls only as ln(w)/w, which is why the widths go so far: Fm 4.5e-18 needs w ≈ 1e19.
- The package defaults are unchanged: `BOUNDS = ((−15, 0.01), (10, 5))`, `WIDTH_GRID` up to 600, and every node summed. So the imposed check, the 101-site run and Figure 4 calibrate as before. `tests/test_bare_fallow_ar_turnover_scan.py` pins them by value: at every default that carries a cap and at the bounds each fit hands its least squares (see the review round below).

**The numerics, checked.**

- The lognormal's Fm against adaptive quadrature: within 1e-12 relative for T from 0.08 to 8928 years and σ from 5 to 20 (1.5e-10 at σ = 25, outside the caps). The 14σ window against the full sum: within 4e-15 for every Fm ≥ 1e-30. Fits at T 0.08–8928 years and Fm 0.5 down to 4.5e-18 all calibrate, with relative Fm residual ≤ 2e-14.
- The lognormal's C(t)/C(0) = 1 − cdfA(t) against mpmath (40 digits), at σ up to 20: within 1e-11 absolute. At large σ the CDF itself is tiny (1e-11 to 1e-23), so C(t)/C(0) is 1 to that accuracy.
- The power law, up to w = 700: T, A, C(t)/C(0) and Fm bit for bit equal to `PowerLawDisKin` for 1,386 models (9 T × 154 widths). For 343 random (T, Fm) that today's widths calibrate, the wider widths give the same t_min and t_max bit for bit. Across w = 700, T, Fm and C(t)/C(0) agree to 2e-16.
- The power law past 700, against mpmath (80 digits) from the definitions with t_max = t_min e^w, at w = 710, 1e3, 1e6, 1e12, 1e20 and 1e30, for T = 0.08, 10 and 9000 years: T, Fm and the CDF within 1.1e-15 relative. Fits down to Fm 4.5e-18 calibrate, with relative Fm residual ≤ 8e-15.

**One cell class that changed, and its fix.** In the first full run (`j_t3tv3a`), 4 power-law cells of the bomb-peak grid came back with a different width: Rothamsted, Ultuna, Askov B3 and Askov B4 (site data), at Fm 1.12–1.16. Their RMSE rose by 0.001–0.011. None has a root on the width grid: two exact widths lie inside one grid step, near the peak of Fm over width. So only the least-squares fallback reaches them, and which of the two it reaches depended on its upper bound, 600 before and 1e30 then. The old run had found the broader of the two in all 4. The fallback is now bounded by the widest grid width up to w = 700, which is 600 for both grids, so it is exactly the old fallback. All 4 cells give back the old t_min and t_max bit for bit, and `test_wider_widths_keep_a_fallback_fit_the_default_calibrates` (two of the cells) fails without the fix. The least-squares path is platform-sensitive: on the Mac it flips Rothamsted and Askov B4 only, and even today's defaults take the narrower root at Askov B3. That the fallback does not itself prefer the broader twin is an older gap, left to the lead.

**Runs (oort, same folder and `.venv`; bundles `c1`–`c6`).**

- `j_x2z1ug` (24a1024, the item 63 merge, then 24f7438): the check at the merge, then at the first caps commit. All 7 CSVs byte-identical and 17 PNGs pixel-identical between the two; the merge's copies are kept in `../wave2_round12/`. The scan's outputs before the caps were copied to `../scan62_caps_round0/`. Its timing part was cancelled: one series took over 27 minutes with the unwindowed sum.
- `j_6taav2` (1e72c91), timing with the window: one series (Bad Lauchstädt, 4 × 25,921 cells) in 217 s (default) and 239 s (bomb peak) on 22 workers (12 cores).
- `j_t3tv3a` (4f2bedd), the first full run: the check identical to `wave2_round12` again; default 1,002 s, bomb peak 1,256 s; 56 tests passed; outputs in `../scan62_caps_round1/`. Step 4 found the 4 cells above.
- `j_nvgbaz` (2224bf3, the fallback fixed; the result): the check's 7 CSVs and 17 PNGs identical to `wave2_round12` again; default 1,001 s, bomb peak 1,326 s on 22 workers (16.7 and 22 min, against 32.5 and 93 before on 12); 58 tests passed; the comparison below. Outputs in `../scan62_caps_round2/`.
- `j_caqhwc` (0a16000, the legend's grey wording): `--figures-only` for both scalings; the scan's six CSVs byte-identical to `j_nvgbaz`'s, the check's 7 CSVs and 17 PNGs identical to `wave2_round12`, ruff clean, 58 tests passed (none skipped: the unit-cell tests read the new tables). Its eight PNGs, copied to `../scan62_caps_round3/`, are the figures of record.

**Every cell calibrated before, against the new grids** (`notebooks/experimental/bare_fallow_ar_turnover_scan_caps_check.py`, run by `j_6akhau` on the grids before the caps, `../scan62_caps_round0/`, and after; with T fixed, the mean age A fixes both parameters of either model; first found by `../compare_caps.py`, outside the repo):

| Grid | Model | Calibrated before | Still, same A and RMSE | Max change | Calibrated now | Grey now |
|---|---|---|---|---|---|---|
| default | lognormal | 380,075 | 380,075 | RMSE 1.1e-12, A 4.4e-11 (rel) | 405,583 | 60,995 |
| default | power law | 392,519 | 392,519 | 0 (bit for bit) | 402,764 | 63,814 |
| bomb peak | lognormal | 165,792 | 165,792 | RMSE 1.3e-11, A 4.0e-10 (rel) | 293,736 | 172,842 |
| bomb peak | power law | 203,513 | 203,513 | 0 (bit for bit) | 289,732 | 176,846 |

Each grid has 466,578 cells per model. The lognormal's changes, all below 1e-9, come from the wider grid's nodes sitting a rounding error away from the default grid's (its Fm differs by up to 3.6e-12 relative inside the old caps).

**What is still grey, and why.** Every grey cell in all four grids lies above the model's ceiling at its T: the highest Fm any of its steady states holds there. None lies below it. The check finds the ceiling at each T of the grids, over each model's range within the caps (lognormal: 2000 values of σ; power law: the widths below 200; each polished between the best value's neighbours). The closest grey cell lies 1e-6 to 9e-6 (relative) above its ceiling. From the other side, no calibrated cell exceeds the ceiling: the highest is 4e-7 to 7e-6 below it. So the ceiling is accurate to well within that margin.

- The bottom edge, where c_Ar → 0 takes Fm to 1 (default) or to B (bomb peak). The ceiling reaches B only at T ≈ 22 years, where a single pool holds it, and falls below 1 as T grows (about 0.78 at T = 2,400 years, 0.48–0.50 at 8,928).
- In the default scaling, the top of Rothamsted (Fm 1.002) and Grignon (1.011): there Fm^c_Ar rises with c_Ar past every steady state's ceiling. So the tops of the default pooled maps for grassland-prior and all nine stay grey too. The bomb-peak maps fill to the top, because B (Fm/B)^c_Ar falls toward 0.

**What moved: nothing on the page or in this note.** Every minimum (its cell and its RMSE, to 2.7e-15), every RMSE at (1, 1), every free fit's coordinates and reset error, and every pooled value are as before, in both scalings. So are the 5 of 18 minima within one grid step under the bomb peak (1 of 18 in the default), and the 34 minima on the default grid's edge (none under the bomb peak). The newly filled cells have RMSE 0.041–0.52. Most are old carbon with near-flat curves; the lognormal's also include short-T cells that μ ≤ 10 had cut. None lies below its map's minimum. Blank cells per series fell from 160,562 to 124,809 (default) and from 563,851 to 349,688 (bomb peak).

**Figures.** All eight are redrawn. The legend now says what grey is: "Fm above the model's ceiling at that T" (default); on the phone layout, "more radiocarbon than any of its steady states holds at that T". On a pooled map, at some series of the group.

### Review round (Astra, 2026-12-19, the caps)

The review of 24a1024..1a3002a held delivery on five points; all are fixed in one commit.

1. **Finite mean ages were exported as inf.** Past w = 700 `WidePowerLaw` set t_max and A to inf, although either fits in a float until its log passes 709.78. A = t_max / (w − γ) is smaller than t_max by a factor of about 700, so A can fit even where t_max does not. The class: a value that fits in a float but is computed through an intermediate that overflows. Its members in the wide form are t_max and A: they are the only values it got by exponentiating. T, the radiocarbon decay rate and the age CDF use w directly, and the lognormal's largest intermediate within the caps, e^(σ²) ≤ e^400, fits. The fix is in `WidePowerLaw`, the one place both are made: log t_max = ln t_min + w and log A = log t_max − ln(w − γ). Each becomes its float where one holds it, inf (np.exp's overflow) where none does, and `log10_t_max` and `log10_A` keep the value either way. The fit's own t_max follows from it. With 1/t_max < 1e-305, Fm and C(t)/C(0) are unchanged to the bit. The scan's grid gains `log10_mean_age_years`; `mean_age_years` is inf only where no float holds A. Tests, red before and green after: the review's example (Rothamsted, bomb peak, T ×10^(−33/40), A_r ×10^(53/40): w = 709.958, A = 9.70e302); a sibling where t_max overflows and A does not (w = 712); a cell where neither fits (w = 1231, log10 A = 529.01); all against 60-digit mpmath. The control: up to w = 700, and Fm and C(t)/C(0) past it, bit for bit as before.
   - Re-exported by rerunning both grids (`j_iaw9su`): the grids store no parameters, and a refit is the run. Against `j_nvgbaz`, every column but the mean age is identical, and so is every finite mean age. Of the cells that were inf, 58 (default) and 353 (bomb peak) now hold their finite A, up to 1.7e308; 9,773 and 84,155 stay inf, with log10 A from 308.26 up. The pooled and summary CSVs are byte-identical, and the eight PNGs pixel-identical.
   - Nothing used the column: the figures, pooled and summary tables draw on the RMSE, and no number on the page or in this note is a scan mean age (the A changes in the table above are of cells calibrated before, at widths ≤ 600).
2. **The pin test passed with changed defaults.** It compared module constants to themselves. Now it compares by value: BOUNDS and WIDTH_GRID; every default that carries a cap (`cached_radiocarbon`, the check's `radiocarbon_tools` and `calibrate`, `fit_observation`, `fit_model`); the evaluator's bounds; and the bounds each fit hands its least squares (the lognormal's, with and without an evaluator that carries them, and the power-law fallback's, [1e-8, 600]). Mutated one at a time, the old test caught 2 of 9 changes, the new one all 9: BOUNDS σ 5 → 6; WIDTH_GRID to 650; `cached_radiocarbon`'s default bounds; its default window; the lognormal fit's own default bounds; the check's `radiocarbon_tools` default; `fit_observation`'s default grid; WIDE 700 → 500; the fallback's bound one grid step lower.
3. **The lognormal's reach was understated.** At σ = 20 it holds Fm 3.4e-21 at T = 0.08 years, not 1e-21 or lower; corrected above and in the script's comment.
4. **The caps proof lived outside the repo.** It is now `notebooks/experimental/bare_fallow_ar_turnover_scan_caps_check.py`. It takes the grids before the caps and after, writes `bare_fallow_ar_turnover_scan_caps_check.csv` beside the latter, and exits 1 if a cell calibrated before moved or went grey, a grey cell lies at or below the ceiling, or a calibrated cell above it. A test checks its ceiling at the single pool's peak (the lognormal's ceiling at T = 22 years is B) and that its table flags each broken claim. `j_6akhau` ran it on the real grids, in 104 s on 22 workers: the table above, to the cell, and no failure.
5. **The power-law fallback could start outside its bounds.** At Fm 1e-32 and T = 10 the grid's nearest width, 1e30, lay past the fallback's bound of 600, and least squares raised. The starts are now clipped to the bounds. No cell on these maps reached it: a raise would have stopped the scan. With the default widths no start lies past 600, so nothing else changes. A test covers that target.

Runs (bundles `c8`, `c9`):

- `j_iaw9su` (98f498d, this commit's code but for the check's pickling and output folder): ruff clean; the check's 7 CSVs and 17 PNGs identical to `wave2_round12`; the default grid in 1,010 s and the bomb peak's in 1,339 s on 22 workers; the comparison of item 1; 64 tests passed. Outputs in `../scan62_caps_round4/`. Its caps check stopped: joblib could not unpickle a function of `__main__`. Fixed as the scan does it, through `import_module`.
- `j_6akhau` (95c8395, this commit but for this note): the grids identical to `j_iaw9su`'s; 15 tests of the scan passed; the caps check passed, its CSV copied to `../scan62_caps_round4/`.

### Files compared

Byte-identity was checked only for these CSVs, and pixel-identity only for these PNGs; no SVG was compared. All are under `results/experimental/` (CSVs) and `figures/experimental/` (PNGs).

- Default scan: `bare_fallow_ar_turnover_scan_{grid,pooled,summary}.csv`; `bare_fallow_ar_turnover_scan_{pooled_products,pooled_site_data,series_lognormal,series_powerlaw}.png`.
- Variant: `bare_fallow_ar_turnover_scan_bomb_peak_soil_{grid,pooled,summary}.csv`; its four PNGs, of the same names with `_bomb_peak_soil`, only between `j_uwdmbq` and `j_rrzdmm`.
- Caps raised: the scan's six CSVs between `j_nvgbaz` and `j_caqhwc`; the check's same 7 CSVs and 17 PNGs between the item 63 merge (`wave2_round12/`, made by `j_x2z1ug`) and each caps run (`j_x2z1ug`, `j_t3tv3a`, `j_nvgbaz`, `j_caqhwc`). The scan's grids before and after were compared cell by cell (`../compare_caps.py`, then the check in the repo), not byte by byte.
- Imposed check: `bare_fallow_imposed_check_{balesdent,factors,pooled,posterior,radiocarbon,regime,series}.csv`; `bare_fallow_imposed_check_{askov_b3,askov_b4,bad_lauchstädt,colmar,fagnières,grignon,rothamsted,ultuna,versailles}.png` and `bare_fallow_imposed_check_summary_{grassland,inputs,level,regime,rmse,slope_range,slope_scatter,slopes}.png`.

## The repo-wide guard tests (2026-12-20)

At a4cd300 the whole suite had 2 failures. The builders of items 62 and 63 had run only the tests of the files they changed, so these repo-wide guards never ran on this branch:

- `tests/test_experiment_site_counts.py::test_no_experiment_writes_a_record_count_into_its_code` (note 0002): `bare_fallow_imposed_check.py` wrote 101 in two places in its docstring, in `balesdent_sites`' docstring, and in the RMSE figure's legend, "Balesdent 101 sites".
- `tests/test_pipeline_tables.py::test_experiments_read_tables_only_through_the_reader` (note 0001): `bare_fallow_ar_turnover_scan_caps_check.py` read the scan's grids with `pd.read_csv`.

The classes:

- An experiment mislabels whenever the Balesdent site count differs from a number written in its code.
- An experiment misses main's column names whenever it reads a table with `pd.read_csv` and not with `read_output`.

Searched for both: every script under `notebooks/experimental/`, including wordings the count finder misses (`\b(99|101|74|635|754)[ -]`), plus `soil_diskin/experimental/`. The other hits were not members:

- grid sizes ("101 log-spaced ages");
- the run harness's cohort check in `experiment_run.py`, whose counts and `pd.read_csv` are its check of the cohort;
- the documented `np.loadtxt` and `pd.read_excel` reads, and `test_python_ports.py`'s `np.loadtxt` of its own temporary files.

Fix (`f4381f3`):

- `balesdent_reference` now returns each model's RMSE with the number of sites it is over, and the legend prints that count.
- The docstrings say "bulk-site" or "all bulk sites".
- The caps check reads its grids through `read_output`.

The reference test now writes 7 sites, a count no code expects. It failed before the fix, with both guards; all three pass after it. Whole suite on the Mac: 514 passed, 34 skipped.

Proof that nothing moved: `docs/decisions/0004-guard-tests-proof.sh`, run as job `j_geeolz` (eb1af3e) on oort in `item45_wave2/repo`, bundle `c11`.

- ruff clean; 78 tests passed.
- The four grids the caps check reads give the same frame through `read_output` as through `pd.read_csv`, exactly, dtypes included. That is 933,156 rows each, before (`../scan62_caps_round0/`) and after the caps.
- The caps check, rerun (106 s), passed, and its CSV is byte-identical to `../scan62_caps_round4/`'s.
- The imposed check, rerun with `--balesdent` and `--wave1` (40 s): its 7 CSVs and 17 PNGs are byte-identical to `../wave2_round12/`. Its 17 SVGs match the ones it overwrote (kept in `../guard_round0/`) once matplotlib's per-save date and salted ids are removed: clip paths `p…`, markers `m…` and images `image…`. The 18 rasters embedded in `summary_inputs.svg` are byte-identical. The script's verdict line says "clip ids" for all three.
- The legend still reads "Balesdent 101 sites", now counted from the predictions.

An earlier run, `j_e3bhja` (5622435), removed only the clip-path ids and so reported every SVG as different; its CSVs and PNGs were byte-identical.

## Open questions

- **What goes to Dan.** Lean: the variant's pooled figure on the indirect NPP and radiocarbon estimates (`..._bomb_peak_soil_pooled_products.png`), which shows that no shared shift closes the gap, and one per-series figure (`..._bomb_peak_soil_series_lognormal.png`), which shows each minimum on its free fit. The default's figures stay as the record of the A_r edge.
