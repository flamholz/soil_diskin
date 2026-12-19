# 0004: Error maps over scaled radiocarbon age and turnover, bare fallows (Dan's scan)

Date: 2026-12-18. Branch: `yinonbaron/bare-fallow-imposed-AT-check`, after `4a9acfa`. Item 62. Follows note 0003 (the imposed check).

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

One difference: the check's lognormal calibration bounds σ ≤ 5, where the Balesdent scan's lognormal goes to σ = 14. So the lognormal maps have more blank cells at large A_r and large T.

**A here is A_r, not the mean age.** As in the Balesdent scan, the scaled age is the radiocarbon age A_r = −8267 ln Fm. The check's `factors.csv` (note 0003) instead moved the models' mean age A, one factor at a time.

## Design (Lead's defaults, where the Balesdent scan does not settle them)

- Two sources: the indirect estimates of NPP and radiocarbon (the base set, all nine series) and the site data. The site data are the site's values where it has any, and indirect estimates elsewhere (Versailles, Grignon and Fagnières copy the indirect-estimate grid).
- Maps:
  - Pooled: grassland-prior (4 series), arable-prior (5) and all nine, for both models. One figure per source.
  - Per series: one map per series and model, on the indirect-estimate factors. On each, the free fit's best (T, Fm) as a cross, with the check's 95% ellipse of its draws in (log10 T, Fm) dotted, and the site-data (T, Fm) as a red diamond.
- Coordinates of a point: c_T = T/T_measured and c_Ar = ln Fm / ln Fm_measured. When the two Fm lie on opposite sides of 1, no positive c_Ar reaches the point. It is then drawn as a triangle on the bottom edge, since c_Ar → 0 takes Fm to 1 and the point lies beyond. Any other point off the map is a triangle on the nearest edge.
- Marks on every map:
  - (1, 1), the measured values;
  - the minimum (star);
  - the contour 5% above the minimum (Balesdent's);
  - a pink dashed contour at the free fit's RMSE, its curve reset to 1 at the same dates (the check's `free_rmse_anchored`), pooled over the dates as the map is. It appears only where some cell falls below it.
- One colour scale per figure. It is logarithmic where the RMSE spans more than tenfold (the per-series figures) and linear otherwise (the pooled ones).
- **Blank cells (the caption's rule).** A cell is grey where the calibration finds no exact match to (c_T T, Fm^c_Ar), meaning any status other than `calibrated`:
  - lognormal: no (μ, σ) within its bounds (σ from 0.01 to 5, the mean log rate from −15 to 10) gives that T and Fm;
  - power law: Fm has no root on its width grid (ln(t_max/t_min) up to 600) at that T.
  - On pooled maps, a cell is grey where any series is.

## Runs (oort)

The runs are in `/home/yinonmb/projects/item45_wave2/repo`, with the 101-site run's `.venv`. Code arrives as git bundles (`s1`–`s3.bundle`). `PROVENANCE.txt` beside the repo records each run.

- **`j_iptpge`** (bc99821), timing run: `--only Rothamsted --n-jobs 12`. It took 41 s for 4 × 6,561 cells, so about 5 minutes for the Balesdent grid and about 20 for the widened one, both under the 2-hour stop.
- **`j_6opevp`** (bc99821): the full scan on the Balesdent grid (10^±1), 5.4 min. Its outputs were copied to `../scan62_round0/`. Minima sat on that grid's edge:
  - for each model, at 7 of 9 series: at c_Ar = 0.1 at six of them, and at Rothamsted on c_Ar = 10;
  - at 3 of 6 pooled maps with indirect estimates, and at 6 of 6 with site data.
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

**The check is untouched.** Its seven CSVs were copied to `wave2_round11/` before the runs, with its 17 PNGs. After `j_6opevp` and after `j_ycbetr`, all seven CSVs were byte-identical and all 17 PNGs pixel-identical.

**Tests.** `tests/test_bare_fallow_ar_turnover_scan.py`:

- The saved (1, 1) cell of all 36 series, model and source rows has the check's T and Fm exactly, and its RMSE to 1e-12. The test reads both saved tables, so it runs where they are, and skips elsewhere.
- Pooling: dates weighted equally (2 and 6 dates, so series-equal pooling would differ), series equally beside it, and a blank cell when one series is blank.

## Result

Each cell below gives the RMSE of C(t)/C(0), "×a, ×b" for c_T and c_Ar, and "edge" for a minimum on the widened grid's edge.

### Pooled (dates weighted equally)

| Group | Model | Source | RMSE at (1, 1) | Minimum at | RMSE there | Free fit (reset to 1) |
|---|---|---|---|---|---|---|
| all nine | lognormal | indirect estimates | 0.076 | ×1.5, ×0.71 | 0.074 | 0.030 |
| all nine | power law | indirect estimates | 0.112 | ×2.8, ×0.94 | 0.077 | 0.030 |
| grassland-prior | lognormal | indirect estimates | 0.119 | ×0.60, ×0.01 (edge) | 0.113 | 0.026 |
| grassland-prior | power law | indirect estimates | 0.126 | ×1.5, ×0.01 (edge) | 0.121 | 0.026 |
| arable-prior | lognormal | indirect estimates | 0.057 | ×2.8, ×0.056 | 0.043 | 0.031 |
| arable-prior | power law | indirect estimates | 0.107 | ×4.0, ×0.040 | 0.042 | 0.031 |
| all nine | lognormal | site data | 0.097 | ×0.89, ×0.01 (edge) | 0.085 | 0.030 |
| all nine | power law | site data | 0.110 | ×1.6, ×0.01 (edge) | 0.101 | 0.030 |
| grassland-prior | lognormal | site data | 0.134 | ×0.50, ×0.01 (edge) | 0.119 | 0.026 |
| grassland-prior | power law | site data | 0.137 | ×1.3, ×0.01 (edge) | 0.132 | 0.026 |
| arable-prior | lognormal | site data | 0.082 | ×1.1, ×0.01 (edge) | 0.068 | 0.031 |
| arable-prior | power law | site data | 0.100 | ×1.8, ×0.01 (edge) | 0.089 | 0.031 |

### Per series (indirect estimates)

"Within one step" asks whether the minimum lies within one grid step (0.025 decades) of the free fit's best on both axes.

| Series | Model | RMSE at (1, 1) | Minimum at | RMSE there | Free fit (reset to 1) | Free fit at | Within one step |
|---|---|---|---|---|---|---|---|
| Rothamsted | lognormal | 0.163 | ×0.32, ×28 | 0.030 | 0.030 | ×0.28, ×27 | no (2 steps in T) |
| Versailles | lognormal | 0.150 | ×0.05, ×0.01 (edge) | 0.060 | 0.016 | ×2.2; Fm 1.110, other side of 1 | no |
| Grignon | lognormal | 0.066 | ×5.6, ×5.6 | 0.012 | 0.013 | ×5.2, ×5.5 | no (1.3 steps in T) |
| Fagnières | lognormal | 0.085 | ×4.2, ×0.01 (edge) | 0.038 | 0.038 | ×5.1; Fm 1.029, other side of 1 | no |
| Ultuna | lognormal | 0.043 | ×2.8, ×0.01 (edge) | 0.030 | 0.022 | ×7.1; Fm 1.068, other side of 1 | no |
| Askov B3 | lognormal | 0.067 | ×3.3, ×0.01 (edge) | 0.036 | 0.023 | ×7.7; Fm 1.123, other side of 1 | no |
| Askov B4 | lognormal | 0.057 | ×2.5, ×0.01 (edge) | 0.037 | 0.032 | ×5.6; Fm 1.105, other side of 1 | no |
| Bad Lauchstädt | lognormal | 0.060 | ×0.28, ×4.7 | 0.040 | 0.041 | ×0.14, ×5.1 | no (12 steps in T, along a flat valley) |
| Colmar | lognormal | 0.042 | ×0.71, ×0.01 (edge) | 0.037 | 0.029 | ×2.8; Fm 1.116, other side of 1 | no |
| Rothamsted | power law | 0.124 | ×0.63, ×33 | 0.029 | 0.029 | ×0.63, ×34 | yes |
| Versailles | power law | 0.112 | ×0.27, ×0.01 (edge) | 0.071 | 0.016 | ×2.4; Fm 1.115, other side of 1 | no |
| Grignon | power law | 0.124 | ×6.3, ×6.3 | 0.012 | 0.013 | ×5.9, ×6.1 | no (1.2 steps in T) |
| Fagnières | power law | 0.140 | ×5.3, ×0.01 (edge) | 0.037 | 0.038 | ×5.8; Fm 1.031, other side of 1 | no |
| Ultuna | power law | 0.079 | ×4.2, ×0.01 (edge) | 0.033 | 0.023 | ×7.4; Fm 1.074, other side of 1 | no |
| Askov B3 | power law | 0.125 | ×4.7, ×0.01 (edge) | 0.036 | 0.024 | ×7.5; Fm 1.119, other side of 1 | no |
| Askov B4 | power law | 0.114 | ×4.0, ×0.01 (edge) | 0.035 | 0.032 | ×5.7; Fm 1.107, other side of 1 | no |
| Bad Lauchstädt | power law | 0.111 | ×1.8, ×8.9 | 0.039 | 0.040 | ×1.6, ×8.8 | no (2 steps in T, along a flat valley) |
| Colmar | power law | 0.058 | ×1.8, ×0.01 (edge) | 0.036 | 0.029 | ×2.9; Fm 1.114, other side of 1 | no |

The site-data rows are in `summary.csv`. They differ only where the site data differ:

- Rothamsted: lognormal minimum ×0.014, ×0.01 (edge), 0.043; power law ×0.11, ×0.01 (edge), 0.053.
- Ultuna: lognormal ×0.28, ×0.01 (edge), 0.030; power law ×0.42, ×0.01 (edge), 0.033.
- Bad Lauchstädt: lognormal ×0.079, ×1.4, 0.040; power law ×0.56, ×2.5, 0.039.
- Colmar: lognormal ×0.60, ×0.01 (edge), 0.037; power law ×1.5, ×0.01 (edge), 0.036.
- Askov: as with the indirect estimates, to 0.001.

**Why the minimum misses the free fit.**

- **At 7 of 9 series the free fit is out of reach.** The free fits hold Fm 1.03–1.12 in 2000, which means bomb-enriched carbon. Where the measured Fm is below 1 (Versailles, Fagnières, Ultuna, Askov, Colmar), Fm^c_Ar stays below 1 for every positive c_Ar. The minimum then runs to the bottom edge, where c_Ar → 0 takes Fm to 1. That edge cannot be closed by widening:
  - at c_Ar = 0.01, Fm is already within 0.1% of 1 (Ultuna 0.924^0.01 = 0.9992);
  - from the Balesdent grid's edge (c_Ar = 0.1) to the widened one's (0.01), the lognormal minimum barely moved at the series whose T stayed inside: Fagnières 0.03762 → 0.03759, Askov B3 0.0364 → 0.0363, Colmar 0.0372 → 0.0372, Ultuna 0.0315 → 0.0305.
- **Where the free fit is in reach, the minimum sits next to it.** These are Rothamsted and Grignon (measured Fm above 1) and Bad Lauchstädt (the free fit's Fm below 1). The minimum's RMSE equals the free fit's or is slightly lower: the scan holds C(0) at 1, where the free fit also fits C0 and year zero. That is why it lies 1–2 steps off in T. Bad Lauchstädt's minimum lies along a long, flat valley; its free fits constrain little (note 0003).

### Reading: (a) or (b)?

- **Per series, (a).** Once T and A_r are moved, both models fit each decline about as well as the free fits.
  - Rothamsted, Grignon, Fagnières and Bad Lauchstädt reach their free fit's RMSE (ratio 0.96–1.00).
  - Askov B4, Colmar and Ultuna come within 1.1–1.45 times it, and Askov B3 within 1.49–1.55. All four of these stop at the Fm = 1 edge.
  - Only Versailles stays far off: 0.060–0.071 against 0.016. It needs Fm 1.11, which the scaling cannot reach from 0.988.
- **The shifts are large and point both ways**, unlike Balesdent's.
  - Balesdent: T × 0.7–2.5 and A_r × 0.5–0.75, for a 4–9% gain.
  - Fallows, T: 2.5–6.3 times longer at five series (Grignon, Fagnières, Ultuna, both Askov plots), 0.7–1.8 times at Colmar, and 0.05–0.63 times at Rothamsted and Versailles.
  - Fallows, A_r: driven to zero or past it, to Fm at or above 1, at seven series. Rothamsted and Grignon, already near Fm 1, want Fm higher still (A_r × 5.6–33 of a small negative age). Bad Lauchstädt alone wants an older A_r (× 4.7–8.9).
- **Pooled, (b).** No common shift fixes the group.
  - All nine: the RMSE goes from 0.076 to 0.074 (lognormal) and from 0.112 to 0.077 (power law), against 0.030 for the free fits.
  - Grassland-prior: 0.119–0.126 falls only to 0.113–0.121, because Rothamsted and Versailles want T shorter while Grignon and Fagnières want it longer.
  - Arable-prior, the exception: the indirect estimates go from 0.057 and 0.107 to 0.043 and 0.042 (free fits 0.031). That takes T × 2.8–4 and A_r × 0.04–0.06, so Fm near 1.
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
- Outputs take the name `bare_fallow_ar_turnover_scan_bomb_peak_soil_*`. The summary adds `reference_fm`, `reference_apparent_age_years` and `reference_pool_turnover_years`, as the Balesdent variant's does. The default's outputs are untouched.
- The variant's figures are laid out for a phone: two maps across, the colour bar under them, and the series figure's legend in its tenth cell. The default figures keep their layout.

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

**Pooled (indirect estimates, dates weighted equally).** "×a, ×b" is c_T, c_Ar.

| Group | Model | RMSE at (1, 1) | Minimum at | RMSE there | Free fit (reset to 1) |
|---|---|---|---|---|---|
| all nine | lognormal | 0.076 | ×5.3, ×0.50 | 0.065 | 0.030 |
| all nine | power law | 0.112 | ×5.6, ×0.47 | 0.065 | 0.030 |
| grassland-prior | lognormal | 0.119 | ×4.0, ×0.50 | 0.108 | 0.026 |
| grassland-prior | power law | 0.126 | ×5.0, ×0.45 | 0.108 | 0.026 |
| arable-prior | lognormal | 0.057 | ×5.3, ×0.56 | 0.039 | 0.031 |
| arable-prior | power law | 0.107 | ×5.6, ×0.53 | 0.040 | 0.031 |

With site data: all nine 0.097 → 0.094 (lognormal, ×0.53, ×1.06) and 0.110 → 0.106 (power law, ×1.2, ×1.3); grassland-prior 0.134 → 0.126 and 0.137 → 0.128; arable-prior 0.082 → 0.078 and 0.100 → 0.090.

**Per series (indirect estimates).** "Fm there" is the Fm at the minimum; the measured Fm is in the default's table above.

| Series | Model | RMSE at (1, 1) | Minimum at | Fm there | RMSE there | Free fit (reset to 1) | Free fit at |
|---|---|---|---|---|---|---|---|
| Rothamsted | lognormal | 0.163 | ×0.28, ×0.67 | 1.068 | 0.030 | 0.030 | ×0.28, ×0.66 |
| Versailles | lognormal | 0.150 | ×2.2, ×0.42 | 1.112 | 0.016 | 0.016 | ×2.2, ×0.43 |
| Grignon | lognormal | 0.066 | ×5.6, ×0.71 | 1.066 | 0.012 | 0.013 | ×5.2, ×0.73 |
| Fagnières | lognormal | 0.085 | ×6.0, ×0.79 | 1.035 | 0.037 | 0.038 | ×5.1, ×0.83 |
| Ultuna | lognormal | 0.043 | ×7.5, ×0.47 | 1.066 | 0.022 | 0.022 | ×7.1, ×0.47 |
| Askov B3 | lognormal | 0.067 | ×7.9, ×0.40 | 1.118 | 0.023 | 0.023 | ×7.7, ×0.37 |
| Askov B4 | lognormal | 0.057 | ×7.5, ×0.38 | 1.123 | 0.025 | 0.032 | ×5.6, ×0.45 |
| Bad Lauchstädt | lognormal | 0.060 | ×0.30, ×1.9 | 0.752 | 0.040 | 0.041 | ×0.14, ×2.0 |
| Colmar | lognormal | 0.042 | ×3.2, ×0.40 | 1.122 | 0.028 | 0.029 | ×2.8, ×0.43 |
| Rothamsted | power law | 0.124 | ×0.60, ×0.60 | 1.083 | 0.029 | 0.029 | ×0.63, ×0.58 |
| Versailles | power law | 0.112 | ×2.2, ×0.42 | 1.112 | 0.016 | 0.016 | ×2.4, ×0.41 |
| Grignon | power law | 0.124 | ×6.3, ×0.67 | 1.074 | 0.012 | 0.013 | ×5.9, ×0.69 |
| Fagnières | power law | 0.140 | ×6.3, ×0.79 | 1.035 | 0.037 | 0.038 | ×5.8, ×0.81 |
| Ultuna | power law | 0.079 | ×7.9, ×0.45 | 1.074 | 0.022 | 0.023 | ×7.4, ×0.44 |
| Askov B3 | power law | 0.125 | ×7.5, ×0.40 | 1.118 | 0.024 | 0.024 | ×7.5, ×0.39 |
| Askov B4 | power law | 0.114 | ×7.5, ×0.38 | 1.123 | 0.025 | 0.032 | ×5.7, ×0.44 |
| Bad Lauchstädt | power law | 0.111 | ×1.7, ×3.0 | 0.568 | 0.039 | 0.040 | ×1.6, ×2.9 |
| Colmar | power law | 0.058 | ×3.2, ×0.42 | 1.117 | 0.028 | 0.029 | ×2.9, ×0.44 |

- **The minimum now sits on the free fit**, within 1.5 grid steps on both axes at 12 of 18 rows. The rest lie 1.8–2.8 steps off in T (Fagnières and Colmar lognormal, Colmar power law), along Bad Lauchstädt's flat valley (13 steps in T, lognormal), or at Askov B4 (5 steps in T, 3 in age), whose minimum is a fifth below the free fit's RMSE: the scan holds C(0) at 1, where the free fit also fits C0 and year zero.
- **Its RMSE is the free fit's:** 0.79–1.02 times it, at every series and both models.
- **Site data** change the factors only at Rothamsted, Ultuna, Bad Lauchstädt and Colmar, where the site's T or Fm differ. The minimum's RMSE stays within 0.001 of the indirect estimates' at every series.

**Against Balesdent.** The Balesdent scan's bulk minimum (99 records), in its default convention: lognormal T × 0.71, A_r × 0.75, RMSE 0.106 → 0.101; power law T × 2.5, A_r × 0.47, 0.116 → 0.106. Under this same bomb-peak variant (its `bomb_peak_soil/summary.csv`): lognormal T × 1.0, age × 0.84, 0.106 → 0.101; power law T × 2.7, age × 0.75, 0.116 → 0.104. The common shift there gains 5–11%; here, pooled over all nine, 15% (lognormal) and 42% (power law), and still stops at twice the free fits' RMSE.

### Reading with the variant: (a) or (b)?

The variant settles what the default left open at 7 series, and does not change the reading.

- **Per series, (a) is possible.** With its own T and A_r moved, each model fits each fallow as well as its free fit (0.79–1.02 times its RMSE, at all 18 rows). So neither model's shape is ruled out by any single fallow.
- **But each series needs its own inputs.**
  - Fm: 1.03–1.12 at the minimum at eight series, against 0.92–1.01 measured: more bomb carbon than the radiocarbon map shows. Bad Lauchstädt alone wants less (0.57–0.75 against 0.94).
  - T: × 0.28–0.60 at Rothamsted, × 2.2–3.2 at Versailles and Colmar, × 5.6–7.9 at the other five arable and grassland series, and × 0.30 or × 1.7 at Bad Lauchstädt.
- **Pooled, no common shift does it.** All nine: 0.076 → 0.065 (lognormal) and 0.112 → 0.065 (power law), against 0.030 for the free fits. Grassland-prior stays near 0.108 against 0.026, because Rothamsted wants T shorter and the others longer. Arable-prior comes closest: 0.039–0.040 against 0.031, with T × 5.3–5.6 and age × 0.53–0.56.
- **So, against Dan's two cases:** the models can be right only if each site's T and A_r are wrong in its own way; one shared error in A and T, the kind Balesdent's scan found, does not explain the fallows. Whether the site inputs are wrong, or the models' age structure is (b), the scan cannot tell apart.

### Final check of the variant

`j_rrzdmm` (4beb207; the commit that lands differs from it only in this paragraph), `bash ../run_bomb_final.sh` on oort:

- ruff 0.15.17 on the script and its test: all checks passed;
- `--figures-only` for both scalings, then: the variant's three tables byte-identical to `j_bfq1sw`'s and its four PNGs pixel-identical to `j_uwdmbq`'s; the default's three tables byte-identical and four PNGs pixel-identical to `scan62_round3/`; the check's seven CSVs and 17 PNGs identical to `wave2_round11/`;
- pytest of this scan's test (now four tests, the unit cell for both scalings and the variant's mapping), `test_experiment_module_attributes` and the check's reference and regime tests: 26 passed.

## Open questions

- **What goes to Dan.** Lean: the variant's pooled figure on the indirect estimates (`..._bomb_peak_soil_pooled_products.png`), which shows that no shared shift closes the gap, and one per-series figure (`..._bomb_peak_soil_series_lognormal.png`), which shows each minimum on its free fit. The default's figures stay as the record of the A_r edge.
