# 0005: Commit the 101-site outputs that item 27 left on oort

Date: 2026-12-20. Branch: `yinonbaron/kinetics-101-sites`, from `a4cd300` (`yinonbaron/bare-fallow-imposed-AT-check`) with `yinonbaron/101-site-rerun-code` (`1bfd1e6`) merged in. Item 68.

## Goal

Yinon ruled "Follow main's 101" (2026-12-16, item 8). The committed kinetics tables (`lognormal_kinetics_*`, `powerlaw_alpha1_kinetics_*`) still held 99 bulk records on every branch, so `npp_scaling_sensitivity.py` stopped at its own baseline check, and its committed records were 99-site too.

## Cause and class

The schedule was not the cause: `experiment_run.STEPS` runs `plot_lognormal_kinetics`, `plot_powerlaw_kinetics` and `npp_scaling_sensitivity`, and item 27's run (`j_ot9kh9`, 97 steps, all ok) wrote their 101-site versions. It wrote them into oort's working trees (`soil_diskin_rerun_101_20261216/repo-exp`, and the pipeline's figures in `repo/`), and no stage of `0002-rerun-101-sites.sh` carried any output into a commit; only code was pushed.

**Class:** a committed output stays at October's 99 sites whenever item 27's run remade it, because the run's outputs never left oort's working trees and nothing in git noticed a table of another cohort.

**Members:** 211 tracked files under `figures/` that cohort-reading steps remade (every experiment step but the bare-fallow, Rothamsted, synthetic-recovery and CENTURY ones, which do not read the Balesdent cohort), the pipeline's `figures/fig1–3`, `figS1–S8`, `fig4b_powerlaw_alpha1*`, and the old-numbering Figure 4 (`figures/fig4.*`), plus 26 tracked files whose script now writes another name: `sigma_vs_powerlaw_ratio_99_sites` and `age_vs_radiocarbon_age_99_sites` (the count left the names, note 0002), `site_*rate_distributions_0*` and `site_soft_cutoff_alpha_scan_rates_0_kge*` (now named by site_id, `N100`, 56dc569), `median_mode/rate_approximations_record_{3,8,54}` (now `N004`, `N062`, `N073`), and `median_mode/median_mode_record_{3,8,54}` (the quantile rule picks rows 16, 55 and 71 of 101).

## Fix

- `experiment_run check-outputs` (`check_outputs`), against `soil_diskin/experimental/bulk_cohort.csv` (the 101 records of step 01's table, by row, site_id, place, duration and f_new; `check-inputs` refuses a run whose step 01 table is not these records):
  - every tracked table under `figures/` with one row per bulk record (a latitude and `Duration_labeling`, `site_row`, `source_row` or `source_index`; the `bulk` rows of a table that also holds layers) must hold each of the cohort's records exactly once, by every key column it carries, for each model, NPP multiplier, vegetation lag or shared alpha it repeats: none missing, none twice, none other;
  - every summary table states the cohort's counts where it speaks of the bulk cohort as a whole: `N`, `n`, `n_records`, `n_fits`, `records` must be 101 and `n_sites`, `n_locations`, `distinct_coordinate_pairs` 74, in rows that say bulk (or every row of a file named for bulk or beside a bulk-record table), not in rows of a land-use, group, decile or bin subset; so must a JSON summary's top level, unless it speaks only of depth or layers.
  - Review round 1 found that the first version, which counted rows only, passed October's `figures/fig4.csv` (bulk `N` 99), October's `npp_scaling_sensitivity/metrics.csv` (bulk `n` 99) and each 99-row kinetics table padded with two duplicate rows. `test_the_output_check_fails_each_stale_output_the_review_named` puts each of the four alone in a repository: each passed the check at `7e9ca5e` (the test failed 4 of 4 there) and fails it now, while its committed version passes. On October's whole tree (`a4cd300`) the check names every 99-site table and both JSON summaries; on this commit's it finds nothing (`test_every_committed_bulk_table_holds_the_agreed_cohort`). `test_the_output_check_names_a_table_of_another_cohort_and_passes_the_agreed_one` covers 99 records, two records written twice, one model short, a stale summary row, a stale JSON count, and controls that pass (layer tables and summaries, a land-use subset row, a fitted alpha, 1-based rows); `test_101_records_other_than_the_agreed_ones_are_refused` changes one f_new in step 01's table.
  - The first version's own test, `test_every_committed_bulk_table_holds_the_agreed_cohort`, failed on `5c5196f` with 11 tables (the four named and seven siblings: `age_vs_radiocarbon_age_99_sites`, `bulk_log_rate_moments`, `generalized_powerlaw_exact_scaling_optima`, `lognormal_age_collapse/site_data`, `median_mode/site_diagnostics`, `sigma_vs_powerlaw_ratio_99_sites`, `site_turnover_temperature_overlay`, `vegetation_lag_sensitivity/records`) and passes after.
- `0005-commit-101-site-outputs.sh` remakes the members at this commit on oort and `0005-compare.py` compares them with item 27's and stages them; the outputs were committed in one commit from oort and brought back by bundle.

## Runs (oort, `/home/yinonmb/projects/item68_kinetics_101`)

| Stage | Job | Commit | Result |
|---|---|---|---|
| setup: item 27's pipeline `results/` and `data/` copied (dates kept), the ISRaD NPP cache, `check-inputs --after-pipeline` | `j_wfajhr` | `a02a312` | the agreed cohort and the recorded NPP tables |
| experiments: 72 cohort-reading steps | `j_p7ngqk` | `08e47e7` | 72 ok, 0 failed, 0 skipped (about 40 minutes, 12 cores) |
| pipeline: 13 Snakemake plot rules, only those allowed; `fig4.py` from `2ae24a3`, as item 44 ran it | `j_egh2pd` | `cdbf141` | ok (`j_kejs7l`, `j_crurcy` failed on the script's own symlink, since fixed) |

`08e47e7` and `cdbf141` differ only in the pipeline stage of the shell script; `cdbf141`'s tree is `5c5196f`'s.

## Against item 27's outputs

Of 261 files, 163 are byte-identical to item 27's (62 CSV, 1 gzip, 7 JSON, 93 PNG), 93 are vector files (38 PDF, 55 SVG, which embed their date and generated ids), and 5 differ, each with its cause (below). Review round 1 asked for this to be recounted from the files rather than from `0005-compare.py`'s summary: `0005-recount.py` takes only the list of paths from that report and compares each committed file with item 27's copy on its own (`j_o6p3rc`, at `8ebdc53`). It finds the same 163, 93 and 5. Of the 55 SVGs, 54 are identical to item 27's once the date and matplotlib's hashed ids are blanked; the other is `fig4b_powerlaw_alpha1_vegetation_age.svg`, below. All 55 SVGs this branch commits render (macOS QuickLook, none blank, each parses as XML).

The five that differ:

- `npp_scaling_sensitivity/settings.json`: the source hashes of `lognormal.py` and `powerlaw_calibration.py`, which item 62 changed after item 27 (their defaults reproduce the old fits: `records.csv` and `metrics.csv` are byte-identical to item 27's).
- `fig4b_powerlaw_alpha1_vegetation_age.{csv,png}` and `_by_depth.csv` (and its SVG): item 27's run never remade them (not in the default graph); its copy is October's.
- `figS5.png` (0.03% of pixels): its binned error bars are seaborn's unseeded bootstrap (`figS5.py`, `regplot(..., x_bins=..., ci=95)`).

## What moved

- The 97 records October and main share agree in both bulk kinetics tables to rounding, which is identical at the precision reported: the largest differences are 1.59e-14 in μ (4e-13 relative) and 1.57e-9 years in t_max (8e-15 relative). They are not identical to the bit: 3 lognormal rows and 37 FL rows of the 97 match exactly. (Review round 1 found this note's first wording, "identical ... (to 1e-14)", wrong for t_max.) Two October records, each a mean over two land uses at one place and duration, are now two records each: Dalal et al. 2005, Australia (−27.98°, 148.55°, 20 years): crop N002 and grassland N001; Osher et al. 2003, Hawaii (19.47°, −155.28°, 90 years): crop N097 and grassland N096.
- Depth-resolved tables (635 layers) agree to rounding in the kinetics and NPP tables, again identical at the precision reported but not to the bit: the kinetics tables differ by at most 1.4e-12 relative (μ; t_max by 4.4e-7 years, 2e-14 relative; 6 lognormal and 127 FL layers of 635 match exactly), and the NPP sensitivity's depth rows by at most 7e-15 relative, apart from the fits' own residuals, which are about 1e-14 either way. Figure 4, Figures S1–S8 and `fig4b_*` were October's in git, so they also move by item 27's other changes (main's atmosphere tail and Earth Engine NPP), not by the count alone.
- The Balesdent A_r × T scan (quoted in note 0004 at 99 records): lognormal minimum T × 0.67, A_r × 0.79, RMSE 0.1018 against 0.1056 unscaled (was 0.71, 0.75, 0.1015 against 0.1058); FL T × 2.5, A_r × 0.53, 0.1063 against 0.1171 (was 2.5, 0.47, 0.1057 against 0.1163). Depth-resolved unchanged.

## Left as they are

- Tracked outputs no scheduled step makes, still October's: `fig3_clm45_normalization`, `fig3_sasu`, `fig3_weibull`, `fig_13C`, `fig4_bulk_layers{,_no_layered_soilgrids}.{pdf,svg}` (the step writes only PNG and CSV), `lognormal_param_env_corr_*`, `powerlaw_radiocarbon_log_age`, `sigma_vs_powerlaw_*_99_sites` (analytical, theory, τ_max), `sigma_vs_powerlaw_ratio_linearization`, `site_kpk_distributions_0_*`, `site_rate_distributions_0_three_models_loglog`, `site_soft_cutoff_alpha_scan_rates_0{,_rmse}*`, `ar_turnover_scaling/unmatched_records_examples.csv`, and `docs/notes/modeling/figures/sigma_vs_powerlaw_ratio_single_panel.png`.
- Remade files never tracked (65, listed by `0005-compare.py`), among them `figures/fig3.csv` and `figures/experimental/fig4_new.png`.
- Notes that quote 99-site numbers in prose (`lognormal_mu_sigma_correlation_theory.md`, `lognormal_time_renormalization.md`, `bulk_log_rate_shuffle.md`, `atmospheric_lognormal_variants.md`, note 0004's Balesdent figures above).
