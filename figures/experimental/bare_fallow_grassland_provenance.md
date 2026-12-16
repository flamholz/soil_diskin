# bare_fallow_grassland.{png,svg}

- Made by: `python -m notebooks.experimental.bare_fallow_grassland_ensembles --plot-only`
  (station job j_i0gqki, 2026-12-16 Israel time), on oort, in a clone of
  `yinonbaron/101-site-rerun-code` at 5de3fd9 with this commit on top (rebased since onto 6521c37,
  whose changes touch only the experiment runner, not this figure's code). Bottom row: turnover time against
  steady-state mean age, each model's 95% normal ellipse of its draws in (log10 T, log10 A), on
  shared limits of 0.01-300 years (turnover) and 30-1e8 years (mean age); 36 of the 16,000 draws
  and parts of Fagnières' two ellipses fall outside and are clipped.
  Earlier versions (per-model figures with radiocarbon age, de373f6; both models with radiocarbon
  age, 23f1c4d and 6541b80; mean age on per-panel limits, 994361d) are in git history.
- Draws: `results/experimental/bare_fallow_grassland_ensemble.csv` (16,000 rows, md5 76e860d3…),
  made once by the same script without `--plot-only` (job j_mg3hcm, 2026-12-16 19:52 Israel time);
  it stays on oort in `/home/yinonmb/projects/item36_grassland_fits/repo`. Mean ages are computed
  from each draw's parameters at plot time.
- Inputs: `results/experimental/bare_fallow_rate_fits{,_bands}.csv` copied unchanged from the
  101-site re-run (job j_f2hb7q, step `bare_fallow_rate_fits` ok, written 2026-12-16 19:47 Israel
  time; md5 fc137cd2… and cba99a54…); `data/fujisaki2026/` (Fujisaki et al. 2026, not in git) and
  `data/14C_atm_annot.csv` (md5 bb753e1f…, the re-run's).
