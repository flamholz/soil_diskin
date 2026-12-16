# bare_fallow_grassland.{png,svg}

- Made by: `python -m notebooks.experimental.bare_fallow_grassland_ensembles --plot-only`
  (station job j_vkgll7, 2026-12-16 Israel time), on oort, in a clone of
  `yinonbaron/101-site-rerun-code` with this commit on top. Bottom row: turnover time against
  steady-state mean age, each model's 95% normal ellipse of its draws in (log10 T, log10 A).
  Earlier versions (per-model figures with radiocarbon age, c0556fe; both models with radiocarbon
  age, d1b1b21 and 64d1782) are in git history.
- Draws: `results/experimental/bare_fallow_grassland_ensemble.csv` (16,000 rows, md5 76e860d3…),
  made once by the same script without `--plot-only` (job j_mg3hcm, 2026-12-16 19:52 Israel time);
  it stays on oort in `/home/yinonmb/projects/item36_grassland_fits/repo`. Mean ages are computed
  from each draw's parameters at plot time.
- Inputs: `results/experimental/bare_fallow_rate_fits{,_bands}.csv` copied unchanged from the
  101-site re-run (job j_f2hb7q, step `bare_fallow_rate_fits` ok, written 2026-12-16 19:47 Israel
  time; md5 fc137cd2… and cba99a54…); `data/fujisaki2026/` (Fujisaki et al. 2026, not in git) and
  `data/14C_atm_annot.csv` (md5 bb753e1f…, the re-run's).
