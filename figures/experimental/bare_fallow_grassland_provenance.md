# bare_fallow_grassland_{lognormal,powerlaw}.{png,svg}

- Made by: `python -m notebooks.experimental.bare_fallow_grassland_ensembles --n-jobs 4`
  (station job j_mg3hcm, 2026-12-16 19:52 Israel time), on oort, in a clone of
  `yinonbaron/101-site-rerun-code` with this commit on top.
- Inputs: `results/experimental/bare_fallow_rate_fits{,_bands}.csv` copied unchanged from the
  101-site re-run (job j_f2hb7q, step `bare_fallow_rate_fits` ok, written 2026-12-16 19:47 Israel
  time; md5 fc137cd2… and cba99a54…); `data/fujisaki2026/` (Fujisaki et al. 2026, not in git) and
  `data/14C_atm_annot.csv` (md5 bb753e1f…, the re-run's).
- The draws (`results/experimental/bare_fallow_grassland_ensemble.csv`, 16,000 rows) stay on oort
  in `/home/yinonmb/projects/item36_grassland_fits/repo`.
