"""Wave 1 of note 0003: per series, model and source of (T, Fm), the imposed prediction's error and log-time slopes.

Run: python docs/decisions/0003-bare-fallow-imposed-AT-check.py RESULTS_DIR OUT_CSV   (about a second)
RESULTS_DIR holds the saved outputs of bare_fallow_lognormal_collapse.py, bare_fallow_fl_collapse.py,
bare_fallow_age_turnover.py and bare_fallow_rate_fits.py (results/experimental of a run). Nothing is refitted:
each model is rebuilt from the parameters those scripts saved, and its exact survival 1 - cdfA(t) is
evaluated at the series' sampling times after year zero.

Columns of OUT_CSV: rmse of stock / first stock about the imposed survival (no free parameter);
mean_residual (data minus model); rmse_after_level = sqrt(rmse^2 - mean_residual^2), the RMSE left after one
additive shift; obs_slope (with its OLS standard error) and imposed_slope, each the OLS slope against
log10(years) over the same times, as in bare_fallow_age_turnover.py; free_rmse and free_n, the RMSE of the
fit to the decline from bare_fallow_rate_fits.csv (C0 fitted, year zero included).
The script stops if its lognormal survival differs from the saved one or its slopes from
bare_fallow_age_turnover.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress

from soil_diskin.continuum_models import LognormalDisKin, PowerLawDisKin

results, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for model in ['lognormal', 'fl']:
    series = pd.read_csv(results / f'bare_fallow_{model}_collapse_series.csv')
    points = pd.read_csv(results / f'bare_fallow_{model}_collapse_points.csv')
    for r in series.itertuples():
        if model == 'fl' and r.t_max_years / r.t_min_years < 1.01:
            # Historical exclusion, kept so wave 1's table stays as it was: Askov B3's FL fit sits at the shape
            # bound (t_max/t_min = 1.001; not a single exponential), where the collapse's approximate time
            # coordinate needs log(t_max/t_min) > Euler's constant. Wave 2 keeps all nine series exactly.
            continue
        part = points[(points.source == r.source) & (points.name == r.name)]
        years, ratio = part.years.to_numpy(), part.ratio.to_numpy()
        built = (LognormalDisKin(r.mu, r.sigma) if model == 'lognormal'
                 else PowerLawDisKin(r.t_min_years, r.t_max_years))
        survival = 1 - np.array([float(built.cdfA(t)) for t in years])
        if model == 'lognormal' and not np.allclose(survival, part.survival_exact, atol=1e-6):
            raise ArithmeticError(f'{r.source}, {r.name}: survival differs from the saved one')
        observed = linregress(np.log10(years), ratio)
        residual = ratio - survival
        rows.append(dict(
            model='powerlaw' if model == 'fl' else model, source=r.source, name=r.name, used=r.used,
            turnover_years=r.turnover_years, fm=r.fm, mean_age_years=float(built.A), n=len(years),
            rmse=np.sqrt(np.mean(residual**2)), mean_residual=residual.mean(), rmse_after_level=residual.std(),
            obs_slope=observed.slope, obs_slope_se=observed.stderr,
            imposed_slope=linregress(np.log10(years), survival).slope))
table = pd.DataFrame(rows)

check = table.merge(pd.read_csv(results / 'bare_fallow_age_turnover.csv'), on=['model', 'source', 'name'])
if not (len(check) == 32 and np.allclose(check.imposed_slope, check.calibrated_slope_per_log10_year)
        and np.allclose(check.obs_slope, check.measured_slope_per_log10_year)):
    raise ArithmeticError('slopes differ from bare_fallow_age_turnover.csv')

free = pd.read_csv(results / 'bare_fallow_rate_fits.csv').set_index(['model', 'name'])
table['free_rmse'] = [free.loc[key, 'rmse'] for key in zip(table.model, table.name)]
table['free_n'] = [free.loc[key, 'n'] for key in zip(table.model, table.name)]
table.to_csv(out, index=False)

pd.set_option('display.width', 250)
print(table.to_string(index=False, float_format=lambda v: f'{v:.3g}'))
print('\nmodel     source     series  RMSE: series equally | points equally   after one shift   '
      'shallower than data   |gap| > 2 SE   median gap')
for (model, source), g in table.groupby(['model', 'source']):
    gap = g.obs_slope - g.imposed_slope
    print(f'{model:9s} {source:10s} {len(g):3d}     {np.sqrt(np.mean(g.rmse**2)):.3f} | '
          f'{np.sqrt(np.sum(g.rmse**2 * g.n) / g.n.sum()):.3f}               '
          f'{np.sqrt(np.mean(g.rmse_after_level**2)):.3f}             {(gap < 0).sum()}/{len(g)}'
          f'                  {(gap.abs() > 2 * g.obs_slope_se).sum()}/{len(g)}        {gap.median():+.3f}')
