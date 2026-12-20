"""The scan's raised caps, checked: the cells calibrated before keep their model, and the grey cells lie above the ceiling.

Run: python -m notebooks.experimental.bare_fallow_ar_turnover_scan_caps_check BEFORE [--after DIR] [--n-jobs 12]
BEFORE holds the scan's two grid CSVs made with the packages' caps (the scan before commit 1a3002a); --after holds
the ones made with the scan's caps (CAPS; default results/experimental). Decision note:
docs/decisions/0004-bare-fallow-ar-turnover-scan.md, "The caps raised".

Kept models. With T fixed, the mean age A fixes both parameters of either model. A cell calibrated before keeps its
model when it is calibrated now with the same A and RMSE, to TOLERANCE (relative on A, absolute on RMSE). The
lognormal's wider radiocarbon grid moves both by less than that; the power law's widths move neither.

The ceiling. The highest Fm any steady state of the model holds at T, within the scan's caps, found at each T of the
grids. Lognormal: the most of 2000 values of sigma over its range at that T (mu = sigma^2 / 2 - ln T within the caps),
then polished between the neighbours of the best. Power law: the most over the scan's widths below 200, polished the
same way (Fm falls past its peak, at widths of a few units, as ln(w) / w). Each with the calibration's own
radiocarbon evaluator. A grey cell lies above the ceiling when its Fm exceeds it. As a check on the ceiling from the
other side, no calibrated cell may exceed it by more than TOLERANCE (relative).

Writes bare_fallow_ar_turnover_scan_caps_check.csv beside the grids it checks (--after), one row per scaling and
model, prints it, and exits with status 1 if a cell calibrated before moved or is grey now, a grey cell lies at or
below the ceiling, or a calibrated cell lies above it.
"""

import argparse
from importlib import import_module
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from scipy.special import exp1

from notebooks.experimental.bare_fallow_ar_turnover_scan import CAPS, RESULTS, SCAN, VARIANTS
from notebooks.experimental.bare_fallow_imposed_check import MODELS, radiocarbon_tools
from soil_diskin.experimental.pipeline_tables import read_output
from soil_diskin.powerlaw_calibration import WidePowerLaw

KEY = ['name', 'model', 'source', 'c_T', 'c_Ar']
TOLERANCE = 1e-9
CEILING_WIDTHS = CAPS['width_grid'][CAPS['width_grid'] < 200.]


def tools():
    """The calibration's radiocarbon evaluators with the scan's caps: lognormal Fm(mu, sigma), power-law Fm(model)."""
    return radiocarbon_tools(2000., CAPS['lognormal_bounds'], CAPS['lognormal_tails'])[1:]


def highest(fm, grid):
    """The most fm(x) over a grid, polished between the neighbours of the grid's best."""
    values = np.array([fm(x) for x in grid])
    best = int(np.argmax(values))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    polish = minimize_scalar(lambda x: -fm(x), bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12))
    return max(values[best], -polish.fun)


def ceiling(model_name, turnover):
    """The highest Fm any steady state of the model holds at T = turnover years, within the scan's caps."""
    lognormal_fm, powerlaw_fm = tools()
    log_t = np.log(turnover)
    if model_name == 'lognormal':
        (mu_lo, sigma_lo), (mu_hi, sigma_hi) = CAPS['lognormal_bounds']
        top = min(sigma_hi, np.sqrt(2 * (mu_hi + log_t)) * (1 - 1e-12))
        bottom = max(sigma_lo, np.sqrt(max(2 * (mu_lo + log_t), 0.)) * (1 + 1e-12))
        return highest(lambda sigma: lognormal_fm(sigma**2 / 2 - log_t, sigma), np.linspace(bottom, top, 2000))

    def fm(width):
        ratio = np.exp(-width)
        return powerlaw_fm(WidePowerLaw(turnover / (np.exp(ratio) * exp1(ratio)), width))
    return highest(fm, CEILING_WIDTHS)


def ceilings(turnovers, n_jobs=1):
    """{model: {T: ceiling}} at each distinct T."""
    turnovers = np.unique(turnovers)
    at = import_module('notebooks.experimental.bare_fallow_ar_turnover_scan_caps_check').ceiling  # not __main__'s
    return {model: dict(zip(turnovers, Parallel(n_jobs=n_jobs)(delayed(at)(model, t) for t in turnovers), strict=True))
            for model in MODELS}


def compare(before, after, ceiling_at):
    """One row per model: what the cells calibrated before became, and where the grey cells lie.

    before, after: a scan grid each, the same cells; ceiling_at: {model: {T: ceiling}}.
    """
    before, after = before.set_index(KEY).sort_index(), after.set_index(KEY).sort_index()
    if not (before.index.equals(after.index) and np.array_equal(before.fm, after.fm)
            and np.array_equal(before.turnover_years, after.turnover_years)):
        raise ValueError('the grids before and after are not of the same cells')
    rows = []
    for model in MODELS:
        selected = before.index.get_level_values('model') == model
        old, new = before[selected], after[selected]
        was = old.rmse.notna()
        kept_old, kept_new = old[was], new[was]
        lost = kept_new.rmse.isna()
        rmse_change = (kept_new.rmse - kept_old.rmse).abs()
        age_change = (kept_new.mean_age_years / kept_old.mean_age_years - 1).abs()
        top = new.turnover_years.map(ceiling_at[model])
        over = new.fm / top
        grey, calibrated = new.rmse.isna(), new.rmse.notna()
        rows.append(dict(
            model=model, cells=len(new), calibrated_before=int(was.sum()), still_calibrated=int((~lost).sum()),
            max_rmse_change=rmse_change.max(), max_relative_mean_age_change=age_change.max(),
            moved=int(((rmse_change > TOLERANCE) | (age_change > TOLERANCE)).sum()),
            calibrated_now=int(calibrated.sum()), grey=int(grey.sum()),
            grey_above_ceiling=int((grey & (over > 1)).sum()), grey_at_or_below_ceiling=int((grey & (over <= 1)).sum()),
            min_grey_fm_over_ceiling=over[grey].min(), max_calibrated_fm_over_ceiling=over[calibrated].max()))
    return pd.DataFrame(rows)


def failures(table):
    """The rows of a compare() table that break a claim."""
    return table[(table.still_calibrated < table.calibrated_before) | (table.moved > 0)
                 | (table.grey_at_or_below_ceiling > 0) | (table.max_calibrated_fm_over_ceiling > 1 + TOLERANCE)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('before', type=Path, help="folder of the scan's grids made with the packages' caps")
    parser.add_argument('--after', type=Path, default=RESULTS, help="folder of the scan's grids with CAPS")
    parser.add_argument('--n-jobs', type=int, default=1)
    args = parser.parse_args()
    grids = {suffix: [read_output(folder / f'{SCAN}{suffix}_grid.csv') for folder in (args.before, args.after)]
             for suffix in VARIANTS.values()}
    turnovers = np.concatenate([after.turnover_years for _, after in grids.values()])
    ceiling_at = ceilings(turnovers, args.n_jobs)
    table = pd.concat([compare(before, after, ceiling_at).assign(scaling=suffix.strip('_') or 'default')
                       for suffix, (before, after) in grids.items()], ignore_index=True)
    table = table[['scaling'] + [column for column in table.columns if column != 'scaling']]
    table.to_csv(args.after / f'{SCAN}_caps_check.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', None):
        print(table.to_string(index=False))
    broken = failures(table)
    if len(broken):
        print(f'FAILED: {len(broken)} rows break a claim', file=sys.stderr)
        sys.exit(1)
    print('every cell calibrated before keeps its model; every grey cell lies above the ceiling')


if __name__ == '__main__':
    main()
