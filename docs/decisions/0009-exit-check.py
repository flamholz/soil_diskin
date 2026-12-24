"""Exit check of decision note 0009: every power-law prediction Figure S4 plots comes from a fit that meets
its target, or from a fit labelled approximate.

Reads step 06a's three power-law tables (`powerlaw_turnover_sensitivity_results{,_q05,_q95}.csv`, the
new-carbon fraction of each record at each turnover ratio) and the record of the fits behind them
(`powerlaw_turnover_sensitivity_fits.csv`, which 06a writes since note 0009). For every plotted prediction it

  1. finds its fit (record, scenario, ratio) in the record, and checks that the prediction is that fit's
     new-carbon fraction at the record's labelling duration (to 1e-12);
  2. recomputes the fit's turnover and its Fm with the pipeline's own `calibration.exact_fm`, against the
     target taken from the input table (the record's turnover, q05 or q95 turnover times the ratio, and its
     fm_obs), and calls the fit a miss when the relative turnover error or the absolute Fm error is not
     below the pipeline's tolerance (`calibration.EXACT_FM_TOL`, 1e-6), as `fit_observation` labels a fit.

It fails (exit 1) when a plotted prediction has no fit or is not its fit's prediction, when a fit misses
without the label 'approximate_fit', or when any fit is labelled 'fit_failed'.

06a wrote no record of its fits before note 0009. --fits-from-0008 takes them from note 0008's
reproduction of that script's simplex (`docs/decisions/0008-tables/sensitivity.csv`: simplex_t_min and
simplex_t_max at each record, scenario and ratio), which carry no label; step 1 holds them to the same
test, so they stand for the saved tables only where they give each saved prediction.

    python docs/decisions/0009-exit-check.py RESULTS [--fits-from-0008 CSV] [--n-jobs N]

RESULTS is a results folder: it holds all_sites_14C_turnover.csv, processed_balesdent_2018.csv and
06_sensitivity_analysis/. Run from the project root (the atmosphere is read from data/).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from soil_diskin.calibration import EXACT_FM_TOL, exact_fm
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.radiocarbon_utils import default_atmosphere

TABLES = {'central': 'powerlaw_turnover_sensitivity_results.csv',
          'q05': 'powerlaw_turnover_sensitivity_results_q05.csv',
          'q95': 'powerlaw_turnover_sensitivity_results_q95.csv'}
FITS = 'powerlaw_turnover_sensitivity_fits.csv'
TURNOVER_COLUMN = {'central': 'turnover', 'q05': 'turnover_q05', 'q95': 'turnover_q95'}
PREDICTION_TOL = 1e-12


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def plotted_predictions(results):
    """One row per finite prediction in the three tables: row, scenario, ratio, fnew."""
    frames = []
    for scenario, name in TABLES.items():
        table = read(results/'06_sensitivity_analysis'/name)
        table.columns = table.columns.astype(float)
        long = table.rename_axis('row').reset_index().melt(id_vars='row', var_name='ratio', value_name='fnew')
        frames.append(long.dropna(subset=['fnew']).assign(scenario=scenario))
    return pd.concat(frames, ignore_index=True)


def fits_record(results, fits_from_0008):
    """The fits: row, scenario, ratio, t_min, t_max, calibration_status; None when there is no record."""
    if fits_from_0008 is not None:
        simplex = read(fits_from_0008)
        return pd.DataFrame({'row': simplex.row, 'scenario': simplex.scenario, 'ratio': simplex.ratio,
                             't_min': simplex.simplex_t_min, 't_max': simplex.simplex_t_max,
                             'calibration_status': 'no label'})
    path = results/'06_sensitivity_analysis'/FITS
    return read(path) if path.exists() else None


def turnover_and_fm(t_min, t_max):
    """The fit's turnover and its Fm under the pipeline's exact_fm, on the project's atmosphere."""
    if not np.isfinite([t_min, t_max]).all():
        return np.nan, np.nan
    model = PowerLawDisKin(t_min, t_max, atm=default_atmosphere())
    return model.T, exact_fm(model)


def check(results, fits_from_0008=None, n_jobs=1):
    """Print the check's counts and failures; return the number of failures."""
    results = Path(results)
    plotted = plotted_predictions(results)
    print(f'plotted predictions: {len(plotted)} '
          f'({plotted.scenario.value_counts().reindex(list(TABLES)).to_dict()})')
    fits = fits_record(results, fits_from_0008)
    if fits is None:
        print(f'FAIL: no record of the fits ({FITS}): none of the {len(plotted)} plotted predictions '
              'can show that its fit met its target')
        return len(plotted)
    print(f'fits in the record: {len(fits)}, by label {fits.calibration_status.value_counts().to_dict()}')

    turnover = read(results/'all_sites_14C_turnover.csv')
    sites = read(results/'processed_balesdent_2018.csv')
    if fits.duplicated(['row', 'scenario', 'ratio']).any():
        print('FAIL: the record holds a fit twice')
        return 1
    # Only the fit itself: the target and the prediction are recomputed, never read from the record.
    fit_columns = ['row', 'scenario', 'ratio', 't_min', 't_max', 'calibration_status']
    joined = plotted.merge(fits[fit_columns], on=['row', 'scenario', 'ratio'], how='left', indicator=True)
    failures = 0
    unmatched = joined[joined._merge != 'both']
    if len(unmatched):
        failures += len(unmatched)
        print(f'FAIL: {len(unmatched)} plotted predictions have no fit in the record')

    joined = joined[joined._merge == 'both'].drop(columns='_merge').reset_index(drop=True)
    joined['site_id'] = sites.site_id.to_numpy()[joined.row]
    joined['duration'] = sites.Duration_labeling.to_numpy()[joined.row]
    joined['target_T'] = [turnover.loc[r, TURNOVER_COLUMN[s]] * ratio
                          for r, s, ratio in zip(joined.row, joined.scenario, joined.ratio)]
    joined['target_fm'] = turnover.fm_obs.to_numpy()[joined.row]
    joined['fit_fnew'] = [PowerLawDisKin(a, b).cdfA(d) for a, b, d in zip(joined.t_min, joined.t_max, joined.duration)]
    not_its_fit = joined[~(np.abs(joined.fit_fnew - joined.fnew) <= PREDICTION_TOL)]
    if len(not_its_fit):
        failures += len(not_its_fit)
        print(f'FAIL: {len(not_its_fit)} plotted predictions are not their fit\'s (largest difference '
              f'{np.nanmax(np.abs(not_its_fit.fit_fnew - not_its_fit.fnew)):.3g})')
    print(f'plotted predictions that are their fit\'s: {len(joined) - len(not_its_fit)} of {len(plotted)} '
          f'(largest difference {np.nanmax(np.abs(joined.fit_fnew - joined.fnew)):.3g})')

    recomputed = Parallel(n_jobs=n_jobs)(delayed(turnover_and_fm)(a, b) for a, b in zip(joined.t_min, joined.t_max))
    joined['model_T'], joined['model_fm'] = np.array(recomputed).T
    joined['fm_error'] = joined.model_fm - joined.target_fm
    joined['relative_T_error'] = (joined.model_T - joined.target_T) / joined.target_T
    meets = (np.abs(joined.relative_T_error) < EXACT_FM_TOL) & (np.abs(joined.fm_error) < EXACT_FM_TOL)
    joined['meets'] = meets
    print('fits behind plotted predictions, by label and whether they meet the target '
          f'(relative turnover and absolute Fm error below {EXACT_FM_TOL:g}, Fm by calibration.exact_fm):')
    print(joined.groupby(['calibration_status', 'meets']).size().to_string())
    misses = joined[~meets & (joined.calibration_status != 'approximate_fit')]
    if len(misses):
        failures += len(misses)
        big = misses[np.abs(misses.fm_error) > 1e-3]
        print(f'FAIL: {len(misses)} fits miss their target without the label approximate_fit; '
              f'|Fm error| median {np.abs(misses.fm_error).median():.2g}, largest {np.abs(misses.fm_error).max():.3g}; '
              f'{len(big)} miss Fm by more than 1e-3 (at {sorted(big.site_id.unique())}); '
              f'largest relative turnover error {np.abs(misses.relative_T_error).max():.2g}')
        columns = ['site_id', 'scenario', 'ratio', 'target_T', 'target_fm', 'fm_error', 'relative_T_error',
                   'calibration_status', 'fnew']
        print(misses.reindex(np.abs(misses.fm_error).sort_values(ascending=False).index)[columns]
              .head(25).to_string(index=False))
    approximate = joined[joined.calibration_status == 'approximate_fit']
    if len(approximate):
        print('approximate fits, kept in the figure:')
        print(approximate[['site_id', 'scenario', 'ratio', 'fm_error', 'relative_T_error', 'fnew']].to_string(index=False))
    failed = fits[fits.calibration_status == 'fit_failed']
    if len(failed):
        failures += len(failed)
        print(f'FAIL: {len(failed)} fits are labelled fit_failed')
    print('PASS' if failures == 0 else f'FAIL: {failures} failures')
    return failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results', help='results folder with the inputs and 06_sensitivity_analysis/')
    parser.add_argument('--fits-from-0008', help="note 0008's sensitivity table, for tables from before note 0009")
    parser.add_argument('--n-jobs', type=int, default=1, help='parallel jobs for the Fm recomputation')
    args = parser.parse_args()
    sys.exit(1 if check(args.results, args.fits_from_0008, args.n_jobs) else 0)
