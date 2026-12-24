"""Exit check of decision note 0009: every power-law prediction Figure S4 plots comes from a fit that meets
its target, or from a fit labelled approximate.

Reads step 06a's three power-law tables (`powerlaw_turnover_sensitivity_results{,_q05,_q95}.csv`, the
new-carbon fraction of each record at each turnover ratio) and the record of the fits behind them
(`powerlaw_turnover_sensitivity_fits.csv`, which 06a writes since note 0009). It starts from the inputs, not
from the values it finds: every record of the input table, each of the three scenarios, and each expected ratio.

  0. Each table's headers are the expected ratios, in that order, with a row per record; a prediction is missing
     exactly where its input is invalid (as the pipeline's fits call it: a turnover or fm_obs that is not
     positive and finite) and finite everywhere else; and the record holds each of those fits once and no other,
     labelled 'invalid_input' exactly where the input is invalid.

Then, for every plotted prediction, it

  1. finds its fit (record, scenario, ratio) in the record, and checks that the prediction is that fit's
     new-carbon fraction at the record's labelling duration (to 1e-12);
  2. recomputes the fit's turnover and its Fm with the pipeline's own `calibration.exact_fm`, against the
     target taken from the input table (the record's turnover, q05 or q95 turnover times the ratio, and its
     fm_obs), and calls the fit a miss when the relative turnover error or the absolute Fm error is not
     below the pipeline's tolerance (`calibration.EXACT_FM_TOL`, 1e-6), as `fit_observation` labels a fit.

It fails (exit 1) when step 0 finds a difference, when a plotted prediction has no fit or is not its fit's
prediction, when a fit misses without the label 'approximate_fit', or when any fit is labelled 'fit_failed'.

06a wrote no record of its fits before note 0009. --fits-from-0008 takes them from note 0008's
reproduction of that script's simplex (`docs/decisions/0008-tables/sensitivity.csv`: simplex_t_min and
simplex_t_max at each record, scenario and ratio), which carry no label; step 1 holds them to the same
test, so they stand for the saved tables only where they give each saved prediction.

    python docs/decisions/0009-exit-check.py RESULTS [--fits-from-0008 CSV] [--ratios 1] [--n-jobs N]

--ratios names the ratios to expect: the five of Figure S4, unless a smoke run made fewer.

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
RATIOS = [0.5, 1/1.5, 1.0, 1.5, 2.0]
PREDICTION_TOL = 1e-12
KEYS = ['row', 'scenario', 'ratio']


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def expected_predictions(results, ratios=RATIOS):
    """Every prediction 06a's inputs ask for: a row per record, scenario and ratio, and whether its input is valid."""
    turnover = read(results/'all_sites_14C_turnover.csv')
    n_sites = len(read(results/'processed_balesdent_2018.csv'))
    if len(turnover) != n_sites:
        raise ValueError(f'the turnover table has {len(turnover)} records and the site table {n_sites}')
    frames = []
    for scenario, column in TURNOVER_COLUMN.items():
        both = turnover[[column, 'fm_obs']]
        valid = (np.isfinite(both) & (both > 0)).all(axis=1)
        frames += [pd.DataFrame({'row': turnover.index, 'scenario': scenario, 'ratio': ratio, 'valid': valid})
                   for ratio in ratios]
    return pd.concat(frames, ignore_index=True)


def table_predictions(results, tables, ratios=RATIOS):
    """The predictions of one model's three tables ({scenario: file name}), against every one its inputs ask for.

    Returns the expected predictions with their fnew, and a list of what is wrong. The predictions are None when
    a table's headers or rows are wrong, since its values then have no sure key.
    """
    expected = expected_predictions(results, ratios)
    problems, frames = [], []
    for scenario, name in tables.items():
        table = read(results/'06_sensitivity_analysis'/name)
        headers = pd.to_numeric(table.columns, errors='coerce').tolist()
        if headers != list(ratios):
            problems.append(f'{name}: its columns {list(table.columns)} are not the ratios {list(ratios)}, in that order')
        if len(table) != expected.row.nunique():
            problems.append(f'{name}: it has {len(table)} rows for {expected.row.nunique()} records')
        frames.append(table.set_axis(headers, axis=1))
    if problems:
        return None, problems
    long = pd.concat([table.rename_axis('row').reset_index().melt(id_vars='row', var_name='ratio', value_name='fnew')
                      .assign(scenario=scenario) for scenario, table in zip(tables, frames)])
    predictions = expected.merge(long.astype({'ratio': float}), on=KEYS, how='left', validate='one_to_one')
    finite = np.isfinite(predictions.fnew)
    for wrong, what in [(predictions.valid & ~finite, 'missing although their input is valid'),
                        (~predictions.valid & predictions.fnew.notna(), 'present although their input is invalid')]:
        if wrong.any():
            problems.append(f'{", ".join(tables.values())}: {int(wrong.sum())} predictions are {what} '
                            f'({keys_of(predictions[wrong])})')
    return predictions, problems


def keys_of(frame, most=5):
    """The first few keys of a frame, for a message."""
    shown = [f'row {k.row} {k.scenario} x{k.ratio:.3g}' for k in frame.head(most).itertuples()]
    return ', '.join(shown + ['...']*(len(frame) > most))


def record_problems(fits, expected):
    """What is wrong with the record's keys and labels, against every fit the inputs ask for. A record without
    labels (note 0008's) holds no invalid inputs."""
    problems = []
    if fits.duplicated(KEYS).any():
        problems.append(f'the record holds a fit twice ({keys_of(fits[fits.duplicated(KEYS)])})')
    labelled = not fits.calibration_status.eq('no label').all()
    wanted = expected if labelled else expected[expected.valid]
    joined = wanted.merge(fits.drop_duplicates(KEYS)[KEYS + ['calibration_status']], on=KEYS, how='outer', indicator=True)
    for side, what in [('left_only', 'are not in the record'), ('right_only', 'are in the record but not in the inputs')]:
        part = joined[joined._merge == side]
        if len(part):
            problems.append(f'{len(part)} fits {what} ({keys_of(part)})')
    both = joined[joined._merge == 'both']
    wrong = both[(both.calibration_status == 'invalid_input') == both.valid.astype(bool)]
    if len(wrong):
        problems.append(f'{len(wrong)} fits are labelled invalid_input for a valid input, or not for an invalid one '
                        f'({keys_of(wrong)})')
    return problems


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


def check(results, fits_from_0008=None, n_jobs=1, ratios=RATIOS):
    """Print the check's counts and failures; return the number of failures."""
    results = Path(results)
    predictions, problems = table_predictions(results, TABLES, ratios)
    failures = len(problems)
    for problem in problems:
        print(f'FAIL: {problem}')
    if predictions is None:
        print(f'FAIL: {failures} failures')
        return failures
    print(f'expected predictions: {len(predictions)} ({predictions.row.nunique()} records, {len(TABLES)} scenarios, '
          f'{len(ratios)} ratios); {int(predictions.valid.sum())} with a valid input')
    plotted = predictions[np.isfinite(predictions.fnew)].drop(columns='valid').reset_index(drop=True)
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
    for problem in record_problems(fits, predictions[KEYS + ['valid']]):
        failures += 1
        print(f'FAIL: {problem}')
    fits = fits.drop_duplicates(KEYS)
    # Only the fit itself: the target and the prediction are recomputed, never read from the record.
    fit_columns = ['row', 'scenario', 'ratio', 't_min', 't_max', 'calibration_status']
    joined = plotted.merge(fits[fit_columns], on=KEYS, how='left', indicator=True)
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
    parser.add_argument('--ratios', type=float, nargs='+', default=RATIOS,
                        help="the ratios to expect, for a smoke run's tables (default: all five)")
    parser.add_argument('--n-jobs', type=int, default=1, help='parallel jobs for the Fm recomputation')
    args = parser.parse_args()
    sys.exit(1 if check(args.results, args.fits_from_0008, args.n_jobs, args.ratios) else 0)
