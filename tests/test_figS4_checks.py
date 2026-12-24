"""Figure S4's exit check and comparison (note 0009) hold each table to every prediction its inputs ask for.

Each test runs the two scripts as the note does, on a results folder of three records cut from note 0008's
tracked table: its saved tables stand for item 27's, the pipeline's fits for the refit's. One fault goes into the
refit's folder, with the record of the fits altered to match, so that nothing but the key set can show it.
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DECISIONS = Path(__file__).resolve().parents[1]/'docs'/'decisions'
RATIOS = [0.5, 1/1.5, 1.0, 1.5, 2.0]
SUFFIX = {'central': '', 'q05': '_q05', 'q95': '_q95'}
SITES = ['N100', 'N105', 'N032']   # two SoilGrids-backfilled records and one without q05 and q95 turnovers
FITS = 'powerlaw_turnover_sensitivity_fits.csv'
Q05 = 'powerlaw_turnover_sensitivity_results_q05.csv'


def cut_table():
    table = pd.read_csv(DECISIONS/'0008-tables'/'sensitivity.csv', float_precision='round_trip')
    table = table[table.site_id.isin(SITES)]
    return table.assign(row=table.site_id.map({site: k for k, site in enumerate(SITES)}))


def write_results(folder, table, column, ratios=RATIOS, record=True):
    """A results folder whose power-law tables hold `column` of the cut table."""
    out = folder/'06_sensitivity_analysis'
    out.mkdir(parents=True)
    one = table[table.ratio == 1.0].set_index(['row', 'scenario'])
    central = one.xs('central', level='scenario')
    pd.DataFrame({'site_id': central.site_id, 'total_fnew': central.total_fnew, 'Duration_labeling': central.duration,
                  'C_data_source': np.where(central.soilgrids, 'SoilGrids backfill', 'measured')}).sort_index().to_csv(
                      folder/'processed_balesdent_2018.csv', index=False)
    turnover = one.turnover.unstack().reindex(columns=list(SUFFIX)).set_axis(['turnover', 'turnover_q05', 'turnover_q95'], axis=1)
    turnover.assign(fm_obs=central.fm).to_csv(folder/'all_sites_14C_turnover.csv', index=False)
    (folder/'03_calibrate_models').mkdir()
    pd.concat([one[['exact_t_min', 'exact_t_max']].xs(s, level='scenario').set_axis([f't_min{x}', f't_max{x}'], axis=1)
               for s, x in [('central', ''), ('q05', '_05'), ('q95', '_95')]], axis=1).sort_index().to_csv(
                   folder/'03_calibrate_models'/'powerlaw_model_optimization_results.csv', index=False)
    for scenario, suffix in SUFFIX.items():
        wide = table[table.scenario == scenario].pivot(index='row', columns='ratio', values=column)
        wide = wide.reindex(index=range(len(SITES)), columns=ratios)
        wide.to_csv(out/f'powerlaw_turnover_sensitivity_results{suffix}.csv', index=False)
        wide.to_csv(out/f'06a_lognormal_fnew{suffix}.csv', index=False)
    if record:
        keys = pd.MultiIndex.from_product([range(len(SITES)), list(SUFFIX), ratios], names=['row', 'scenario', 'ratio'])
        fits = table.set_index(['row', 'scenario', 'ratio']).reindex(keys).reset_index()
        pd.DataFrame({'row': fits.row, 'site_id': [SITES[r] for r in fits.row], 'scenario': fits.scenario,
                      'ratio': fits.ratio, 't_min': fits.exact_t_min, 't_max': fits.exact_t_max,
                      'calibration_status': fits.exact_status.fillna('invalid_input'),
                      'relative_turnover_error': 0.0, 'relative_fm_error': 0.0, 'fnew': fits.exact_fnew}).to_csv(
                          out/FITS, index=False)


@pytest.fixture
def folders(tmp_path):
    table = cut_table()
    write_results(tmp_path/'old', table, 'saved_fnew', record=False)
    write_results(tmp_path/'new', table, 'exact_fnew')
    # The comparison wants the lognormal tables unchanged between the two folders.
    for suffix in SUFFIX.values():
        name = f'06_sensitivity_analysis/06a_lognormal_fnew{suffix}.csv'
        (tmp_path/'new'/name).write_bytes((tmp_path/'old'/name).read_bytes())
    table.to_csv(tmp_path/'sensitivity.csv', index=False)
    return tmp_path


def edit(folder, name, change):
    path = folder/'new'/'06_sensitivity_analysis'/name
    change(pd.read_csv(path, float_precision='round_trip')).to_csv(path, index=False)


def reversed_q05(folder):
    edit(folder, Q05, lambda t: t[t.columns[::-1]])


def dropped_ratio(folder):
    for suffix in SUFFIX.values():
        edit(folder, f'powerlaw_turnover_sensitivity_results{suffix}.csv', lambda t: t.drop(columns='2.0'))
    edit(folder, FITS, lambda t: t[t.ratio != 2.0])


def dropped_record(folder):
    for suffix in SUFFIX.values():
        edit(folder, f'powerlaw_turnover_sensitivity_results{suffix}.csv', lambda t: t.drop(index=len(SITES)-1))
    edit(folder, FITS, lambda t: t[t.row != len(SITES)-1])


def blanked_prediction(folder):
    """N100's q05 prediction at x1.5 blanked, in both folders and in the record, as if its input were invalid."""
    for which in ['old', 'new']:
        path = folder/which/'06_sensitivity_analysis'/Q05
        table = pd.read_csv(path, float_precision='round_trip')
        table.loc[0, '1.5'] = np.nan
        table.to_csv(path, index=False)

    def label(fits):
        gone = (fits.row == 0) & (fits.scenario == 'q05') & (fits.ratio == 1.5)
        fits.loc[gone, ['t_min', 't_max', 'fnew']] = np.nan
        fits.loc[gone, 'calibration_status'] = 'invalid_input'
        return fits
    edit(folder, FITS, label)


FAULTS = {'nothing': (lambda folder: None, None),
          'reversed q05 table': (reversed_q05, 'not the ratios'),
          'dropped ratio': (dropped_ratio, 'not the ratios'),
          'dropped record': (dropped_record, 'it has 2 rows for 3 records'),
          'blanked prediction': (blanked_prediction, 'missing although their input is valid (row 0 q05 x1.5)')}


def run_check(script, folder, *more):
    args = {'0009-exit-check.py': ['new'], '0009-compare.py': ['old', 'new', 'sensitivity.csv']}[script]
    run = subprocess.run([sys.executable, str(DECISIONS/script), *[str(folder/a) for a in args], *more],
                         capture_output=True, text=True, cwd=DECISIONS.parents[1])
    print(run.stdout[-3000:], run.stderr[-2000:])
    return run


@pytest.mark.parametrize('script', ['0009-exit-check.py', '0009-compare.py'])
@pytest.mark.parametrize('fault', list(FAULTS))
def test_a_table_without_the_predictions_its_inputs_ask_for_fails(folders, script, fault):
    alter, message = FAULTS[fault]
    alter(folders)
    run = run_check(script, folders)
    if message is None:
        assert run.returncode == 0 and 'PASS' in run.stdout
        return
    assert 'PASS' not in run.stdout, f'{script} passes with a {fault}'
    assert run.returncode == 1 and message in run.stdout
    assert 'Traceback' not in run.stderr


def test_a_fit_missing_from_the_record_or_labelled_against_its_input_fails(folders):
    """The record alone altered: an invalid input's row dropped, and one relabelled as calibrated."""
    edit(folders, FITS, lambda t: t.drop(index=t.index[t.calibration_status == 'invalid_input'][0]))
    edit(folders, FITS, lambda t: t.assign(calibration_status=t.calibration_status.where(
        t.index != t.index[t.calibration_status == 'invalid_input'][-1], 'calibrated')))
    run = run_check('0009-exit-check.py', folders)
    assert run.returncode == 1, 'the exit check passes with a fit gone from its record'
    assert '1 fits are not in the record' in run.stdout and '1 fits are labelled invalid_input for a valid' in run.stdout


def test_a_smoke_run_at_ratio_1_is_checked_against_ratio_1(tmp_path):
    write_results(tmp_path/'new', cut_table().query('ratio == 1'), 'exact_fnew', ratios=[1.0])
    with ThreadPoolExecutor(2) as pool:
        smoke, full = pool.map(lambda more: run_check('0009-exit-check.py', tmp_path, *more), [['--ratios', '1'], []])
    assert smoke.returncode == 0 and 'PASS' in smoke.stdout, 'the smoke mode fails on a sound ratio-1 run'
    assert full.returncode == 1 and 'not the ratios' in full.stdout
