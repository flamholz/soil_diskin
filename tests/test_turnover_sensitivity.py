"""Tests of step 06a, the turnover sensitivity behind Figure S4 (decision note 0009).

The scripts run through their command lines from a temporary project folder that holds only the inputs they
read, with records copied from the 101-site run (item 27): N105, whose high-stock turnover the old simplex
stopped short of (note 0008), and N078, whose turnover and Fm the pipeline's fit cannot meet together.
"""
import ast
import os
import runpy
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soil_diskin import calibration
from soil_diskin.calibration import EXACT_FM_TOL, exact_fm
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.radiocarbon_utils import default_atmosphere

ROOT = Path(__file__).resolve().parents[1]
POWER_LAW = ROOT/'notebooks'/'06a_turnover_sensitivity.py'
CALIBRATE_03A = ROOT/'notebooks'/'03a_calibrate_powerlaw_model.py'
SENSITIVITY = Path('results')/'06_sensitivity_analysis'
TABLES = {'central': 'powerlaw_turnover_sensitivity_results.csv',
          'q05': 'powerlaw_turnover_sensitivity_results_q05.csv',
          'q95': 'powerlaw_turnover_sensitivity_results_q95.csv'}

# Rows 29 and 77 of item 27's results/all_sites_14C_turnover.csv and results/processed_balesdent_2018.csv.
N105 = dict(site_id='N105', Duration_labeling=1000.0, fm_obs=0.948965797210161, turnover=72.07114526589785,
            turnover_q05=9.518830506816698, turnover_q95=150.94145517952194)
N078 = dict(site_id='N078', Duration_labeling=12.0, fm_obs=0.7373540270239867, turnover=39.712761312586146,
            turnover_q05=np.nan, turnover_q95=np.nan)

# The pipeline's fit (calibration.fit_observation, power_law_spec) at these inputs, from note 0008's counter
# (docs/decisions/0008-tables/sensitivity.csv, exact_fnew; run j_nd5ta8 at 0a9a2f5, whose calibration code is
# this branch's), and what the old simplex plotted there (saved_fnew).
N105_X2 = {'central': 0.721173475011817, 'q95': 0.7451506701882002}  # simplex: 0.6031879588760447, 0.4722110941453084
N078_X1 = 0.13629573421128982  # approximate_fit; simplex: 0.1363509786677427


def project(tmp_path, records):
    """A project folder holding the inputs 06a and 03a read, with only these records."""
    (tmp_path/'data').mkdir()
    shutil.copy(ROOT/'data'/'14C_atm_annot.csv', tmp_path/'data')
    (tmp_path/SENSITIVITY).mkdir(parents=True)
    (tmp_path/'results'/'03_calibrate_models').mkdir()
    frame = pd.DataFrame(records)
    frame[['site_id', 'Duration_labeling']].to_csv(tmp_path/'results'/'processed_balesdent_2018.csv', index=False)
    frame[['fm_obs', 'turnover', 'turnover_q05', 'turnover_q95']].to_csv(
        tmp_path/'results'/'all_sites_14C_turnover.csv', index=False)
    return tmp_path


def run(script, cwd, *args):
    """Run a script from cwd with this checkout's code, as Snakemake runs it from the project root."""
    env = {**os.environ, 'PYTHONPATH': str(ROOT)}
    done = subprocess.run([sys.executable, str(script), *args], cwd=cwd, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]


def table(root, scenario):
    frame = pd.read_csv(root/SENSITIVITY/TABLES[scenario], float_precision='round_trip')
    frame.columns = frame.columns.astype(float)
    return frame


def fits(root):
    path = root/SENSITIVITY/'powerlaw_turnover_sensitivity_fits.csv'
    assert path.exists(), '06a writes no record of its fits and their labels'
    return pd.read_csv(path, float_precision='round_trip').set_index(['site_id', 'scenario', 'ratio'])


def test_ratio_one_gives_the_pipelines_own_fits(tmp_path):
    """At ratio 1 the sensitivity's prediction is 03a's fit's, on the same input."""
    root = project(tmp_path, [{**N105, 'turnover_q05': np.nan, 'turnover_q95': np.nan}])
    run(POWER_LAW, root, '--ratios', '1', '--n-jobs', '1')
    run(CALIBRATE_03A, root, '--n-jobs', '1')
    pipeline = pd.read_csv(root/'results'/'03_calibrate_models'/'powerlaw_model_optimization_results.csv',
                           float_precision='round_trip')
    assert pipeline.calibration_status[0] == 'calibrated'
    expected = PowerLawDisKin(pipeline.t_min[0], pipeline.t_max[0]).cdfA(N105['Duration_labeling'])
    # The old simplex plotted 0.7001014183902994 here, 0.016 off.
    assert table(root, 'central')[1.0][0] == pytest.approx(expected, rel=0, abs=1e-12)
    fit = fits(root).loc[('N105', 'central', 1.0)]
    assert (fit.t_min, fit.t_max) == (pipeline.t_min[0], pipeline.t_max[0])


def test_a_fit_stopped_short_is_refitted_and_one_the_pipeline_cannot_meet_is_labelled(tmp_path):
    """N105 at twice its turnover: the old simplex stopped on its evaluation cap, 0.27 short at the high-stock
    turnover. N078 at its own turnover (half of it, scaled by 2): the pipeline's fit is approximate, and is kept."""
    root = project(tmp_path, [N105, {**N078, 'turnover': N078['turnover']/2}])
    run(POWER_LAW, root, '--ratios', '2', '--n-jobs', '2')
    for scenario, expected in N105_X2.items():
        assert table(root, scenario)[2.0][0] == pytest.approx(expected, rel=0, abs=1e-9), scenario
    assert table(root, 'central')[2.0][1] == pytest.approx(N078_X1, rel=0, abs=1e-6)

    record = fits(root)
    atm = default_atmosphere()
    for scenario, column in [('central', 'turnover'), ('q05', 'turnover_q05'), ('q95', 'turnover_q95')]:
        fit = record.loc[('N105', scenario, 2.0)]
        assert fit.calibration_status == 'calibrated', scenario
        model = PowerLawDisKin(fit.t_min, fit.t_max, atm=atm)  # recomputed here, not read from the record
        assert abs(model.T/(2*N105[column]) - 1) < EXACT_FM_TOL, scenario
        assert abs(exact_fm(model) - N105['fm_obs']) < EXACT_FM_TOL, scenario
        assert table(root, scenario)[2.0][0] == model.cdfA(N105['Duration_labeling'])

    approximate = record.loc[('N078', 'central', 2.0)]
    assert approximate.calibration_status == 'approximate_fit'
    model = PowerLawDisKin(approximate.t_min, approximate.t_max, atm=atm)
    assert abs(exact_fm(model) - N078['fm_obs']) >= EXACT_FM_TOL  # it does miss, and says so
    assert table(root, 'central')[2.0][1] == model.cdfA(N078['Duration_labeling'])
    assert table(root, 'q95')[2.0].isna().tolist() == [False, True]  # N078 has no high-stock turnover


def fit_failed(spec, *args, **kwargs):
    return calibration._empty_record(spec, 'fit_failed')


def test_a_failed_fit_stops_the_power_law_script(tmp_path, monkeypatch):
    root = project(tmp_path, [N078])
    monkeypatch.chdir(root)
    monkeypatch.setattr(calibration, 'fit_observation', fit_failed)  # n_jobs 1 fits in this process
    monkeypatch.setattr(sys, 'argv', [str(POWER_LAW), '--ratios', '1', '--n-jobs', '1'])
    with pytest.raises(RuntimeError, match='fit_failed'):
        runpy.run_path(str(POWER_LAW), run_name='__main__')
    assert list((root/SENSITIVITY).iterdir()) == []


def test_a_failed_fit_stops_the_lognormal_script(tmp_path, monkeypatch):
    root = project(tmp_path, [N078])
    monkeypatch.setattr(calibration, 'fit_observation', fit_failed)
    lognormal = import_module('notebooks.06a_lognormal_turnover_sensitivity')
    with pytest.raises(RuntimeError, match='fit_failed'):
        lognormal.main(root/'results'/'all_sites_14C_turnover.csv', root/'results'/'processed_balesdent_2018.csv',
                       ROOT/'data'/'14C_atm_annot.csv', root/SENSITIVITY, n_jobs=1)
    assert list((root/SENSITIVITY).iterdir()) == []


@pytest.mark.parametrize('name, params', [('06a_lognormal_turnover_sensitivity', dict(mu=1., sigma=2.)),
                                          ('06a_turnover_sensitivity', dict(t_min=1., t_max=1000.))])
@pytest.mark.parametrize('fails', [True, False], ids=['the last fit fails', 'every fit succeeds'])
def test_a_late_failed_fit_leaves_the_output_folder_as_it_was(tmp_path, monkeypatch, name, params, fails):
    """The high-stock fit at twice the turnover fails after every other ratio and scenario was fitted. Stand-in
    fits: this tests what the script writes, not the fits."""
    fitted = []

    def fit(spec, turnover, *args, **kwargs):
        fitted.append(turnover)
        if fails and turnover == 2*N105['turnover_q95']:
            return calibration._empty_record(spec, 'fit_failed')
        return {**calibration._empty_record(spec, 'calibrated'), **params}
    monkeypatch.setattr(calibration, 'fit_observation', fit)
    root = project(tmp_path, [N105])
    folder = root/SENSITIVITY
    (folder/'before.csv').write_text('kept')
    script = import_module(f'notebooks.{name}')
    options = dict(turnover_path=root/'results'/'all_sites_14C_turnover.csv',
                   sites_path=root/'results'/'processed_balesdent_2018.csv', output_dir=folder, n_jobs=1)
    if fails:
        with pytest.raises(RuntimeError, match='fit_failed'):
            script.main(**options)
        assert [path.name for path in folder.iterdir()] == ['before.csv']
    else:
        script.main(**options)
        assert len(list(folder.iterdir())) > 1
    assert (folder/'before.csv').read_text() == 'kept'
    assert len(fitted) == 15 and fitted[-1] == 2*N105['turnover_q95']  # it did fail last


def project_modules(path, seen=()):
    """The project files a Python file imports, directly and through one another."""
    found = set()
    for node in ast.walk(ast.parse((ROOT/path).read_text())):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *(f'{node.module}.{alias.name}' for alias in node.names)]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        found |= {f for f in (name.replace('.', '/') + '.py' for name in names) if (ROOT/f).is_file()}
    for each in found - set(seen):
        found |= project_modules(each, {*seen, *found})
    return found


@pytest.mark.parametrize('rule, script', [
    ('turnover_sensitivity_analysis_powerlaw_gamma', 'notebooks/06a_turnover_sensitivity.py'),
    ('turnover_sensitivity_analysis_lognormal', 'notebooks/06a_lognormal_turnover_sensitivity.py')])
def test_the_06a_rules_list_every_project_module_their_script_runs(rule, script):
    """A change to a module alone (the model, the atmosphere) must rerun the step, or Figure S4 goes stale."""
    from soil_diskin.experimental.pipeline_tables import _rules
    inputs = {str(path) for path in next(each for each in _rules() if each.name == rule).input}
    modules = project_modules(script)
    assert 'soil_diskin/continuum_models.py' in modules
    assert {script, *modules} - inputs == set()
