"""The experiment stage of the 101-site re-run (soil_diskin.experimental.experiment_run).

Round 1 of review found the stage's command list wrong in ways its unit tests could not
see: readers before their producers, scripts reading files nothing scheduled makes, tracked
figure variants left out, and a stage that exited 0 whatever failed. These tests check the
schedule itself, run the runner over the whole schedule with a mock command runner (from an
empty output folder, then with stale files and a failed producer), check the cohort gate,
and run the file-trace hook in a real Python process.
"""
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soil_diskin.experimental import experiment_run as er
from soil_diskin.utils import file_digest

ROOT = er.ROOT
LABELS = [step.label for step in er.STEPS]
EXPERIMENTS = ROOT / 'notebooks/experimental'


def module_file(step):
    module = step.command[2] if step.command[:2] == ('python', '-m') else None
    return ROOT / (module.replace('.', '/') + '.py') if module else None


def position(label):
    return LABELS.index(label)


# The schedule.

def test_every_step_is_unique_runnable_and_comes_after_what_it_reads():
    assert len(set(LABELS)) == len(LABELS)
    for step in er.STEPS:
        assert module_file(step) is None or module_file(step).is_file(), step.label
        for name in step.after:
            assert position(name) < position(step.label), f'{step.label} runs before {name}'


@pytest.mark.parametrize('producer, reader', [
    ('simulate_lognormal_input_variability', 'calibrate_lognormal_input_variability'),
    ('rothamsted_site_calibration', 'rothamsted_calibration_diagnosis'),
    ('03h_calibrate_weibull_model', '04c_collect_weibull_predictions'),
    ('frozen_bulk', 'fig_age_distributions_fnew_quintiles'),
    ('powerlaw_full_match_range', 'plot_powerlaw_alpha_rmse_full_match'),
])
def test_readers_name_their_producers(producer, reader):
    """Round 1's reversed pairs (the first two) and their neighbours."""
    assert producer in er.STEPS[position(reader)].after


def test_tracked_variants_are_made_and_producerless_figures_are_not_scheduled():
    commands = {' '.join(step.command[2:]) for step in er.STEPS}
    assert 'notebooks.experimental.plot_site_rate_distributions --site-row 0 --log-density --log-y' in commands
    assert 'notebooks.experimental.plot_powerlaw_alpha_rmse --full-match' in commands
    for script in ('fig3_rate_models_calcs', 'fig3_rate_models', '03b_lognormal_age_scan'):
        assert not any(f'notebooks.experimental.{script}' == step.command[2] for step in er.STEPS)
        assert script in er.NOT_RUN


def test_scripts_that_guard_their_figures_are_told_to_remake_them():
    """A fresh checkout holds October's figures; a guarded script stops on them without the flag."""
    for step in er.STEPS:
        source = module_file(step)
        if source and 'add_figure_arguments' in source.read_text():
            assert er.O in step.command, step.label


def test_every_worker_pool_is_capped():
    for step in er.STEPS:
        for flag in ('--n-jobs', '--workers', '--cores'):
            if flag in step.command:
                assert int(step.command[step.command.index(flag) + 1]) <= er.CORES, step.label
    env = er.environment(Path('/trace'), ROOT)
    assert env['LOKY_MAX_CPU_COUNT'] == env['N_JOBS'] == str(er.CORES)  # joblib's n_jobs=-1, the 03b scans
    assert env['OMP_NUM_THREADS'] == '1' and env['PYTHONPATH'].split(os.pathsep)[0] == str(er.HOOK)
    assert er.CORES + 1 <= 16  # with 03g's core, within the share of oort the plan takes


def result_paths(source):
    """Repository paths of tables written out in full in a script's source."""
    return {node.value for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Constant)
            and isinstance(node.value, str) and re.fullmatch(r'results/[\w./-]+\.(csv|json|npz)', node.value)}


WRITES = ('to_csv', 'savetxt', 'write_text', 'savefig', 'save', 'savez', 'to_netcdf')
# Read only when present (03f's warm starts); nothing on main makes them, and 03f starts cold without.
OPTIONAL = {'results/03_calibrate_models/general_powerlaw_model_optimization_results_fixed_tmin2.csv',
            'results/03_calibrate_models/general_powerlaw_model_optimization_results_fixed_tmin.csv'}


def self_written(source, path):
    """Whether the script writes `path`: a write call names it, or a name it is assigned to (any case)."""
    tree = ast.parse(source)
    names = {path}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(c, ast.Constant) and c.value == path
                                                for c in ast.walk(node.value)):
            names |= {target.id.lower() for target in node.targets if isinstance(target, ast.Name)}
    calls = [ast.unparse(node).lower() for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr in WRITES]
    return any(re.search(rf'\b{re.escape(name)}\b', call) for name in names for call in calls)


def test_every_table_a_scheduled_script_names_has_a_producer():
    """A full results/ path in a scheduled script is made by a pipeline rule, or named by a scheduled
    script that can write it; an archived or unscheduled producer is no producer."""
    from soil_diskin.experimental.pipeline_tables import producer
    sources = {step.label: module_file(step).read_text() for step in er.STEPS if module_file(step)}
    sources['frozen_bulk'] += (ROOT / 'soil_diskin/experimental/lognormal.py').read_text()
    unmade = {}
    for label, source in sources.items():
        for path in result_paths(source):
            name = Path(path).name
            if producer(ROOT / path) or path.startswith(er.EXTERNAL) or path in OPTIONAL:
                continue
            if self_written(source, path) or any(name in other for other_label, other in sources.items()
                                                 if other_label != label):
                continue
            unmade.setdefault(label, []).append(path)
    assert unmade == {}


def test_the_decision_note_states_the_schedule_s_size():
    note = (ROOT / 'docs/decisions/0002-rerun-101-sites.md').read_text()
    assert f'{len(er.STEPS)} steps' in note


# The runner, with a mock command runner.

def output(label):
    return f'results/experimental/{label}.csv'


def mock(root, fail=(), extra_reads=None):
    """A command runner that reads its producers' outputs and a pipeline table, then writes its own."""
    extra_reads = extra_reads or {}
    ran = []

    def execute(step, env, log, workdir):
        ran.append(step.label)
        reads = [output(name) for name in step.after] + ['results/pipeline_table.csv'] + extra_reads.get(step.label, [])
        with open(Path(env['EXPERIMENT_TRACE_DIR']) / f'{len(ran)}.tsv', 'w') as trace:
            trace.writelines(f'r\t{root / path}\n' for path in reads)
            if step.label not in fail:
                (root / output(step.label)).write_text('made\n')
                trace.write(f'w\t{root / output(step.label)}\n')
        Path(log).write_text('')
        return 1 if step.label in fail else 0
    return execute, ran


@pytest.fixture
def run_root(tmp_path):
    root = tmp_path / 'repo'
    (root / 'results/experimental').mkdir(parents=True)
    (root / 'figures/experimental').mkdir(parents=True)
    old = root / 'figures/experimental/october.csv'  # a tracked October file
    old.write_text('october\n')
    os.utime(old, (1e9, 1e9))
    (root / er.MARKER).write_text('marker\n')
    (root / 'results/pipeline_table.csv').write_text('made by the pipeline\n')
    return root


def summary(root):
    return pd.read_csv(root.parent / 'logs/summary.tsv', sep='\t', keep_default_na=False).set_index('label')


def test_from_an_empty_output_folder_every_step_runs_and_the_stage_succeeds(run_root):
    execute, ran = mock(run_root)
    code = er.run(er.STEPS, run_root, run_root.parent / 'logs', execute, lambda path: path.name == 'pipeline_table.csv')
    table = summary(run_root)
    assert code == 0 and ran == LABELS
    assert table.status.eq('ok').all() and len(table) == len(er.STEPS)
    assert all((run_root / output(label)).exists() for label in LABELS)


def test_a_failed_producer_skips_its_readers_and_stale_files_are_refused(run_root):
    # Stale outputs of the earlier run, older than this run's inputs.
    for label in ('simulate_lognormal_input_variability', 'npp_scaling_sensitivity'):
        stale = run_root / output(label)
        stale.write_text('stale\n')
        os.utime(stale, (1e9, 1e9))
    execute, ran = mock(run_root, fail={'simulate_lognormal_input_variability'},
                        # age_moment_scaling_surface also reads a committed October table it never declared
                        extra_reads={'age_moment_scaling_surface': ['figures/experimental/october.csv']})
    code = er.run(er.STEPS, run_root, run_root.parent / 'logs', execute, lambda path: path.name == 'pipeline_table.csv')
    table = summary(run_root)
    assert code == 1
    assert table.loc['simulate_lognormal_input_variability', 'status'] == 'failed'
    assert table.loc['calibrate_lognormal_input_variability', 'status'] == 'skipped'
    assert 'simulate_lognormal_input_variability (failed)' in table.loc['calibrate_lognormal_input_variability', 'notes']
    assert 'calibrate_lognormal_input_variability' not in ran  # the stale table was never read
    assert table.loc['age_moment_scaling_surface', 'status'] == 'failed'
    assert 'figures/experimental/october.csv' in table.loc['age_moment_scaling_surface', 'notes']
    # Independent work ran on.
    assert table.loc['fig4_new', 'status'] == 'ok' and table.loc['atmospheric_variants', 'status'] == 'ok'
    assert table.status.value_counts().to_dict() == {'ok': len(er.STEPS) - 3, 'failed': 2, 'skipped': 1}


def test_a_file_written_by_a_failed_step_is_refused_and_an_undeclared_reader_is_noted(run_root):
    steps = [er.Step('a', ()), er.Step('b', ()), er.Step('c', ())]

    def execute(step, env, log, workdir):
        trace = Path(env['EXPERIMENT_TRACE_DIR']) / '1.tsv'
        path = run_root / 'results/experimental/shared.csv'
        if step.label == 'a':
            path.write_text('half\n')
            trace.write_text(f'w\t{path}\n')
            return 1  # wrote, then failed
        trace.write_text(f'r\t{path}\nw\t{run_root / output(step.label)}\n')
        return 0
    assert er.run(steps, run_root, run_root.parent / 'logs', execute, lambda path: False) == 1
    assert 'written by a, which failed' in summary(run_root).loc['b', 'notes']


def test_a_step_that_writes_nothing_fails(run_root):
    def execute(step, env, log, workdir):
        return 0
    assert er.run([er.Step('quiet', ())], run_root, run_root.parent / 'logs', execute, lambda path: True) == 1
    assert 'wrote nothing' in summary(run_root).loc['quiet', 'notes']


# The cohort gate.

def inputs(root, bulk=101, places=74, layers=754):
    rng = np.random.default_rng(0)
    place = rng.integers(places, size=bulk)
    place[:places] = np.arange(places)
    sites = pd.DataFrame({'Latitude': place * 1.5 - 40, 'Longitude': place * 2. - 70})
    (root / 'results/02_npp').mkdir(parents=True, exist_ok=True)
    sites.to_csv(root / er.MARKER, index=False)
    pd.DataFrame({'profile_id': np.arange(layers)}).to_csv(root / 'results/processed_balesdent_2018_sampled_soilgrids.csv',
                                                           index=False)
    (root / 'results/israd').mkdir(exist_ok=True)
    (root / 'results/israd/israd_profiles.csv').write_text('profile\n')
    for table, sources in er.NPP_TABLES.items():
        (root / table).write_text('latitude,longitude,NPP\n')
        meta = {'table_sha256': file_digest(root / table), 'n_locations': places,
                'sources': {name: {'path': f'/mac/run/results/{p}', 'sha256': file_digest(root / 'results' / p)}
                            for name in sources for p in [{'israd_profiles': 'israd/israd_profiles.csv'}.get(
                                name, f'{name}.csv')]}}
        (root / table).with_suffix('.json').write_text(json.dumps(meta))
    return root


def test_the_agreed_cohort_passes(tmp_path):
    assert er.check_inputs(inputs(tmp_path)) == []


def test_a_self_consistent_99_record_cohort_is_refused(tmp_path):
    problems = er.check_inputs(inputs(tmp_path, bulk=99, places=74, layers=635))
    assert any('99 rows, not 101' in p for p in problems) and any('635 rows, not 754' in p for p in problems)


def test_an_npp_table_other_than_its_record_is_refused(tmp_path):
    root = inputs(tmp_path)
    (root / 'results/02_npp/site_npp.csv').write_text('latitude,longitude,NPP\n1,2,3\n')
    assert er.check_inputs(root) == ['results/02_npp/site_npp.csv is not the table its record describes (table_sha256)']


def test_an_npp_record_without_a_table_digest_is_refused_not_crashed_on(tmp_path):
    """Found on oort: the rehearsal's stub record has no table_sha256 and the gate died with KeyError."""
    root = inputs(tmp_path)
    (root / 'results/02_npp/site_npp.json').write_text(json.dumps({'stub': 'constant NPP', 'n_locations': 74}))
    assert er.check_inputs(root) == ['results/02_npp/site_npp.csv: its record lacks table_sha256, sources']

# The trace hook, in a real Python process.

def test_the_hook_records_reads_and_writes_under_results_and_figures(tmp_path):
    root = tmp_path / 'repo'
    (root / 'results').mkdir(parents=True)
    (root / 'results/in.csv').write_text('a\n1\n')
    trace = tmp_path / 'trace'
    trace.mkdir()
    script = ("import pandas as pd, os, numpy as np\n"
              "t = pd.read_csv('results/in.csv')\n"
              "t.to_csv('results/out.csv', index=False)\n"
              "open('results/tmp.csv', 'w').write('x')\n"
              "os.replace('results/tmp.csv', 'results/moved.csv')\n"
              "pd.read_csv('results/out.csv')\n"
              "np.savetxt('elsewhere.csv', [1])\n")
    subprocess.run([sys.executable, '-c', script], cwd=root, check=True,
                   env=dict(er.environment(trace, root), PYTHONPATH=os.pathsep.join([str(er.HOOK), str(ROOT)])))
    events = [event for process in er.read_trace(trace) for event in process]
    relative = [(kind, Path(path).relative_to(root).as_posix()) for kind, path in events]
    assert relative == [('r', 'results/in.csv'), ('w', 'results/out.csv'), ('w', 'results/tmp.csv'),
                        ('w', 'results/moved.csv'), ('r', 'results/out.csv')]
