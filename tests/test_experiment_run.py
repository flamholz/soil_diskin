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

def test_every_step_is_unique_runnable_and_reads_only_what_an_earlier_step_makes():
    assert len(set(LABELS)) == len(LABELS)
    made = er.producers(er.STEPS)
    for step in er.STEPS:
        assert module_file(step) is None or module_file(step).is_file(), step.label
        for path in step.reads:
            assert path in made and position(made[path]) < position(step.label), f'{step.label} reads {path}'


def test_tracked_variants_are_made_and_producerless_figures_are_not_scheduled():
    commands = {' '.join(step.command[2:]) for step in er.STEPS}
    assert 'notebooks.experimental.plot_site_rate_distributions --site N100 --log-density --log-y' in commands
    assert 'notebooks.experimental.plot_powerlaw_alpha_rmse --full-match' in commands
    for script in ('fig3_rate_models_calcs', 'fig3_rate_models', '03b_lognormal_age_scan'):
        assert not any(f'notebooks.experimental.{script}' == step.command[2] for step in er.STEPS)
        assert script in er.NOT_RUN


def test_every_switch_of_a_scheduled_script_is_passed_by_a_step():
    """A switch (a store_true option) picks a variant a script writes under its own name, such as
    plot_raw_fnew_ols --depth-resolved; a switch no step passes leaves that variant October's."""
    passed = {}
    for step in er.STEPS:
        if module_file(step):
            passed.setdefault(module_file(step), set()).update(step.command[3:])
    unpassed = set()
    for source, flags in passed.items():
        for node in ast.walk(ast.parse(source.read_text())):
            if (isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument'
                    and any(k.arg == 'action' and getattr(k.value, 'value', '') == 'store_true' for k in node.keywords)):
                switch = next(a.value for a in node.args if str(a.value).startswith('--'))
                if switch not in flags and (source.stem, switch) not in er.NOT_PASSED:
                    unpassed.add((source.stem, switch))
    assert unpassed == set()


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
#
# What each command really reads and writes among the files steps make for each other,
# written out here from the scripts (file:line in notebooks/experimental/ unless said), not
# from the runner's declarations: round 2 found tests that took the reads from the schedule
# they tested, and so could not see a wrong declaration. The mock reads and writes exactly
# these files, so a missing declaration lets a reader start on a stale file and an excessive
# one keeps an independent command from starting; both fail the tests below.

FE, EX = 'figures/experimental', 'results/experimental'
FB = 'results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv'
FL = 'results/03_calibrate_models/depth_resolved/03b_lognormal_predictions_calcurve_python.csv'
KIN = {f'{FE}/{m}_kinetics_{c}.csv' for m in ('lognormal', 'powerlaw_alpha1') for c in ('bulk', 'depth_resolved')}
NPP = f'{FE}/npp_scaling_sensitivity/records.csv'
SW = f'{EX}/generalized_powerlaw_alpha_sweep'
SOFT = {f'{EX}/soft_cutoff_alpha_sweep_interior/fits_and_predictions.csv',
        f'{EX}/soft_cutoff_alpha_sweep_interior/metrics.csv'}
GRASS, RATE, INERT = (f'{EX}/bare_fallow_{n}.csv' for n in ('grassland_inputs', 'rate_fits', 'lognormal_inert_fits'))
SELECTION = {f'{EX}/rothamsted_model_selection_fits.csv', f'{EX}/rothamsted_model_selection_posteriors.csv'}

TRUE_WRITES = {
    'frozen_bulk': {FB},  # soil_diskin/experimental/lognormal.py
    'frozen_layers': {FL},
    'plot_lognormal_kinetics': {f'{FE}/lognormal_kinetics_bulk.csv', f'{FE}/lognormal_kinetics_depth_resolved.csv'},
    'plot_powerlaw_kinetics': {f'{FE}/powerlaw_alpha1_kinetics_bulk.csv',
                               f'{FE}/powerlaw_alpha1_kinetics_depth_resolved.csv'},
    'npp_scaling_sensitivity': {NPP, f'{FE}/npp_scaling_sensitivity/metrics.csv'},  # :139-142
    'vegetation_lag_sensitivity': {f'{FE}/vegetation_lag_sensitivity/records.csv',
                                   f'{FE}/vegetation_lag_sensitivity/metrics.csv'},  # :180-183
    'depth_paired_permutation': {f'{FE}/depth_paired_permutation/example_layers.csv'},  # :143
    'ar_turnover_scaling': {f'{FE}/ar_turnover_scaling/surface.csv'},  # :238
    'ar_turnover_site_coverage': {f'{FE}/ar_turnover_scaling/site_coverage_grid.csv'},  # :82
    'plot_lognormal_parameters_climate': {f'{FE}/bulk_lognormal_parameters_climate.csv',
                                          f'{FE}/layered_lognormal_parameters_climate.csv'},  # :144-148
    'predict_lognormal_worldclim': {'results/worldclim_prediction/site_data.csv',
                                    'results/worldclim_prediction/method.json',
                                    'results/worldclim_prediction/summary.csv'},  # :127,164,192
    'bulk_powerlaw_alpha_rmse': {f'{SW}/bulk.csv'},
    'depth_powerlaw_alpha_rmse': {f'{SW}/depth.csv'},
    'powerlaw_full_match_range': {f'{SW}/full_match.csv'},  # :92
    'soft_cutoff_alpha_sweep': SOFT,  # :138-139
    'bulk_log_rate_shuffle': {f'{EX}/bulk_log_rate_shuffle_completed/original_inputs.csv',
                              f'{EX}/bulk_log_rate_shuffle_completed/original_refits.csv'},  # :197,299
    'simulate_lognormal_input_variability': {f'{EX}/lognormal_input_variability.csv'},
    '03h_calibrate_weibull_model': {f'{EX}/03h_weibull_model_optimization_results.csv'},
    'bare_fallow_grassland_inputs': {GRASS},
    'bare_fallow_rate_fits': {RATE},
    'bare_fallow_lognormal_inert_fits': {INERT},
    'rothamsted_model_selection': SELECTION,  # :340-344
    'rothamsted_site_calibration': {f'{EX}/rothamsted_site_calibration_summary.csv'},  # :167, no suffix
}
SITE_RATES = ('plot_site_rate_distributions', 'plot_site_rate_distributions_log_density',
              'plot_site_rate_distributions_log_y', 'plot_site_rate_distributions_log_density_log_y')
LAYERED = ('plot_layered_lognormal_parameters', 'plot_layered_lognormal_parameters_binned',
           'plot_layered_lognormal_parameters_correlation')
TRUE_READS = {
    'npp_scaling_sensitivity': KIN,  # :88-91, both models and cohorts
    'vegetation_lag_sensitivity': KIN,  # :98-101,166-168
    'plot_npp_scaling_sensitivity': {NPP, f'{FE}/npp_scaling_sensitivity/metrics.csv'},
    'plot_vegetation_lag_sensitivity': {f'{FE}/vegetation_lag_sensitivity/records.csv',
                                        f'{FE}/vegetation_lag_sensitivity/metrics.csv'},
    'age_moment_scaling_surface': {NPP}, 'depth_paired_permutation': {NPP}, 'binned_kinetics_rmse': {NPP},
    'binned_curve_rmse': {f'{FE}/depth_paired_permutation/example_layers.csv'},
    'depth_fnew_spearman': {f'{FE}/lognormal_kinetics_depth_resolved.csv',
                            f'{FE}/powerlaw_alpha1_kinetics_depth_resolved.csv'},
    'ar_turnover_scaling': {NPP}, 'ar_turnover_scaling_positive': {NPP}, 'ar_turnover_scaling_soil': {NPP},
    'ar_turnover_scaling_atmosphere': {NPP},
    'ar_turnover_site_coverage': {NPP, f'{FE}/ar_turnover_scaling/surface.csv'},
    'plot_ar_turnover_site_cutoff': {f'{FE}/ar_turnover_scaling/site_coverage_grid.csv'},
    'plot_powerlaw_exact_scaling': {f'{FE}/powerlaw_alpha1_kinetics_depth_resolved.csv'},
    '20261016_rothman_results': {FB, FL},  # :63-99, the bulk result is written before the layers are read
    'plot_mu_worldclim_correlations': {FB, FL},  # :45,61-66
    'plot_lognormal_parameters_climate': {FB, FL},
    **{label: {FL} for label in LAYERED},
    **{label: {FB} for label in SITE_RATES + (
        'plot_sigma_vs_powerlaw_ratio', 'plot_median_mode_illustration', 'plot_lognormal_age_collapse',
        'plot_age_vs_radiocarbon_age', 'fig_age_distributions_fnew_quintiles', 'plot_bulk_log_rate_moments',
        'plot_rate_approximations', 'bulk_log_rate_shuffle', 'slow_tail_shape_experiment',
        'slow_tail_removal_experiment', 'slow_tail_identifiability_experiment')},
    'predict_lognormal_worldclim': TRUE_WRITES['plot_lognormal_parameters_climate'],
    'predict_lognormal_worldclim_random': TRUE_WRITES['predict_lognormal_worldclim'],
    'plot_powerlaw_exact_scaling_optima': {f'{SW}/bulk.csv', f'{SW}/depth.csv'},
    'powerlaw_full_match_range': {f'{SW}/bulk.csv', f'{SW}/depth.csv'},
    'plot_powerlaw_alpha_rmse': {f'{SW}/bulk.csv', f'{SW}/depth.csv'},  # :46, not full_match.csv
    'plot_powerlaw_alpha_rmse_full_match': {f'{SW}/full_match.csv'},  # :27-28
    'plot_soft_cutoff_scan_rates': SOFT | {FB},
    'plot_lognormal_constraint_slopes': {f'{EX}/bulk_log_rate_shuffle_completed/original_inputs.csv'},
    'plot_lognormal_constraint_isolines': {f'{EX}/bulk_log_rate_shuffle_completed/original_refits.csv'},
    'calibrate_lognormal_input_variability': {f'{EX}/lognormal_input_variability.csv'},
    '04c_collect_weibull_predictions': {f'{EX}/03h_weibull_model_optimization_results.csv'},
    'bare_fallow_pool_plus_inert': {GRASS},  # :132, not the rate fits
    'bare_fallow_fl_collapse': {RATE, GRASS},  # :99-100, estimates()
    'bare_fallow_lognormal_collapse': {RATE, GRASS},  # sources_of_t_and_fm
    'bare_fallow_age_turnover': {RATE, GRASS},  # :107-108
    'bare_fallow_prediction_scatter': {RATE, GRASS},  # :141,159; the inert fits only with --inert
    'bare_fallow_prediction_scatter_inert': {RATE, INERT, GRASS},  # :142-144
    'bare_fallow_prediction_scatter_grassland': {RATE, GRASS},
    'bare_fallow_prediction_tests': {GRASS, RATE, INERT},  # :50,94-95
    'rothamsted_model_selection': {GRASS},  # :84, on import
    'rothamsted_model_selection_report': {GRASS} | SELECTION,  # imports the selection module; :132-133
    'rothamsted_site_calibration': {GRASS}, 'rothamsted_site_calibration_turnover10': {GRASS},  # :76
    'rothamsted_calibration_diagnosis': {RATE, f'{EX}/rothamsted_site_calibration_summary.csv'},  # :45-46
}


def own_output(label):
    return f'results/experimental/{label}.out'


def mock(root, fail=(), silent=()):
    """A command runner that reads and writes what the scripts do (TRUE_READS, TRUE_WRITES) and a pipeline table.
    A label in `fail` exits 1 after its reads; one in `silent` exits 0 without its TRUE_WRITES."""
    started = []

    def execute(step, env, log, workdir):
        started.append(step.label)
        with open(Path(env['EXPERIMENT_TRACE_DIR']) / f'{len(started)}.tsv', 'w') as trace:
            for path in sorted(TRUE_READS.get(step.label, ())) + ['results/pipeline_table.csv']:
                trace.write(f'r\t{root / path}\n')
            if step.label not in fail:
                made = [own_output(step.label)] + ([] if step.label in silent else sorted(TRUE_WRITES.get(step.label, ())))
                for path in made:
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).write_text('made\n')
                    trace.write(f'w\t{root / path}\n')
        Path(log).write_text('')
        return 1 if step.label in fail else 0
    return execute, started


def readers_of(label):
    """Every command that reads, directly or through others, what `label` writes (from TRUE_READS and TRUE_WRITES)."""
    files, found = set(TRUE_WRITES.get(label, ())), set()
    while True:
        new = {reader for reader, reads in TRUE_READS.items() if reads & files} - found
        if not new:
            return found
        found |= new
        files |= set().union(*(TRUE_WRITES.get(reader, set()) for reader in new))


@pytest.fixture
def run_root(tmp_path):
    """A repository after an earlier run: every file the steps make is there, older than this run's inputs."""
    root = tmp_path / 'repo'
    for path in set().union(*TRUE_WRITES.values()) | {'figures/experimental/october.csv'}:
        stale = root / path
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text('stale\n')
        os.utime(stale, (1e9, 1e9))
    (root / er.MARKER).write_text('marker\n')
    (root / 'results/pipeline_table.csv').write_text('made by the pipeline\n')
    return root


def summary(root):
    return pd.read_csv(root.parent / 'logs/summary.tsv', sep='\t', keep_default_na=False).set_index('label')


def run_mock(root, **failures):
    execute, started = mock(root, **failures)
    code = er.run(er.STEPS, root, root.parent / 'logs', execute, lambda path: path.name == 'pipeline_table.csv')
    return code, started, summary(root)


def test_the_table_here_covers_every_scheduled_label():
    assert set(TRUE_READS) | set(TRUE_WRITES) <= set(LABELS)


def test_from_an_empty_output_folder_every_step_runs_and_the_stage_succeeds(tmp_path):
    root = tmp_path / 'repo'
    (root / 'results').mkdir(parents=True)
    (root / er.MARKER).write_text('marker\n')
    (root / 'results/pipeline_table.csv').write_text('made by the pipeline\n')
    code, started, table = run_mock(root)
    assert code == 0 and started == LABELS
    assert table.status.eq('ok').all() and len(table) == len(er.STEPS)
    assert not table.notes.str.contains('not declared').any()


@pytest.mark.parametrize('producer', sorted(TRUE_WRITES))
def test_a_failed_producer_stops_exactly_its_real_readers_before_they_start(run_root, producer):
    """Stale copies of every made file are present; none may be read, and nothing else may be held back."""
    readers = readers_of(producer)
    code, started, table = run_mock(run_root, fail={producer})
    assert code == 1
    assert set(LABELS) - set(started) == readers, 'never started'
    assert table.loc[producer, 'status'] == 'failed'
    assert set(table.index[table.status.eq('skipped')]) == readers
    assert set(table.index[table.status.eq('ok')]) == set(LABELS) - readers - {producer}


# Round 2's cases, spelled out.
@pytest.mark.parametrize('producer, never_started, still_run', [
    # A stale layer table is never read: both readers of the bulk and layer tables wait for the layers.
    ('frozen_layers', {'20261016_rothman_results', 'plot_mu_worldclim_correlations', 'plot_lognormal_parameters_climate',
                       'predict_lognormal_worldclim', 'predict_lognormal_worldclim_random', *LAYERED},
     {'plot_sigma_vs_powerlaw_ratio', 'fig_age_distributions_fnew_quintiles', *SITE_RATES}),
    # The default alpha plot reads the two sweeps, not the full-match table.
    ('powerlaw_full_match_range', {'plot_powerlaw_alpha_rmse_full_match'},
     {'plot_powerlaw_alpha_rmse', 'plot_powerlaw_exact_scaling_optima'}),
    # Only the inert scatter and the prediction tests read the inert fits.
    ('bare_fallow_lognormal_inert_fits', {'bare_fallow_prediction_scatter_inert', 'bare_fallow_prediction_tests'},
     {'bare_fallow_prediction_scatter', 'bare_fallow_prediction_scatter_grassland', 'bare_fallow_fl_collapse',
      'bare_fallow_lognormal_collapse', 'bare_fallow_age_turnover', 'bare_fallow_pool_plus_inert'}),
    # Model selection reads the grassland inputs when imported.
    ('bare_fallow_grassland_inputs', {'rothamsted_model_selection', 'rothamsted_model_selection_report',
                                      'rothamsted_site_calibration', 'rothamsted_site_calibration_turnover10',
                                      'rothamsted_calibration_diagnosis', 'bare_fallow_pool_plus_inert',
                                      'bare_fallow_fl_collapse', 'bare_fallow_lognormal_collapse',
                                      'bare_fallow_age_turnover', 'bare_fallow_prediction_scatter',
                                      'bare_fallow_prediction_scatter_inert', 'bare_fallow_prediction_scatter_grassland',
                                      'bare_fallow_prediction_tests'},
     {'bare_fallow_rate_fits', 'bare_fallow_log_time', 'bare_fallow_weighted_fits'}),
    # Controls round 2 found right: the shuffle and the site calibration.
    ('bulk_log_rate_shuffle', {'plot_lognormal_constraint_slopes', 'plot_lognormal_constraint_isolines'},
     {'slow_tail_shape_experiment'}),
    ('rothamsted_site_calibration', {'rothamsted_calibration_diagnosis'}, {'rothamsted_site_calibration_turnover10'}),
])
def test_round_two_s_cases(run_root, producer, never_started, still_run):
    code, started, table = run_mock(run_root, fail={producer})
    assert code == 1
    assert never_started.isdisjoint(started) and still_run <= set(started)
    assert all(table.loc[label, 'status'] == 'ok' for label in still_run)


def test_a_producer_that_succeeds_without_its_file_holds_its_readers(run_root):
    code, started, table = run_mock(run_root, silent={'frozen_layers'})
    assert code == 1
    assert table.loc['frozen_layers', 'status'] == 'ok'
    assert '20261016_rothman_results' not in started
    assert 'which frozen_layers did not write' in table.loc['20261016_rothman_results', 'notes']


def test_an_undeclared_read_of_a_stale_file_fails_the_reader(run_root):
    """The trace still backs the declarations: a read nobody declared, of a file older than the run, fails."""
    execute, started = mock(run_root)
    READS_EXTRA = {'fig4_new': 'figures/experimental/october.csv'}

    def with_extra(step, env, log, workdir):
        code = execute(step, env, log, workdir)
        if step.label in READS_EXTRA:
            with open(Path(env['EXPERIMENT_TRACE_DIR']) / 'extra.tsv', 'w') as trace:
                trace.write(f"r\t{run_root / READS_EXTRA[step.label]}\n")
        return code
    assert er.run(er.STEPS, run_root, run_root.parent / 'logs', with_extra,
                  lambda path: path.name == 'pipeline_table.csv') == 1
    table = summary(run_root)
    assert table.loc['fig4_new', 'status'] == 'failed' and 'october.csv' in table.loc['fig4_new', 'notes']
    assert table.status.value_counts().to_dict() == {'ok': len(er.STEPS) - 1, 'failed': 1}


def test_a_file_written_by_a_failed_step_is_refused_and_an_undeclared_reader_is_noted(run_root):
    steps = [er.Step('a', ()), er.Step('b', ()), er.Step('c', ())]

    def execute(step, env, log, workdir):
        trace = Path(env['EXPERIMENT_TRACE_DIR']) / '1.tsv'
        path = run_root / 'results/experimental/shared.csv'
        if step.label == 'a':
            path.write_text('half\n')
            trace.write_text(f'w\t{path}\n')
            return 1  # wrote, then failed
        trace.write_text(f'r\t{path}\nw\t{run_root / own_output(step.label)}\n')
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
    if bulk == len(er.cohort()):  # the agreed records themselves
        sites = er.cohort().rename(columns={'latitude': 'Latitude', 'longitude': 'Longitude'}).drop(columns='row')
    else:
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


def test_101_records_other_than_the_agreed_ones_are_refused(tmp_path):
    root = inputs(tmp_path)
    sites = pd.read_csv(root / er.MARKER)
    sites.loc[2, 'total_fnew'] += .01  # one record's f_new
    sites.to_csv(root / er.MARKER, index=False)
    assert ('results/processed_balesdent_2018.csv is not the cohort bulk_cohort.csv lists, '
            'row for row (site_id, place, duration, f_new)') in er.check_inputs(root)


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
    events = er.read_trace(trace)
    relative = [(kind, Path(path).relative_to(root).as_posix()) for kind, path in events]
    assert relative == [('r', 'results/in.csv'), ('w', 'results/out.csv'), ('w', 'results/tmp.csv'),
                        ('w', 'results/moved.csv'), ('r', 'results/out.csv')]


# A step of several processes: Snakemake and its jobs, a script and its workers. Each process
# traces to a file named for its pid, so the files' order is not the events' order.
CHILD = "import subprocess, sys; subprocess.run([sys.executable, '-c', {!r}], check=True)\n"
MADE, OCTOBER = 'results/experimental/made.csv', 'results/experimental/october.csv'
EARLIER = 'results/experimental/earlier_run'


@pytest.mark.parametrize('parent, status', [
    # Found on oort (atmospheric_variants): Snakemake's jobs write the predictions and the Snakemake
    # process, whose trace sorts first, reads them after; the runner called them never made.
    (CHILD.format(f"open('{MADE}', 'w').write('x')") + f"open('{MADE}').read()", 'ok'),
    # A worker reads October's file and the parent then overwrites it: a stale read, which the
    # files' order hid (the parent's write came first in its file).
    (CHILD.format(f"open('{OCTOBER}').read()") + f"open('{OCTOBER}', 'w').write('x')", 'failed'),
    # A file no process of the step made: still refused.
    (CHILD.format(f"open('{OCTOBER}').read()") + f"open('{MADE}', 'w').write('x')", 'failed'),
    # The control: one process writes, then reads.
    (f"open('{MADE}', 'w').write('x'); open('{MADE}').read()", 'ok'),
    # j_f2hb7q: Snakemake's forced rerun removes an earlier run's output folder (shutil.rmtree opens
    # it) before remaking it; opening a folder reads no file.
    (f"import shutil, os; shutil.rmtree('{EARLIER}'); os.makedirs('{EARLIER}'); open('{EARLIER}/a.csv', 'w')", 'ok'),
], ids=['parent-reads-its-child-s-file', 'child-reads-what-the-parent-then-overwrites', 'reads-what-none-made',
        'one-process', 'removes-an-earlier-output-folder'])
def test_a_step_s_processes_are_checked_in_the_order_they_opened_files(tmp_path, parent, status):
    root = tmp_path / 'repo'
    (root / 'results/experimental').mkdir(parents=True)
    (root / er.MARKER).write_text('marker\n')
    (root / OCTOBER).write_text('stale\n')
    os.utime(root / OCTOBER, (1e9, 1e9))
    (root / EARLIER).mkdir()
    (root / EARLIER / 'a.csv').write_text('stale\n')

    def execute(step, env, log, workdir):
        env = dict(env, PYTHONPATH=str(er.HOOK))
        return subprocess.run([sys.executable, '-c', parent], cwd=workdir, env=env).returncode
    er.run([er.Step('step', ())], root, root.parent / 'logs', execute, lambda path: False)
    row = summary(root).loc['step']
    stale = f"read {OCTOBER}, which neither this run's pipeline nor an earlier step made"
    assert (row.status, row.notes) == (status, stale if status == 'failed' else '')


def test_a_snakemake_step_forces_every_rule_that_makes_results_and_no_download():
    """j_9kspo9, the stage's second run in one checkout: Snakemake found the first run's atmospheric
    outputs newer than their inputs, did nothing, and the step wrote nothing."""
    for step in er.STEPS:
        if step.command[0] != 'snakemake':
            continue
        text = (ROOT / step.command[step.command.index('-s') + 1]).read_text()
        makers = {block.split(':')[0] for block in re.split(r'^rule ', text, flags=re.M)[1:]
                  if re.search(r'output:[^:]*?"(results|figures)/', block)}
        forced = step.command[step.command.index('--forcerun') + 1:] if '--forcerun' in step.command else ()
        assert makers and set(forced) == makers, step.label


def test_a_second_run_sets_the_first_run_s_result_folders_aside_and_keeps_them(run_root):
    """j_9quqvc, the stage's second run in the same checkout: depth_no_cutoff refused its folder, which
    held the first run's (require_empty_output), and so would every script with that guard."""
    from soil_diskin.run_output import require_empty_output, run_record
    folders = ['results/experimental/depth_no_cutoff', 'results/experimental/bulk_log_rate_shuffle_completed']
    for folder in folders:  # the first run's, each with its record and a nested table
        (run_root / folder / 'calibration').mkdir(parents=True)
        (run_root / folder / 'calibration/fits.csv').write_text('first run\n')
        with run_record(run_root / folder / 'run.json', {}):
            pass
    external = run_root / er.EXTERNAL[0]  # the control: a copied-in input beside them stays
    external.parent.mkdir(parents=True, exist_ok=True)
    external.write_text('input\n')
    steps = [er.Step(Path(folder).name, ()) for folder in folders]

    def execute(step, env, log, workdir):
        output = run_root / 'results/experimental' / step.label
        require_empty_output(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / 'out.csv').write_text('second run\n')
        (Path(env['EXPERIMENT_TRACE_DIR']) / '1.tsv').write_text(f'w\t{output / "out.csv"}\n')
        return 0
    assert er.run(steps, run_root, run_root.parent / 'logs', execute, lambda path: False) == 0
    kept = list((run_root.parent / 'earlier-runs').glob(f'*/{folders[0]}/calibration/fits.csv'))
    assert [path.read_text() for path in kept] == ['first run\n']
    assert external.read_text() == 'input\n'


def test_the_run_ends_its_output_with_the_counts_and_each_step_not_ok(run_root):
    """j_pzepjv's job news showed the log's last 40 lines, and none named the two steps that failed."""
    steps = [er.Step('fine', ()), er.Step('broken', (), makes=('results/experimental/b.csv',)),
             er.Step('reader', (), reads=('results/experimental/b.csv',))]

    def execute(step, env, log, workdir):
        Path(log).write_text('Traceback (most recent call last):\nValueError: Invalid age distribution\n\n')
        (run_root / own_output(step.label)).write_text('made\n')
        (Path(env['EXPERIMENT_TRACE_DIR']) / '1.tsv').write_text(f'w\t{run_root / own_output(step.label)}\n')
        return 1 if step.label == 'broken' else 0
    assert er.run(steps, run_root, run_root.parent / 'logs', execute, lambda path: False) == 1
    assert er.closing_report(run_root.parent / 'logs') == [
        'SUMMARY: 1 ok, 1 failed, 1 skipped of 3 steps',
        'FAILED broken: exit 1: ValueError: Invalid age distribution',
        'SKIPPED reader: not started: needs results/experimental/b.csv from broken (failed)']


# The closing inventory.

def test_the_inventory_names_the_commit_the_times_and_what_was_not_remade(tmp_path):
    root = tmp_path / 'repo'
    for path in ('figures/experimental/old_figure.png', 'figures/experimental/new_figure.png',
                 'figures/experimental/checked_out_late.png',
                 'figures/experimental/site_rate_distributions_0_three_models_loglog.png', er.MARKER):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text('x\n')
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'c'], check=True)
    for path in ('figures/experimental/old_figure.png', 'figures/experimental/site_rate_distributions_0_three_models_loglog.png'):
        os.utime(root / path, (1e9, 1e9))  # October's
    os.utime(root / er.MARKER, (1.5e9, 1.5e9))  # this run's inputs, older than what it made
    logs = tmp_path / 'logs'
    (logs / 'trace/a_step').mkdir(parents=True)
    (logs / 'trace/a_step/1.tsv').write_text(f"w\t{root / 'figures/experimental/new_figure.png'}\n")
    text = er.inventory(root, logs)
    head = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    assert f'Commit: `{head}`' in text and (logs / 'inventory.md').read_text() == text
    assert '| a_step | 1 |' in text
    not_remade = text.split('## Tracked outputs not remade')[1].split('##')[0]
    assert 'old_figure.png' in not_remade and 'new_figure.png' not in not_remade  # the control
    # j_f2hb7q: repo-exp was cloned after the inputs were dated, so its checkout dated every tracked
    # file after them; only a step's trace says a file was remade.
    assert 'checked_out_late.png' in not_remade
    assert '`figures/experimental/site_rate_distributions_0_three_models_loglog*`: 1 tracked, 0 remade' in text
    assert 'unavailable, omitted' in text
    assert '- [ ] `figures/experimental/rothamsted_calibration_diagnosis.png` (NOT made by this run)' in text


# The committed outputs (item 68): item 27's 101-site outputs stayed in oort's working tree, and every
# branch kept October's 99-site tables.

def test_every_committed_bulk_table_holds_the_agreed_cohort():
    assert er.check_outputs(ROOT) == []


def test_the_output_check_names_a_table_of_another_cohort_and_passes_the_agreed_one(tmp_path):
    def write(name, frame):
        path = tmp_path / 'figures/experimental' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith('.json'):
            path.write_text(json.dumps(frame))
        else:
            frame.to_csv(path, index=False)

    cohort = er.cohort()
    bulk = cohort.rename(columns={'total_fnew': 'observed'})[['latitude', 'longitude', 'Duration_labeling', 'observed']]
    october = bulk.drop(index=[3, 59])  # the two land-use records October averaged with their pairs
    write('agreed.csv', bulk)
    write('per_model.csv', pd.concat([bulk.assign(model='ln'), bulk.assign(model='fl')]))
    write('october.csv', october)
    write('padded.csv', pd.concat([october, october.iloc[[10, 50]]]))  # 101 rows, two of them twice
    write('one_model_short.csv', pd.concat([bulk.assign(model='ln'), october.assign(model='fl')]))
    write('site_rows.csv', cohort.rename(columns={'row': 'site_row', 'latitude': 'Latitude', 'longitude': 'Longitude'})
          [['site_row', 'Latitude', 'Longitude']].assign(alpha=np.linspace(.5, 1, 101)))  # alpha fitted, not repeated
    write('one_based.csv', bulk.assign(source_row=cohort.row + 1))
    layers = pd.DataFrame({'latitude': np.zeros(635), 'Duration_labeling': 5, 'profile_id': 'p'})
    write('layers.csv', layers)  # a layer table is not a bulk table
    write('mixed.csv', pd.concat([bulk.assign(cohort='Bulk', npp_multiplier=m) for m in (.5, 1)]
                                 + [layers.assign(cohort='Depth-resolved')]))
    write('fig.csv', pd.DataFrame({'panel': ['bulk soil lognormal model', 'depth-resolved'], 'N': [101, 635]}))
    write('stale_fig.csv', pd.DataFrame({'panel': ['bulk soil lognormal model', 'depth-resolved'], 'N': [99, 635]}))
    write('land_use.csv', pd.DataFrame({'scale': 'bulk', 'land_use': ['CROP', 'All'], 'N': [37, 101]}))
    write('bulk_correlations.csv', pd.DataFrame({'model': ['ln'], 'n_records': [99], 'n_locations': [74]}))
    write('agreed_fits.csv', pd.DataFrame({'model': ['ln'], 'n_records': [101]}))  # beside agreed.csv
    write('diagnostics.json', {'records': 99, 'distinct_coordinate_pairs': 74})
    write('layer_diagnostics.json', {'n_records': 635, 'cohort': 'depth-resolved layers'})
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    subprocess.run(['git', '-C', str(tmp_path), 'add', '.'], check=True)

    problems = er.check_outputs(tmp_path)

    assert sorted(problem.split(':')[0].split(' (')[0].removeprefix('figures/experimental/') for problem in problems) == [
        'bulk_correlations.csv', 'diagnostics.json', 'october.csv', 'one_model_short.csv', 'padded.csv',
        'stale_fig.csv']
    assert ("figures/experimental/padded.csv: 101 bulk rows; 2 of the cohort's 101 records missing, 2 rows not one "
            "of them or repeated (by Duration_labeling, latitude, longitude, total_fnew)") in problems
    assert 'figures/experimental/stale_fig.csv: N 99 for the bulk cohort, not 101' in problems


# The review's three stale outputs, each alone in a repository: October's 99-record file fails, the committed one passes.
OCTOBER_COMMIT = 'a4cd300'  # the last commit before item 68 remade the outputs on the 101-record cohort
FIG4 = 'figures/fig4.csv'
NPP_METRICS = 'figures/experimental/npp_scaling_sensitivity/metrics.csv'
KINETICS = ('figures/experimental/lognormal_kinetics_bulk.csv', 'figures/experimental/powerlaw_alpha1_kinetics_bulk.csv')


def committed(revision, path):
    shown = subprocess.run(['git', '-C', str(ROOT), 'show', f'{revision}:{path}'], capture_output=True)
    if shown.returncode:
        pytest.skip(f'{revision} is not in this clone')
    return shown.stdout


def padded(revision, path):
    """The table with two of its rows written twice, as many rows as the cohort has when the table has 99."""
    table = pd.read_csv(__import__('io').BytesIO(committed(revision, path)))
    return pd.concat([table, table.iloc[[10, 50]]]).to_csv(index=False).encode()


def problems_alone(tmp_path, path, content):
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_bytes(content)
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    subprocess.run(['git', '-C', str(tmp_path), 'add', '.'], check=True)
    return er.check_outputs(tmp_path)


@pytest.mark.parametrize('path, stale, problem', [
    (FIG4, lambda: committed(OCTOBER_COMMIT, FIG4), 'figures/fig4.csv: N 99 for the bulk cohort, not 101'),
    (NPP_METRICS, lambda: committed(OCTOBER_COMMIT, NPP_METRICS),
     'figures/experimental/npp_scaling_sensitivity/metrics.csv: n 99 for the bulk cohort, not 101'),
    *[(path, lambda path=path: padded(OCTOBER_COMMIT, path),
       f"{path}: 101 bulk rows; 4 of the cohort's 101 records missing, 4 rows not one of them or repeated")
      for path in KINETICS],
], ids=['october_fig4', 'october_npp_metrics', 'padded_lognormal_kinetics', 'padded_powerlaw_kinetics'])
def test_the_output_check_fails_each_stale_output_the_review_named(tmp_path, path, stale, problem):
    problems = problems_alone(tmp_path / 'stale', path, stale())
    assert problems and all(found.startswith(problem) for found in problems), problems
    assert problems_alone(tmp_path / 'head', path, committed('HEAD', path)) == []
