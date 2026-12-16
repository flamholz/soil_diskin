"""Run Yinon's experiments on a pipeline run's outputs, one at a time (decision note 0002).

STEPS is the schedule: each step is one command, with the steps whose outputs it reads
(`after`). `run` executes them in order and, for each:

- skips it, naming the reason, when a step it comes after did not succeed;
- records every file its Python processes read and write under results/ and figures/
  (trace_hook/sitecustomize.py), and fails it when it read a file this run did not make:
  a file is current when an earlier step of this run wrote it (and succeeded), when a
  pipeline rule makes it and it is not older than the run's inputs (`marker`), or when
  it is one of the EXTERNAL inputs the run copied in and `check_inputs` checked; an
  earlier step's file read without declaring that step in `after` is noted;
- fails it when it exits nonzero or writes nothing.

Independent steps run on after a failure. The run exits 1 when any step failed or was
skipped, 0 when all succeeded. `check_inputs` refuses a cohort other than the agreed one
(101 bulk records at 74 places, 754 layers, 101-row fits) and NPP tables other than the
ones their records describe, before any step runs.

    python -m soil_diskin.experimental.experiment_run check-inputs [--after-pipeline]
    python -m soil_diskin.experimental.experiment_run run --logs ../logs/experiments [--only LABEL ...]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HOOK = Path(__file__).resolve().parent / 'trace_hook'
CORES = 12  # the pipeline's share of oort, free once it has ended; 03g keeps its one core
O = '--overwrite-figures'  # October's committed figures in these folders are what the run remakes

# The cohort Yinon ruled on ("Follow main's 101", 2026-12-16).
EXPECTED = {'bulk_records': 101, 'places': 74, 'layers': 754}
MARKER = 'results/processed_balesdent_2018.csv'  # copied in and dated first: everything the run makes is newer
BULK_FITS = [f'results/03_calibrate_models/{name}.csv' for name in (
    'lognormal_model_optimization_results', 'powerlaw_model_optimization_results',
    'loguniform_model_optimization_results', 'weibull_model_optimization_results',
    'general_powerlaw_model_optimization_results', 'general_powerlaw_model_optimization_results_alpha_half')]
NPP_TABLES = {'results/02_npp/site_npp.csv': {'processed_balesdent_2018', 'processed_balesdent_2018_sampled_soilgrids'},
              'results/02_npp/israd_npp.csv': {'israd_profiles'}}
# Inputs the run copies in rather than makes (see the run script's copy stages), and files in git.
EXTERNAL = ('results/experimental/bare_fallow_site_inputs.csv', 'results/experimental/bare_fallow_site_products.csv',
            'results/experimental/israd_npp.csv', 'results/experimental/israd_npp.json', 'results/process_he_2016/')


@dataclass(frozen=True)
class Step:
    label: str
    command: tuple  # run as `uv run --no-sync *command` from the repository root
    after: tuple = ()  # labels of the steps whose outputs this one reads


def py(label, module=None, *args, after=()):
    """A step that runs `python -m notebooks.experimental.<module> args` (module defaults to label)."""
    return Step(label, ('python', '-m', f'notebooks.experimental.{module or label}', *map(str, args)), tuple(after))


KINETICS = ('plot_lognormal_kinetics', 'plot_powerlaw_kinetics')
FROZEN, LAYERS = ('frozen_bulk',), ('frozen_layers',)
SWEEPS = ('bulk_powerlaw_alpha_rmse', 'depth_powerlaw_alpha_rmse')
FALLOW_FITS = ('bare_fallow_grassland_inputs', 'bare_fallow_rate_fits', 'bare_fallow_lognormal_inert_fits')

STEPS = [
    # The frozen lognormal fitter (bulk, layers): most experiments read its tables.
    Step('frozen_bulk', ('python', '-m', 'soil_diskin.experimental.lognormal', '--n-jobs', str(CORES))),
    Step('frozen_layers', ('python', '-m', 'soil_diskin.experimental.lognormal', '--sites',
                           'results/all_sites_14C_turnover_depth_resolved.csv', '--out-dir',
                           'results/03_calibrate_models/depth_resolved', '--n-jobs', str(CORES))),
    # Kinetics tables, then what reads them.
    py('plot_lognormal_kinetics'),
    py('plot_powerlaw_kinetics'),
    py('npp_scaling_sensitivity', after=KINETICS),
    py('plot_npp_scaling_sensitivity', after=['npp_scaling_sensitivity']),
    py('age_moment_scaling_surface', after=['npp_scaling_sensitivity']),
    py('depth_paired_permutation', after=['npp_scaling_sensitivity']),
    py('vegetation_lag_sensitivity', after=KINETICS),
    py('plot_vegetation_lag_sensitivity', after=['vegetation_lag_sensitivity']),
    py('binned_kinetics_rmse', after=['npp_scaling_sensitivity']),
    py('binned_curve_rmse', after=['depth_paired_permutation']),
    py('depth_fnew_spearman', after=KINETICS),
    py('ar_turnover_scaling', after=['npp_scaling_sensitivity']),
    py('ar_turnover_scaling_positive', 'ar_turnover_scaling', '--positive-ages-only', after=['npp_scaling_sensitivity']),
    py('ar_turnover_scaling_soil', 'ar_turnover_scaling', '--bomb-reference', 'soil', after=['npp_scaling_sensitivity']),
    py('ar_turnover_scaling_atmosphere', 'ar_turnover_scaling', '--bomb-reference', 'atmosphere',
       after=['npp_scaling_sensitivity']),
    py('ar_turnover_site_coverage', after=['npp_scaling_sensitivity', 'ar_turnover_scaling']),
    py('plot_ar_turnover_site_cutoff', after=['ar_turnover_site_coverage']),
    py('plot_powerlaw_exact_scaling', after=['plot_powerlaw_kinetics']),
    py('matched_century_perturbation'),
    py('depth_no_cutoff', None, O),
    # Figures from the bulk and layer fits.
    py('20261016_rothman_results', after=FROZEN),
    py('plot_sigma_vs_powerlaw_ratio', after=FROZEN),
    py('plot_median_mode_illustration', after=FROZEN),
    py('plot_lognormal_age_collapse', after=FROZEN),
    py('plot_age_vs_radiocarbon_age', after=FROZEN),
    py('plot_site_rate_distributions', None, '--site-row', 0, after=FROZEN),
    py('plot_site_rate_distributions_log_density', 'plot_site_rate_distributions', '--site-row', 0, '--log-density',
       after=FROZEN),
    py('plot_site_rate_distributions_log_y', 'plot_site_rate_distributions', '--site-row', 0, '--log-y', after=FROZEN),
    py('plot_site_rate_distributions_log_density_log_y', 'plot_site_rate_distributions', '--site-row', 0,
       '--log-density', '--log-y', after=FROZEN),
    py('fig_age_distributions_fnew_quintiles', after=FROZEN),
    py('plot_bulk_log_rate_moments', after=FROZEN),
    py('plot_lognormal_parameters_climate', after=FROZEN + LAYERS),
    py('plot_mu_worldclim_correlations', after=FROZEN),
    py('plot_layered_lognormal_parameters', after=LAYERS),
    py('plot_layered_lognormal_parameters_binned', 'plot_layered_lognormal_parameters', '--binned', after=LAYERS),
    py('plot_layered_lognormal_parameters_correlation', 'plot_layered_lognormal_parameters', '--correlation-only',
       after=LAYERS),
    py('plot_site_turnover_overlay'),
    py('predict_lognormal_worldclim', after=['plot_lognormal_parameters_climate']),
    py('predict_lognormal_worldclim_random', after=['predict_lognormal_worldclim']),
    py('rmse_by_land_use'),
    py('fig4_bulk_layers'),
    py('fig4_bulk_layers_no_soilgrids', 'fig4_bulk_layers', '--exclude-layered-soilgrids'),
    py('fig4_stock_ratio'),
    py('fig4_new'),
    py('plot_raw_fnew_ols'),
    py('plot_rate_approximations', after=FROZEN),
    py('fig_weibull_vs_others'),
    # The power-law exponent sweeps, in the order their tables feed each other.
    py('bulk_powerlaw_alpha_rmse', None, '--workers', CORES),
    py('depth_powerlaw_alpha_rmse'),
    py('plot_powerlaw_exact_scaling_optima', after=SWEEPS),
    py('powerlaw_full_match_range', after=SWEEPS),
    py('plot_powerlaw_alpha_rmse', after=SWEEPS + ('powerlaw_full_match_range',)),
    py('plot_powerlaw_alpha_rmse_full_match', 'plot_powerlaw_alpha_rmse', '--full-match',
       after=SWEEPS + ('powerlaw_full_match_range',)),
    py('soft_cutoff_alpha_sweep', None, O),
    py('plot_soft_cutoff_scan_rates', after=('soft_cutoff_alpha_sweep',) + FROZEN),
    py('soft_cutoff_powerlaw', None, O),
    # The log-rate shuffle and the constraint plots that read its fits.
    py('bulk_log_rate_shuffle', None, '--output-dir', 'results/experimental/bulk_log_rate_shuffle_completed',
       '--n-jobs', CORES, O, after=FROZEN),
    py('plot_lognormal_constraint_slopes', after=['bulk_log_rate_shuffle']),
    py('plot_lognormal_constraint_isolines', after=['bulk_log_rate_shuffle']),
    # Lognormal experiments that fit or simulate.
    py('slow_tail_shape_experiment', None, O, after=FROZEN),
    py('slow_tail_removal_experiment', None, O, after=FROZEN),
    py('slow_tail_identifiability_experiment', None, O, after=FROZEN),
    py('lognormal_randomization_experiment', None, O),
    py('lognormal_recovery_experiment'),
    py('lognormal_recovery_experiment_direct', None, O),
    py('lognormal_recovery_experiment_multiroot'),
    py('simulate_lognormal_input_variability'),
    py('calibrate_lognormal_input_variability', None, '--n-jobs', CORES, O,
       after=['simulate_lognormal_input_variability']),
    py('calibrate_lognormal_israd', None, '--n-jobs', CORES, O),
    py('generalized_lognormal_scan', None, O),
    py('fig4a_lognormal_fm_sensitivity'),
    py('fig4a_lognormal_fm_sensitivity_01'),
    # 03b_lognormal_calibration writes the three age scans 03b_lognormal_age_scan writes, on the
    # same age grid, so only it runs.
    py('03b_lognormal_calibration'),
    # Weibull and generalized power law (03h writes its own files; the pipeline owns weibull_*).
    py('03h_calibrate_weibull_model'),
    py('04c_collect_weibull_predictions', after=['03h_calibrate_weibull_model']),
    py('03f_calibrate_generalized_powerlaw_model_shared_alpha'),
    py('03e_calibrate_generalized_powerlaw_model_fixed_tmin'),
    # Bare fallow (the site products were copied from October's run).
    py('bare_fallow_grassland_inputs'),
    py('bare_fallow_rate_fits'),
    py('bare_fallow_weighted_fits'),
    py('bare_fallow_lognormal_inert_fits'),
    py('bare_fallow_pool_plus_inert', after=['bare_fallow_grassland_inputs', 'bare_fallow_rate_fits']),
    py('bare_fallow_fl_collapse', after=FALLOW_FITS),
    py('bare_fallow_lognormal_collapse', after=FALLOW_FITS),
    py('bare_fallow_age_turnover', after=FALLOW_FITS),
    py('bare_fallow_log_time'),
    py('bare_fallow_prediction_scatter', after=FALLOW_FITS),
    py('bare_fallow_prediction_scatter_inert', 'bare_fallow_prediction_scatter', '--inert', after=FALLOW_FITS),
    py('bare_fallow_prediction_tests', after=FALLOW_FITS),
    # Rothamsted (model selection takes about 15 minutes).
    py('rothamsted_model_selection'),
    py('rothamsted_model_selection_report', after=['rothamsted_model_selection']),
    py('rothamsted_site_calibration', after=['bare_fallow_grassland_inputs']),
    py('rothamsted_site_calibration_turnover10', 'rothamsted_site_calibration', '--turnover', 10,
       after=['bare_fallow_grassland_inputs']),
    py('rothamsted_calibration_diagnosis', after=['rothamsted_site_calibration', 'bare_fallow_rate_fits']),
    # Atmospheric variants, through their own Snakefile.
    Step('atmospheric_variants', ('snakemake', '-s', 'notebooks/experimental/Snakefile.atmospheric',
                                  '--cores', str(CORES))),
]

# Scripts the run does not run, each for a reason (decision note 0002).
NOT_RUN = {
    'fig3_rate_models_calcs': 'its Gamma, Gaussian-rate and log-uniform-rate predictions have no producer on main',
    'fig3_rate_models': 'reads fig3_rate_models_calcs and the same predictions',
    '03b_lognormal_age_scan': '03b_lognormal_calibration writes the same three age scans on the same grid',
}


def environment(trace, root):
    """The step's environment: its trace folder, and every worker pool capped at CORES."""
    env = dict(os.environ, EXPERIMENT_TRACE_DIR=str(trace), EXPERIMENT_TRACE_ROOT=str(root), MPLBACKEND='Agg',
               LOKY_MAX_CPU_COUNT=str(CORES), N_JOBS=str(CORES), NUMBA_NUM_THREADS=str(CORES),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(HOOK), env.get('PYTHONPATH')]))
    return env


def execute(step, env, log, root):
    """Run one step; return its exit code."""
    with open(log, 'w') as stream:
        return subprocess.run(['uv', 'run', '--no-sync', *step.command], cwd=root, env=env,
                              stdout=stream, stderr=subprocess.STDOUT).returncode


def read_trace(folder):
    """[(kind, path)] per process, in the order each process opened them."""
    return [[tuple(line.rstrip('\n').split('\t', 1)) for line in path.read_text().splitlines() if '\t' in line]
            for path in sorted(Path(folder).glob('*.tsv'))]


def is_pipeline_output(path):
    from soil_diskin.experimental.pipeline_tables import producer
    return producer(path) is not None


def closure(label, steps):
    """The steps `label` comes after, directly or through others."""
    after = {s.label: s.after for s in steps}
    seen, todo = set(), list(after[label])
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo += after.get(name, ())
    return seen


def run(steps=STEPS, root=ROOT, logs=None, execute=execute, pipeline_output=is_pipeline_output, external=EXTERNAL):
    """Run `steps` in order; return 0 if every one succeeded, else 1. Writes logs/summary.tsv."""
    root, logs = Path(root), Path(logs or root.parent / 'logs/experiments')
    logs.mkdir(parents=True, exist_ok=True)
    marker = (root / MARKER).stat().st_mtime
    writers, status = {}, {}
    summary = logs / 'summary.tsv'
    summary.write_text('label\tstatus\texit\tseconds\tnotes\n')
    for step in steps:
        start, code, notes = time.time(), '', []
        waiting = [name for name in step.after if name in status and status[name] != 'ok']
        if waiting:
            status[step.label] = 'skipped'
            notes.append('needs ' + ', '.join(f'{name} ({status[name]})' for name in waiting))
        else:
            trace = logs / 'trace' / step.label
            trace.mkdir(parents=True, exist_ok=True)
            for old in trace.glob('*.tsv'):
                old.unlink()
            code = execute(step, environment(trace, root), logs / f'{step.label}.log', root)
            problems, own = [], set()
            before = closure(step.label, steps)
            for events in read_trace(trace):
                for kind, path in events:
                    path = Path(path)
                    if kind == 'w':
                        own.add(path)
                        continue
                    if path in own:
                        continue  # this step wrote it first
                    relative = path.relative_to(root).as_posix()
                    if path in writers:
                        writer = writers[path]
                        if status[writer] != 'ok':
                            problems.append(f'read {relative}, written by {writer}, which failed')
                        elif writer != step.label and writer not in before:
                            notes.append(f'reads {relative} from {writer}, not declared in after')
                    elif relative.startswith(external):
                        pass
                    elif not (path.exists() and path.stat().st_mtime >= marker and pipeline_output(path)):
                        problems.append(f'read {relative}, which neither this run\'s pipeline nor an earlier step made')
            if code != 0:
                problems.insert(0, f'exit {code}')
            elif not own:
                problems.append('wrote nothing under results/ or figures/')
            status[step.label] = 'failed' if problems else 'ok'
            notes = problems + sorted(set(notes))
            for path in own:
                writers[path] = step.label
        line = f'{step.label}\t{status[step.label]}\t{code}\t{time.time() - start:.0f}\t{"; ".join(notes)}'
        with summary.open('a') as stream:
            stream.write(line + '\n')
        print(line, flush=True)
    counts = {name: sum(1 for s in status.values() if s == name) for name in ('ok', 'failed', 'skipped')}
    print(f"SUMMARY: {counts['ok']} ok, {counts['failed']} failed, {counts['skipped']} skipped; see {summary}",
          flush=True)
    return 0 if counts['ok'] == len(steps) else 1


def check_inputs(root=ROOT, after_pipeline=False, expected=EXPECTED):
    """Problems with the run's inputs: the cohort's counts and the NPP tables' records. [] if none."""
    import pandas as pd
    from soil_diskin.utils import file_digest
    root, problems = Path(root), []

    def rows(relative, count, **read):
        path = root / relative
        if not path.exists():
            problems.append(f'{relative} is missing')
            return None
        table = pd.read_csv(path, **read)
        if len(table) != count:
            problems.append(f'{relative} has {len(table)} rows, not {count}')
        return table

    sites = rows('results/processed_balesdent_2018.csv', expected['bulk_records'])
    if sites is not None and len(sites[['Latitude', 'Longitude']].drop_duplicates()) != expected['places']:
        problems.append(f"results/processed_balesdent_2018.csv has "
                        f"{len(sites[['Latitude', 'Longitude']].drop_duplicates())} places, not {expected['places']}")
    rows('results/processed_balesdent_2018_sampled_soilgrids.csv', expected['layers'], dtype={'profile_id': str})
    for table, sources in NPP_TABLES.items():
        record = (root / table).with_suffix('.json')
        if not record.exists() or not (root / table).exists():
            problems.append(f'{table} or its record is missing')
            continue
        meta = json.loads(record.read_text())
        lacking = [key for key in ('table_sha256', 'sources') if key not in meta]
        if lacking:  # a stub or hand-made record: not a table the NPP query wrote
            problems.append(f'{table}: its record lacks {", ".join(lacking)}')
            continue
        if file_digest(root / table) != meta['table_sha256']:
            problems.append(f'{table} is not the table its record describes (table_sha256)')
        if set(meta['sources']) != sources:
            problems.append(f'{table} was made from {sorted(meta["sources"])}, not {sorted(sources)}')
        for name, source in meta['sources'].items():
            local = root / 'results' / source['path'].split('/results/', 1)[1]
            if not local.exists() or file_digest(local) != source['sha256']:
                problems.append(f'{table}: {local.relative_to(root)} is not the table the query read')
    record = root / 'results/02_npp/site_npp.json'
    if record.exists() and json.loads(record.read_text()).get('n_locations') != expected['places']:
        problems.append(f"results/02_npp/site_npp.json does not cover {expected['places']} places")
    if after_pipeline:
        rows('results/all_sites_14C_turnover.csv', expected['bulk_records'])
        rows('results/all_sites_14C_turnover_depth_resolved.csv', expected['layers'], dtype={'profile_id': str})
        for fits in BULK_FITS:
            rows(fits, expected['bulk_records'])
        cache = root / 'results/experimental/israd_npp.csv'
        record = cache.with_suffix('.json')
        if not (cache.exists() and record.exists()) or file_digest(cache) != json.loads(record.read_text()).get('table_sha256'):
            problems.append('results/experimental/israd_npp.csv is missing or not the table its record describes')
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['check-inputs', 'run', 'list'])
    parser.add_argument('--after-pipeline', action='store_true', help='also check the turnover and fit tables')
    parser.add_argument('--logs', type=Path)
    parser.add_argument('--only', nargs='+', help='run only these steps (a code-path check)')
    args = parser.parse_args()
    if args.action == 'list':
        for step in STEPS:
            print(step.label, ' '.join(step.command), sep='\t')
        return 0
    problems = check_inputs(ROOT, after_pipeline=args.after_pipeline or args.action == 'run')
    for problem in problems:
        print('STOP:', problem, flush=True)
    if problems:
        return 2
    print('inputs: the agreed cohort and the recorded NPP tables', flush=True)
    if args.action == 'run':
        steps = [step for step in STEPS if not args.only or step.label in args.only]
        return run(steps, ROOT, args.logs)
    return 0


if __name__ == '__main__':
    sys.exit(main())
