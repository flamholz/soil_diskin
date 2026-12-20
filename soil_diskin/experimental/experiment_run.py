"""Run Yinon's experiments on a pipeline run's outputs, one at a time (decision note 0002).

STEPS is the schedule: each step is one command, with the files of other steps that the
command, with its chosen arguments, reads (`reads`), and the files it makes that other
steps read (`makes`). `run` executes the steps in order and, for each:

- does not start it, naming the reason, when a file it reads was not made in this run: its
  producer failed or was itself not started, or succeeded without writing that file (a file
  left from an earlier run is never read in its place);
- records every file its Python processes read and write under results/ and figures/
  (trace_hook/sitecustomize.py), and fails it when it read a file this run did not make:
  a file is current when an earlier step of this run wrote it (and succeeded), when a
  pipeline rule makes it and it is not older than the run's inputs (`marker`), or when
  it is one of the EXTERNAL inputs the run copied in and `check_inputs` checked; an
  earlier step's file read without declaring it in `reads` is noted;
- fails it when it exits nonzero or writes nothing.

Before the first step, the result folders of an earlier run (set_aside_earlier_runs) are moved
aside, kept, so the scripts that refuse to overwrite a run start empty.

Independent steps run on after a failure. The run exits 1 when any step failed or was
skipped, 0 when all succeeded. `check_inputs` refuses a cohort other than the agreed one
(101 bulk records at 74 places, 754 layers, 101-row fits) and NPP tables other than the
ones their records describe, before any step runs. `inventory` writes the stage's closing
checklist (inventory.md beside summary.tsv); `run` writes it too, then prints its closing report
(the counts, then each step not ok with its reason) as its last lines.

    python -m soil_diskin.experimental.experiment_run check-inputs [--after-pipeline]
    python -m soil_diskin.experimental.experiment_run check-outputs
    python -m soil_diskin.experimental.experiment_run run --logs ../logs/experiments [--only LABEL ...]
    python -m soil_diskin.experimental.experiment_run inventory --logs ../logs/experiments
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
import re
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
            'results/experimental/israd_npp.csv', 'results/experimental/israd_npp.json')


@dataclass(frozen=True)
class Step:
    label: str
    command: tuple  # run as `uv run --no-sync *command` from the repository root
    reads: tuple = ()  # files other steps make that this command, with these arguments, reads
    makes: tuple = ()  # files this command makes that other steps read


def py(label, module=None, *args, reads=(), makes=()):
    """A step that runs `python -m notebooks.experimental.<module> args` (module defaults to label)."""
    return Step(label, ('python', '-m', f'notebooks.experimental.{module or label}', *map(str, args)),
                tuple(reads), tuple(makes))


# The files steps make for other steps, each read at the line named (notebooks/experimental/ unless said).
FE, EX, CM = 'figures/experimental', 'results/experimental', 'results/03_calibrate_models'
FROZEN_BULK = f'{CM}/03b_lognormal_predictions_calcurve_python.csv'  # soil_diskin/experimental/lognormal.py
FROZEN_LAYERS = f'{CM}/depth_resolved/03b_lognormal_predictions_calcurve_python.csv'
LN_KINETICS = tuple(f'{FE}/lognormal_kinetics_{c}.csv' for c in ('bulk', 'depth_resolved'))  # plot_lognormal_kinetics:83,93
FL_KINETICS = tuple(f'{FE}/powerlaw_alpha1_kinetics_{c}.csv' for c in ('bulk', 'depth_resolved'))  # plot_powerlaw_kinetics:85,96
NPP_RECORDS, NPP_METRICS = (f'{FE}/npp_scaling_sensitivity/{n}.csv' for n in ('records', 'metrics'))  # :139-142
LAG_RECORDS, LAG_METRICS = (f'{FE}/vegetation_lag_sensitivity/{n}.csv' for n in ('records', 'metrics'))  # :180-183
EXAMPLE_LAYERS = f'{FE}/depth_paired_permutation/example_layers.csv'  # depth_paired_permutation:143
AR_SURFACE, AR_GRID = f'{FE}/ar_turnover_scaling/surface.csv', f'{FE}/ar_turnover_scaling/site_coverage_grid.csv'
CLIMATE_FITS = tuple(f'{FE}/{k}_lognormal_parameters_climate.csv' for k in ('bulk', 'layered'))  # :144-148
WORLDCLIM = tuple(f'results/worldclim_prediction/{n}' for n in ('site_data.csv', 'method.json', 'summary.csv'))
SWEEP = f'{EX}/generalized_powerlaw_alpha_sweep'
SWEEP_BULK, SWEEP_DEPTH, FULL_MATCH = f'{SWEEP}/bulk.csv', f'{SWEEP}/depth.csv', f'{SWEEP}/full_match.csv'
SOFT = tuple(f'{EX}/soft_cutoff_alpha_sweep_interior/{n}.csv' for n in ('fits_and_predictions', 'metrics'))
SHUFFLE = f'{EX}/bulk_log_rate_shuffle_completed'
SHUFFLE_INPUTS, SHUFFLE_REFITS = f'{SHUFFLE}/original_inputs.csv', f'{SHUFFLE}/original_refits.csv'
VARIABILITY = f'{EX}/lognormal_input_variability.csv'
WEIBULL_03H = f'{EX}/03h_weibull_model_optimization_results.csv'
GRASS, RATE_FITS, INERT_FITS = (f'{EX}/bare_fallow_{n}.csv' for n in ('grassland_inputs', 'rate_fits',
                                                                        'lognormal_inert_fits'))
SELECTION = tuple(f'{EX}/rothamsted_model_selection_{n}.csv' for n in ('fits', 'posteriors'))
SITE_SUMMARY = f'{EX}/rothamsted_site_calibration_summary.csv'  # the default (no --turnover) run's

STEPS = [
    # The frozen lognormal fitter (bulk, layers): most experiments read its tables.
    Step('frozen_bulk', ('python', '-m', 'soil_diskin.experimental.lognormal', '--n-jobs', str(CORES)),
         makes=(FROZEN_BULK,)),
    Step('frozen_layers', ('python', '-m', 'soil_diskin.experimental.lognormal', '--sites',
                           'results/all_sites_14C_turnover_depth_resolved.csv', '--out-dir',
                           'results/03_calibrate_models/depth_resolved', '--n-jobs', str(CORES)),
         makes=(FROZEN_LAYERS,)),
    # Kinetics tables, then what reads them.
    py('plot_lognormal_kinetics', makes=LN_KINETICS),
    py('plot_powerlaw_kinetics', makes=FL_KINETICS),
    py('npp_scaling_sensitivity', reads=LN_KINETICS + FL_KINETICS, makes=(NPP_RECORDS, NPP_METRICS)),  # :88-91
    py('plot_npp_scaling_sensitivity', reads=(NPP_RECORDS, NPP_METRICS)),  # :134-135
    py('age_moment_scaling_surface', reads=(NPP_RECORDS,)),  # :163, SOURCE from depth_paired_permutation
    py('depth_paired_permutation', reads=(NPP_RECORDS,), makes=(EXAMPLE_LAYERS,)),  # :33,153
    py('vegetation_lag_sensitivity', reads=LN_KINETICS + FL_KINETICS, makes=(LAG_RECORDS, LAG_METRICS)),  # :98-101
    py('plot_vegetation_lag_sensitivity', reads=(LAG_RECORDS, LAG_METRICS)),  # :175-176
    py('binned_kinetics_rmse', reads=(NPP_RECORDS,)),  # :127
    py('binned_curve_rmse', reads=(EXAMPLE_LAYERS,)),  # :112
    py('depth_fnew_spearman', reads=(LN_KINETICS[1], FL_KINETICS[1])),  # :24-26
    py('ar_turnover_scaling', reads=(NPP_RECORDS,), makes=(AR_SURFACE,)),  # :226,238
    # The variants write to their own subfolders (ar_turnover_scaling:217-220).
    py('ar_turnover_scaling_positive', 'ar_turnover_scaling', '--positive-ages-only', reads=(NPP_RECORDS,)),
    py('ar_turnover_scaling_soil', 'ar_turnover_scaling', '--bomb-reference', 'soil', reads=(NPP_RECORDS,)),
    py('ar_turnover_scaling_atmosphere', 'ar_turnover_scaling', '--bomb-reference', 'atmosphere',
       reads=(NPP_RECORDS,)),
    py('ar_turnover_site_coverage', reads=(NPP_RECORDS, AR_SURFACE), makes=(AR_GRID,)),  # :55,74,82
    py('plot_ar_turnover_site_cutoff', reads=(AR_GRID,)),  # :18
    py('plot_powerlaw_exact_scaling', reads=(FL_KINETICS[1],)),  # :22,82
    py('matched_century_perturbation'),
    py('depth_no_cutoff', None, O),
    # Figures from the bulk and layer fits.
    py('20261016_rothman_results', reads=(FROZEN_BULK, FROZEN_LAYERS)),  # :64-66, both analyses
    py('plot_sigma_vs_powerlaw_ratio', reads=(FROZEN_BULK,)),
    py('plot_median_mode_illustration', reads=(FROZEN_BULK,)),
    py('plot_lognormal_age_collapse', reads=(FROZEN_BULK,)),
    py('plot_age_vs_radiocarbon_age', reads=(FROZEN_BULK,)),  # load_moments, plot_bulk_log_rate_moments:25
    py('plot_site_rate_distributions', None, '--site', 'N100', reads=(FROZEN_BULK,)),
    py('plot_site_rate_distributions_log_density', 'plot_site_rate_distributions', '--site', 'N100', '--log-density',
       reads=(FROZEN_BULK,)),
    py('plot_site_rate_distributions_log_y', 'plot_site_rate_distributions', '--site', 'N100', '--log-y',
       reads=(FROZEN_BULK,)),
    py('plot_site_rate_distributions_log_density_log_y', 'plot_site_rate_distributions', '--site', 'N100',
       '--log-density', '--log-y', reads=(FROZEN_BULK,)),
    py('fig_age_distributions_fnew_quintiles', reads=(FROZEN_BULK,)),
    py('plot_bulk_log_rate_moments', reads=(FROZEN_BULK,)),
    py('plot_lognormal_parameters_climate', reads=(FROZEN_BULK, FROZEN_LAYERS), makes=CLIMATE_FITS),  # :33-35
    py('plot_mu_worldclim_correlations', reads=(FROZEN_BULK, FROZEN_LAYERS)),  # :45,61-66, bulk and layered
    py('plot_layered_lognormal_parameters', reads=(FROZEN_LAYERS,)),
    py('plot_layered_lognormal_parameters_binned', 'plot_layered_lognormal_parameters', '--binned',
       reads=(FROZEN_LAYERS,)),
    py('plot_layered_lognormal_parameters_correlation', 'plot_layered_lognormal_parameters', '--correlation-only',
       reads=(FROZEN_LAYERS,)),
    py('plot_site_turnover_overlay'),
    py('predict_lognormal_worldclim', reads=CLIMATE_FITS, makes=WORLDCLIM),  # :111
    py('predict_lognormal_worldclim_random', reads=WORLDCLIM),  # :31,56,113 (PREVIOUS)
    py('rmse_by_land_use'),
    py('fig4_bulk_layers'),
    py('fig4_bulk_layers_no_soilgrids', 'fig4_bulk_layers', '--exclude-layered-soilgrids'),
    py('fig4_stock_ratio'),
    py('fig4_new'),
    py('plot_raw_fnew_ols'),
    py('plot_raw_fnew_ols_depth_resolved', 'plot_raw_fnew_ols', '--depth-resolved'),
    py('plot_rate_approximations', reads=(FROZEN_BULK,)),
    py('fig_weibull_vs_others'),
    # The power-law exponent sweeps, in the order their tables feed each other.
    py('bulk_powerlaw_alpha_rmse', None, '--workers', CORES, makes=(SWEEP_BULK,)),
    py('depth_powerlaw_alpha_rmse', makes=(SWEEP_DEPTH,)),
    py('plot_powerlaw_exact_scaling_optima', reads=(SWEEP_BULK, SWEEP_DEPTH)),  # :123-124
    py('powerlaw_full_match_range', reads=(SWEEP_BULK, SWEEP_DEPTH), makes=(FULL_MATCH,)),  # :38-39,92
    py('plot_powerlaw_alpha_rmse', reads=(SWEEP_BULK, SWEEP_DEPTH)),  # :46, the default reads the sweeps only
    py('plot_powerlaw_alpha_rmse_full_match', 'plot_powerlaw_alpha_rmse', '--full-match', reads=(FULL_MATCH,)),  # :28
    py('soft_cutoff_alpha_sweep', None, O, makes=SOFT),
    py('plot_soft_cutoff_scan_rates', reads=SOFT + (FROZEN_BULK,)),  # :35-40
    py('soft_cutoff_powerlaw', None, O),
    # The log-rate shuffle and the constraint plots that read its fits.
    py('bulk_log_rate_shuffle', None, '--output-dir', SHUFFLE, '--n-jobs', CORES, O,
       reads=(FROZEN_BULK,), makes=(SHUFFLE_INPUTS, SHUFFLE_REFITS)),  # :263, :197,299
    py('plot_lognormal_constraint_slopes', reads=(SHUFFLE_INPUTS,)),  # :37,49
    py('plot_lognormal_constraint_isolines', reads=(SHUFFLE_REFITS,)),  # :21,45
    # Lognormal experiments that fit or simulate.
    py('slow_tail_shape_experiment', None, O, reads=(FROZEN_BULK,)),
    py('slow_tail_removal_experiment', None, O, reads=(FROZEN_BULK,)),
    py('slow_tail_identifiability_experiment', None, O, reads=(FROZEN_BULK,)),
    py('lognormal_randomization_experiment', None, O),
    py('lognormal_recovery_experiment'),
    py('lognormal_recovery_experiment_direct', None, O),
    py('lognormal_recovery_experiment_multiroot'),
    py('simulate_lognormal_input_variability', makes=(VARIABILITY,)),
    py('calibrate_lognormal_input_variability', None, '--n-jobs', CORES, O, reads=(VARIABILITY,)),  # :46,184
    py('calibrate_lognormal_israd', None, '--n-jobs', CORES, O),
    py('generalized_lognormal_scan', None, O),
    py('fig4a_lognormal_fm_sensitivity'),
    py('fig4a_lognormal_fm_sensitivity_01'),
    # 03b_lognormal_calibration writes the three age scans 03b_lognormal_age_scan writes, on the
    # same age grid, so only it runs.
    py('03b_lognormal_calibration'),
    # Weibull and generalized power law (03h writes its own files; the pipeline owns weibull_*).
    py('03h_calibrate_weibull_model', makes=(WEIBULL_03H,)),
    py('04c_collect_weibull_predictions', reads=(WEIBULL_03H,)),  # :56
    py('03f_calibrate_generalized_powerlaw_model_shared_alpha'),
    py('03e_calibrate_generalized_powerlaw_model_fixed_tmin'),
    # Bare fallow (the site products and inputs were copied from October's run).
    py('bare_fallow_grassland_inputs', makes=(GRASS,)),
    py('bare_fallow_rate_fits', makes=(RATE_FITS,)),
    py('bare_fallow_weighted_fits'),
    py('bare_fallow_lognormal_inert_fits', makes=(INERT_FITS,)),
    py('bare_fallow_pool_plus_inert', reads=(GRASS,)),  # :132
    # sources_of_t_and_fm (bare_fallow_fl_collapse:97-100) reads the rate fits and, through
    # estimates (bare_fallow_prediction_tests:46-51), the grassland inputs.
    py('bare_fallow_fl_collapse', reads=(RATE_FITS, GRASS)),
    py('bare_fallow_lognormal_collapse', reads=(RATE_FITS, GRASS)),
    py('bare_fallow_age_turnover', reads=(RATE_FITS, GRASS)),  # :107-108
    py('bare_fallow_log_time'),
    py('bare_fallow_prediction_scatter', reads=(RATE_FITS, GRASS)),  # :141,159
    py('bare_fallow_prediction_scatter_inert', 'bare_fallow_prediction_scatter', '--inert',
       reads=(RATE_FITS, INERT_FITS, GRASS)),  # :142-144
    py('bare_fallow_prediction_scatter_grassland', 'bare_fallow_prediction_scatter', '--prior', 'grassland',
       reads=(RATE_FITS, GRASS)),
    py('bare_fallow_prediction_tests', reads=(GRASS, RATE_FITS, INERT_FITS)),  # :50,94-95
    # Rothamsted (model selection takes about 15 minutes). Model selection reads the grassland
    # inputs when imported (rothamsted_model_selection:84, site_observations), and so does its report.
    py('rothamsted_model_selection', reads=(GRASS,), makes=SELECTION),
    py('rothamsted_model_selection_report', reads=(GRASS,) + SELECTION),  # :132-133
    py('rothamsted_site_calibration', reads=(GRASS,), makes=(SITE_SUMMARY,)),  # :76,167
    py('rothamsted_site_calibration_turnover10', 'rothamsted_site_calibration', '--turnover', 10, reads=(GRASS,)),
    py('rothamsted_calibration_diagnosis', reads=(RATE_FITS, SITE_SUMMARY)),  # :45-46
    # Atmospheric variants, through their own Snakefile. Its two rules that make results are forced:
    # an earlier run's outputs, newer than their inputs, would otherwise leave Snakemake nothing to do.
    Step('atmospheric_variants', ('snakemake', '-s', 'notebooks/experimental/Snakefile.atmospheric',
                                  '--cores', str(CORES), '--forcerun', 'fit_lognormal_atmospheric_variant',
                                  'plot_atmospheric_variants')),
]

# Scripts the run does not run, each for a reason (decision note 0002).
NOT_RUN = {
    'fig3_rate_models_calcs': 'its Gamma, Gaussian-rate and log-uniform-rate predictions have no producer on main',
    'fig3_rate_models': 'reads fig3_rate_models_calcs and the same predictions',
    '03b_lognormal_age_scan': '03b_lognormal_calibration writes the same three age scans on the same grid',
}
# Switches of scheduled scripts that no step passes, each for a reason: they make no figure or table.
NOT_PASSED = {
    ('calibrate_lognormal_israd', '--fetch-npp'): 'queries Earth Engine for the NPP cache the run copies in',
    ('calibrate_lognormal_israd', '--check-npp'): 'checks that cache; check_inputs checks it before any step',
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
    """[(kind, path)] of all a step's processes, in the order they opened them (by each event's time).

    A process's trace file is named for its pid, so the files' order is not the order of the
    events: a Snakemake parent (lower pid) reads what its jobs wrote after they wrote it. Lines
    without a time (traces written before the hook recorded one) come first, in their files' order.
    """
    events = []
    for path in sorted(Path(folder).glob('*.tsv')):
        for line in path.read_text().splitlines():
            kind, _, rest = line.partition('\t')
            if not rest:
                continue
            where, _, when = rest.rpartition('\t') if rest.count('\t') else (rest, '', '')
            events.append((int(when or 0), kind, where))
    return [(kind, where) for _, kind, where in sorted(events, key=lambda event: event[0])]


def is_pipeline_output(path):
    from soil_diskin.experimental.pipeline_tables import producer
    return producer(path) is not None


def producers(steps):
    """{path: label} of the step that makes each file a later step reads."""
    made = {}
    for step in steps:
        for path in step.makes:
            if path in made:
                raise ValueError(f'{path} is made by both {made[path]} and {step.label}')
            made[path] = step.label
    return made


def set_aside_earlier_runs(root):
    """Move each folder under results/experimental that holds an earlier run's record (run.json, from
    soil_diskin.run_output.run_record) to ../earlier-runs/<time>/, kept as it was. Those scripts refuse a
    folder that already holds a run (require_empty_output), so a second run of the stage in the same
    checkout would otherwise fail them all. Returns the folders moved."""
    root = Path(root)
    folders = sorted({path.parent for path in (root / 'results/experimental').rglob('run.json')})
    folders = [folder for folder in folders if not any(other in folder.parents for other in folders)]
    archive = root.parent / 'earlier-runs' / time.strftime('%Y%m%d-%H%M%S')
    for folder in folders:
        target = archive / folder.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(target)
        print(f'set aside {folder.relative_to(root)}, an earlier run, in {target}', flush=True)
    return folders


def run(steps=STEPS, root=ROOT, logs=None, execute=execute, pipeline_output=is_pipeline_output, external=EXTERNAL):
    """Run `steps` in order; return 0 if every one succeeded, else 1. Writes logs/summary.tsv."""
    root, logs = Path(root), Path(logs or root.parent / 'logs/experiments')
    logs.mkdir(parents=True, exist_ok=True)
    set_aside_earlier_runs(root)
    marker = (root / MARKER).stat().st_mtime
    made = producers(steps)
    writers, wrote, status = {}, {}, {}
    summary = logs / 'summary.tsv'
    summary.write_text('label\tstatus\texit\tseconds\tnotes\n')
    for step in steps:
        start, code, notes = time.time(), '', []
        # Every file the command reads from another step must have been written in this run.
        missing = []
        for path in step.reads:
            maker = made.get(path)
            if maker is None or maker not in status:
                missing.append(f'{path} (no earlier step of this run makes it)')
            elif status[maker] != 'ok':
                missing.append(f'{path} from {maker} ({status[maker]})')
            elif root / path not in wrote[maker]:
                missing.append(f'{path}, which {maker} did not write')
        if missing:
            status[step.label] = 'skipped'
            notes.append('not started: needs ' + ', '.join(missing))
        else:
            trace = logs / 'trace' / step.label
            trace.mkdir(parents=True, exist_ok=True)
            for old in trace.glob('*.tsv'):
                old.unlink()
            code = execute(step, environment(trace, root), logs / f'{step.label}.log', root)
            problems, own = [], set()
            declared = {root / path for path in step.reads}
            for kind, path in read_trace(trace):
                path = Path(path)
                if kind == 'w':
                    own.add(path)
                    continue
                if path in own:
                    continue  # a process of this step wrote it first
                relative = path.relative_to(root).as_posix()
                if path in writers:
                    writer = writers[path]
                    if status[writer] != 'ok':
                        problems.append(f'read {relative}, written by {writer}, which failed')
                    elif path not in declared:
                        notes.append(f'reads {relative} from {writer}, not declared in reads')
                elif relative.startswith(external):
                    pass
                elif not (path.exists() and path.stat().st_mtime >= marker and pipeline_output(path)):
                    problems.append(f'read {relative}, which neither this run\'s pipeline nor an earlier step made')
            if code != 0:
                problems.insert(0, f'exit {code}: {last_line(logs / f"{step.label}.log")}')
            elif not own:
                problems.append('wrote nothing under results/ or figures/')
            status[step.label] = 'failed' if problems else 'ok'
            notes = list(dict.fromkeys(problems)) + sorted(set(notes))
            wrote[step.label] = own
            for path in own:
                writers[path] = step.label
        line = f'{step.label}\t{status[step.label]}\t{code}\t{time.time() - start:.0f}\t{"; ".join(notes)}'
        with summary.open('a') as stream:
            stream.write(line + '\n')
        print(line, flush=True)
    return 0 if all(s == 'ok' for s in status.values()) else 1


def last_line(log):
    """The last nonblank line of a step's log (its error, when it exited nonzero)."""
    lines = [line for line in log.read_text(errors='replace').splitlines() if line.strip()] if log.exists() else []
    return lines[-1].strip() if lines else 'no output'


def closing_report(logs):
    """The stage's last lines: how many steps were ok, failed and skipped, then each one not ok with its reason."""
    rows = [line.split('\t') for line in (Path(logs) / 'summary.tsv').read_text().splitlines()[1:]]
    counts = {name: sum(row[1] == name for row in rows) for name in ('ok', 'failed', 'skipped')}
    return ([f"SUMMARY: {counts['ok']} ok, {counts['failed']} failed, {counts['skipped']} skipped of {len(rows)} steps"]
            + [f'{row[1].upper()} {row[0]}: {row[4]}' for row in rows if row[1] != 'ok'])


# The inventory's named items (decision note 0002, round 2's follow-ups).
NAMED_VARIANTS = {
    'figures/experimental/site_rate_distributions_0_three_models_loglog':
        'tracked, but none of the four scheduled plot_site_rate_distributions variants writes it',
    'figures/experimental/powerlaw_radiocarbon_log_age': 'tracked (decision 0001); no scheduled producer',
    'figures/experimental/site_soft_cutoff_alpha_scan_rates_0': 'October\'s, named by row: the unsuffixed and RMSE '
                                             'variants, which no step writes; the _kge variant was replaced by '
                                             'site_soft_cutoff_alpha_scan_rates_N100_kge (decision note 0005)',
    'figures/experimental/site_rate_distributions_0.': 'replaced by site_rate_distributions_N100* and '
                                             'site_log_rate_distributions_N100*, the same site (decision note 0005)',
    'figures/experimental/median_mode/rate_approximations_record_N': 'named by site_id; they replaced October\'s '
                                             '_record_3, _8 and _54, the same sites (decision note 0005)',
}
UNAVAILABLE = {'fig3_rate_models (PNG, SVG) and its table fig3_rate_models_calcs.csv':
               'no October output exists and main has no producer of its predictions: unavailable, omitted'}
LOOK_AT = [
    ('figures/experimental/lognormal_recovery_experiment_multiroot_musigma_corr.png',
     'with the full draws: a correlation bin above five, and a nonempty legend '
     '(lognormal_recovery_experiment_multiroot.py:160-163,200-205)'),
    ('figures/experimental/rothamsted_calibration_diagnosis.png',
     'with the full grid: the dashed curve clear of the third legend line (rothamsted_calibration_diagnosis.py:89-98)'),
]


def inventory(root=ROOT, logs=None):
    """The stage's closing checklist, as Markdown: the deployed commit, what each step wrote and when,
    the tracked outputs this run did not remake, and the figures to look at by eye."""
    root, logs = Path(root), Path(logs or root.parent / 'logs/experiments')
    marker = (root / MARKER).stat().st_mtime
    git = lambda *args: subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True,
                                       check=True).stdout
    stamp = lambda t: time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))
    lines = ['# Experiment stage inventory', '', f'Commit: `{git("rev-parse", "HEAD").strip()}`. '
             f'Inputs dated {stamp(marker)} ({MARKER}).', '', '## Written by each step', '',
             '| Step | Files | Earliest | Latest | Older than the inputs |', '|---|---|---|---|---|']
    written = set()
    for folder in sorted((logs / 'trace').glob('*')):
        paths = {Path(path) for kind, path in read_trace(folder) if kind == 'w'}
        paths = {path for path in paths if path.exists()}
        written |= paths
        if paths:
            times = [path.stat().st_mtime for path in paths]
            old = sum(t < marker for t in times)
            lines.append(f'| {folder.name} | {len(paths)} | {stamp(min(times))} | {stamp(max(times))} | {old or ""} |')
    tracked = [line for line in git('ls-files', '--', 'figures/experimental', 'results/experimental').splitlines()]
    # Remade means a step of this run wrote it (its trace), not a date: a checkout made after the
    # inputs dates every tracked file after them.
    stale = sorted(path for path in tracked if (root / path).exists() and root / path not in written)
    lines += ['', f'## Tracked outputs not remade by this run ({len(stale)}): still October\'s', '']
    lines += [f'- {path}' for path in stale] or ['- none']
    lines += ['', '## Named variants', '']
    for stem, why in NAMED_VARIANTS.items():
        matches = sorted(path for path in tracked if path.startswith(stem))
        remade = [path for path in matches if root / path in written]
        lines.append(f'- `{stem}*`: {len(matches)} tracked, {len(remade)} remade by this run; {why}')
    lines += [f'- {name}: {why}' for name, why in UNAVAILABLE.items()]
    lines += ['', '## To look at, with the full data', '']
    for path, what in LOOK_AT:
        state = 'made by this run' if root / path in written else 'NOT made by this run'
        lines.append(f'- [ ] `{path}` ({state}): {what}')
    text = '\n'.join(lines) + '\n'
    (logs / 'inventory.md').write_text(text)
    return text


def check_inputs(root=ROOT, after_pipeline=False, expected=EXPECTED):
    """Problems with the run's inputs: the cohort's counts and the NPP tables' records. [] if none."""
    import numpy as np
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
    if sites is not None and len(sites) == expected['bulk_records']:
        # The records themselves, row for row: the committed outputs are checked against COHORT.
        listed, columns = cohort(), ['site_id', 'latitude', 'longitude', 'Duration_labeling', 'total_fnew']
        mine = sites.rename(columns={'Latitude': 'latitude', 'Longitude': 'longitude'})
        if set(columns) - set(mine.columns):
            problems.append(f"results/processed_balesdent_2018.csv lacks {', '.join(sorted(set(columns) - set(mine.columns)))}")
        else:
            numbers = columns[1:]
            same = (mine.site_id.astype(str).to_numpy() == listed.site_id.astype(str).to_numpy()).all() and \
                np.allclose(mine[numbers].to_numpy(float), listed[numbers].to_numpy(float), rtol=1e-12, atol=0)
            if not same:
                problems.append(f'results/processed_balesdent_2018.csv is not the cohort {COHORT.name} lists, '
                                'row for row (site_id, place, duration, f_new)')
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


# The cohort's bulk records, in step 01's row order: the record keys a committed table is checked against.
# check_inputs refuses a run whose step 01 table is not these records.
COHORT = Path(__file__).resolve().parent / 'bulk_cohort.csv'
# Columns that carry a bulk record's identity, named as in COHORT, and the row columns with their base.
KEY_COLUMNS = {'latitude': 'latitude', 'Latitude': 'latitude', 'longitude': 'longitude', 'Longitude': 'longitude',
               'Duration_labeling': 'Duration_labeling', 'duration_years': 'Duration_labeling',
               'observed': 'total_fnew', 'total_fnew': 'total_fnew', 'observed_fnew': 'total_fnew'}
ROW_COLUMNS = {'site_row': 0, 'source_index': 0, 'source_row': 1}  # source_row counts from 1
DECIMALS = {'latitude': 5, 'longitude': 5, 'Duration_labeling': 3, 'total_fnew': 9, 'row': 0}
# Columns that can repeat a bulk table's records: one full cohort per model, NPP multiplier, vegetation lag
# or shared alpha. A column repeats them when it takes few values (alpha is a fitted parameter elsewhere).
REPLICATES = ('model', 'npp_multiplier', 'lag_mean_years', 'alpha')
# A summary row's counts: of the records it covers, and of their places.
RECORD_COUNTS = ('N', 'n', 'n_records', 'n_fits', 'records')
PLACE_COUNTS = ('n_sites', 'n_locations', 'distinct_coordinate_pairs')
# Columns whose value other than all or pooled makes a summary row cover a subset of the records.
SUBSETS = ('land_use', 'group', 'decile', 'bin', 'bin_left')
# Tracked tables that hold a selection of the records by design, not the cohort.
SELECTIONS = {'figures/experimental/ar_turnover_scaling/unmatched_records_examples.csv':
              'examples of unmatched records; no script makes it'}


def cohort():
    import pandas as pd
    return pd.read_csv(COHORT)


def record_keys(table):
    """The table's record keys (as COHORT names them), one row per table row, rounded to compare."""
    import pandas as pd
    keys = {KEY_COLUMNS[column]: table[column] for column in table.columns if column in KEY_COLUMNS}
    keys.update({'row': table[column] - base for column, base in ROW_COLUMNS.items() if column in table})
    keys = pd.DataFrame(keys)
    return keys[sorted(keys.columns)].astype(float).round({k: DECIMALS[k] for k in keys.columns})


def check_outputs(root=ROOT, expected=EXPECTED):
    """Problems with the committed tables under figures/: [] when each holds the agreed cohort.

    A run's outputs reach git only by a commit (item 27's stayed in oort's working tree, so October's
    99-site tables stayed in every branch); this check fails on a committed table of another cohort.

    - A bulk-record table (a latitude and a record key: Duration_labeling, site_row, source_row or
      source_index; in one that also holds layers, its rows of cohort 'bulk') must hold each of COHORT's
      records exactly once, by every key column it carries, for each model, NPP multiplier, vegetation lag
      or shared alpha it repeats: none missing, none twice, none other. A table of layers alone
      (profile_id or z_top_cm, no cohort) is not one, nor is a table in SELECTIONS.
    - A summary table (no latitude) states in each row about the bulk cohort as a whole (a cell that says
      bulk, or every row when the file is named for bulk or for a bulk-record table beside it; not a row
      of a subset in SUBSETS) the cohort's record count in RECORD_COUNTS and its place count in PLACE_COUNTS.
      So does a JSON summary's top level, unless it speaks of depth or layers and not of bulk.
    """
    import pandas as pd
    root, problems = Path(root), []
    records = cohort()
    if len(records) != expected['bulk_records']:
        problems.append(f"{COHORT.name} lists {len(records)} records, not {expected['bulk_records']}")
    places = len(records[['latitude', 'longitude']].drop_duplicates())
    listed = subprocess.run(['git', '-C', str(root), 'ls-files', '--', 'figures'], capture_output=True,
                            text=True, check=True).stdout.split('\n')
    tables = [path for path in listed if path.endswith('.csv') and path not in SELECTIONS]
    stems = []
    for relative in tables:  # the bulk-record tables first, so a summary beside one is known
        columns = set(pd.read_csv(root / relative, nrows=0).columns)
        if not ({'latitude', 'Latitude'} & columns and ({'Duration_labeling'} | set(ROW_COLUMNS)) & columns):
            continue
        if 'cohort' not in columns and {'profile_id', 'z_top_cm'} & columns:
            continue
        stems.append(relative[:-len('.csv')])
        table = pd.read_csv(root / relative, low_memory=False)
        if 'cohort' in columns:
            table = table[table.cohort.str.lower() == 'bulk']
        replicates = [column for column in REPLICATES if column in columns and table[column].nunique() <= 10]
        groups = table.groupby(replicates) if replicates else [('', table)]
        for name, group in groups:
            keys = record_keys(group)
            wanted = records[keys.columns].astype(float).round({k: DECIMALS[k] for k in keys.columns})
            have, want = keys.value_counts(), wanted.value_counts()
            joined = pd.concat([have.rename('have'), want.rename('want')], axis=1).fillna(0)
            missing = int((joined.want - joined.have).clip(lower=0).sum())
            extra = int((joined.have - joined.want).clip(lower=0).sum())
            if missing or extra:
                where = f" ({', '.join(f'{k}={v}' for k, v in zip(replicates, name if isinstance(name, tuple) else (name,)))})" \
                    if replicates else ''
                problems.append(f"{relative}{where}: {len(group)} bulk rows; {missing} of the cohort's {len(records)} "
                                f"records missing, {extra} rows not one of them or repeated (by {', '.join(keys.columns)})")
    for relative in tables:
        table = pd.read_csv(root / relative, low_memory=False)
        if {'latitude', 'Latitude'} & set(table.columns):
            continue
        counts = {c: len(records) for c in RECORD_COUNTS if c in table} | {c: places for c in PLACE_COUNTS if c in table}
        if not counts:
            continue
        text = table.select_dtypes(exclude='number').astype(str)
        says_bulk = text.apply(lambda column: column.str.contains(r'\bbulk\b', case=False)).any(axis=1)
        says_any = text.apply(lambda column: column.str.contains(r'bulk|depth|layer', case=False)).any(axis=1)
        bulk_file = 'bulk' in Path(relative).name or any(relative.startswith(stem + '_') for stem in stems)
        scope = says_bulk | (~says_any & bulk_file)
        for column in SUBSETS:
            if column in table:
                scope &= table[column].isna() | table[column].astype(str).str.lower().isin(['all', 'pooled'])
        for column, count in counts.items():
            stated = table.loc[scope, column].dropna()
            wrong = sorted(set(stated[stated != count].astype(int)))
            if wrong:
                problems.append(f"{relative}: {column} {', '.join(map(str, wrong))} for the bulk cohort, not {count}")
    for relative in [path for path in listed if path.endswith('.json')]:
        text = (root / relative).read_text()
        document = json.loads(text)
        if not isinstance(document, dict) or (re.search('depth|layer', text, re.I) and not re.search(r'\bbulk\b', text, re.I)):
            continue
        for column, count in ({c: len(records) for c in RECORD_COUNTS} | {c: places for c in PLACE_COUNTS}).items():
            value = document.get(column)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value != count:
                problems.append(f"{relative}: {column} {value} for the bulk cohort, not {count}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['check-inputs', 'check-outputs', 'run', 'list', 'inventory'])
    parser.add_argument('--after-pipeline', action='store_true', help='also check the turnover and fit tables')
    parser.add_argument('--logs', type=Path)
    parser.add_argument('--only', nargs='+', help='run only these steps (a code-path check)')
    args = parser.parse_args()
    if args.action == 'inventory':
        print(inventory(ROOT, args.logs))
        return 0
    if args.action == 'check-outputs':
        problems = check_outputs(ROOT)
        print(*problems or ['committed outputs: every bulk-record table holds the agreed cohort'], sep='\n')
        return 1 if problems else 0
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
        logs = args.logs or ROOT.parent / 'logs/experiments'
        try:
            return run(steps, ROOT, logs)
        finally:  # the inventory, then the closing report, so a log's tail names what failed
            inventory(ROOT, logs)
            print(f'inventory: {logs / "inventory.md"}', *closing_report(logs), sep='\n', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
