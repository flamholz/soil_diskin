"""Read pipeline outputs into the column names the experiments were written with.

Avi's main renamed columns in the pipeline's tables (fm became fm_obs, the
calibration tables report calibration_status instead of params_valid, ...).
The experiments keep their own names, as the frozen step 03b fitter does
(docs/decisions/0001-organize-experimental-and-merge-main.md). Every experiment
reads a pipeline output through `read_output`, so the renames live in one map
here and nowhere else:

- a column main writes is copied to the experiments' old name, next to it;
- a table from a pipeline rule in the pre-merge format (it has the old name,
  not main's) is read as it is, with a warning naming the rule to rerun; no
  column is ever filled with NaN, so a column neither name provides raises;
- a missing file raises FileNotFoundError naming its rule, and an old file name
  raises naming the new one.
"""
from functools import cache
import warnings
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = ('', '_05', '_95')
OK_STATUSES = ('calibrated', 'approximate_fit')

# Main's column -> the experiments' name(s), in every pipeline table that has it.
SITE_COLUMNS = {'fm_obs': ('fm',)}
# The same for the calibration tables of soil_diskin.calibration, per scenario suffix.
CALIBRATION_COLUMNS = {
    'objective': ('objective_value',),
    'model_T': ('modeled_tau', 'modeled_T'),
    'model_fm': ('modeled_14C',),
    'model_A': ('modeled_age',),
    'relative_fm_error': ('relative_14C_error',),
}
# Columns only soil_diskin.calibration's tables have, before or after the merge.
CALIBRATION_MARKERS = ('model_T', 'model_fm', 'model_A', 'objective_value', 'modeled_14C', 'modeled_tau',
                       'modeled_T', 'params_valid')
# The generalized power law's exponent was beta before main named it alpha.
EXPONENT_FILES = re.compile(r'general_powerlaw_model_optimization_results')

# Files main renamed or stopped making -> what to read instead.
RENAMED_FILES = {
    'general_powerlaw_model_optimization_results_beta_half.csv':
        'renamed on main to general_powerlaw_model_optimization_results_alpha_half.csv',
    'general_power_law_model_predictions_beta_half.csv':
        'renamed on main to general_power_law_model_predictions_alpha_half.csv',
    '03b_lognormal_predictions_calcurve_python.csv':
        'main no longer makes it; the frozen fitter makes it: python -m soil_diskin.experimental.lognormal '
        '(add --sites results/all_sites_14C_turnover_depth_resolved.csv '
        '--out-dir results/03_calibrate_models/depth_resolved for the layers)',
}


@cache
def _rules():
    """The Snakefile's rules, as Snakemake itself reads them.

    Snakemake evaluates the Snakefile, so outputs built with expand() or directory(),
    downloads under data/, and wildcard constraints are all taken into account.
    """
    from snakemake.api import SnakemakeApi
    from snakemake.settings.types import OutputSettings, ResourceSettings
    with SnakemakeApi(OutputSettings()) as api:
        return list(api.workflow(resource_settings=ResourceSettings(cores=1), snakefile=ROOT / 'Snakefile',
                                 workdir=ROOT)._workflow.rules)


def producer(path):
    """The Snakemake rule that makes `path` (or the folder holding it), or None if no rule does."""
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        return None
    relative = path.relative_to(ROOT).as_posix()
    for rule in _rules():
        if rule.is_producer(relative) or any(
                output.is_directory and relative.startswith(str(output).rstrip('/') + '/') for output in rule.output):
            return rule.name
    return None


def _source(path):
    rule = producer(path)
    if path.name in RENAMED_FILES:
        return RENAMED_FILES[path.name]
    return f'rule {rule} makes it' if rule else 'no pipeline rule makes it'


def to_experiment_names(table, path):
    """Copy main's columns to the experiments' names; refuse a table missing main's columns."""
    path = Path(path)
    rule = producer(path)
    table = table.copy()
    renames = dict(SITE_COLUMNS)
    # Only soil_diskin.calibration's tables (or their pre-merge forms) get the calibration names;
    # other rule tables with a calibration_status (the depth power law's) keep theirs unchanged.
    is_calibration = any(column + s in table for column in CALIBRATION_MARKERS for s in SUFFIXES)
    if is_calibration:
        for new, olds in CALIBRATION_COLUMNS.items():
            renames.update({new + s: tuple(o + s for o in olds) for s in SUFFIXES})
        if EXPONENT_FILES.search(path.name):
            renames.update({'alpha' + s: ('beta' + s,) for s in SUFFIXES})
    for new, olds in renames.items():
        stale = [old for old in olds if old in table and new not in table]
        if stale and rule:
            warnings.warn(f'{path} has {stale[0]} where main writes {new}: it is pre-merge output. '
                          f'Rerun rule {rule} to refresh it.', stacklevel=3)
        if new in table:
            for old in olds:
                if old not in table:
                    table[old] = table[new]
    for s in SUFFIXES:
        status = table.get(f'calibration_status{s}')
        if is_calibration and status is not None:
            ok = status.isin(OK_STATUSES)
            table[f'params_valid{s}'] = table.get(f'params_valid{s}', ok)
            table[f'fit_success{s}'] = table.get(f'fit_success{s}', ok)
    return table


def read_output(path, *args, **read_csv_kwargs):
    """pd.read_csv for the experiments: a pipeline output comes back with their column names.

    Takes what pd.read_csv takes; a relative path is relative to the working
    directory, as for pd.read_csv. Anything other than a path is read unchanged.
    """
    if not isinstance(path, (str, Path)):
        return pd.read_csv(path, *args, **read_csv_kwargs)
    path = Path(path).resolve()
    if RENAMED_FILES.get(path.name, '').startswith('renamed'):
        raise FileNotFoundError(f'{path}: {RENAMED_FILES[path.name]}; a file under the old name is pre-merge output')
    if not path.exists():
        raise FileNotFoundError(f'{path} does not exist; {_source(path)}')
    return to_experiment_names(pd.read_csv(path, *args, **read_csv_kwargs), path)


def require_columns(table, columns, path):
    """Return table[columns], raising with the source named if any is missing (no silent NaN)."""
    missing = [c for c in columns if c not in table]
    if missing:
        raise KeyError(f'{path} lacks {missing}; {_source(Path(path))}')
    return table[list(columns)]
