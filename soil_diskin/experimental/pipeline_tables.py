"""Read pipeline outputs into the column names the experiments were written with.

Avi's main renamed columns in the pipeline's tables (fm became fm_obs, the
calibration tables report calibration_status instead of params_valid, ...).
The experiments keep their own names, as the frozen step 03b fitter does
(docs/decisions/0001-organize-experimental-and-merge-main.md). Every experiment
reads a pipeline output through `read_output`, so the renames live in one map
here and nowhere else:

- a column main writes comes back under the experiments' old name only, so a
  table holds one value per quantity and a change to it cannot leave a stale
  copy under another name; a table that holds several names for one quantity
  (saved by an earlier reader, which also wrote modeled_T beside modeled_tau)
  is read as one when they all agree and refused when any two do not;
- main's calibration names are translated only in tables a pipeline rule makes,
  so an experiment's own table keeps the names it was written with;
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = ('', '_05', '_95')
OK_STATUSES = ('calibrated', 'approximate_fit')

# Main's column -> the experiments' name, then any other name an earlier reader wrote for the
# same quantity; every name found is compared, and only the experiments' name is kept.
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
    """Give main's columns the experiments' names, one name per quantity.

    Raises ValueError when the table holds a quantity under two of its names with different values.
    """
    path = Path(path)
    rule = producer(path)
    table = table.copy()
    groups = [(new, *names) for new, names in SITE_COLUMNS.items()]
    # Only soil_diskin.calibration's tables (or their pre-merge forms) get the calibration names;
    # other rule tables with a calibration_status (the depth power law's) keep theirs unchanged,
    # and so do the experiments' own tables (03e writes alpha into a general_powerlaw file).
    is_calibration = bool(rule) and any(column + s in table for column in CALIBRATION_MARKERS for s in SUFFIXES)
    if is_calibration:
        for new, names in CALIBRATION_COLUMNS.items():
            groups += [(new + s, *(name + s for name in names)) for s in SUFFIXES]
        if EXPONENT_FILES.search(path.name):
            groups += [('alpha' + s, 'beta' + s) for s in SUFFIXES]
    for new, old, *others in groups:
        present = [name for name in (new, old, *others) if name in table]
        if not present:
            continue
        if new not in table and rule:
            warnings.warn(f'{path} has {present[0]} where main writes {new}: it is pre-merge output. '
                          f'Rerun rule {rule} to refresh it.', stacklevel=3)
        first = present[0]
        for name in present[1:]:
            differ = ~((table[first] == table[name]) | (table[first].isna() & table[name].isna()))
            if differ.any():
                raise ValueError(f'{path}: {first} and {name} disagree in {differ.sum()} row(s) '
                                 f'(first at row {differ.idxmax()}); one of them was changed after the '
                                 f'other was copied from it. Remake it: '
                                 + (f'rerun rule {rule}.' if rule else 'rerun the script that wrote it.'))
        table[old] = table[first]
        table = table.drop(columns=[name for name in present if name != old])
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


def fit_statuses(table):
    """Each row's calibration status: calibration_status, or, in a pre-merge table that has
    only params_valid, 'calibrated' where it is true (those fitters kept exact fits only)."""
    if 'calibration_status' in table:
        return table['calibration_status']
    return table['params_valid'].map({True: 'calibrated', False: 'fit_failed'})


def check_fit_turnover(model_T, turnover, status, reached=None, rtol=3e-8, name='fit'):
    """Check fitted models' mean transit times T against the turnovers they were fit to.

    A fitter keeps a fit that stops short of its targets as 'approximate_fit', and the
    pipeline counts it as valid (OK_STATUSES), so it reaches the experiments. Only a
    'calibrated' fit must reproduce its turnover to `rtol`; an approximate fit must
    reproduce the T its own table reports reaching (`reached`, main's model_T), so a
    table that reports no finite T for an approximate fit is refused. Any other status
    raises. Returns the mask of approximate fits, for the caller to report.
    """
    model_T = np.atleast_1d(np.asarray(model_T, dtype=float))
    turnover = np.broadcast_to(np.asarray(turnover, dtype=float), model_T.shape)
    status = np.broadcast_to(np.asarray(status, dtype=object), model_T.shape)
    unusable = ~np.isin(status, OK_STATUSES)
    if unusable.any():
        raise ValueError(f'{name}: {unusable.sum()} fit(s) have status {status[unusable][0]!r}, '
                         f'not one of {OK_STATUSES}')
    exact = status == 'calibrated'
    np.testing.assert_allclose(model_T[exact], turnover[exact], rtol=rtol,
                               err_msg=f'{name}: a calibrated fit does not reproduce its turnover')
    approximate = ~exact
    if approximate.any():
        reached = np.broadcast_to(np.asarray(np.nan if reached is None else reached, dtype=float), model_T.shape)
        if not np.isfinite(reached[approximate]).all():
            raise ValueError(f'{name}: {approximate.sum()} approximate fit(s) without a finite reported T '
                             '(model_T) to check them against')
        np.testing.assert_allclose(model_T[approximate], reached[approximate], rtol=rtol,
                                   err_msg=f'{name}: an approximate fit does not reproduce the T it reported')
    return approximate


def describe_approximate(name, approximate, model_T, turnover, rows=None):
    """One line naming the approximate fits and how far each T is from its turnover, or ''."""
    approximate = np.atleast_1d(approximate)
    if not approximate.any():
        return ''
    rows = np.arange(len(approximate)) if rows is None else np.atleast_1d(rows)
    errors = np.atleast_1d(model_T)[approximate] / np.broadcast_to(turnover, approximate.shape)[approximate] - 1
    listed = ', '.join(f'row {r} ({e:+.1e})' for r, e in zip(rows[approximate], errors))
    return f'{name}: {approximate.sum()} approximate fit(s), kept as the pipeline keeps them: T/turnover-1 at {listed}'


# Example sites, by their site_id (step 01's stable record id: the Identifier_1 of the record's
# first workbook row), so a change in the bulk table's rows leaves each figure on the same sites.
# Each list is the records October's figures showed, by row then: October's 99-record table had
# no site_id, so its rows were matched to records by location, labeling duration and total_fnew.
EXAMPLE_SITES = {
    'fig4_new': ['N035', 'N075', 'N090', 'N103', 'N095'],      # October rows 22, 52, 76, 41, 60
    'plot_rate_approximations': ['N004', 'N062', 'N073'],      # October rows 3, 8, 54
    'single_site': ['N100'],                                   # October row 0 (site_rate_distributions_0,
                                                               # the soft-cutoff figures, figX)
}


def site_rows(site_ids, table=None):
    """Zero-based rows of the bulk records named by their site_id.

    Every bulk table (step 01's sites, step 02's turnover, the fits and predictions) keeps
    step 01's row order, so a row found here indexes each of them; `table`, when given, must
    be in that order (the same coordinates row by row), or this raises ValueError. An id not
    in step 01's table raises KeyError.
    """
    path = ROOT / 'results/processed_balesdent_2018.csv'
    sites = read_output(path)
    if table is not None and (len(table) != len(sites) or not np.allclose(
            table[['Latitude', 'Longitude']].to_numpy(float), sites[['Latitude', 'Longitude']].to_numpy(float))):
        raise ValueError(f'the table is not in the row order of {path}, so a row there names another record in it')
    ids = pd.Index(sites['site_id'])
    missing = [site for site in site_ids if site not in ids]
    if missing:
        raise KeyError(f'{missing} are not site_ids in {path}')
    return [ids.get_loc(site) for site in site_ids]
