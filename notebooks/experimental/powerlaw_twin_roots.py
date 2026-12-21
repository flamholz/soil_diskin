"""Item 67: which fits miss the broadest exact width, found independently of the fits' own root search.

Run: python -m notebooks.experimental.powerlaw_twin_roots LOG_FOLDER [--n-jobs 22]

Reads the fits logged by soil_diskin.powerlaw_calibration.fit_model and soil_diskin.experimental.lognormal
.fit_observation when the environment variable EXACT_WIDTH_LOG names LOG_FOLDER (powerlaw_calibration.log_fit). For each
logged fit it finds every exact solution at the fit's turnover, by its own search: Fm on a dense mesh of the shape
parameter (the power law's width w = ln(t_max / t_min) at step 0.002 up to w = 40, then 4000 geometric steps; the
lognormal's sigma at step 0.002), each extremum of the mesh refined by bounded Brent, and a root bracketed on every
monotone piece between extrema whose ends straddle the target. The Fm is the fit's own (PowerLawAtmosphere's
quadrature; the lognormal's cached_radiocarbon evaluator, rebuilt from its logged atmosphere, bounds and tails).

Writes LOG_FOLDER/census_powerlaw.csv and census_lognormal.csv, one row per distinct logged fit: its inputs, the
fit's pick (current_*), every exact root found here (n_exact, broadest), and whether the pick is the broadest exact
solution. --pipeline and --records do the same for the pipeline's and the NPP sensitivity's saved fits.
"""

import argparse
import glob
import os
import pickle
from functools import cache

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import exp1

from soil_diskin.constants import LAMBDA_14C
from soil_diskin.experimental.lognormal import cached_radiocarbon
from soil_diskin.experimental.pipeline_tables import read_output
from soil_diskin.parallel import run_parallel
from soil_diskin.powerlaw_calibration import WIDE, PowerLawAtmosphere, WidePowerLaw

SAME = 1e-6  # two widths (or sigmas) within this relative distance are the same root


def read_logs(folder, model):
    paths = sorted(glob.glob(os.path.join(folder, f'{model}_*.csv')))
    if not paths:
        return pd.DataFrame()
    logs = pd.concat([read_output(path, keep_default_na=False, na_values=['nan'], dtype=str) for path in paths],
                     ignore_index=True)
    for column in logs.columns.drop(['atm', 'path', 'status', 'tails'], errors='ignore'):
        text = logs[column]
        logs[column] = text.map({'True': True, 'False': False}) if column == 'current_exact' else pd.to_numeric(text)
    return logs.drop_duplicates(ignore_index=True)


@cache
def atmosphere(folder, key):
    with open(os.path.join(folder, f'atm_{key}.pkl'), 'rb') as handle:
        return pickle.load(handle)


def all_roots(f, mesh, targets, scalar):
    """Every x on mesh's span with f(x) = target, for each target. f is vectorized; scalar(x) is f at one x."""
    values = f(mesh)
    if not np.isfinite(values).all():
        raise ArithmeticError('non-finite Fm on the mesh')
    turns = np.flatnonzero(np.sign(np.diff(values[1:])) * np.sign(np.diff(values[:-1])) < 0) + 1
    ends = [mesh[0]]
    for j in turns:
        peak = values[j] > values[j - 1]
        best = minimize_scalar(lambda x: -scalar(x) if peak else scalar(x), bounds=(mesh[j - 1], mesh[j + 1]),
                               method='bounded', options=dict(xatol=1e-13 * max(1., mesh[j + 1])))
        ends.append(best.x)
    ends.append(mesh[-1])
    ends = np.array(ends)
    levels = np.array([scalar(x) for x in ends])
    out = []
    for target in targets:
        roots = []
        for a, b, fa, fb in zip(ends[:-1], ends[1:], levels[:-1], levels[1:]):
            if fa == target:
                roots.append(a)
            if (fa - target) * (fb - target) < 0:
                if a > 0 and b > 10 * a:  # a piece over decades (widths to 1e30): solve in log x
                    roots.append(np.exp(brentq(lambda u: scalar(np.exp(u)) - target, np.log(a), np.log(b),
                                               xtol=1e-15, rtol=1e-15, maxiter=300)))
                else:
                    roots.append(brentq(lambda x: scalar(x) - target, a, b, xtol=1e-13, rtol=1e-14, maxiter=300))
        if levels[-1] == target:
            roots.append(ends[-1])
        out.append(sorted(set(roots)))
    return out, len(turns), levels


def powerlaw_group(folder, key, grid_lo, grid_hi, turnover, fms):
    return powerlaw_roots(powerlaw_evaluator(atmosphere(folder, key)), grid_lo, grid_hi, turnover, fms)


@cache
def powerlaw_evaluator(atm):
    return PowerLawAtmosphere(atm)


def powerlaw_roots(evaluator, grid_lo, grid_hi, turnover, fms):
    """Every exact width in [grid_lo, grid_hi] at this turnover, for each target Fm."""
    ages, jumps = evaluator.fit_ages, evaluator.fit_jumps

    def t_min(width):
        width = np.asarray(width, dtype=float)
        ratio = np.exp(-np.minimum(width, WIDE))
        e1 = np.where(width <= WIDE, np.exp(ratio) * exp1(ratio), width - np.euler_gamma)
        return turnover / e1, e1

    def fm(widths):
        # PowerLawAtmosphere's sum, vectorized over widths: E1 of the decayed ages over the turnover's E1.
        out = np.empty(len(widths))
        for start in range(0, len(widths), 512):
            w = widths[start:start + 512]
            short, e1 = t_min(w)
            ratio = np.where(w <= WIDE, np.exp(-np.minimum(w, WIDE)), 0.)
            rate = ratio / short + LAMBDA_14C
            z = (ages[None, :] + short[:, None]) * rate[:, None]
            with np.errstate(all='ignore'):  # spurious warnings of the BLAS matmul; the values are checked
                out[start:start + 512] = np.exp(LAMBDA_14C * short) * (exp1(z) @ jumps) / (e1 * np.exp(-ratio))
        return out

    def scalar(width):
        return evaluator(WidePowerLaw(float(t_min(width)[0]), width))

    top = min(grid_hi, 40.)
    mesh = np.r_[grid_lo, np.arange(.002, top, .002), top]
    if grid_hi > top:
        mesh = np.r_[mesh, np.geomspace(top, grid_hi, 4000)[1:]]
    roots, n_turns, levels = all_roots(fm, mesh, fms, scalar)
    return [dict(n_turns=n_turns, roots=r, levels=levels) for r in roots]


def lognormal_group(folder, key, bounds, tails, turnover, fms):
    return lognormal_roots(lognormal_evaluator(folder, key, bounds, tails), bounds, turnover, fms)


def lognormal_roots(evaluator, bounds, turnover, fms):
    """Every exact sigma within the bounds at this turnover, for each target Fm."""
    (mu_lo, sigma_lo), (mu_hi, sigma_hi) = bounds
    log_t = np.log(turnover)
    # mu = sigma^2 / 2 - ln T keeps T; its bounds bound sigma.
    lo = max(sigma_lo, np.sqrt(max(0., 2 * (mu_lo + log_t))))
    hi = min(sigma_hi, np.sqrt(max(0., 2 * (mu_hi + log_t))))
    if not lo < hi:
        return [dict(n_turns=0, roots=[], levels=np.array([])) for _ in fms]

    def scalar(sigma):
        return evaluator(np.clip(sigma**2 / 2 - log_t, mu_lo, mu_hi), sigma)

    mesh = np.r_[lo, np.arange(np.ceil(lo / .002) * .002 + .002, hi, .002), hi]
    roots, n_turns, levels = all_roots(lambda s: np.array([scalar(x) for x in s]), mesh, fms, scalar)
    return [dict(n_turns=n_turns, roots=r, levels=levels) for r in roots]


@cache
def lognormal_evaluator(folder, key, bounds, tails):
    return cached_radiocarbon(atmosphere(folder, key), bounds, tails)


def shape_levels(result, fm):
    """Fm at the ends of the shape's range and at each extremum; margin: the target's distance from the nearest,
    the change in Fm that would change how many exact solutions it has."""
    levels = np.asarray(result['levels'], dtype=float)
    return dict(levels=' '.join(f'{v:.9g}' for v in levels),
                margin=np.min(np.abs(levels - fm)) if len(levels) else np.nan)


def census_powerlaw(folder, n_jobs):
    logs = read_logs(folder, 'powerlaw')
    if logs.empty:
        return logs
    groups = list(logs.groupby(['atm', 'grid_lo', 'grid_hi', 'turnover'], sort=False))
    found = run_parallel(powerlaw_group, [(folder, *name, rows.fm.to_numpy()) for name, rows in groups], n_jobs,
                         batch_size=8)
    rows = []
    for (name, group), results in zip(groups, found):
        for row, result in zip(group.itertuples(index=False), results):
            roots = result['roots']
            rows.append(row._asdict() | shape_levels(result, row.fm) | dict(n_turns=result['n_turns'], n_exact=len(roots),
                                              exact_roots=' '.join(repr(float(r)) for r in roots),
                                              broadest=max(roots, default=np.nan)))
    table = pd.DataFrame(rows)
    scale = np.maximum(1., table.broadest.abs())
    has_root = table.n_exact > 0
    table['current_is_broadest'] = table.current_exact & (np.abs(table.current_width - table.broadest)
                                                          <= SAME * scale)
    table['current_misses_broadest'] = has_root & ~table.current_is_broadest
    table['current_exact_but_narrower'] = table.current_misses_broadest & table.current_exact
    table['current_missed_every_root'] = has_root & ~table.current_exact
    table.to_csv(os.path.join(folder, 'census_powerlaw.csv'), index=False)
    return table


def census_lognormal(folder, n_jobs):
    logs = read_logs(folder, 'lognormal')
    if logs.empty:
        return logs
    logs['tails'] = pd.to_numeric(logs.tails.where(logs.tails != 'None'))
    groups = list(logs.groupby(['atm', 'mu_lo', 'sigma_lo', 'mu_hi', 'sigma_hi', 'tails', 'turnover'],
                               sort=False, dropna=False))
    found = run_parallel(lognormal_group, [(folder, key, ((mu_lo, sigma_lo), (mu_hi, sigma_hi)),
                                            None if np.isnan(tails) else tails, turnover, rows.fm.to_numpy())
                                           for (key, mu_lo, sigma_lo, mu_hi, sigma_hi, tails, turnover), rows in groups],
                         n_jobs, batch_size=4)
    rows = []
    for (name, group), results in zip(groups, found):
        for row, result in zip(group.itertuples(index=False), results):
            roots = result['roots']
            rows.append(row._asdict() | shape_levels(result, row.fm) | dict(n_turns=result['n_turns'], n_exact=len(roots),
                                              exact_roots=' '.join(repr(float(r)) for r in roots),
                                              broadest=max(roots, default=np.nan)))
    table = pd.DataFrame(rows)
    exact = table.status.eq('calibrated')
    has_root = table.n_exact > 0
    table['current_is_broadest'] = exact & (np.abs(table.sigma - table.broadest)
                                            <= SAME * np.maximum(1., table.broadest))
    table['current_misses_broadest'] = has_root & ~table.current_is_broadest
    table['current_exact_but_narrower'] = table.current_misses_broadest & exact
    table['current_missed_every_root'] = has_root & ~exact
    table.to_csv(os.path.join(folder, 'census_lognormal.csv'), index=False)
    return table


# ---------------------------------------------------------------- the 101-site pipeline's saved fits

# soil_diskin.calibration fits the power law in (log10 t_min, log10(t_max - t_min)) within [-8, 8] each, and the
# lognormal within lognormal_spec's bounds, which are BOUNDS. Its fits are exact to 1e-6 in Fm under its own
# quadrature, which differs from PowerLawAtmosphere's by up to ~1e-5: a fit is matched to the nearest root found here.
PIPELINE_TABLES = {
    'powerlaw': ['03_calibrate_models/powerlaw_model_optimization_results.csv',
                 '03_calibrate_models/powerlaw_model_optimization_results_permuted_turnover.csv',
                 '03_calibrate_models/powerlaw_model_optimization_results_permuted_fm.csv',
                 '03_calibrate_models/israd/powerlaw_model_optimization_results.csv',
                 '03_calibrate_models/israd/powerlaw_model_optimization_results_permuted_turnover.csv'],
    'lognormal': ['03_calibrate_models/lognormal_model_optimization_results.csv',
                  '03_calibrate_models/lognormal_model_optimization_results_permuted_turnover.csv',
                  '03_calibrate_models/lognormal_model_optimization_results_permuted_fm.csv',
                  '03_calibrate_models/israd/lognormal_model_optimization_results.csv',
                  '03_calibrate_models/israd/lognormal_model_optimization_results_permuted_turnover.csv']}


def powerlaw_allowed(turnover, width):
    ratio = np.exp(-width)
    t_min = turnover / (np.exp(ratio) * exp1(ratio))
    return -8 <= np.log10(t_min) <= 8 and -8 <= np.log10(t_min * np.expm1(width)) <= 8


def pipeline_rows(results, model):
    from soil_diskin.calibration import atmospheres_by_year
    from soil_diskin.radiocarbon_utils import default_atmosphere
    shape = 'sigma' if model == 'lognormal' else 't_max'
    rows = []
    for table_name in PIPELINE_TABLES[model]:
        path = os.path.join(results, table_name)
        if not os.path.exists(path):
            print(f'missing {path}')
            continue
        # The experiments' names: fm_obs is read as fm, and under this repository's rules model_T as modeled_tau.
        table = read_output(path).rename(columns={f'modeled_tau{s}': f'model_T{s}' for s in ['', '_05', '_95']})
        years = table.sampling_year if 'sampling_year' in table else None
        atms = atmospheres_by_year(years) if years is not None else None
        for index, row in table.iterrows():
            atm = default_atmosphere() if atms is None else atms.get(row.sampling_year)
            for suffix in ['', '_05', '_95']:
                if row.get('calibration_status' + suffix) != 'calibrated' or atm is None:
                    continue
                fit = dict(table=table_name, row=index, suffix=suffix, atm=atm, turnover=row['model_T' + suffix],
                           fm=row.fm, year=None if years is None else row.sampling_year)
                if model == 'lognormal':
                    fit |= dict(mu=row['mu' + suffix], sigma=row['sigma' + suffix])
                else:
                    fit |= dict(t_min=row['t_min' + suffix], t_max=row[shape + suffix],
                                width=np.log(row[shape + suffix] / row['t_min' + suffix]))
                rows.append(fit)
    return rows


def pipeline_group(model, atm, turnover, fms, grid=False):
    """grid: the widths fit_observation allows (WIDTH_GRID's ends), else the pipeline's timescale bounds."""
    if model == 'lognormal':
        from soil_diskin.experimental.lognormal import BOUNDS
        return lognormal_roots(pipeline_lognormal_evaluator(atm), BOUNDS, turnover, fms)
    if grid:
        from soil_diskin.powerlaw_calibration import WIDTH_GRID
        return powerlaw_roots(powerlaw_evaluator(atm), WIDTH_GRID[0], WIDTH_GRID[-1], turnover, fms)
    found = powerlaw_roots(powerlaw_evaluator(atm), 1e-8, 60., turnover, fms)
    return [dict(r, roots=[w for w in r['roots'] if powerlaw_allowed(turnover, w)]) for r in found]


@cache
def pipeline_lognormal_evaluator(atm):
    return cached_radiocarbon(atm)


def records_rows(path, model):
    """The NPP sensitivity's saved fits (records.csv): fit_observation of either model, ages counted from 2000."""
    from soil_diskin.radiocarbon_utils import load_atm14c
    atm = load_atm14c(os.path.join(os.path.dirname(__file__), '../../data/14C_atm_annot.csv'))
    table = read_output(path, low_memory=False)
    table = table[table.model.eq('fl' if model == 'powerlaw' else 'lognormal')
                  & table.calibration_status.eq('calibrated')]
    rows = []
    for index, row in table.iterrows():
        fit = dict(table=f'{row.cohort} x{row.npp_multiplier:.4f}', row=index, suffix='', atm=atm,
                   turnover=row.turnover_years, fm=row.fm, year=None)
        if model == 'lognormal':
            fit |= dict(mu=row.mu, sigma=row.sigma)
        else:
            fit |= dict(t_min=row.t_min, t_max=row.t_max, width=np.log(row.t_max / row.t_min))
        rows.append(fit)
    return rows


def census_pipeline(results, model, out, n_jobs, records=False):
    """records: `results` is the NPP sensitivity's records.csv rather than the pipeline's results folder."""
    rows = records_rows(results, model) if records else pipeline_rows(results, model)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame['atm_id'] = frame.atm.map(id)
    groups = list(frame.groupby(['atm_id', 'turnover'], sort=False))
    found = run_parallel(pipeline_group, [(model, rows.atm.iloc[0], turnover, rows.fm.to_numpy(), records)
                                          for (_, turnover), rows in groups], n_jobs, batch_size=4)
    shape = 'sigma' if model == 'lognormal' else 'width'
    out_rows = []
    for (_, group), results_ in zip(groups, found):
        for row, result in zip(group.drop(columns=['atm', 'atm_id']).to_dict('records'), results_):
            roots = np.array(result['roots'])
            nearest = roots[np.argmin(np.abs(roots - row[shape]))] if len(roots) else np.nan
            out_rows.append(row | shape_levels(result, row['fm']) | dict(n_turns=result['n_turns'], n_exact=len(roots),
                                       exact_roots=' '.join(repr(float(r)) for r in roots),
                                       nearest_root=nearest, broadest=roots.max() if len(roots) else np.nan))
    table = pd.DataFrame(out_rows)
    table['fit_minus_nearest'] = table[shape] - table.nearest_root
    table['current_is_broadest'] = table.nearest_root == table.broadest
    table['current_misses_broadest'] = (table.n_exact > 0) & ~table.current_is_broadest
    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, f'census_{"records" if records else "pipeline"}_{model}.csv'), index=False)
    return table


# ---------------------------------------------------------------- outputs under the two rules

def compare_folders(old, new, out):
    """Each CSV in `new` against its namesake in `old`: identical, or which columns and rows changed.

    Rows are matched by position (the analyses write them in a fixed order). A value changed when it differs by more
    than 1e-12 relative (NaN equal to NaN). Writes OUT/changed_<name>.csv with each changed row, old and new.
    """
    import filecmp
    os.makedirs(out, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(new, '*.csv'))):
        name = os.path.basename(path)
        before = os.path.join(old, name)
        if not os.path.exists(before):
            print(f'{name}: no counterpart in {old}')
            continue
        if filecmp.cmp(before, path, shallow=False):
            print(f'{name}: identical')
            continue
        a, b = read_output(before, low_memory=False), read_output(path, low_memory=False)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            print(f'{name}: shapes differ, {a.shape} and {b.shape}')
            continue
        changed = pd.DataFrame(False, index=a.index, columns=a.columns)
        for column in a.columns:
            x, y = a[column], b[column]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                x, y = x.to_numpy(float), y.to_numpy(float)
                with np.errstate(invalid='ignore'):  # inf - inf: equal infinities are caught by x == y
                    same = (x == y) | (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-12 * np.maximum(1., np.abs(x)))
                changed[column] = ~same
            else:
                changed[column] = ~((x == y) | (x.isna() & y.isna()))
        rows = changed.any(axis=1)
        columns = [c for c in a.columns if changed[c].any()]
        print(f'{name}: {int(rows.sum())} of {len(a)} rows changed, in {columns}')
        for column in columns:
            if pd.api.types.is_numeric_dtype(a[column]) and pd.api.types.is_numeric_dtype(b[column]):
                diff = (b[column] - a[column])[changed[column]]
                print(f'    {column}: {int(changed[column].sum())} rows, change {diff.min():.6g} to {diff.max():.6g}')
        a[rows].join(b[rows][columns].add_suffix('_new')).to_csv(os.path.join(out, f'changed_{name}'), index=False)


def report(name, table):
    if table.empty:
        print(f'{name}: no logged fits')
        return
    counts = {column: int(table[column].sum()) for column in table.columns
              if column.startswith('current_') and table[column].dtype == bool}
    print(f'{name}: {len(table)} distinct fits, {int((table.n_exact > 1).sum())} with more than one exact root, '
          f'max {int(table.n_exact.max())}; {counts}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--only', choices=['powerlaw', 'lognormal'])
    parser.add_argument('--compare', nargs=2, metavar=('OLD', 'NEW'),
                        help='compare the CSVs of two output folders; the differences go to FOLDER')
    parser.add_argument('--records', metavar='CSV', help="census the NPP sensitivity's saved fits (its records.csv)")
    parser.add_argument('--pipeline', metavar='RESULTS',
                        help="census the pipeline's saved fits in this results folder instead of the logs")
    args = parser.parse_args()
    if args.compare:
        compare_folders(*args.compare, args.folder)
        return
    if args.records:
        for model in ['powerlaw', 'lognormal']:
            if args.only in (None, model):
                report(f'records {model}', census_pipeline(args.records, model, args.folder, args.n_jobs, True))
        return
    if args.pipeline:
        for model in ['powerlaw', 'lognormal']:
            if args.only in (None, model):
                report(f'pipeline {model}', census_pipeline(args.pipeline, model, args.folder, args.n_jobs))
        return
    if args.only != 'lognormal':
        report('power law', census_powerlaw(args.folder, args.n_jobs))
    if args.only != 'powerlaw':
        report('lognormal', census_lognormal(args.folder, args.n_jobs))


if __name__ == '__main__':
    main()
