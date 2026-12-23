"""Note 0007 part 5, review 2: which adaptive solves over the calendar-month forcing step over months, and how far each
one is from the exact monthly solve.

CLM5 and JSBACH take a forcing that is constant inside each calendar month. An adaptive solver that never samples a
month integrates the months around it instead (JSBACH.pA did, until item 84's second review). Each solve below runs
through the code that makes it, with solve_ivp wrapped to keep every time the solver evaluated the right-hand side.
For each solve this prints the months it spans, the months it never sampled, and its largest relative error against
the exact monthly solve: each month's affine map composed through matrix exponentials
(notebooks/experimental/monthly_orbit.py, read off the model's own _dX), from the solve's own start.

  tests      TestJSBACHFnewAccuracy and TestCLM45FnewAccuracyMonthlyForcing's setUpClass, every solve of _dX in them,
             their F_new against the exact one from the same spun-up start, and the tracer pair at the solver's default
             tolerance (as notebooks/experimental/{jsbach,clm}_tracer_test.ipynb run it); predict_fnew for both models
  sasu       compare_sasu_fnew_methods.tracer_fnew at each Balesdent record, at its default and tight tolerance
  jsbach     at each record, JSBACH's spin-up as the test does it (default tolerance), then tracers at 1e-8: what
             each part costs F_new at the labeling duration (j_fvz0jn's JSBACH gap against the exact table)
  means      at each record, CLM4.5's run from X_ss as .reports/month_clm_means.py did it (j_h0l7on), done exactly,
             against j_h0l7on's table and the exact orbit's yearly means (the table's 5e-4)
  notebooks  notebooks/experimental/{jsbach,clm}_tracer_test.ipynb as committed (their long pair capped at a month)
             and with the cap taken out (as before it): their code cells run in order up to the long pair (IPython
             magics dropped, CSV writes skipped, solve_ivp traced), then each solve and their F_new against the same
             pipeline done exactly

usage (oort, from the repository's root): python docs/decisions/0007-month-skips.py STAGE [OUT_DIR]
The jsbach and means stages compare with j_fvz0jn's and j_h0l7on's tables when OUT_DIR holds them
(p5_sites_jsbach.csv, p5_means.csv). The per-record stages run in a fork pool whose workers each open their own inputs (CLM4.5's global input is read
lazily from a netCDF file, and workers sharing the parent's open file got non-finite forcing a serial run does not),
one BLAS thread a worker, and recompute their first record serially to check the pool against it.
"""
import os

for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')  # before numpy: each pool worker is one process with one thread

import copy  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import namedtuple  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
os.chdir(REPO)

from notebooks.experimental.monthly_orbit import JSBACH_A_I, YearlyOrbit, monthly_operators  # noqa: E402
from soil_diskin.compartmental_models import JSBACH, months_since_year_0  # noqa: E402

CORES = 24


def no_input_copy(model):
    copy0 = copy.copy(model)
    copy0.I = np.zeros_like(np.asarray(model.I))  # CLM5's setter keeps its ndarray cache in step
    return copy0


def orbit_of(model):
    """The exact monthly maps of a model (its input as it is, zero for an input-free copy)."""
    n = model.X_size if np.ndim(model.X_size) == 0 else model.X_size[0]
    return YearlyOrbit(*monthly_operators(model._dX, no_input_copy(model)._dX, n))


def exact(orbit, X0, ts):
    """The states at the ascending times ts (years from 1 January) from X0, through each month's exact map."""
    n = orbit.n
    z, year, out = np.r_[X0, 1.0], 0, []
    for t in ts:
        while year + 1 <= t:
            z = orbit.year @ z
            year += 1
        out.append(orbit.propagate(z[:n], t - year))
    return np.array(out)


def unsampled_months(times, t0, t1):
    """(months the span covers, months in it where the solver never evaluated the right-hand side)."""
    span = np.arange(months_since_year_0(float(t0)), months_since_year_0(np.nextafter(float(t1), -np.inf)) + 1)
    hit = np.unique(months_since_year_0(np.asarray(times, dtype=float)))
    return int(span.size), int(np.setdiff1d(span, hit, assume_unique=True).size)


class Trace:
    """solve_ivp in `module`, wrapped to keep each call with the times its right-hand side was evaluated at."""

    def __init__(self, module=None, orig=None):
        self.module, self.orig, self.calls = module, orig, []

    def __enter__(self):
        self.orig = self.module.solve_ivp
        self.module.solve_ivp = self.run
        return self

    def __exit__(self, *exc):
        self.module.solve_ivp = self.orig

    def run(self, fun, t_span, y0, **kw):
        times = []

        def traced(t, y):
            times.append(t)
            return fun(t, y)

        sol = self.orig(traced, t_span, y0, **kw)
        self.calls.append(dict(fun=fun, t_span=t_span, y0=np.array(y0, dtype=float), kw=kw, times=times, sol=sol))
        return sol


def judge(call, orbits):
    """A traced solve of a model's _dX against the exact monthly solve from the same start; None for other RHSs."""
    model = getattr(call['fun'], '__self__', None)
    if model is None:
        return None  # a constant operator (the annual mean): no monthly forcing to skip
    key = id(model)
    if key not in orbits:
        orbits[key] = orbit_of(model)
    months, skipped = unsampled_months(call['times'], *call['t_span'])
    sol = call['sol']
    want = exact(orbits[key], call['y0'], sol.t)
    got = sol.y.T
    held = want > 1e-9 * np.abs(want).max()
    return dict(rtol=call['kw'].get('rtol', 'default'), span=float(call['t_span'][1]), evaluations=len(call['times']),
                months=months, unsampled=skipped,
                total_error=float(np.max(np.abs(got.sum(1) / want.sum(1) - 1))),
                pool_error=float(np.max(np.abs(got[held] / want[held] - 1))))


def fnew_exact(orbit, X_spun, ages):
    labeled = exact(orbit, np.zeros(orbit.n), ages).sum(1)
    orbit0 = YearlyOrbit(np.zeros_like(orbit.b), orbit.M)
    unlabeled = exact(orbit0, X_spun, ages).sum(1)
    return labeled / (labeled + unlabeled), labeled + unlabeled


def pooled(func, recs, load):
    """func over the records in a fork pool whose workers each run load() first; the first record recomputed here."""
    with get_context('fork').Pool(CORES, initializer=load) as pool:
        out = pd.DataFrame(pool.map(func, recs))
    load()
    serial = pd.DataFrame([func(recs[0])])
    pd.testing.assert_frame_equal(out.iloc[:1].reset_index(drop=True), serial, check_dtype=False, rtol=1e-12)
    print(f'record {recs[0][0]} recomputed outside the pool: the same', flush=True)
    return out


def show(rows, title):
    print(f'\n== {title}')
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f'{v:.3g}'), flush=True)


def stage_tests():
    import soil_diskin.age_dist_utils as adu
    import tests.test_CLM_models as tc
    import tests.test_JSBACH_model as tj
    for name, module, cls in [('JSBACH tracer tests (Balesdent site 19)', tj, tj.TestJSBACHFnewAccuracy),
                              ('slow CLM4.5 tracer tests (Balesdent site 19)', tc,
                               tc.TestCLM45FnewAccuracyMonthlyForcing)]:
        start = time.time()
        with Trace(module) as trace:
            cls.setUpClass()
            ages = cls.AGES if hasattr(cls, 'AGES') else cls.ages
            n = len(cls.X_spun)
            # The default-tolerance tracer pair, as the tracer notebooks run it.
            module.solve_ivp(cls.model._dX, (0, ages[-1]), np.zeros(n), method='LSODA', t_eval=ages)
            module.solve_ivp(cls.model_no_input._dX, (0, ages[-1]), cls.X_spun, method='LSODA', t_eval=ages)
        print(f'\n{name}: setUpClass and the default pair took {time.time() - start:.0f} s')
        orbits = {}
        labels = ['spin-up', 'labeled', 'unlabeled', 'labeled (control)', 'unlabeled (control)',
                  'labeled (default)', 'unlabeled (default)']
        rows = [r for r in (judge(c, orbits) for c in trace.calls) if r is not None]
        show([dict(solve=lab, **r) for lab, r in zip(labels, rows)], f'{name}: each solve of _dX')
        orbit = orbits[id(cls.model)]
        fnew, total = fnew_exact(orbit, cls.X_spun, ages)
        monthly = cls.fnew_monthly if hasattr(cls, 'fnew_monthly') else cls.fnew_simulated
        default = np.array([c['sol'].y.sum(0) for c in trace.calls[-2:]])
        show([dict(fnew='tracers (1e-8)', largest_abs_gap=np.abs(monthly - fnew).max()),
              dict(fnew='control', largest_abs_gap=np.abs(cls.fnew_reference - fnew).max()),
              dict(fnew='default tolerance', largest_abs_gap=np.abs(default[0] / default.sum(0) - fnew).max()),
              dict(fnew='total, tracers (1e-8), relative',
                   largest_abs_gap=np.abs((cls.labeled_C + cls.unlabeled_C) / total - 1).max())],
             f'{name}: F_new against the exact one from the same spun-up start, ages {list(ages)}')
        t_spin = next(c for c in trace.calls if getattr(c['fun'], '__self__', None) is cls.model)['t_span'][1]
        spun = exact(orbit, np.zeros(orbit.n), [t_spin])[0]
        print(f'spun-up state against the exact one: total {abs(cls.X_spun.sum() / spun.sum() - 1):.2e}, '
              f'largest pool {np.max(np.abs(cls.X_spun / spun - 1)[spun > 1e-9 * spun.max()]):.2e}')

    # predict_fnew (no caller), as it runs: default tolerance, from bare soil, 11,000 years.
    from tests.test_CLM_models import make_CLM_config_years
    from soil_diskin.compartmental_models import CLM5
    config, global_data = make_CLM_config_years()
    jconfig = namedtuple('Config', ['a_i'])(JSBACH_A_I)
    Env = namedtuple('EnvParams', ['I', 'T', 'P', 'd'])
    from soil_diskin.data_wrangling import jsbach_forcing, jsbach_site_forcing
    lat, lon = tj.TestJSBACHFnewAccuracy.LAT, tj.TestJSBACHFnewAccuracy.LON
    rows = []
    for name, model, cfg, env in [('JSBACH', JSBACH, jconfig, Env(*jsbach_site_forcing(jsbach_forcing(), lat, lon), 4)),
                                  ('CLM4.5', CLM5, config, global_data.make_ldd(lat, lon))]:
        start = time.time()
        with Trace(adu) as trace:
            adu.predict_fnew(model, cfg, env)
        rows.append(dict(model=name, seconds=round(time.time() - start), **judge(trace.calls[0], {})))
    show(rows, 'age_dist_utils.predict_fnew (no caller), Balesdent site 19: its one solve')


def records():
    from soil_diskin.experimental.pipeline_tables import read_output
    sites = read_output('results/processed_balesdent_2018.csv')
    return list(zip(range(len(sites)), sites['Latitude'], sites['Longitude'], sites['Duration_labeling'].astype(float)))


_CLM = {}


def sasu_record(rec):
    import notebooks.experimental.compare_sasu_fnew_methods as cs
    from soil_diskin.compartmental_models import CLM5
    i, lat, lon, duration = rec
    config, global_data = _CLM['data']
    ldd = global_data.make_ldd(lat, lon)
    model = CLM5(config, ldd)
    model0 = no_input_copy(model)
    orbit = orbit_of(model)
    row = dict(record=i, duration=duration)
    for label, kw in [('default', {}), ('tight', dict(rtol=1e-8, atol=1e-10))]:
        with Trace(cs) as trace:
            fnew = cs.tracer_fnew(model, model0, orbit.start, duration, **kw)
        orbits = {id(model): orbit, id(model0): YearlyOrbit(np.zeros_like(orbit.b), orbit.M)}
        judged = [judge(c, orbits) for c in trace.calls]
        row[f'{label}_unsampled'] = sum(j['unsampled'] for j in judged)
        row[f'{label}_months'] = sum(j['months'] for j in judged)
        row[f'{label}_fnew_error'] = abs(fnew - orbit.fnew(duration))
    return row


def load_sasu():
    from notebooks.experimental.clm45_sasu_spinup import build_config_and_data
    _CLM['data'] = build_config_and_data()


def stage_sasu():
    out = pooled(sasu_record, records(), load_sasu)
    return out, ['default_unsampled', 'tight_unsampled', 'default_fnew_error', 'tight_fnew_error']


def jsbach_record(rec, forcing):
    from scipy.integrate import solve_ivp
    from soil_diskin.age_dist_utils import calc_age_dist_cdf
    from soil_diskin.data_wrangling import jsbach_site_forcing
    i, lat, lon, duration = rec
    npp, T, P = jsbach_site_forcing(forcing, lat, lon)
    Env = namedtuple('EnvParams', ['I', 'T', 'P', 'd'])
    config = namedtuple('Config', ['a_i'])(JSBACH_A_I)
    model, model0 = JSBACH(config, Env(npp, T, P, 4)), JSBACH(config, Env(np.zeros_like(npp), T, P, 4))
    M = model.A @ model.K.mean(axis=0)
    real = np.linalg.eigvals(M).real
    t_spin = np.ceil(15 * (-1.0 / real[real < 0].max()))
    trace = Trace(orig=solve_ivp)
    spin = trace.run(model._dX, (0, t_spin), np.zeros(18), method='LSODA', t_eval=[t_spin])
    X_spun = spin.y[:, -1]
    lab = trace.run(model._dX, (0, duration), np.zeros(18), method='LSODA', rtol=1e-8, atol=1e-8, t_eval=[duration])
    unl = trace.run(model0._dX, (0, duration), X_spun, method='LSODA', rtol=1e-8, atol=1e-8, t_eval=[duration])
    orbit = orbit_of(model)
    orbits = {id(model): orbit, id(model0): YearlyOrbit(np.zeros_like(orbit.b), orbit.M)}
    judged = [judge(c, orbits) for c in trace.calls]
    tracer = lab.y.sum() / (lab.y.sum() + unl.y.sum())
    exact_spun = exact(orbit, np.zeros(18), [t_spin])[0]
    from_adaptive_spin = fnew_exact(orbit, X_spun, [duration])[0][0]
    from_exact_spin = fnew_exact(orbit, exact_spun, [duration])[0][0]
    analytic = float(np.asarray(calc_age_dist_cdf(M, np.asarray(npp).mean() * model.u, np.array([duration]))).reshape(-1)[0])
    return dict(record=i, duration=duration, dry_months=int((np.asarray(P) <= 0).sum()),
                spin_unsampled=judged[0]['unsampled'], spin_months=judged[0]['months'],
                spin_pool_error=judged[0]['pool_error'], tracer_unsampled=judged[1]['unsampled'] + judged[2]['unsampled'],
                gap_tracers=analytic - tracer,  # as j_fvz0jn's gap_at_duration
                cost_from_spinup=from_exact_spin - from_adaptive_spin,
                cost_from_tracers=from_adaptive_spin - tracer,
                orbit_vs_exact_spin=orbit.fnew(duration) - from_exact_spin)


def _jsbach(rec):
    return jsbach_record(rec, _CLM['forcing'])


def load_jsbach():
    from soil_diskin.data_wrangling import jsbach_forcing
    _CLM['forcing'] = jsbach_forcing()


def stage_jsbach():
    out = pooled(_jsbach, records(), load_jsbach)
    cols = []
    if os.path.exists(os.path.join(_CLM['out'], 'p5_sites_jsbach.csv')):
        old = pd.read_csv(os.path.join(_CLM['out'], 'p5_sites_jsbach.csv'))
        out['gap_j_fvz0jn'] = old['gap_at_duration'].to_numpy()
        out['reproduces_j_fvz0jn'] = out['gap_tracers'] - out['gap_j_fvz0jn']
        cols = ['reproduces_j_fvz0jn']
    return out, cols + ['dry_months', 'spin_unsampled', 'tracer_unsampled', 'spin_pool_error', 'cost_from_spinup',
                 'cost_from_tracers', 'orbit_vs_exact_spin']


POOLS = ['CWD', 'Litter1', 'Litter2', 'Litter3', 'SOM1', 'SOM2', 'SOM3']


def means_record(rec):
    from soil_diskin.compartmental_models import CLM5
    i, lat, lon, _ = rec
    config, global_data = _CLM['data']
    model = CLM5(config, global_data.make_ldd(lat, lon))
    orbit = orbit_of(model)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        M = model.A @ model.K_ts.mean(axis=0) - model.V
    X_ss = np.linalg.solve(-M, np.asarray(model.I).mean(axis=0))
    nl = len(X_ss) // 7
    y = exact(orbit, X_ss, 99 + np.arange(97) / 96).T  # j_h0l7on's 97 samples of year 99 to 100, exact
    row = dict(record=i)
    for label, mean in [('replica', y[:, :-1].mean(axis=1)), ('orbit', orbit.mean)]:
        pooled = np.abs(mean.reshape(7, nl).sum(1) / X_ss.reshape(7, nl).sum(1) - 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            dev = np.abs(mean / X_ss - 1)
        row[f'{label}_pool_summed_max'] = pooled.max()
        row[f'{label}_layer_pool_max'] = np.where(np.isfinite(dev), dev, 0).max()
        row[f'{label}_total_mean_dev'] = abs(mean.sum() / X_ss.sum() - 1)
    end_vs_orbit = exact(orbit, X_ss, [99.0])[0]
    held = orbit.start > 1e-9 * orbit.start.max()
    row['start_off_orbit'] = float(np.max(np.abs(end_vs_orbit / orbit.start - 1)[held])) if held.any() else np.nan
    return row


def load_means():
    from tests.test_CLM_models import make_CLM_config_years
    _CLM['data'] = make_CLM_config_years()


def stage_means():
    out = pooled(means_record, records(), load_means)
    cols = []
    if not os.path.exists(os.path.join(_CLM['out'], 'p5_means.csv')):
        return out, cols
    old = pd.read_csv(os.path.join(_CLM['out'], 'p5_means.csv'))
    for c in ['pool_summed_max', 'layer_pool_max', 'total_mean_dev']:
        out[f'{c}_j_h0l7on'] = old[c].to_numpy()
        out[f'{c}: j_h0l7on - replica (solver)'] = out[f'{c}_j_h0l7on'] - out[f'replica_{c}']
        out[f'{c}: replica - orbit (method)'] = out[f'replica_{c}'] - out[f'orbit_{c}']
        cols += [f'{c}: j_h0l7on - replica (solver)', f'{c}: replica - orbit (method)']
    return out, cols


NOTEBOOKS = ['notebooks/experimental/jsbach_tracer_test.ipynb', 'notebooks/experimental/clm_tracer_test.ipynb']


def notebook_pair(path, capped):
    """Run a tracer notebook's code cells through its long tracer pair, capped or with the cap taken out; judge it."""
    import json
    import scipy.integrate
    cells = [''.join(c['source']) for c in json.load(open(path))['cells'] if c['cell_type'] == 'code']
    if not capped:
        cells = [c.replace(', max_step=1/12)', ')') for c in cells]
    trace = Trace(orig=scipy.integrate.solve_ivp)
    ns = {}
    to_csv, pd.DataFrame.to_csv = pd.DataFrame.to_csv, lambda *a, **k: None
    imports_solve_ivp = None
    start = time.time()
    try:
        for src in cells:
            src = '\n'.join(line for line in src.splitlines() if not line.lstrip().startswith('%'))
            if 'labeled_long = solve_ivp(' in src:
                imports_solve_ivp = 'solve_ivp' in ns
                ns['solve_ivp'] = trace.run
                exec(src, ns)
                break
            exec(src, ns)
    finally:
        pd.DataFrame.to_csv = to_csv
    seconds = time.time() - start
    orbits = {}
    lab, unl = (judge(c, orbits) for c in trace.calls)
    labeled = trace.calls[0]['fun'].__self__
    orbit = orbits[id(labeled)]
    ts = ns['ts_long']
    lab_x = exact(orbit, np.zeros(orbit.n), ts)
    unl_x = exact(YearlyOrbit(np.zeros_like(orbit.b), orbit.M), lab_x[-50:].mean(axis=0), ts)
    fnew_x = lab_x.sum(1) / (lab_x.sum(1) + unl_x.sum(1))
    kw = trace.calls[0]['kw']
    return dict(notebook=os.path.basename(path), max_step=kw.get('max_step', 'none'),
                imports_solve_ivp=imports_solve_ivp, seconds=round(seconds),
                labeled_unsampled=f"{lab['unsampled']} of {lab['months']}",
                unlabeled_unsampled=f"{unl['unsampled']} of {unl['months']}",
                labeled_total_error=lab['total_error'], unlabeled_total_error=unl['total_error'],
                fnew_error=float(np.max(np.abs(np.asarray(ns['age_CDF_long']) - fnew_x))))


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'notebooks':
        show([notebook_pair(path, capped) for capped in (False, True) for path in NOTEBOOKS],
             'the tracer notebooks\' long pair against the same pipeline done exactly')
        sys.exit(0)
    out_dir = _CLM['out'] = sys.argv[2] if len(sys.argv) > 2 else '.'
    start = time.time()
    if stage == 'tests':
        stage_tests()
    else:
        out, cols = {'sasu': stage_sasu, 'jsbach': stage_jsbach, 'means': stage_means}[stage]()
        out.to_csv(os.path.join(out_dir, f'month_skips_{stage}.csv'), index=False)
        print(f'\n== {stage}: {len(out)} records')
        for c in cols:
            a = out[c].abs()
            print(f'  {c:50s} |.| median {a.median():.2e}  max {a.max():.2e} (record {int(out.loc[a.idxmax(), "record"])}); '
                  f'records nonzero: {int((a > 0).sum())}', flush=True)
    print(f'\n{stage} took {time.time() - start:.0f} s')
