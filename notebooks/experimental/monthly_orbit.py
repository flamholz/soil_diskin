#%%
"""
The exact yearly orbit of a monthly-forced soil model, and what the annual-mean
approximation costs CLM4.5 and JSBACH at every Balesdent record.

CLM5 and JSBACH are linear in their state, and their forcing is constant within
each calendar month: at time t (in years) their `_dX` is b_m + M_m X, with
m = month_index(t). This module reads b_m and M_m off the models' own `_dX`
(b_m is `_dX` at X = 0; column j of M_m is the input-free copy's `_dX` at the
j-th unit vector), so it follows the model code. Each month's affine map is then
exact through one matrix exponential. That gives, with no ODE solver and so no
solver error:

- the yearly orbit the model settles onto, by solving for the state that one
  year's maps carry back to itself (`YearlyOrbit.start`, the state on 1 January);
- each pool's mean over that orbit, integrated exactly over every month;
- F_new under the calendar month: the labeled tracer, started from zero, over
  the orbit's own stock at the same point of the year. The labeled and
  unlabeled tracers of the tests add up to the orbit, as the system is linear,
  so this is the tests' F_new, exact.

The scheduled predictions use instead the annual-mean operator
M = mean_m M_m and input I_bar = mean_m b_m, whose steady state is X_ss and whose
F_new is calc_age_dist_cdf(M, I_bar, t). The difference between the two F_new is
what the annual-mean approximation costs.

Run from the repo root (item 84, docs/decisions/0007-old-checks.md part 5):
    python notebooks/experimental/monthly_orbit.py OUT.csv
writes one row per Balesdent record and model: F_new from the annual mean and
from the calendar month at the record's labeling duration, each pool's
yearly-mean offset from X_ss, the total's, and a check that the orbit is the
model's own. For CLM4.5 a pool's offset is that of its sum over the 10 layers;
largest_cell_offset and stock_share_over_10pct look instead at the 70 single
layer-pool cells (the largest cell offset, and the share of the stock in cells
more than 10% off), and stock_share_in_pools_over_10pct at the 7 summed pools.
JSBACH has no layers, so its cells are its pools (one year of `_dX` from the orbit's start, solved at rtol 1e-10,
returns to it).
"""

import os
import sys
from collections import namedtuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from soil_diskin.age_dist_utils import calc_age_dist_cdf  # noqa: E402

MONTHS = 12
CLM_POOLS = ['CWD', 'Litter1', 'Litter2', 'Litter3', 'SOM1', 'SOM2', 'SOM3']
# JSBACH's 18 pools: non-woody then woody; in each, 4 above-ground litter pools
# (acid-, water-, ethanol-soluble and non-soluble), the same 4 below ground, and
# humus (soil_diskin.compartmental_models.JSBACH).
JSBACH_POOLS = [f'{kind}_{where}_{awen}' for kind in ('nonwoody', 'woody')
                for where in ('above', 'below') for awen in 'AWEN']
JSBACH_POOLS = JSBACH_POOLS[:8] + ['nonwoody_humus'] + JSBACH_POOLS[8:] + ['woody_humus']
JSBACH_A_I = np.array([0.72, 5.9, 0.28, 0.031])  # as in tests/test_JSBACH_model.py


def monthly_operators(dX, dX_no_input, n):
    """b (12, n) and M (12, n, n), with dX(t, X) = b[m] + M[m] @ X in calendar month m.

    Reads both off the model's own right-hand sides at the middle of each month,
    and checks that dX is that affine map at a random state.
    """
    b = np.empty((MONTHS, n))
    M = np.empty((MONTHS, n, n))
    eye = np.eye(n)
    rng = np.random.default_rng(0)
    for m in range(MONTHS):
        t = (m + 0.5) / MONTHS
        b[m] = dX(t, np.zeros(n))
        M[m] = np.column_stack([dX_no_input(t, eye[j]) for j in range(n)])
        X = rng.random(n)
        np.testing.assert_allclose(dX(t, X), b[m] + M[m] @ X, rtol=1e-10,
                                   atol=1e-12 * np.abs(b[m]).max())
    return b, M


class YearlyOrbit:
    """Exact monthly maps of an affine system with forcing constant in each month."""

    def __init__(self, b, M):
        self.b, self.M = b, M
        self.n = n = M.shape[1]
        h = 1.0 / MONTHS
        # Van Loan: for B = [[M, b], [0, 0]], expm([[B, Id], [0, 0]] h) holds
        # expm(B h), the month's map of [X; 1], and the integral of expm(B s)
        # over the month, which maps [X; 1] at the month's start to the
        # integral of X over the month.
        self.step = np.empty((MONTHS, n + 1, n + 1))
        self.integral = np.empty((MONTHS, n, n + 1))
        for m in range(MONTHS):
            big = np.zeros((2 * (n + 1), 2 * (n + 1)))
            big[:n, :n] = M[m]
            big[:n, n] = b[m]
            big[:n + 1, n + 1:] = np.eye(n + 1)
            E = expm(big * h)
            self.step[m] = E[:n + 1, :n + 1]
            self.integral[m] = E[:n, n + 1:]
        year = np.eye(n + 1)
        for m in range(MONTHS):
            year = self.step[m] @ year
        self.year = year
        # The state that one year carries back to itself.
        self.start = np.linalg.solve(np.eye(n) - year[:n, :n], year[:n, n])
        self.mean = self.yearly_integral(self.start)

    def yearly_integral(self, X0):
        """The integral of X over one year from X0 on 1 January: its yearly mean."""
        z = np.r_[X0, 1.0]
        total = np.zeros(self.n)
        for m in range(MONTHS):
            total += self.integral[m] @ z
            z = self.step[m] @ z
        return total

    def propagate(self, X0, t, with_input=True):
        """The state at time t from X0 at time 0 (1 January)."""
        z = np.r_[X0, 1.0 if with_input else 0.0]
        years, rest = divmod(float(t), 1.0)
        for _ in range(int(years)):
            z = self.year @ z
        months, frac = divmod(rest * MONTHS, 1.0)
        for m in range(int(months)):
            z = self.step[m] @ z
        if frac > 1e-12:
            m = int(months)
            B = np.zeros((self.n + 1, self.n + 1))
            B[:self.n, :self.n] = self.M[m]
            B[:self.n, self.n] = self.b[m]
            z = expm(B * frac / MONTHS) @ z
        return z[:self.n]

    def fnew(self, t):
        """F_new at t under the calendar month: labeled from zero over the orbit's stock at that point of the year."""
        labeled = self.propagate(np.zeros(self.n), t)
        return labeled.sum() / self.propagate(self.start, t).sum()


def annual_mean(b, M):
    """The annual-mean input and operator, as the scheduled predictions use them."""
    return b.mean(axis=0), M.mean(axis=0)


def orbit_residual(dX, X0):
    """Largest |X(1) / X0 - 1| over the pools holding carbon, X(1) from one year of dX solved at rtol 1e-10."""
    y = solve_ivp(dX, (0, 1), X0, method='LSODA', rtol=1e-10, atol=1e-12 * X0.max()).y[:, -1]
    held = X0 > 1e-9 * X0.max()
    return float(np.max(np.abs(y[held] / X0[held] - 1)))


def measure(dX, dX_no_input, n, duration, pool_of, pool_names):
    """One record: F_new both ways at its labeling duration, and the pools' yearly-mean offsets from X_ss."""
    b, M = monthly_operators(dX, dX_no_input, n)
    orbit = YearlyOrbit(b, M)
    I_bar, M_bar = annual_mean(b, M)
    X_ss = np.linalg.solve(-M_bar, I_bar)
    fnew_annual = float(np.asarray(calc_age_dist_cdf(M_bar, I_bar, np.array([duration]))).reshape(-1)[0])
    fnew_calendar = orbit.fnew(duration)
    mean = np.zeros(len(pool_names))
    ss = np.zeros(len(pool_names))
    np.add.at(mean, pool_of, orbit.mean)
    np.add.at(ss, pool_of, X_ss)
    row = dict(fnew_annual_mean=fnew_annual, fnew_calendar_month=fnew_calendar,
               fnew_cost=fnew_annual - fnew_calendar,
               total_offset=orbit.mean.sum() / X_ss.sum() - 1)
    row.update({f'offset_{p}': mean[k] / ss[k] - 1 for k, p in enumerate(pool_names)})
    with np.errstate(divide='ignore', invalid='ignore'):
        cell = np.abs(orbit.mean / X_ss - 1)
    cell = np.where(np.isfinite(cell), cell, 0.0)
    row['largest_cell_offset'] = float(cell.max())
    row['stock_share_over_10pct'] = float(X_ss[cell > 0.1].sum() / X_ss.sum())  # cells: CLM4.5's 70 layer-pools
    with np.errstate(divide='ignore', invalid='ignore'):
        pooled = np.abs(mean / ss - 1)  # pools: CLM4.5's 7, each summed over its layers
    row['stock_share_in_pools_over_10pct'] = float(ss[pooled > 0.1].sum() / X_ss.sum())
    row['orbit_residual'] = orbit_residual(dX, orbit.start)
    return row


def clm_record(lat, lon, duration):
    from soil_diskin.compartmental_models import CLM5
    from tests.test_CLM_models import make_CLM_config_years
    config, global_data = make_CLM_config_years()
    ldd = global_data.make_ldd(lat, lon)
    model, model0 = CLM5(config, ldd), CLM5(config, ldd)
    model0.I = np.zeros_like(np.asarray(model0.I))
    n = model.X_size
    layers = n // len(CLM_POOLS)
    return measure(model._dX, model0._dX, n, duration, np.arange(n) // layers, CLM_POOLS)


def jsbach_record(duration, npp, T, P):
    from soil_diskin.compartmental_models import JSBACH
    config = namedtuple('Config', ['a_i'])(JSBACH_A_I)
    Env = namedtuple('EnvParams', ['I', 'T', 'P', 'd'])
    model, model0 = JSBACH(config, Env(npp, T, P, 4)), JSBACH(config, Env(np.zeros_like(npp), T, P, 4))
    return measure(model._dX, model0._dX, 18, duration, np.arange(18), JSBACH_POOLS)


#%%
if __name__ == '__main__':
    import pandas as pd
    from joblib import Parallel, delayed

    from soil_diskin.data_wrangling import jsbach_forcing, jsbach_site_forcing
    from soil_diskin.experimental.pipeline_tables import read_output

    os.chdir(REPO_ROOT)
    sites = read_output('results/processed_balesdent_2018.csv')
    rows = list(zip(range(len(sites)), sites['Latitude'], sites['Longitude'],
                    sites['Duration_labeling'].astype(float)))
    forcing = jsbach_forcing()
    jsb = Parallel(n_jobs=-1)(delayed(jsbach_record)(d, *jsbach_site_forcing(forcing, la, lo))
                              for _, la, lo, d in rows)
    clm = Parallel(n_jobs=-1)(delayed(clm_record)(la, lo, d) for _, la, lo, d in rows)
    head = [dict(record=i, lat=la, lon=lo, duration=d) for i, la, lo, d in rows]
    out = pd.concat([pd.DataFrame([dict(model='CLM4.5', **h, **r) for h, r in zip(head, clm)]),
                     pd.DataFrame([dict(model='JSBACH', **h, **r) for h, r in zip(head, jsb)])])
    out.to_csv(sys.argv[1], index=False)
    for name, g in out.groupby('model', sort=False):
        offsets = g.filter(like='offset_').abs()
        cost = g['fnew_cost'].abs()
        print(f'{name}: |F_new cost| at the labeling duration median {cost.median():.2e}, max {cost.max():.2e} '
              f'(record {int(g.loc[cost.idxmax(), "record"])}); records with a pool over 10%: '
              f'{int((offsets.max(axis=1) > 0.1).sum())}; largest pool offset {offsets.max().max():.3f} '
              f'({offsets.max().idxmax()}); |total offset| max {g["total_offset"].abs().max():.2e}; '
              f'orbit residual max {g["orbit_residual"].max():.1e}', flush=True)
        for col in offsets.columns:
            if (offsets[col] > 0.1).any():
                print(f'   {col}: over 10% at {int((offsets[col] > 0.1).sum())} records, max {offsets[col].max():.3f}')
        for col, what in [('stock_share_in_pools_over_10pct', 'pools (summed over layers)'),
                          ('stock_share_over_10pct', 'single cells (layer-pools)')]:
            share = g[col]
            print(f'   share of the stock in {what} over 10%: at {int((share > 0).sum())} records, '
                  f'median {share.median():.4%}, max {share.max():.4%} (record {int(g.loc[share.idxmax(), "record"])})')
