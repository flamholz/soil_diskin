#%%
"""
Compare two ways of computing CLM4.5 F_new normalized to the SASU steady state.

They differ in how the stock that F_new is a fraction of evolves:

  (1) "tracer"      -- numerically integrate the model's own monthly forcing
      (CLM5._dX, which takes the calendar month from month_index), as the
      tracer tests in tests/test_CLM_models.py do: a labeled tracer from zero
      with the real input, and an unlabeled one from the yearly orbit's state
      on 1 January with no input. F_new(t) = labeled(t) / (labeled(t) +
      unlabeled(t)): new carbon over the stock at the same point of the year.
      The orbit's start comes exact from notebooks/experimental/monthly_orbit.py
      rather than from a 350 kyr spin-up.

  (2) "analytical"  -- the closed form used in
      04_CLM45_model_predictions_sasu.py, which integrates the ANNUAL-MEAN
      operator M = A K_bar - V exactly:
          F_new(t) = 1 - 1^T expm(M t) eta,   eta = X_ss / sum(X_ss),
      X_ss = -(A K_bar - V)^{-1} I_bar the SASU steady state.

So this comparison isolates one thing: the cost of replacing the monthly-varying
forcing with its annual mean. "exact" is (1) without a solver, from
monthly_orbit.YearlyOrbit.fnew, which the tracer approaches as its tolerance
tightens.

Until item 84 method (1) divided the labeled total by sum(X_ss), the annual-mean
steady state, rather than by the stock at the same point of the year. Under the
old month index, which ran through the twelve months inside every month, the
two barely differed. With the calendar month the stock swings over the year,
and that measure added the swing: across the Balesdent records its largest gap to (2)
grew from 3.9e-3 to 5.2e-2, and at one 4,000-year record its tracer read
F_new = 1.025 (note 0007, part 5).

Method (1) is run at two solver tolerances: the scipy defaults, which is what
the original notebooks/04_CLM45_model_predictions.py used, and a tight setting.
The gap between those two shows how much of any discrepancy is solver error
rather than physics.

Run from the repo root:
    python notebooks/experimental/compare_sasu_fnew_methods.py
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.integrate import solve_ivp
from joblib import Parallel, delayed, parallel_backend

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from soil_diskin.compartmental_models import CLM5  # noqa: E402
from notebooks.experimental.clm45_sasu_spinup import build_config_and_data  # noqa: E402
from notebooks.experimental.monthly_orbit import (  # noqa: E402
    YearlyOrbit,
    monthly_operators,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# The prediction script's module name starts with a digit, so load it by path.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "clm45_sasu_predictions",
    os.path.join(REPO_ROOT, "notebooks", "experimental",
                 "04_CLM45_model_predictions_sasu.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
fnew_curve = _mod.fnew_curve


def tracer_fnew(model, model_no_input, start, duration, rtol=None, atol=None):
    """F_new from numerical tracers driven by the model's own RHS, as the tests do it.

    Integrates CLM5._dX directly (tres='Y', so it uses the model's monthly
    forcing, switched at each calendar month by month_index): the labeled
    tracer from zero with the real input, the unlabeled one from `start`, the
    yearly orbit's state on 1 January, with the input zeroed. Their sum is the
    stock at the same point of the year, which is what F_new is a fraction of.

    Using the built-in _dX rather than a local reimplementation keeps this in
    sync with the model definition. It costs ~37x more per RHS evaluation than
    an equivalent pure-numpy closure, because _dX does an xarray lookup
    (`self.I[t_ind, :].values`) on every call.
    """
    kwargs = {}
    if rtol is not None:
        kwargs = dict(rtol=rtol, atol=atol)
    labeled = solve_ivp(model._dX, (0, duration), np.zeros(model.X_size),
                        t_eval=[duration], method="LSODA", **kwargs).y[:, -1].sum()
    unlabeled = solve_ivp(model_no_input._dX, (0, duration), start,
                          t_eval=[duration], method="LSODA", **kwargs).y[:, -1].sum()
    return float(labeled / (labeled + unlabeled))


def one_site(lat, lon, duration, config, global_data):
    ldd = global_data.make_ldd(lat, lon)
    model, model_no_input = CLM5(config, ldd), CLM5(config, ldd)
    model_no_input.I = np.zeros_like(np.asarray(model_no_input.I))
    orbit = YearlyOrbit(*monthly_operators(model._dX, model_no_input._dX,
                                           model.X_size))
    analytic = float(fnew_curve(model, np.array([duration]))[0][0])
    return {
        "analytic": analytic,
        "exact": float(orbit.fnew(duration)),
        "tracer_default_tol": tracer_fnew(model, model_no_input, orbit.start,
                                          duration),
        "tracer_tight_tol": tracer_fnew(model, model_no_input, orbit.start,
                                        duration, rtol=1e-8, atol=1e-10),
    }


#%%
if __name__ == "__main__":
    config, global_data = build_config_and_data()
    sites = read_output("results/processed_balesdent_2018.csv")
    print(f"Comparing methods across {len(sites)} sites "
          f"(total integration span {sites['Duration_labeling'].sum():.0f} yr)...")

    t0 = time.time()
    with parallel_backend("loky", n_jobs=-1):
        out = Parallel(verbose=1)(
            delayed(one_site)(r["Latitude"], r["Longitude"], r["Duration_labeling"],
                              config, global_data)
            for _, r in sites.iterrows()
        )
    print(f"Done in {time.time() - t0:.0f} s")

    res = pd.DataFrame(out)
    res.insert(0, "Duration_labeling", sites["Duration_labeling"].values)
    res.insert(0, "observed_fnew", sites["total_fnew"].values)

    d_phys = res["analytic"] - res["tracer_tight_tol"]      # mean-operator effect
    d_solver = res["tracer_default_tol"] - res["tracer_tight_tol"]  # solver error
    d_exact = res["analytic"] - res["exact"]  # mean-operator effect, no solver

    print("\nanalytic (mean operator) minus tracer (monthly forcing, tight tol):")
    print(f"  mean   {d_phys.mean():+.2e}   median {d_phys.median():+.2e}")
    print(f"  max|.| {d_phys.abs().max():.2e}  (at duration "
          f"{res.loc[d_phys.abs().idxmax(), 'Duration_labeling']:.0f} yr)")

    print("\nanalytic minus exact (monthly forcing, no solver):")
    print(f"  mean   {d_exact.mean():+.2e}   median {d_exact.median():+.2e}")
    print(f"  max|.| {d_exact.abs().max():.2e}")
    print(f"  tight tracer vs exact: max|.| "
          f"{(res['tracer_tight_tol'] - res['exact']).abs().max():.2e}")

    print("\ntracer at default vs tight solver tolerance (pure solver error):")
    print(f"  mean   {d_solver.mean():+.2e}   median {d_solver.median():+.2e}")
    print(f"  max|.| {d_solver.abs().max():.2e}")

    from permetrics.regression import RegressionMetric
    from sklearn.metrics import root_mean_squared_error

    obs = res["observed_fnew"].values
    m = ~pd.isna(obs)
    print("\nskill against observations:")
    for name in ["analytic", "exact", "tracer_tight_tol", "tracer_default_tol"]:
        p = res[name].values
        kge = RegressionMetric(y_true=obs[m], y_pred=p[m]).kling_gupta_efficiency()
        rmse = root_mean_squared_error(obs[m], p[m])
        print(f"  {name:20s} KGE={kge:6.3f}  RMSE={rmse:7.5f}")

    out_path = "results/experimental/CLM45_sasu_method_comparison.csv"
    res.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")
