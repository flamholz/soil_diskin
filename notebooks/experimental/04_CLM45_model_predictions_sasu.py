#%%
"""
CLM4.5 F_new predictions normalized to the SASU steady state.

Experimental re-run of notebooks/04_CLM45_model_predictions.py.

What changes
------------
The original script obtains the age CDF from a tracer run and normalizes by the
tracer total at the end of the simulation:

    age_CDF = labeled.y.sum(axis=0) / labeled.y.sum(axis=0)[-1]      # old

This assumes the tracer has fully replaced the standing soil carbon stock by
`tmax`. It has not: the slowest eigenmode of the CLM4.5 operator has an
e-folding time of ~18,000-38,000 yr across these sites, so even at tmax =
100,000 yr the tracer is still a few percent short of steady state. Dividing by
a too-small denominator inflates F_new.

Here we normalize by the semi-analytical (SASU) steady state instead
(see clm45_sasu_spinup.py, Liao et al. 2023 Eq. 7):

    X_ss = -(A @ K_bar - V)^{-1} @ I_bar

For the linear, time-invariant mean system the tracer started from zero has a
closed form, so no numerical integration is needed at all:

    X(t)     = (Id - expm(M t)) @ X_ss,      M = A @ K_bar - V
    F_new(t) = 1 - 1^T @ expm(M t) @ eta,    eta = X_ss / sum(X_ss)

which is the steady-state age CDF of Sierra et al. (2018). We get it straight
from soil_diskin.age_dist_utils.calc_age_dist_cdf: given the mean operator M and
mean input I_bar, that function derives xss = -M^-1 I_bar internally, which IS
the SASU steady state, so the SASU normalization comes for free. By construction
F_new(inf) = 1, and no numerical integration is involved.

calc_age_dist_cdf evaluates the CDF through an eigendecomposition of M rather
than one dense matrix exponential per age (see _expm_bilinear in
age_dist_utils.py), which is ~59x faster and matches the dense-expm reference to
~1e-13. It falls back to the direct expm loop if M is not safely diagonalizable,
so this script does not depend on M being well conditioned.
We evaluate it via an eigendecomposition of M, so all 1000 output times cost
one 70x70 decomposition.

Validation (site 0, against numerical tracers driven by the monthly forcing
of CLM5._dX, solved at rtol 1e-8, as compare_sasu_fnew_methods.py runs them:
labeled over labeled + unlabeled, the unlabeled from the yearly orbit's state
on 1 January): agreement to 5.7e-3 in F_new at t = 4-200 yr (see the note on
the monthly forcing below), and F_new(1e6) = 1.0 exactly.

Note on the monthly forcing: CLM5._dX takes the calendar month,
`int((t % 1) * 12)` (soil_diskin.compartmental_models.month_index), so the
forcing has real seasons and the system rides a yearly orbit about the steady
state of the annual-mean operator used here. Until item 84 it took
`int((t % (1/12)) * 144)`, which ran through all 12 months inside each month,
144 times a year; that hid the seasons, and this note then quoted an
agreement of ~2e-4 at site 0 (5.9e-4 when measured again under it, dividing
the labeled tracer by sum(X_ss)). With the calendar month and the stock at the
same point of the year, the analytical F_new at site 0 is 3.5e-3 to 5.7e-3
below the tracer at t = 4-200 yr, as it is below the exact yearly orbit
(notebooks/experimental/monthly_orbit.py, no solver; item 84 job j_kuw7e8).
Across the 101 Balesdent
records the annual mean moves F_new at the labeling duration by a median
1.6e-3 and at most 2.1e-2, and Litter1's yearly mean sits more than 10% from
X_ss at 50 of them. This script uses the annual-mean operator, as the
scheduled notebooks/04_CLM45_model_predictions.py does; what the approximation
costs these predictions is measured separately. See
docs/decisions/0007-old-checks.md, part 5.

Run from the repo root:
    python notebooks/experimental/04_CLM45_model_predictions_sasu.py
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.interpolate import interp1d

# Run from the repo root regardless of where the script was invoked from, so the
# relative data/ and results/ paths resolve and the package imports work.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from soil_diskin.age_dist_utils import calc_age_dist_cdf
from soil_diskin.compartmental_models import CLM5
from notebooks.experimental.clm45_sasu_spinup import (
    build_config_and_data,
    sasu_steady_state,
)

warnings.filterwarnings("ignore", category=FutureWarning)

TMAX = 100_000        # yr; upper end of the output CDF grid (kept as in the original)
N_TIMES = 1000        # number of points on the log-spaced time grid


def mean_operator(model):
    """Annual-mean state operator M = A @ K_bar - V (as used by CLM5._dX)."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return model.A @ model.K_ts.mean(axis=0) - model.V


def fnew_curve(model, ts):
    """Analytical F_new(t) normalized to the SASU steady state.

    Delegates to soil_diskin.age_dist_utils.calc_age_dist_cdf, the project's
    steady-state age CDF (Sierra et al. 2018):

        F_new(t) = 1 - 1^T expm(M t) eta,   eta = X_ss / sum(X_ss)

    Given the annual-mean operator M = A K_bar - V and the annual-mean input
    I_bar, calc_age_dist_cdf derives X_ss = -M^{-1} I_bar internally, which is
    exactly the SASU steady state -- so the normalization is the SASU one
    without having to pass it in.

    Parameters
    ----------
    model : CLM5
    ts : np.ndarray
        Times (yr) at which to evaluate F_new.

    Returns
    -------
    fnew : np.ndarray, same shape as ts
    X_ss : np.ndarray, shape (70,)  -- the SASU steady state used to normalize
    """
    M = mean_operator(model)
    I_bar = np.asarray(model.I).mean(axis=0)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        # calc_age_dist_cdf returns shape (len(ts), 1); drop the trailing axis
        # explicitly so a single-time call still yields a 1-element array.
        fnew = np.asarray(calc_age_dist_cdf(M, I_bar, ts)).squeeze(axis=-1)

    return fnew, sasu_steady_state(model)


#%%
if __name__ == "__main__":
    print("Loading CLM4.5 configuration and global drivers...")
    config, global_data = build_config_and_data()

    site_data = read_output("results/processed_balesdent_2018.csv")
    ts = np.logspace(-1, np.log10(TMAX), N_TIMES)
    print(f"Computing SASU-normalized F_new for {len(site_data)} sites...")

    curves, fnew_at_duration, ss_totals = [], [], []
    t_start = time.time()
    for _, row in site_data.iterrows():
        ldd = global_data.make_ldd(row["Latitude"], row["Longitude"])
        model = CLM5(config, ldd)
        fnew, X_ss = fnew_curve(model, ts)
        curves.append(fnew)
        ss_totals.append(X_ss.sum())
        fnew_at_duration.append(float(interp1d(ts, fnew)(row["Duration_labeling"])))
    elapsed = time.time() - t_start

    curves = np.array(curves)
    fnew_at_duration = np.array(fnew_at_duration)

    print(f"Done in {elapsed:.1f} s ({elapsed / len(site_data) * 1e3:.0f} ms/site).")

    # --- sanity checks on the curves -------------------------------------
    # At TMAX the curve is close to but not exactly 1: the slowest eigenmode has
    # an e-folding time of ~18-38 kyr, so ~exp(-TMAX/tau) is still outstanding.
    # The normalization is exact, so pushing t far past that must give exactly 1.
    far_future = np.array([1e7])
    converged = np.array([fnew_curve(
        CLM5(config, global_data.make_ldd(row["Latitude"], row["Longitude"])), far_future
    )[0][0] for _, row in site_data.head(5).iterrows()])
    print(f"F_new at TMAX={TMAX:g} yr: min={curves[:, -1].min():.4f} "
          f"(slow passive mode not yet decayed -- expected)")
    print(f"F_new(1e7 yr) for first 5 sites: {np.round(converged, 6)} (must be 1)")
    monotonic = bool(np.all(np.diff(curves, axis=1) >= -1e-9))
    print(f"All curves monotonically increasing: {monotonic}")
    in_range = bool(np.all((curves >= -1e-9) & (curves <= 1 + 1e-9)))
    print(f"All curves within [0, 1]: {in_range}")

    # --- save -------------------------------------------------------------
    out_dir = "results/experimental"
    os.makedirs(out_dir, exist_ok=True)

    cdf_path = f"{out_dir}/CLM45_sasu.csv"
    predictions = pd.DataFrame(curves, columns=ts)
    predictions.to_csv(cdf_path, index=False)
    print(f"Saved F_new curves to {cdf_path}")

    # headerless single column, matching the format of CLM45_fnew.csv
    fnew_path = f"{out_dir}/CLM45_sasu_fnew.csv"
    np.savetxt(fnew_path, fnew_at_duration)
    print(f"Saved per-site F_new to {fnew_path}")

    #%% comparison against the original normalization
    old_path = "results/04_model_predictions/CLM45_fnew.csv"
    if os.path.exists(old_path):
        old = read_output(old_path, header=None, names=["prediction"])["prediction"].values
        obs = site_data["total_fnew"].values
        delta = fnew_at_duration - old
        print("\nEffect of the SASU normalization on F_new:")
        print(f"  mean change   : {delta.mean():+.4f}")
        print(f"  median change : {np.median(delta):+.4f}")
        print(f"  max |change|  : {np.abs(delta).max():.4f}")

        from permetrics.regression import RegressionMetric
        from sklearn.metrics import root_mean_squared_error

        mask = ~pd.isna(obs)
        for name, pred in [("original", old), ("SASU-normalized", fnew_at_duration)]:
            kge = RegressionMetric(y_true=obs[mask], y_pred=pred[mask]).kling_gupta_efficiency()
            rmse = root_mean_squared_error(obs[mask], pred[mask])
            print(f"  {name:16s} KGE={kge:6.3f}  RMSE={rmse:6.4f}")

        comp = site_data[["Latitude", "Longitude", "Duration_labeling", "total_fnew"]].copy()
        comp["fnew_original"] = old
        comp["fnew_sasu"] = fnew_at_duration
        comp["steady_state_C_gCm2"] = ss_totals
        comp.to_csv(f"{out_dir}/CLM45_sasu_vs_original.csv", index=False)
        print(f"Saved side-by-side comparison to {out_dir}/CLM45_sasu_vs_original.csv")
