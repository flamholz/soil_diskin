#%%
"""
Semi-Analytical Spin-Up (SASU) of the CLM4.5-style soil carbon model for the
99 Balesdent (2018) sites used in the soil_diskin project.

Method
------
The `CLM5` model in this repo is the CLM4.5bgc matrix soil-carbon model
(Huang et al. 2018; Lu et al. 2020). Its state equation is linear:

    dX/dt = I(t) + (A @ K(t) - V) @ X

where
    X      : 70-vector of pools (7 carbon pools x 10 soil levels, pool-major),
    I(t)   : carbon input from vegetation to litter/CWD (gC/m2/yr),
    A      : transfer-coefficient matrix (respiration + inter-pool transfers),
    K(t)   : diagonal decomposition-rate matrix; carries the monthly
             environmental scalars xi (temperature, water, oxygen, nitrogen)
             and the depth attenuation,
    V      : vertical transport (diffusion + advection) matrix.

Following the Semi-Analytical Spin-Up of Liao et al. (2023,
doi:10.1029/2023MS003625, their Eq. 7) and Xia et al. (2012), the theoretical
steady state is obtained by averaging the time-dependent operators over the
forcing loop (here the 12 monthly matrices and the annual-mean input) and
setting dX/dt = 0:

    0 = I_bar + (A @ K_bar - V) @ X_ss
    X_ss = -(A @ K_bar - V)^{-1} @ I_bar

Because this reduced model is linear (K does not depend on X -- there is no
online nitrogen feedback), a single matrix solve gives the exact steady state
of the annual-mean system, replacing thousands of years of native-dynamics
time-stepping.

Run from the repo root:  python notebooks/experimental/clm45_sasu_spinup.py
"""

import time
import warnings

import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
import xarray as xr
from scipy.io import loadmat

from soil_diskin.compartmental_models import CLM5, ConfigParams, GlobalData

warnings.filterwarnings("ignore", category=FutureWarning)

# Pool names in the order the state vector / matrices use (pool-major blocks).
POOL_NAMES = ["CWD", "Litter1", "Litter2", "Litter3", "SOM1", "SOM2", "SOM3"]


def build_config_and_data():
    """Load the CLM4.5 configuration and the gridded global driver dataset.

    Mirrors the setup in notebooks/04_CLM45_model_predictions.py so the SASU
    steady state is computed for exactly the same model as the transient runs.
    """
    mat = loadmat("data/CLM5_global_simulation/soildepth.mat")
    zisoi = mat["zisoi"].squeeze()
    zsoi = mat["zsoi"].squeeze()
    dz = mat["dz"].squeeze()
    dz_node = mat["dz_node"].squeeze()

    global_da = xr.open_dataset("data/CLM5_global_simulation/global_demo_in.nc")
    global_da = global_da.rename({"LON": "x", "LAT": "y"})
    global_da["x"] = xr.where(global_da["x"] >= 180, global_da["x"] - 360, global_da["x"])
    global_da = global_da.sortby("x")

    clm_params = xr.open_dataset("data/CLM5_global_simulation/clm5_params.c171117.nc")
    taus = np.array([
        clm_params["tau_cwd"],
        clm_params["tau_l1"],
        clm_params["tau_l2_l3"],
        clm_params["tau_l2_l3"],
        clm_params["tau_s1"],
        clm_params["tau_s2"],
        clm_params["tau_s3"],
    ]).squeeze()

    config = ConfigParams(
        decomp_depth_efolding=0.5, taus=taus, Gamma_soil=1e-4, F_soil=0,
        zsoi=zsoi, zisoi=zisoi, dz=dz, dz_node=dz_node, nlevels=10, npools=7,
    )
    global_data = GlobalData(global_da)
    return config, global_data


def sasu_steady_state(model):
    """Semi-analytical steady-state pools for one CLM4.5 grid cell.

    Averages the 12 monthly K matrices and the monthly inputs over the forcing
    loop and solves the resulting linear system (Liao et al. 2023, Eq. 7).

    Returns
    -------
    X_ss : np.ndarray, shape (70,)
        Steady-state carbon in each (pool, level), gC/m2.
    """
    I_bar = np.asarray(model.I).mean(axis=0)          # annual-mean input, gC/m2/yr
    K_bar = model.K_ts.mean(axis=0)                    # annual-mean decomposition matrix
    # errstate guards against a spurious numpy "divide by zero in matmul"
    # RuntimeWarning from the SIMD kernel; all inputs are finite here.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        operator = model.A @ K_bar - model.V           # the term multiplying X in dX/dt
        # Solve -(A K_bar - V) X_ss = I_bar  (i.e. (V - A K_bar) X_ss = I_bar).
        X_ss = np.linalg.solve(-operator, I_bar)
    return X_ss


def steady_state_residual(model, X_ss):
    """Relative residual ||I_bar + operator @ X_ss|| / ||I_bar||.

    A near-zero value confirms the solve reached the analytical steady state.
    """
    I_bar = np.asarray(model.I).mean(axis=0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        operator = model.A @ model.K_ts.mean(axis=0) - model.V
        residual = np.linalg.norm(I_bar + operator @ X_ss) / np.linalg.norm(I_bar)
    return residual


def run_all_sites(sites, config, global_data):
    """Spin up every site with SASU and collect steady-state carbon stocks."""
    nlevels = config.nlevels
    full_profiles = []   # 70-vector per site (pool, level)
    summary_rows = []    # per-pool totals + diagnostics per site

    t_start = time.time()
    for i, row in sites.iterrows():
        ldd = global_data.make_ldd(row["Latitude"], row["Longitude"])
        model = CLM5(config, ldd)

        X_ss = sasu_steady_state(model)
        residual = steady_state_residual(model, X_ss)

        # Sum each pool over the 10 soil levels (state is pool-major).
        by_pool = X_ss.reshape(config.npools, nlevels).sum(axis=1)

        full_profiles.append(X_ss)
        summary_rows.append({
            "site": i,
            "Latitude": row["Latitude"],
            "Longitude": row["Longitude"],
            **{f"{name}_gCm2": by_pool[p] for p, name in enumerate(POOL_NAMES)},
            "total_C_gCm2": X_ss.sum(),
            "min_pool_gCm2": X_ss.min(),   # should be >= 0 at a physical steady state
            "residual": residual,
        })
    elapsed = time.time() - t_start

    summary = pd.DataFrame(summary_rows)

    # Column labels "<pool>_L<level>" for the full 70-value profile per site.
    profile_cols = [f"{name}_L{lev}" for name in POOL_NAMES for lev in range(nlevels)]
    profiles = pd.DataFrame(np.array(full_profiles), columns=profile_cols)
    profiles.insert(0, "Longitude", sites["Longitude"].values)
    profiles.insert(0, "Latitude", sites["Latitude"].values)

    return summary, profiles, elapsed


#%%
if __name__ == "__main__":
    print("Loading CLM4.5 configuration and global drivers...")
    config, global_data = build_config_and_data()

    sites = read_output("results/processed_balesdent_2018.csv")
    print(f"Running SASU spin-up for {len(sites)} sites...")

    summary, profiles, elapsed = run_all_sites(sites, config, global_data)

    print(f"Done in {elapsed:.2f} s ({elapsed / len(sites) * 1e3:.1f} ms/site).")
    print(f"Max steady-state residual across sites: {summary['residual'].max():.2e}")
    n_negative = int((summary["min_pool_gCm2"] < -1e-6).sum())
    print(f"Sites with a negative pool (should be 0): {n_negative}")
    print(
        "Total soil C (gC/m2): "
        f"min={summary['total_C_gCm2'].min():.0f}, "
        f"median={summary['total_C_gCm2'].median():.0f}, "
        f"max={summary['total_C_gCm2'].max():.0f}"
    )

    out_dir = "results/experimental"
    import os
    os.makedirs(out_dir, exist_ok=True)
    summary_path = f"{out_dir}/clm45_sasu_steady_state_summary.csv"
    profiles_path = f"{out_dir}/clm45_sasu_steady_state_profiles.csv"
    summary.to_csv(summary_path, index=False)
    profiles.to_csv(profiles_path, index=False)
    print(f"Saved per-site pool totals to {summary_path}")
    print(f"Saved full (pool, level) profiles to {profiles_path}")
