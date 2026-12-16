import numpy as np
import pandas as pd
import xarray as xr
from collections import namedtuple
from scipy.interpolate import interp1d
from soil_diskin.data_wrangling import jsbach_forcing, jsbach_site_forcing
from soil_diskin.compartmental_models import JSBACH
from soil_diskin.age_dist_utils import calc_age_dist_cdf
from joblib import Parallel, delayed, parallel_backend


# Load the site data
site_data = pd.read_csv('results/processed_balesdent_2018.csv')
turnover_14C = pd.read_csv('results/all_sites_14C_turnover.csv')

print("Generating JSBACH model predictions...")
# from https://pure.mpg.de/rest/items/item_3279802_26/component/file_3316522/content#page=107.51 and 
# https://gitlab.dkrz.de/icon/icon-model/-/blob/release-2024.10-public/externals/jsbach/src/carbon/mo_carbon_process.f90
a_i=np.array([0.72, 5.9, 0.28, 0.031]) # Eq. 6.28
a_h = 0.0016 # Eq. 6.34
b1 = 9.5e-2; b2 = -1.4e-3; gamma = -1.21; # Eq. 6.30 - T in C and P in m/yr
phi1 = -1.71; phi2 = 0.86; r = -0.306; # Eq. 6.31

# The JSBACH forcing's monthly means, gaps filled
JSBACH_forcing = jsbach_forcing()

JSBACH_config = namedtuple('Config', ['a_i', 'a_h', 'b1', 'b2', 'gamma', 'phi1', 'phi2', 'r'])
JSBACH_config.a_i = a_i
JSBACH_config.a_h = a_h
JSBACH_config.b1 = b1
JSBACH_config.b2 = b2
JSBACH_config.gamma = gamma
JSBACH_config.phi1 = phi1
JSBACH_config.phi2 = phi2
JSBACH_config.r = r

def get_env_params(row):
    """Get the environmental parameters for a given site."""
    I, T, P = jsbach_site_forcing(JSBACH_forcing, row.loc['Latitude'], row.loc['Longitude'])
    d = 4  # from WoodLitterSize in https://gitlab.dkrz.de/icon/icon-model/-/blob/release-2024.10-public/externals/jsbach/data/lctlib_nlct21.def it is 4  # Example diameter values in cm
    return namedtuple('EnvParams', ['I', 'T', 'P', 'd'])(I, T, P, d)


def JSBACH_predict_site(row):
    """Predict F_new for a given site using the JSBACH model.

    Uses the analytical steady-state age CDF rather than a tracer run. JSBACH is
    linear, dX/dt = I(t) u + (A K(t)) X, so with the annual-mean operator
    M = A K_bar and mean input I_bar = mean(I) u, calc_age_dist_cdf normalizes
    by xss = -M^-1 I_bar (the steady state) instead of by the tracer total at
    tmax, and is evaluated directly at the site's labeling duration.
    """
    env_params = get_env_params(row)
    model = JSBACH(JSBACH_config, env_params)
    M = model.A @ model.K.mean(axis=0)
    I_bar = np.asarray(model.I).mean() * model.u
    return calc_age_dist_cdf(M, I_bar, row['Duration_labeling']).squeeze(axis=-1)

with parallel_backend('loky', n_jobs=-1):
    JSBACH_predictions = Parallel(verbose=1)(
        delayed(JSBACH_predict_site)(site_data.iloc[i]) for i in range(len(site_data))
    )
JSBACH_fnew_predictions = np.array(JSBACH_predictions)

# Save the model predictions
new_format_fname = f'results/04_model_predictions/JSBACH_fnew.csv'
print(f"Saving JSBACH fnew predictions to {new_format_fname} ...")
np.savetxt(new_format_fname, JSBACH_fnew_predictions)
