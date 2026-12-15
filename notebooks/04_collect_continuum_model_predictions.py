#%%
from pathlib import Path

import numpy as np
import pandas as pd

from soil_diskin.continuum_models import PowerLawDisKin, GeneralPowerLawDisKin, WeibullDisKin, LognormalDisKin
from soil_diskin.continuum_models import SoftCutoffPowerLawDisKin

"""
Collects the continuum model predictions for all sites and saves them to CSV files.
"""

def check_aligned(params_df, site_data):
    """Raise unless params_df has one row for each of site_data's index labels.

    Calibrations carry no site identifier: their index is the row of the processed
    sites they were fit to (or site_index, for long-format tables), and predictions
    pair them with site_data by that label (e.g. for the labeling duration). A
    calibration that dropped, added or duplicated rows would silently attach
    predictions to the wrong sites. Calibrations that carry coordinates (03a, 03b)
    must also match site_data's at each label.
    """
    if params_df.index.has_duplicates or set(params_df.index) != set(site_data.index):
        raise ValueError(f'calibration rows ({len(params_df)}) do not match the {len(site_data)} sites')
    for column in ['Latitude', 'Longitude']:
        if column in params_df and column in site_data and not np.allclose(
                params_df[column], site_data.loc[params_df.index, column], equal_nan=True):
            raise ValueError(f'calibration {column} does not match the sites at the same rows')


def generate_predictions(model_class, params_df, param_names, site_data=None):
    """Predict f_new for bulk sites or layers at their labeling durations.

    Parameters
    ----------
    model_class : class
        Continuum model providing params_valid() and cdfA(duration).
    params_df : pd.DataFrame
        Calibrated parameters, aligned with site_data by row index. Optional
        columns ending in _05 or _95 contain stock uncertainty scenarios.
    param_names : list of str
        Model constructor arguments, e.g. ['mu', 'sigma'] for the lognormal model.
    site_data : pd.DataFrame, optional
        Observations and metadata, including Duration_labeling in years.
        Defaults to the prepared bulk table, loaded only when needed.

    Returns
    -------
    pd.DataFrame
        Copy of site_data with predicted_fnew and any available _05/_95 scenario
        predictions. Missing or invalid parameters and durations leave NaN;
        rows are retained. Scenarios are evaluated independently and need not
        give ordered lower and upper bounds on f_new.
    """
    if site_data is None:
        site_data = pd.read_csv('results/processed_balesdent_2018.csv')
    check_aligned(params_df, site_data)
    result = site_data.copy()
    durations = site_data['Duration_labeling']
    print(f"Generating {model_class.__name__} model predictions...")
    for suffix in ['', '_05', '_95']:
        columns = [name+suffix for name in param_names]
        if not all(column in params_df for column in columns):
            continue
        result['predicted_fnew'+suffix] = np.nan
        for i, row in params_df[columns].iterrows():
            if not np.isfinite(row).all() or not np.isfinite(durations.loc[i]) or durations.loc[i] < 0:
                continue
            model = model_class(**dict(zip(param_names, row)))
            if not model.params_valid():
                print(f"Invalid parameters for site {i}: {row.to_dict()}")
                continue
            result.loc[i, 'predicted_fnew'+suffix] = model.cdfA(durations.loc[i])
    return result

def generate_sweep_predictions(model_class, sweep_df, param_names, site_data, by='alpha'):
    """Predict f_new for long-format calibrations, one row per (by, site).

    For example an alpha sweep (by='alpha') or permutation replicates
    (by='replicate'). site_index in sweep_df aligns with site_data rows.
    Returns one row per (by, site) with leading by and site_index columns.
    """
    results = []
    for value, params in sweep_df.groupby(by):
        result = generate_predictions(model_class, params.set_index('site_index'), param_names, site_data)
        result.insert(0, by, value)
        results.append(result.rename_axis('site_index').reset_index())
    return pd.concat(results, ignore_index=True)

def main():
    site_data = pd.read_csv('results/processed_balesdent_2018.csv')
    #%% Power-law model

    # load the power-law parameters
    fname = 'powerlaw_model_optimization_results.csv'
    power_law_params = pd.read_csv(f'results/03_calibrate_models/{fname}')
    print("Generating power-law model predictions...")
    result = generate_predictions(PowerLawDisKin, power_law_params, ['t_min', 't_max'])
    result.to_csv('results/04_model_predictions/power_law_model_predictions.csv', index=False)

    #%% Generalized Power-law model with alpha = np.exp(-GAMMA)

    # load the power-law parameters
    fname = 'general_powerlaw_model_optimization_results.csv'
    general_power_law_params = pd.read_csv(f'results/03_calibrate_models/{fname}')

    print("Generating generalized power-law model predictions...")
    result = generate_predictions(GeneralPowerLawDisKin, general_power_law_params, ['t_min', 't_max', 'alpha'])
    result.to_csv('results/04_model_predictions/general_power_law_model_predictions.csv', index=False)

    #%% Generalized Power-law model with alpha = np.exp(-GAMMA) / 2

    # load the power-law parameters
    fname = 'general_powerlaw_model_optimization_results_alpha_half.csv'
    general_power_law_params = pd.read_csv(f'results/03_calibrate_models/{fname}')

    print("Generating generalized power-law model predictions...")
    result = generate_predictions(GeneralPowerLawDisKin, general_power_law_params, ['t_min', 't_max', 'alpha'])
    result.to_csv('results/04_model_predictions/general_power_law_model_predictions_alpha_half.csv', index=False)

    #%% Generalized (hard-cutoff) power-law model, swept over fixed alpha values

    fname = 'general_powerlaw_model_alpha_sweep.csv'
    general_power_law_sweep = pd.read_csv(f'results/03_calibrate_models/{fname}')
    result = generate_sweep_predictions(GeneralPowerLawDisKin, general_power_law_sweep,
                                        ['t_min', 't_max', 'alpha'], site_data)
    result.to_csv('results/04_model_predictions/general_power_law_model_predictions_alpha_sweep.csv', index=False)

    #%% Soft-cutoff power-law model, swept over fixed alpha values

    fname = 'soft_cutoff_powerlaw_model_alpha_sweep.csv'
    soft_cutoff_params = pd.read_csv(f'results/03_calibrate_models/{fname}')
    result = generate_sweep_predictions(SoftCutoffPowerLawDisKin, soft_cutoff_params,
                                        ['t_min', 't_max', 'alpha'], site_data)
    result.to_csv('results/04_model_predictions/soft_cutoff_power_law_model_predictions_alpha_sweep.csv', index=False)


    #%% Permutation null: power law and lognormal fit to turnover shuffled across sites

    # One row per (replicate, site); see 02b_permute_data.py.
    for model_class, param_names, model_name, prediction_name in [
            (PowerLawDisKin, ['t_min', 't_max'], 'powerlaw', 'power_law'),
            (LognormalDisKin, ['mu', 'sigma'], 'lognormal', 'lognormal')]:
        params = pd.read_csv(f'results/03_calibrate_models/{model_name}_model_optimization_results_permuted_turnover.csv')
        result = generate_sweep_predictions(model_class, params, param_names, site_data, by='replicate')
        result.to_csv(f'results/04_model_predictions/{prediction_name}_model_predictions_permuted_turnover.csv', index=False)

    #%% Weibull / hockey-stick model
    fname = 'weibull_model_optimization_results.csv'
    weibull_params = pd.read_csv(f'results/03_calibrate_models/{fname}')

    result = generate_predictions(WeibullDisKin, weibull_params, ['k', 'alpha'])

    output_path = 'results/04_model_predictions/weibull_model_predictions.csv'
    result.to_csv(output_path, index=False)
    print(f'wrote {output_path}')


    #%% Lognormal model

    # Bulk and layers use the fitted mu/sigma from 03b and the same prediction function.
    for folder in ['', 'depth_resolved']:
        source = Path('results/03_calibrate_models')/folder/'lognormal_model_optimization_results.csv'
        if folder and not source.exists():
            continue  # Layer calibration is optional in the bulk pipeline.
        params = pd.read_csv(source, dtype={'profile_id': str})
        result = generate_predictions(LognormalDisKin, params, ['mu', 'sigma'], params if folder else site_data)
        output = Path('results/04_model_predictions')/folder/'lognormal_model_predictions.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False)

    #%% Lognormal layer fits to the profile-swap nulls (02d_permute_layer_profiles.py)

    # One row per (replicate, layer); each row carries its layer's labeling duration and fnew_obs.
    # Turnover, fm or both (independent donors) swapped between profiles.
    for suffix in ['_permuted_turnover', '_permuted_fm', '_permuted_turnover_fm']:
        source = Path(f'results/03_calibrate_models/depth_resolved/lognormal_model_optimization_results{suffix}.csv')
        if not source.exists():
            continue  # Layer calibration is optional in the bulk pipeline.
        params = pd.read_csv(source, dtype={'profile_id': str, 'turnover_donor_profile_id': str,
                                            'fm_donor_profile_id': str})
        result = generate_predictions(LognormalDisKin, params, ['mu', 'sigma'], params)
        result.to_csv(f'results/04_model_predictions/depth_resolved/lognormal_model_predictions{suffix}.csv',
                      index=False)


if __name__ == '__main__':
    main()
