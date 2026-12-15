"""Fit the fixed α=1 power law to the sampled intervals used in Figure 4B.

Run from the repository root with python -m notebooks.depth_resolved_powerlaw.
Turnover and Shi fraction modern constrain each fit. Only the subsequent
resident-age CDF calculation uses the profile's labeling duration.
"""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere, fit_observation
from soil_diskin.radiocarbon_utils import load_atm14c

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ROOT / 'results/all_sites_14C_turnover_depth_resolved.csv'
ATMOSPHERE = ROOT / 'data/14C_atm_annot.csv'
PREDICTIONS = ROOT / 'results/04_model_predictions/depth_resolved/power_law_model_predictions.csv'
generate_predictions = import_module('notebooks.04_collect_continuum_model_predictions').generate_predictions


def fit_layers(layers, fm_evaluator):
    """Keep every source row and fit each available stock scenario independently."""
    out = layers.assign(alpha=1.0)
    for column, suffix in [('turnover', ''), ('turnover_q05', '_05'), ('turnover_q95', '_95')]:
        # turnover and fm_obs are required: plain indexing raises if either is missing (e.g. a table
        # with the pre-merge name fm) rather than fitting nothing. A stock scenario column may be absent.
        if column != 'turnover' and column not in layers:
            targets = pd.DataFrame(np.nan, index=layers.index, columns=[column, 'fm_obs'])
        else:
            targets = layers[[column, 'fm_obs']]
        valid = np.isfinite(targets).all(axis=1) & targets.gt(0).all(axis=1)
        fits = [fit_observation(fm_evaluator, tau, fm)
                for tau, fm in targets.loc[valid].itertuples(index=False, name=None)]
        fitted = pd.DataFrame(fits, index=targets.index[valid]).reindex(layers.index)
        # Preserve the scenario columns even if no layer has that stock estimate.
        for name in ['t_min', 't_max', 'calibration_status']:
            if name not in fitted:
                fitted[name] = np.nan
        fitted['calibration_status'] = fitted['calibration_status'].fillna('invalid_input')
        out = out.join(fitted.add_suffix(suffix))
    return generate_predictions(PowerLawDisKin, out, ['t_min', 't_max'], out)


def main():
    layers = pd.read_csv(LAYERS, dtype={'profile_id': str})
    predictions = fit_layers(layers, PowerLawAtmosphere(load_atm14c(ATMOSPHERE)))
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTIONS, index=False)
    print(predictions.calibration_status.value_counts().to_string())
    print(f'Wrote {len(predictions)} sampled intervals to {PREDICTIONS}')


if __name__ == '__main__':
    main()
