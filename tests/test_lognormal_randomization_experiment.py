"""Independent permutations preserve the data and feed the existing fitter."""
import json

import numpy as np
import pandas as pd
import pytest

from notebooks.experimental import lognormal_randomization_experiment as experiment
from soil_diskin.radiocarbon_utils import AtmC14


def test_randomization_and_both_fitted_outputs(tmp_path, monkeypatch):
    source = pd.DataFrame({'profile_id': ['001', '002', '003', '004', '005', '006'],
                           'turnover': [4., 8., 16., 32., np.nan, -1.],
                           'fm': [.82, .86, .90, .94, .98, 1.0]})
    untouched = source.copy(deep=True)
    shuffled, excluded = experiment.randomize_inputs(source, seed=42)
    pd.testing.assert_frame_equal(source, untouched)
    pd.testing.assert_frame_equal(shuffled, experiment.randomize_inputs(source, seed=42)[0])
    assert excluded.source_row.tolist() == [4, 5]
    assert not shuffled.turnover_source_row.equals(shuffled.fm_source_row)
    for variable in ['turnover', 'fm']:
        np.testing.assert_array_equal(np.sort(shuffled[variable]), np.sort(source[variable].iloc[:4]))
        np.testing.assert_array_equal(shuffled[variable], source[variable].iloc[shuffled[variable+'_source_row']])

    atm = AtmC14(np.array([0.]), np.array([1.]), 1.)
    monkeypatch.setattr(experiment, 'load_atm14c', lambda path: atm)
    bulk, layered, output = tmp_path/'bulk.csv', tmp_path/'layered.csv', tmp_path/'out'
    source.to_csv(bulk, index=False)
    source.rename(columns={'turnover': 'implied_turnover_years', 'fm': 'fm_obs'}).assign(
        z_top_cm=0., z_bottom_cm=10.).to_csv(layered, index=False)
    experiment.main(bulk_input=bulk, layered_input=layered, output_dir=output, seed=42, n_jobs=1)
    for kind in ['bulk', 'layered']:
        fits = pd.read_csv(output/f'{kind}_fits.csv', dtype={'profile_id': str})
        assert fits.profile_id.tolist() == source.profile_id.iloc[:4].tolist()
        assert fits.calibration_status.eq('calibrated').all()
        np.testing.assert_allclose(fits.model_turnover_years, fits.turnover, rtol=1e-10)
        np.testing.assert_allclose(fits.fm_pred, fits.fm, atol=1e-10)
        np.testing.assert_allclose(np.exp(fits.sigma**2/2-fits.mu), fits.turnover, rtol=1e-10)
        assert fits.original_calibration_status.eq('calibrated').all()
        np.testing.assert_allclose(fits.original_turnover, source.turnover.iloc[:4])
        np.testing.assert_allclose(fits.original_fm, source.fm.iloc[:4])
        np.testing.assert_allclose(fits.original_model_turnover_years, fits.original_turnover, rtol=1e-10)
        np.testing.assert_allclose(fits.original_fm_pred, fits.original_fm, atol=1e-10)
        np.testing.assert_allclose(np.exp(fits.original_sigma**2/2-fits.original_mu), fits.original_turnover, rtol=1e-10)
        assert not np.allclose(fits[['mu', 'sigma']], fits[['original_mu', 'original_sigma']])
        assert len(pd.read_csv(output/f'{kind}_excluded_inputs.csv')) == 2
    for extension in ['png', 'pdf', 'svg']:
        assert (output/f'mu_vs_sigma.{extension}').stat().st_size > 0
    assert json.loads((output/'run.json').read_text())['status'] == 'complete'
    with pytest.raises(FileExistsError):
        experiment.main(bulk_input=bulk, layered_input=layered, output_dir=output)
