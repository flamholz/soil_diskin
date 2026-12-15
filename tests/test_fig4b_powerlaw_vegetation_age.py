import numpy as np
import pandas as pd
from scipy.integrate import quad

from notebooks.fig4b_powerlaw_vegetation_age import apply_vegetation_age
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.radiocarbon_utils import AtmC14


def test_vegetation_delay_matches_soil_age_integral_for_each_stock_scenario():
    durations = np.array([20., 0., np.nan, 4000., 4.])
    layers = pd.DataFrame({
        "profile_id": ["001", "001", "002", "003", "004"],
        "source_excel_row": [14, 18, 25, 31, 42],
        "Duration_labeling": durations, "fnew_obs": [np.nan, 0., .2, .8, .1],
        "alpha": 1.,
    }, index=[4, 6, 11, 20, 25])
    expected = {}
    for suffix, t_min, t_max, available in [
        ("", 1., 6000., [True, True, True, True, False]),
        ("_05", .4, 3500., [True, False, False, False, True]),
        ("_95", 2.5, 14000., [True, True, False, True, False]),
    ]:
        model = PowerLawDisKin(t_min, t_max, atm=AtmC14(np.array([0.]), np.array([1.])))
        layers["t_min" + suffix] = np.where(available, t_min, np.nan)
        layers["t_max" + suffix] = np.where(available, t_max, np.nan)
        layers["predicted_fnew" + suffix] = np.where(available, model.cdfA(durations), np.nan)
        layers["calibration_status" + suffix] = np.where(available, "calibrated", "invalid_input")
        # Integrate over soil age and use the exponential vegetation CDF for
        # the remaining time since labeling. Missing observations do not enter.
        expected[suffix] = [
            quad(lambda age: model.pA(age) * -np.expm1(-(duration - age) / 9.),
                 0, duration, epsabs=1e-12, epsrel=1e-12)[0]
            if valid and np.isfinite(duration) else np.nan
            for duration, valid in zip(durations, available)
        ]

    original = layers.copy()
    result = apply_vegetation_age(layers)
    pd.testing.assert_frame_equal(layers, original)
    pd.testing.assert_frame_equal(result[original.columns], original)
    assert result.vegetation_mean_age_years.eq(9.).all()
    for suffix, values in expected.items():
        np.testing.assert_allclose(result["predicted_fnew_vegetation" + suffix],
                                   values, atol=1e-10, rtol=0)
