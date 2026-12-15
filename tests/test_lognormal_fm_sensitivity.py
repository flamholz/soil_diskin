import numpy as np
import pytest

from notebooks.experimental.fig4a_lognormal_fm_sensitivity import (
    AGES,
    calibrate_and_predict,
)
from soil_diskin.experimental.lognormal import lognormal_radiocarbon, scan_ages
from soil_diskin.radiocarbon_utils import AtmC14


def test_fm_error_propagates_through_calibration_and_collapses_at_zero():
    """Recover a synthetic measurement and forward-check both perturbed fits."""
    atm = AtmC14(np.array([0.0, 100.0]), np.ones(2), tail_fm=1.0)
    turnover, known_age, duration = 10.0, 5000.0, 25.0
    fm = lognormal_radiocarbon(atm, turnover, known_age)
    scan = scan_ages(atm, turnover, AGES)
    result = calibrate_and_predict(scan, turnover, fm, duration)
    assert result["mean_age"] == pytest.approx(known_age, rel=0.02)
    for suffix in ("", "_fm_minus", "_fm_plus"):
        recovered_fm = lognormal_radiocarbon(atm, turnover, result[f"mean_age{suffix}"])
        assert recovered_fm == pytest.approx(result[f"fm_target{suffix}"], abs=0.002)
        assert not result[f"extrapolated{suffix}"]
    assert result["mean_age_fm_plus"] < result["mean_age"] < result["mean_age_fm_minus"]
    assert (0 < result["predicted_fnew_lower"] < result["predicted_fnew"]
            < result["predicted_fnew_upper"] < 1)
    zero = calibrate_and_predict(scan, turnover, fm, duration, fm_error=0)
    assert zero["predicted_fnew_lower"] == zero["predicted_fnew"] == zero["predicted_fnew_upper"]
    assert zero["predicted_fnew"] == result["predicted_fnew"]

    extrapolated = calibrate_and_predict(scan, turnover, scan[-1] - 0.03, duration)
    assert extrapolated["extrapolated"]
    with pytest.raises(ValueError, match="Non-monotonic"):
        calibrate_and_predict(np.ones_like(AGES), turnover, fm, duration)
