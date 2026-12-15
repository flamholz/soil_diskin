import numpy as np
import pytest

from notebooks.experimental.fig4a_lognormal_fm_sensitivity_01 import fit_outside_grid
from soil_diskin.experimental.lognormal import lognormal_radiocarbon
from soil_diskin.radiocarbon_utils import AtmC14


@pytest.mark.parametrize("known_age", [500.0, 500_000.0])
def test_refit_recovers_physical_ages_beyond_both_grid_boundaries(known_age):
    atm = AtmC14(np.array([0.0, 100.0]), np.ones(2), tail_fm=1.0)
    turnover = 10.0
    target = lognormal_radiocarbon(atm, turnover, known_age, rtol=1e-6)
    recovered_age = fit_outside_grid(atm, turnover, target)
    assert recovered_age == pytest.approx(known_age, rel=1e-6)
