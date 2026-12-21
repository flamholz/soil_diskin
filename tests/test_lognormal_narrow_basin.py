"""Both lognormal fitters take the broadest exact sigma even when every start lies in the narrow root's basin.

T = 3 years, Fm = 1.13 is met at sigma 0.988 and 1.775 (the bomb peak of Fm over sigma is near 1.4). The fitters'
own starts (sigma 2.5, 1 and 4) reach the broadest already, so a test with them cannot tell the search from the
starts (item 67 review round 1). Here every start is sigma 0.8: before item 67 both fitters ended at 0.988. The
broadest sigma is found independently, by Brent's method on the sign change of a fine scan.
"""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from soil_diskin.calibration import exact_fm, fit_observation, lognormal_spec
from soil_diskin.continuum_models import LognormalDisKin
from soil_diskin.experimental import lognormal
from soil_diskin.radiocarbon_utils import default_atmosphere

TURNOVER, FM, NARROW_START = 3., 1.13, .8


def broadest_by_scan(fm_at):
    sigmas = np.arange(.05, 3.5, .01)
    errors = np.array([fm_at(s) for s in sigmas]) - FM
    changes = np.flatnonzero(errors[1:] * errors[:-1] < 0)
    assert len(changes) == 2  # two exact sigmas, the narrow one above the start
    assert NARROW_START < sigmas[changes[0]]
    return brentq(lambda s: fm_at(s) - FM, sigmas[changes[-1]], sigmas[changes[-1] + 1], xtol=1e-13)


def start(sigma):
    return [sigma**2 / 2 - np.log(TURNOVER), sigma]


def test_the_pipeline_lognormal_takes_the_broadest_from_a_narrow_start():
    atm = default_atmosphere()
    broadest = broadest_by_scan(lambda s: exact_fm(LognormalDisKin(s**2 / 2 - np.log(TURNOVER), s, atm=atm)))
    spec = replace(lognormal_spec(), starts=lambda turnover, fm_obs: [start(NARROW_START)])
    fit = fit_observation(spec, TURNOVER, FM, atm)
    assert fit['calibration_status'] == 'calibrated'
    assert fit['sigma'] == pytest.approx(broadest, rel=1e-9)


def test_the_experimental_lognormal_takes_the_broadest_from_a_narrow_start(monkeypatch):
    atm = lognormal.load_atm14c(lognormal.ATM_PATH)
    predict_fm = lognormal.cached_radiocarbon(atm)
    broadest = broadest_by_scan(lambda s: predict_fm(s**2 / 2 - np.log(TURNOVER), s))
    original = lognormal.least_squares

    def from_the_narrow_basin(fun, x0, *args, **kwargs):  # each of the fitter's three starts, moved to sigma 0.8
        return original(fun, np.clip(start(NARROW_START), *kwargs['bounds']), *args, **kwargs)

    monkeypatch.setattr(lognormal, 'least_squares', from_the_narrow_basin)
    fit = lognormal.fit_observation(atm, predict_fm, TURNOVER, FM)
    assert fit['calibration_status'] == 'calibrated'
    assert fit['sigma'] == pytest.approx(broadest, rel=1e-9)
