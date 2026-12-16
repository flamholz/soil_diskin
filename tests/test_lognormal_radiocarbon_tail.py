"""The Mathematica port's radiocarbon (notebooks/experimental/lognormal_radiocarbon.py) uses main's atmosphere.

Main holds the atmosphere beyond its last knot at the value of the oldest age
(soil_diskin.radiocarbon_utils, Avi's atmosphere); the port held it at the mean of the
last 50,000 rows of the file, which moved a long-lived lognormal pool's radiocarbon by
about 5e-7. Four experiments (03b_lognormal_age_scan, 03b_lognormal_calibration and
the two recovery experiments) load the atmosphere through the port's loader, so the
loader carries the tail; the original's tail stays available, by name, for parity checks.
"""
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from notebooks.experimental import lognormal_radiocarbon as port
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.experimental.pipeline_tables import ROOT
from soil_diskin.radiocarbon_utils import load_atm14c

ATM = ROOT / 'data/14C_atm_annot.csv'


def main_radiocarbon(tau, age):
    """The port's lognormal integral evaluated with main's atmosphere (AtmC14.laplace), written out here."""
    atm = load_atm14c(ATM)
    sigma, mu = sqrt(log(age / tau)), -log(sqrt(tau**3 / age))
    density = lambda u: exp(-.5 * ((u - mu) / sigma)**2) / (sigma * sqrt(2 * np.pi))
    value, _ = quad(lambda u: density(u) * atm.laplace(LAMBDA_14C + exp(u)), mu - 10 * sigma, mu + 10 * sigma,
                    epsrel=1e-10, limit=200)
    return value * exp(mu - sigma**2 / 2)


@pytest.mark.parametrize('tau, age', [(15., 10000.),    # long-lived: the tail matters
                                      (30., 3000.)])
def test_port_radiocarbon_matches_main_atmosphere(tau, age):
    np.testing.assert_allclose(port.lognormal_radiocarbon(port.load_atm14c(str(ATM)), tau, age, rtol=1e-10),
                               main_radiocarbon(tau, age), rtol=1e-9)


def test_port_atmosphere_is_mains_at_every_rate():
    """Every consumer passes through the loader: its atmosphere is main's, knots and tail."""
    ported, main = port.load_atm14c(str(ATM)), load_atm14c(ATM)
    np.testing.assert_array_equal(ported.ages, main.ages)
    assert ported.tail_fm == main.tail_fm
    for rate in (1e-5, 1e-3, .1, 10.):
        assert port.inner_integral(ported, LAMBDA_14C + rate) == pytest.approx(main.laplace(LAMBDA_14C + rate), rel=1e-14)


def test_short_lived_pool_does_not_depend_on_the_tail():
    """Control: a pool that turns over in years never reaches the tail."""
    main = port.lognormal_radiocarbon(port.load_atm14c(str(ATM)), 2., 5., rtol=1e-10)
    historical = port.lognormal_radiocarbon(port.load_atm14c(str(ATM), tail='historical'), 2., 5., rtol=1e-10)
    assert main == pytest.approx(historical, rel=1e-12)


def test_the_original_tail_is_kept_by_name_for_parity_checks():
    assert port.load_atm14c(str(ATM), tail='historical').tail_fm == pytest.approx(1.3593903729999997, rel=1e-15)
    assert port.load_atm14c(str(ATM)).tail_fm == 1.5285
    with pytest.raises(ValueError):
        port.load_atm14c(str(ATM), tail='mean')
