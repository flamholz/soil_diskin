"""Check modeled compartmental Fm against independent analytical/quadrature results."""

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm

from notebooks.experimental.plot_age_vs_radiocarbon_age import compartmental_fm, general_powerlaw_fm
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.continuum_models import GeneralPowerLawDisKin
from soil_diskin.radiocarbon_utils import AtmC14


def test_constant_atmosphere_single_pool():
    rate = 1 / 1000
    atmosphere = AtmC14(np.array([0., 10., 100.]), np.ones(3), 1.)
    predicted = compartmental_fm(np.array([[-rate]]), np.array([2.]), atmosphere)
    np.testing.assert_allclose(predicted, rate / (rate + LAMBDA_14C), rtol=1e-12)


def test_changing_atmosphere_connected_pools_matches_direct_quadrature():
    operator = np.array([[-.1, .002], [.04, -.005]])
    inputs = np.array([1., .1])
    atmosphere = AtmC14(np.array([0., 20., 60., 2000.]),
                       np.array([1.1, 1.7, 1.05, 1.]), 1.03)
    stock = np.linalg.solve(-operator, inputs).sum()

    def density(age):
        return (expm(operator * age) @ inputs).sum() / stock * np.exp(-LAMBDA_14C * age)

    expected = sum(fm * quad(density, left, right, epsabs=1e-11)[0]
                   for left, right, fm in zip(atmosphere.ages[:-1],
                                               atmosphere.ages[1:], atmosphere.fm[:-1]))
    expected += atmosphere.tail_fm * quad(density, atmosphere.ages[-1], np.inf, epsabs=1e-11)[0]
    np.testing.assert_allclose(compartmental_fm(operator, inputs, atmosphere), expected, rtol=1e-10)


def test_general_powerlaws_match_direct_quadrature_over_atmospheric_intervals():
    atmosphere = AtmC14(np.array([0., 1., 30., 5000.]),
                       np.array([1.1, 1.7, 1.05, .97]), 1.8)
    for beta in [np.exp(-np.euler_gamma), np.exp(-np.euler_gamma)/2]:
        model = GeneralPowerLawDisKin(.1, 2000., alpha=beta)

        def density(age):
            return model.pA(age) * np.exp(-LAMBDA_14C * age)

        expected = sum(fm * quad(density, left, right, epsabs=1e-11)[0]
                       for left, right, fm in zip(atmosphere.ages[:-1],
                                                   atmosphere.ages[1:], atmosphere.fm[:-1]))
        expected += atmosphere.fm[-1] * quad(density, atmosphere.ages[-1], np.inf, epsabs=1e-11)[0]
        np.testing.assert_allclose(general_powerlaw_fm(model, atmosphere), expected, rtol=1e-10)
