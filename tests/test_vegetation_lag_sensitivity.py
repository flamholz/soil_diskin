import numpy as np
import pytest

from notebooks.experimental.vegetation_lag_sensitivity import (
    equivalent_soil_time,
    exponential_lag_cdf,
)


@pytest.mark.parametrize("soil_rate", [0.02, 1 / 9, 0.5])
def test_exponential_lag_matches_sum_of_exponentials(soil_rate):
    duration = np.array([0., 0.001, 4., 9., 83., 4000.])
    lag_rate = 1 / 9
    cdf = lambda time: -np.expm1(-soil_rate * time)

    if soil_rate == lag_rate:
        expected = 1 - np.exp(-soil_rate * duration) * (1 + soil_rate * duration)
    else:
        expected = 1 - (
            lag_rate * np.exp(-soil_rate * duration)
            - soil_rate * np.exp(-lag_rate * duration)
        ) / (lag_rate - soil_rate)

    actual = exponential_lag_cdf(cdf, duration, 9.)
    np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=2e-10)
    assert actual[0] == 0


def test_zero_lag_preserves_soil_cdf():
    duration = np.array([0., 4., 9., 83.])
    rates = np.array([0.1, 0.02, 1 / 9, 0.5])
    cdf = lambda time: -np.expm1(-rates * time)

    np.testing.assert_array_equal(exponential_lag_cdf(cdf, duration, 0.), cdf(duration))


def test_equivalent_time_matches_analytic_exponential_inverse():
    duration = np.array([0., 4., 9., 30.])
    rates = np.array([0.1, 0.02, 1 / 9, 0.5])
    cdf = lambda time: -np.expm1(-rates * time)
    delayed = exponential_lag_cdf(cdf, duration, 9.)

    actual = equivalent_soil_time(cdf, duration, delayed)
    expected = -np.log1p(-delayed) / rates
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
    assert np.all((0 <= actual) & (actual <= duration))
    np.testing.assert_allclose(cdf(actual), delayed, atol=1e-12, rtol=1e-12)
