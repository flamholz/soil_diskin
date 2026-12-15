"""Lognormal predictions at scaled turnover and apparent radiocarbon age.

At fixed turnover T, stock-weighted log(k) is Normal(-log(T)-sigma²/2, sigma²).
Convolving the single-rate historical atmospheric response with that normal
gives Fm. The same convolution applied to 1-exp(-exp(x)), at x=log(dt/T),
gives f_new. Select the broadest exact radiocarbon match, including sigma=0.
"""

from functools import lru_cache

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.interpolate import CubicSpline, PPoly, RectBivariateSpline
from scipy.optimize import elementwise

from soil_diskin.experimental.lognormal import C14_MEAN_LIFE, inner_integral
from soil_diskin.experimental.radiocarbon import scaled_fraction_modern


SIGMA = np.linspace(0, 14, 561)


@lru_cache(maxsize=1)
def _response_tables(atmosphere):
    # Extend the log-rate grid beyond the shifted means and normal tails in
    # the interpolation window. Reflection at its outer edges avoids an FFT seam.
    dx = .025
    x = np.arange(-10400, 2401) * dx
    keep = np.abs(x) <= 30
    rates = np.exp(x)
    decay = 1 / C14_MEAN_LIFE
    radio = np.array([k * inner_integral(atmosphere, k + decay) for k in rates])
    new = -np.expm1(-rates)
    signals = np.stack([radio, new])
    transform = rfft(np.concatenate([signals, signals[:, ::-1]], axis=1), axis=1)
    omega = 2 * np.pi * rfftfreq(2 * x.size, dx)
    # Fourier multiplier for normal smoothing and a shift to x-sigma²/2.
    exponent = -.5 * (omega**2 + 1j * omega)
    tables = np.empty((len(SIGMA), 2, keep.sum()))
    for i, sigma in enumerate(SIGMA):
        smoothed = irfft(transform * np.exp(sigma**2 * exponent), axis=1)
        tables[i] = smoothed[:, :x.size][:, keep]
    return tuple(RectBivariateSpline(SIGMA, x[keep], values)
                 for values in tables.transpose(1, 0, 2))


def ln_predictions(data, c_t, c_ar, atmosphere, *, reference_fm=1.):
    """Return (age multiplier, record) f_new, with NaN for unrealizable targets."""
    turnover = c_t * data.turnover_years.to_numpy()
    targets = scaled_fraction_modern(data.fm.to_numpy(), c_ar, reference_fm)
    log_rate = -np.log(turnover)
    log_time = np.log(data.Duration_labeling.to_numpy()) + log_rate
    if (not np.isfinite([log_rate, log_time]).all()
            or np.max(np.abs([log_rate, log_time])) > 30):
        raise ValueError("Turnover or labeling duration outside response table")
    # k/(k+lambda) <= sqrt(k/lambda)/2. Averaging over stock and bounding the
    # atmosphere by its maximum proves there are no roots beyond our last knot.
    max_atm = max(np.max(atmosphere.fm), atmosphere.tail_fm)
    tail_bound = .5 * max_atm * np.sqrt(C14_MEAN_LIFE / turnover) * np.exp(-SIGMA[-1]**2/8)
    if not np.all(np.isfinite(targets) & (targets > tail_bound)):
        raise ValueError("Scaled radiocarbon target needs a wider sigma search")

    fm, fnew = _response_tables(atmosphere)
    centers, inverse = np.unique(log_rate, return_inverse=True)
    curves = CubicSpline(SIGMA, fm(SIGMA, centers)[:, inverse])
    left = np.full_like(targets, np.nan)
    right = left.copy()
    # Splitting at interpolated extrema catches narrow double roots near the
    # bomb-pulse peak. Later intervals overwrite earlier, narrower solutions.
    for j in range(len(log_rate)):
        curve = PPoly.construct_fast(curves.c[:, :, j], SIGMA, extrapolate=False)
        # Solve each scalar derivative separately. Batched PPoly.roots can
        # omit the bomb peak from repeated curves depending on their order.
        extrema = curve.derivative().roots(extrapolate=False)
        edges = np.r_[SIGMA[0], extrema, SIGMA[-1]]
        levels = curve(edges)
        for i, (a, b) in enumerate(zip(levels[:-1], levels[1:])):
            use = (targets[:, j] >= min(a, b)) & (targets[:, j] <= max(a, b))
            left[use, j], right[use, j] = edges[i:i+2]

    out = np.full_like(targets, np.nan)
    scenario, row = np.where(np.isfinite(left))
    if not len(row):
        return out

    def residual(sigma, j, target):
        k = np.clip(np.searchsorted(SIGMA, sigma, side="right") - 1, 0, len(SIGMA) - 2)
        d = sigma - SIGMA[k]
        a, b, c, e = curves.c[:, k, j]
        return ((a*d + b)*d + c)*d + e - target

    cells = (scenario, row)
    roots = elementwise.find_root(residual, (left[cells], right[cells]),
                                  args=(row, targets[cells]),
                                  tolerances={"xatol": 1e-12, "fatol": 1e-14})
    if not np.all(roots.success):
        raise ArithmeticError("Unable to resolve a bracketed lognormal solution")
    predicted = fnew.ev(roots.x, log_time[row])
    if np.min(predicted) < -1e-10 or np.max(predicted) > 1 + 1e-10:
        raise ArithmeticError("Lognormal CDF outside [0, 1]")
    out[cells] = np.clip(predicted, 0, 1)
    return out
