"""Invert scaled turnover and apparent ¹⁴C age for the historical α=1 FL model."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq
from scipy.optimize.elementwise import find_root
from scipy.special import exp1

from soil_diskin.constants import LAMBDA_14C
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere, WIDTH_GRID
from soil_diskin.experimental.radiocarbon import scaled_fraction_modern


_atmosphere = lru_cache(maxsize=1)(PowerLawAtmosphere)
V_MIN = np.log1p(WIDTH_GRID[0])  # ordered timescales, as in fit_observation


def _parameters(width, turnover):
    """Use width = ln(t_max/t_min), keeping even unrepresentably large t_max in log space."""
    ratio = np.exp(-width)
    e1 = np.where(width > 50, width - np.euler_gamma, exp1(ratio))
    short = turnover / (np.exp(ratio) * e1)
    return ratio, e1, short


def _fm(v, log_turnover, atmosphere):
    """Historical Fm at v=ln(1+width), via the calibration's annual-atmosphere quadrature."""
    v, log_turnover = np.broadcast_arrays(v, log_turnover)
    result = np.empty(v.size)
    # Limit working memory for the atmosphere's integration nodes.
    for start in range(0, result.size, 1024):
        batch = slice(start, start + 1024)
        ratio, e1, short = _parameters(np.expm1(v.flat[batch]), np.exp(log_turnover.flat[batch]))
        rate = ratio / short + LAMBDA_14C
        z = (atmosphere.fit_ages + short[:, None]) * rate[:, None]
        # exp(lambda*t_min) is well within floating point range for this study.
        result[batch] = np.exp(LAMBDA_14C * short) / e1 * np.sum(
            exp1(z) * atmosphere.fit_jumps, axis=1)
    return result.reshape(v.shape)


@lru_cache(maxsize=128)
def _surface(atmosphere, tile, v_max):
    """A smooth interpolant accelerates inversion; each accepted root is checked with _fm."""
    log_turnover = np.linspace(tile, tile + 1, 17)
    v = np.linspace(V_MIN, v_max, int(50 * v_max) + 1)
    values = _fm(v[None, :], log_turnover[:, None], atmosphere)
    return RectBivariateSpline(log_turnover, v, values, kx=5, ky=5, s=0)


def _broad_roots(log_t, targets, atmosphere, tile, v_max):
    """Bracket all resolvable extrema, including the bomb peak, then choose the broadest root."""
    surface = _surface(atmosphere, tile, v_max)
    v = np.linspace(V_MIN, v_max, int(15 * v_max) + 1)
    slopes = surface.ev(log_t[:, None], v, dy=1)
    rows, bins = np.nonzero(np.signbit(slopes[:, 1:]) != np.signbit(slopes[:, :-1]))
    turns = [[] for _ in log_t]
    if rows.size:
        extrema = find_root(lambda z, t: surface.ev(t, z, dy=1), (v[bins], v[bins + 1]),
                            args=(log_t[rows],), tolerances={"xatol": 1e-12})
        if not extrema.success.all():
            raise ArithmeticError("Could not bracket an FL radiocarbon extremum")
        for row, value in zip(rows, extrema.x, strict=True):
            turns[row].append(value)

    # Evaluate the actual Fm at every boundary, so attainable targets are independent
    # of the width mesh. On overlapping branches later (broader) intervals win.
    endpoints = [np.array([V_MIN, *values, v_max]) for values in turns]
    repeated_t = np.repeat(log_t, [len(vv) for vv in endpoints])
    fm = _fm(np.concatenate(endpoints), repeated_t, atmosphere)
    lower = np.full_like(targets, np.nan)
    upper = lower.copy()
    offset = 0
    for i, vv in enumerate(endpoints):
        levels = fm[offset:offset + len(vv)]
        offset += len(vv)
        if levels[-1] >= targets[:, i].min():
            raise ArithmeticError("FL radiocarbon tail does not span the requested apparent ages")
        for j in range(len(vv) - 1):
            lo, hi = sorted(levels[j:j + 2])
            match = (targets[:, i] >= lo) & (targets[:, i] <= hi)
            lower[match, i], upper[match, i] = vv[j:j + 2]

    a, i = np.nonzero(np.isfinite(lower))
    roots = np.full_like(targets, np.nan)
    if not a.size:
        return roots
    wanted, t, left, right = targets[a, i], log_t[i], lower[a, i], upper[a, i]
    inv = find_root(lambda z, t, f: surface.ev(t, z) - f, (left, right), args=(t, wanted),
                    tolerances={"xatol": 1e-13, "fatol": 1e-14})
    fitted = inv.x.copy()
    error = _fm(fitted, t, atmosphere) - wanted
    # Rare targets extremely near an extremum may straddle spline error. Refine
    # directly whenever a root could move perceptibly or its Fm residual is material.
    slope = surface.ev(t, fitted, dy=1)
    refine = (~inv.success | ~np.isfinite(error) |
              (np.abs(error) > np.minimum(2e-10, 2e-8 * np.abs(slope))))
    for j in np.flatnonzero(refine):
        fitted[j] = brentq(lambda z: _fm(z, t[j], atmosphere).item() - wanted[j],
                           left[j], right[j], xtol=1e-13)
    roots[a, i] = fitted
    return roots


def fl_predictions(data, c_t, c_ar, atmosphere, *, reference_fm=1.):
    """Return exact-target f_new[age factor, record], with NaN for unattainable targets.

    T_i' = c_t*T_i. Scale apparent ages relative to reference_fm.
    Width can exceed 600 when strongly scaled ages
    require an extremely broad tail. Labeling durations stay unscaled.
    """
    t, fm, durations = data[["turnover_years", "fm", "Duration_labeling"]].to_numpy().T
    if (not np.isfinite(c_t) or c_t <= 0 or not np.isfinite([t, durations]).all()
            or np.any(t <= 0) or np.any(durations < 0)):
        raise ValueError("Finite positive turnover and scale factor and nonnegative durations required")
    log_t = np.log(t * c_t)
    targets = scaled_fraction_modern(fm, c_ar, reference_fm)
    # Keep the last width on the decaying tail, well past the smallest target.
    v_max = max(7, int(np.ceil(np.log1p(100 / targets.min()))))
    quadrature = _atmosphere(atmosphere)
    widths = np.full_like(targets, np.nan)
    tiles = np.floor(log_t).astype(int)
    for tile in np.unique(tiles):
        select = tiles == tile
        roots = _broad_roots(log_t[select], targets[:, select], quadrature, tile, v_max)
        widths[:, select] = np.expm1(roots)
    ratio, e1, short = _parameters(widths, c_t * t)
    # For very broad widths both E1 arguments are tiny. Their difference is
    # ln(1+duration/t_min) even when exp(-width) underflows.
    prediction = np.where(widths > 60, np.log1p(durations / short) / e1,
                          1 - exp1(ratio * (1 + durations / short)) / e1)
    if np.any((prediction < -1e-12) | (prediction > 1 + 1e-12)):
        raise ArithmeticError("FL new-carbon fraction is outside [0, 1]")
    return prediction
