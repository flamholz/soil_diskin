"""The one search for exact widths: every power-law and lognormal fit takes the broadest (item 67, note 0006).

At a fixed turnover one shape value s fixes the whole model: the power law's width w = ln(t_max / t_min), or the
lognormal's sigma. An exact fit is a zero of error(s) = Fm(s) - Fm_target. Near the bomb peak Fm turns over in s,
so a target can be met at two widths, often inside one step of a fitter's grid, where no sign change shows it.
exact_roots finds every zero over a grid's span, and every fit keeps the broadest (pick).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar

__all__ = ['Root', 'SIGMA_GRID', 'exact_roots', 'pick', 'within']

# Trial lognormal sigmas: step 0.05 where two exact sigmas occur (both lie below 3.1 in 1.9 million fits), then
# geometric to the widest bound any fit uses (sigma 20). Each fit searches the part its bounds allow (within).
SIGMA_GRID = np.r_[.01, np.arange(.05, 5., .05), np.geomspace(5., 20., 15)]


class Root(NamedTuple):
    """An exact width x, and the interval [lo, hi] that holds it and no other root exact_roots found."""
    x: float
    lo: float
    hi: float


def exact_roots(error, grid, errors=None, xtol=1e-12, *, tol):
    """Every zero of error over [grid[0], grid[-1]] that the grid resolves, ascending.

    A zero is a width where |error| <= tol, the caller's own tolerance for an exact fit. A sign change is not a zero
    by itself: error may jump across zero between nearby widths (the exact Fm's adaptive quadrature changes its
    subdivision there, by about 7e-4), and Brent's method then ends at the jump; such a width is no root.
    Each step whose ends differ in sign holds one root. A step can also hold two, where the error turns toward
    zero and back without changing sign: at each grid point whose error is no farther from zero than its
    neighbours' and of the same sign (outside a flat run), the extremum over its two steps is refined (bounded
    Brent), and if it crosses zero, a root is bracketed on each side of it. A grid point whose error is exactly zero
    is a root, and it has no sign to compare: each step beside it is searched for a turn (bounded Brent toward the
    sign of the step's far end), and a turn past zero brackets one more root between it and that end. Each root's
    [lo, hi] ends at the turn that separates it from its twin, so pick cannot keep a twin's value as the other root;
    two neighbouring grid points that are both roots part at the turn between them, or midway along a run of zeros.
    `errors` are error(grid), when the caller has them already.
    """
    grid = np.asarray(grid, dtype=float)
    errors = np.array([error(x) for x in grid], dtype=float) if errors is None else np.asarray(errors, dtype=float)
    n = len(grid)
    roots = []
    for i in np.flatnonzero(errors == 0):
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n - 1)]
        for far in (i - 1, i + 1):  # the steps beside a zero: a twin there changes no sign at the step's ends
            if not 0 <= far < n:
                continue
            if errors[far] == 0:  # the neighbour is a root too: the two meet at the turn between them
                split = _between(error, grid[i], grid[far])
                lo, hi = (lo, split) if far > i else (split, hi)
                continue
            s = np.sign(errors[far])
            a, b = sorted((grid[i], grid[far]))
            turn = minimize_scalar(lambda x: s * error(x), bounds=(a, b), method='bounded',
                                   options=dict(xatol=1e-12 * max(1., abs(b))))
            if turn.fun < 0 and abs(turn.x - grid[i]) > 1e-9 * max(1., abs(grid[i])):  # past zero: one more root
                if far > i:
                    roots.append(Root(brentq(error, turn.x, grid[far], xtol=xtol), turn.x, grid[far]))
                    hi = turn.x
                else:
                    roots.append(Root(brentq(error, grid[far], turn.x, xtol=xtol), grid[far], turn.x))
                    lo = turn.x
        roots.append(Root(grid[i], lo, hi))
    for i in np.flatnonzero(errors[1:] * errors[:-1] < 0):
        roots.append(Root(brentq(error, grid[i], grid[i + 1], xtol=xtol), grid[i], grid[i + 1]))
    # Discrete extrema toward zero: |error| no larger than at either neighbour, with no change of sign among them.
    sign = np.sign(errors)
    padded = np.r_[np.inf, np.abs(errors), np.inf]
    same = np.r_[True, sign[1:] == sign[:-1]] & np.r_[sign[1:] == sign[:-1], True]
    # A run of three or more equal errors is flat (Fm saturated, as for power-law widths past ~1e18): no root lies in
    # it, so none of its points is searched. Two equal errors can be the two sides of a turn and are kept.
    flat = np.r_[False, errors[1:] == errors[:-1]] & np.r_[errors[1:] == errors[:-1], False]
    flat = flat | np.r_[flat[1:], False] | np.r_[False, flat[:-1]]
    turns = np.flatnonzero(same & (sign != 0) & ~flat & (padded[1:-1] <= padded[:-2]) & (padded[1:-1] <= padded[2:]))
    for i in turns:
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n - 1)]
        s = sign[i]
        turn = minimize_scalar(lambda x: s * error(x), bounds=(lo, hi), method='bounded',
                               options=dict(xatol=1e-12 * max(1., abs(hi))))
        if turn.fun < 0:  # the extremum lies across zero: a root between it and each end
            roots += [Root(brentq(error, lo, turn.x, xtol=xtol), lo, turn.x),
                      Root(brentq(error, turn.x, hi, xtol=xtol), turn.x, hi)]
    # Only a width that meets the caller's tolerance is exact: Brent's method ends at a jump across zero as well.
    roots = [r for r in roots if abs(error(r.x)) <= tol]
    roots.sort()
    # Neighbouring grid points that tie as extrema search overlapping steps: keep each root once.
    return [r for k, r in enumerate(roots) if k == 0 or r.x - roots[k - 1].x > 1e-9 * max(1., abs(r.x))]


def _between(error, a, b):
    """Where two neighbouring grid roots a and b part: the turn of the error between them (bounded Brent toward
    the sign it has midway), or the midpoint when it is zero there too (a run of zeros). The same for (a, b) and
    (b, a), so the two roots' intervals meet."""
    a, b = sorted((a, b))
    s = np.sign(error((a + b) / 2))
    if s == 0:
        return (a + b) / 2
    turn = minimize_scalar(lambda x: -s * error(x), bounds=(a, b), method='bounded',
                           options=dict(xatol=1e-12 * max(1., abs(b))))
    return float(turn.x)


def pick(roots, candidates):
    """Which of a fitter's own results to keep: its index, or None to take the broadest root, roots[-1].

    `candidates` holds one (width, exact, rank) per result of the fitter's own search (its starts, its fallback);
    rank is the fitter's own order of its results (its objective, or its order before item 67), lowest first. With
    a root, a result is kept only when it is exact and lies on the broadest root's piece (its width at least
    roots[-1].lo): it is then the fitter's own value of that root (several starts there differ by round-off), and
    the lowest rank among such results wins. Without a root no exact width exists to choose, and the lowest rank
    wins (an approximate fit); None when there are no candidates.
    """
    if roots:
        on = [k for k, (width, exact, _) in enumerate(candidates) if exact and width >= roots[-1].lo]
    else:
        on = list(range(len(candidates)))
    return min(on, key=lambda k: candidates[k][2]) if on else None


def within(grid, valid, tol=1e-12):
    """The grid's points where valid(s) holds, with the edge of that interval between grid points found by bisection.

    For a fit whose bounds limit the shape at a given turnover (an interval of s): the search then covers that
    interval to its ends. Empty when no grid point is valid.
    """
    grid = np.asarray(grid, dtype=float)
    ok = np.array([valid(s) for s in grid])
    if not ok.any():
        return grid[:0]
    first, last = np.flatnonzero(ok)[[0, -1]]
    points = list(grid[first:last + 1])
    for inside, outside in ((first, first - 1), (last, last + 1)):
        if 0 <= outside < len(grid):
            a, b = grid[inside], grid[outside]
            while abs(b - a) > tol * max(1., abs(a)):
                middle = (a + b) / 2
                a, b = (middle, b) if valid(middle) else (a, middle)
            points.append(a)
    return np.unique(points)
