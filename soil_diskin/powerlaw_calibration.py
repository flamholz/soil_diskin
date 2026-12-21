"""Fit the alpha=1 power law to turnover and historical radiocarbon."""

import hashlib
import os
import pickle

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.optimize import least_squares
from scipy.special import exp1

from .constants import LAMBDA_14C
from .continuum_models import PowerLawDisKin
from .exact_width import exact_roots, pick


class PowerLawAtmosphere:
    """Integrate the resident age density against Figure 4B's stepwise atmosphere."""

    def __init__(self, atmosphere):
        ages, fm = atmosphere.ages, atmosphere.fm
        if (ages.ndim != 1 or not len(ages) or fm.shape != ages.shape
                or not np.isfinite(ages).all() or ages[0] != 0 or np.any(np.diff(ages) <= 0)
                or not np.isfinite(fm).all() or np.any(fm < 0)
                or not np.isfinite(atmosphere.tail_fm) or atmosphere.tail_fm < 0):
            raise ValueError("atmosphere needs increasing ages from zero and finite nonnegative Fm")
        self.atmosphere = atmosphere
        self.ages = ages
        # The final interval extends to infinity at tail_fm, as in inner_integral.
        self.levels = np.r_[fm[:-1], atmosphere.tail_fm]
        jumps = np.diff(self.levels, prepend=0.)
        changed = jumps != 0
        self.jump_ages, self.jumps = ages[changed], jumps[changed]

        # Fm is a sum of atmosphere jumps times smooth, decay-weighted age tails.
        # Evaluate that tail at 16 Chebyshev nodes per age octave during fitting.
        # Folding the interpolation weights into the jumps preserves annual forcing.
        angles = np.arange(16) * np.pi / 15
        nodes = (1 + np.cos(angles)) / 2
        weights = (-1.) ** np.arange(16)
        weights[[0, -1]] *= .5
        basis = BarycentricInterpolator(nodes, np.eye(16), wi=weights)
        fit_ages, fit_jumps = [ages[:1]], [jumps[:1]]
        nonzero = (ages > 0) & changed
        log_ages, changes = np.log2(ages[nonzero]), jumps[nonzero]
        octaves = np.floor(log_ages).astype(int)
        for octave in np.unique(octaves):
            selected = octaves == octave
            if selected.sum() <= len(nodes):
                fit_ages.append(np.exp2(log_ages[selected]))
                fit_jumps.append(changes[selected])
            else:
                fit_ages.append(np.exp2(octave + nodes))
                fit_jumps.append(np.sum(changes[selected, None] * basis(log_ages[selected] - octave),
                                        axis=0))
        self.fit_ages, self.fit_jumps = np.concatenate(fit_ages), np.concatenate(fit_jumps)

    def at_age(self, age):
        return self.levels[np.searchsorted(self.ages, age, side="right") - 1]

    @staticmethod
    def _decayed_tail(model, ages):
        """Integral of p_A(a) exp(-lambda*a) from each supplied age to infinity."""
        rate = 1 / model.t_max + LAMBDA_14C
        x = model.t_min / model.t_max
        z0 = model.t_min * rate
        z = z0 + rate * ages
        if z0 < 500:
            return np.exp(LAMBDA_14C * model.t_min) * exp1(z) / model.e1_term
        # Scaled E1 asymptotic avoids overflow for very large t_min.
        inv = 1 / z
        scaled_e1 = inv * (1 - inv * (1 - inv * (2 - inv * (6 - inv * (24 - 120 * inv)))))
        return np.exp(-x - rate * ages) * scaled_e1 / model.e1_term

    def __call__(self, model):
        return float(np.sum(self.fit_jumps * self._decayed_tail(model, self.fit_ages)))

    def exact(self, model):
        """Evaluate directly at every atmospheric change for the final fit check."""
        return float(np.sum(self.jumps * self._decayed_tail(model, self.jump_ages)))


# Width is ln(t_max/t_min). Resolve the bomb-pulse peak at small widths and
# allow a long slow tail. Both endpoints preserve finite, strictly ordered times.
WIDTH_GRID = np.r_[1e-8, np.arange(.25, 32., .25), np.geomspace(32., 600., 24)]

# Past this width t_max = t_min e^w nears float overflow (at w ~ 705 for T ~ 10^4 years), while
# E1(e^-w) = w - gamma + e^-w - ... is w - gamma to double precision (e^-w < 1e-304).
WIDE = 700.

# An exact fit: relative turnover error and absolute Fm error both below this. exact_roots keeps a width only
# where its Fm error meets it.
EXACT_TOL = 1e-10


class WidePowerLaw(PowerLawDisKin):
    """The alpha = 1 power law of t_min and width w = ln(t_max / t_min), at any width.

    Up to WIDE it is PowerLawDisKin(t_min, t_min / e^-w), number for number. Past WIDE it works from w, not from
    t_max, which nears or passes float overflow: E1(t_min / t_max) is w - gamma, so T = t_min (w - gamma); the
    radiocarbon decay rate 1/t_max + lambda is lambda, as PowerLawAtmosphere computes it; and the age CDF,
    1 - E1((t_min + a) / t_max) / E1(t_min / t_max), is ln(1 + a / t_min) / (w - gamma), the two E1 differenced
    in closed form (the terms dropped are below e^-w (1 + a / t_min) < 1e-290 at the ages and widths used).
    t_max = t_min e^w and the mean age A = t_max e^-r / E1(r) - t_min (r = e^-w, so e^-r = 1) are taken from
    their logarithms: each is the float it is where a float holds it, inf (np.exp's overflow) where none does, and
    log10_t_max and log10_A keep the value either way. 1/t_max < 1e-305 then leaves the radiocarbon decay rate at
    lambda to the bit, so the radiocarbon and the age CDF are those of t_max = inf.
    """

    def __init__(self, t_min, width, atm=None):
        self.width = width
        if width <= WIDE:
            super().__init__(t_min, t_min / np.exp(-width), atm=atm)
            self.log10_t_max, self.log10_A = np.log10(self.t_max), np.log10(self.A)
            return
        super(PowerLawDisKin, self).__init__(atm=atm)
        self.t_min, self.I = t_min, None
        self.e1_term = width - np.euler_gamma
        self.T = t_min * self.e1_term
        log_t_max = np.log(t_min) + width
        log_age = log_t_max - np.log(self.e1_term)  # t_min is below e^-w of A: it drops out of the log
        with np.errstate(over='ignore'):
            self.t_max, self.A = np.exp(log_t_max), np.exp(log_age) - t_min
        self.log10_t_max, self.log10_A = log_t_max / np.log(10), log_age / np.log(10)

    def cdfA(self, a):
        if self.width <= WIDE:
            return super().cdfA(a)
        return np.log1p(np.asarray(a, dtype=float) / self.t_min) / self.e1_term


def fit_observation(atmosphere_evaluator, turnover, fm, width_grid=WIDTH_GRID):
    """Match turnover and Fm, taking the broadest exact width (soil_diskin.exact_width).

    At each trial width the turnover identity determines t_min. When Fm has
    no root at the target turnover, minimize the two relative errors jointly.
    `width_grid` holds the trial widths, its ends the widths allowed.
    """
    return fit_model(atmosphere_evaluator, turnover, fm, width_grid)[0]


def fit_model(atmosphere_evaluator, turnover, fm, width_grid=WIDTH_GRID):
    """fit_observation's result and the WidePowerLaw it describes, which widths past WIDE need."""
    if not np.isfinite([turnover, fm]).all() or min(turnover, fm) <= 0:
        raise ValueError("positive finite turnover and Fm required")

    def model_at(width, scale=1.):
        if width <= WIDE:
            ratio = np.exp(-width)
            t_min = turnover * scale / (np.exp(ratio) * exp1(ratio))
        else:
            t_min = turnover * scale / (width - np.euler_gamma)
        return WidePowerLaw(t_min, width, atm=atmosphere_evaluator.atmosphere)

    def fm_error(width):
        return atmosphere_evaluator(model_at(width)) - fm

    errors = np.array([fm_error(width) for width in width_grid])
    roots = exact_roots(fm_error, width_grid, errors, tol=EXACT_TOL)
    widest = width_grid[-1]
    log_scale, width, success, path = 0., np.nan, True, 'root'
    if not roots or not (np.any(errors == 0) or np.any(errors[1:] * errors[:-1] < 0)):
        # No exact width, or no sign change on the grid: least squares, for an approximate fit, or to the one exact width of a pair
        # inside one grid step that it reaches, kept when that is the broadest (pick).
        def residual(params):
            scale = np.exp(params[0])
            return [scale - 1., atmosphere_evaluator(model_at(params[1], scale)) / fm - 1.]

        # Bounded by the widest trial width up to WIDE (600 on both grids, as before widths past it): the least
        # squares' path depends on its bounds, and where two exact widths share one grid step near the peak of Fm,
        # on which one it reaches. The starts are clipped to the bounds: the grid's nearest width lies past them
        # when the target is below every width's Fm (Fm 1e-32 at T = 10).
        widest = width_grid[width_grid <= WIDE][-1]
        starts = np.unique(np.clip([width_grid[np.argmin(np.abs(errors))], .1, 5., 15., 35.], width_grid[0], widest))
        fits = [least_squares(residual, [0., start], bounds=([-20., width_grid[0]],
                             [20., widest]), ftol=1e-13, xtol=1e-13, gtol=1e-13)
                for start in starts]
        fit = min(fits, key=lambda r: (not r.success, r.cost))
        log_scale, width = fit.x
        model = model_at(width, np.exp(log_scale))
        success, path = fit.success, 'fallback'
        exact = success and max(abs(model.T / turnover - 1.), abs(atmosphere_evaluator.exact(model) - fm)) < EXACT_TOL
        if roots and pick(roots, [(width, exact, fit.cost)]) is None:
            width = np.nan
    if np.isnan(width):  # the broadest exact width
        log_scale, width, success, path, widest = 0., roots[-1].x, True, 'root', width_grid[-1]
        model = model_at(width)

    fm_pred = atmosphere_evaluator.exact(model)
    quadrature_error = abs(atmosphere_evaluator(model) - fm_pred)
    if not np.isfinite(quadrature_error) or quadrature_error > 1e-9:
        raise ArithmeticError(f"radiocarbon interpolation error {quadrature_error:g}")
    turnover_error, fm_residual = model.T / turnover - 1., fm_pred - fm
    exact = max(abs(turnover_error), abs(fm_residual)) < EXACT_TOL
    if os.environ.get('EXACT_WIDTH_LOG'):
        log_fit('powerlaw', atmosphere_evaluator.atmosphere, dict(
            grid_lo=width_grid[0], grid_hi=width_grid[-1], n_grid=len(width_grid), turnover=turnover, fm=fm,
            path=path, current_width=width, current_log_scale=log_scale,
            current_exact=bool(success and exact)))
    return dict(t_min=model.t_min if success else np.nan, t_max=model.t_max if success else np.nan,
                model_turnover_years=model.T, fm_pred=fm_pred,
                turnover_relative_residual=turnover_error, fm_residual=fm_residual,
                objective=turnover_error**2 + (fm_residual / fm)**2,
                calibration_status=("calibrated" if exact else "approximate_fit") if success else "fit_failed",
                at_bound=bool(width <= width_grid[0] + 1e-7 or width >= widest - 1e-7
                              or (not roots and abs(log_scale) >= 20 - 1e-7)),
                n_roots=len(roots), radiocarbon_quadrature_error=quadrature_error), model


# ---------------------------------------------------------------- the fit log (item 67)

def log_fit(model, atmosphere, fields):
    """Append one fit to EXACT_WIDTH_LOG/<model>_<pid>.csv, with its atmosphere saved once beside it as atm_<key>.pkl.

    notebooks/experimental/powerlaw_twin_roots.py reads these logs and finds every exact width of each fit on its
    own, to check that the fit took the broadest. Values are written with repr, so the census reads them exactly.
    """
    folder = os.environ['EXACT_WIDTH_LOG']
    key = hashlib.sha256(np.r_[atmosphere.ages, atmosphere.fm, atmosphere.tail_fm].tobytes()).hexdigest()[:16]
    path = os.path.join(folder, f'atm_{key}.pkl')
    if not os.path.exists(path):
        with open(f'{path}.{os.getpid()}', 'wb') as handle:
            pickle.dump(atmosphere, handle)
        os.replace(f'{path}.{os.getpid()}', path)
    path = os.path.join(folder, f'{model}_{os.getpid()}.csv')
    new = not os.path.exists(path)
    values = [key] + [repr(float(v)) if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool)
                      else str(v) for v in fields.values()]
    with open(path, 'a') as handle:
        if new:
            handle.write(','.join(['atm', *fields]) + '\n')
        handle.write(','.join(values) + '\n')
