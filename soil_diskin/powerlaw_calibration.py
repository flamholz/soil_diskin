"""Fit the alpha=1 power law to turnover and historical radiocarbon."""

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.optimize import brentq, least_squares
from scipy.special import exp1

from .constants import LAMBDA_14C
from .continuum_models import PowerLawDisKin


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


def fit_observation(atmosphere_evaluator, turnover, fm):
    """Match turnover and Fm, preferring the broadest detected exact solution.

    At each trial width the turnover identity determines t_min. When Fm has
    no root at the target turnover, minimize the two relative errors jointly.
    """
    if not np.isfinite([turnover, fm]).all() or min(turnover, fm) <= 0:
        raise ValueError("positive finite turnover and Fm required")

    def model_at(width, scale=1.):
        ratio = np.exp(-width)
        t_min = turnover * scale / (np.exp(ratio) * exp1(ratio))
        return PowerLawDisKin(t_min, t_min / ratio, atm=atmosphere_evaluator.atmosphere)

    def fm_error(width):
        return atmosphere_evaluator(model_at(width)) - fm

    errors = np.array([fm_error(width) for width in WIDTH_GRID])
    roots = list(WIDTH_GRID[errors == 0])
    for i in np.flatnonzero(errors[1:] * errors[:-1] < 0):
        roots.append(brentq(fm_error, WIDTH_GRID[i], WIDTH_GRID[i+1], xtol=1e-12))
    if roots:
        width = max(roots)
        model = model_at(width)
        success = True
    else:
        def residual(params):
            scale = np.exp(params[0])
            return [scale - 1., atmosphere_evaluator(model_at(params[1], scale)) / fm - 1.]

        starts = np.unique([WIDTH_GRID[np.argmin(np.abs(errors))], .1, 5., 15., 35.])
        fits = [least_squares(residual, [0., start], bounds=([-20., WIDTH_GRID[0]],
                             [20., WIDTH_GRID[-1]]), ftol=1e-13, xtol=1e-13, gtol=1e-13)
                for start in starts]
        fit = min(fits, key=lambda r: (not r.success, r.cost))
        log_scale, width = fit.x
        model = model_at(width, np.exp(log_scale))
        success = fit.success

    fm_pred = atmosphere_evaluator.exact(model)
    quadrature_error = abs(atmosphere_evaluator(model) - fm_pred)
    if not np.isfinite(quadrature_error) or quadrature_error > 1e-9:
        raise ArithmeticError(f"radiocarbon interpolation error {quadrature_error:g}")
    turnover_error, fm_residual = model.T / turnover - 1., fm_pred - fm
    exact = max(abs(turnover_error), abs(fm_residual)) < 1e-10
    return dict(t_min=model.t_min if success else np.nan, t_max=model.t_max if success else np.nan,
                model_turnover_years=model.T, fm_pred=fm_pred,
                turnover_relative_residual=turnover_error, fm_residual=fm_residual,
                objective=turnover_error**2 + (fm_residual / fm)**2,
                calibration_status=("calibrated" if exact else "approximate_fit") if success else "fit_failed",
                at_bound=bool(width <= WIDTH_GRID[0] + 1e-7 or width >= WIDTH_GRID[-1] - 1e-7
                              or (not roots and abs(log_scale) >= 20 - 1e-7)),
                n_roots=len(roots), radiocarbon_quadrature_error=quadrature_error)
