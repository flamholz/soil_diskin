"""Item 83 (note 0008): count the exact widths of the fits the bomb-peak fix left alone.

Run from the repository root, one row of note 0008 at a time:

    python -m notebooks.experimental.left_alone_count ROW --results RESULTS --exp-results EXP --out OUT [--n-jobs 22]

ROW is loguniform, sensitivity, jump, genlognormal, gig, fixed_tmin, exp_loguniform, hockey or shared_alpha.
RESULTS is the bulk pipeline's results folder, EXP the experiments' results folder (their saved fits are compared;
nothing here writes to either). Each row writes OUT/<row>.csv, one line per input, and OUT/<row>.json, its counts.

At a fixed turnover each model has one free width that fixes the rest. An exact fit is a zero of Fm(width) - Fm_obs.
Every zero over the widths a fit's bounds allow is found by the census's root finder (powerlaw_twin_roots.all_roots:
a fine mesh, each mesh extremum refined, a root on every monotone piece that straddles the target), on a smooth Fm of
the same model and atmosphere: the fit's own where it uses fixed nodes, else a closed form or fixed Gauss-Legendre nodes
over the atmosphere's steps (never an adaptive quadrature, whose result jumps between nearby widths). A saved fit is
matched to its nearest root; it took a narrower width when it is exact and that root is not the broadest.
"""

import argparse
import json
import os
import warnings
from functools import cache

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize
from scipy.special import exp1, gamma, gammaln, kve

from notebooks.experimental.powerlaw_twin_roots import all_roots, powerlaw_roots
from soil_diskin.calibration import exact_fm, fit_observation, power_law_spec
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.experimental.pipeline_tables import read_output
from soil_diskin.continuum_models import (GeneralPowerLawDisKin, LogUniformDisKin, PowerLawDisKin,
                                          SoftCutoffPowerLawDisKin, WeibullDisKin, expint)
from soil_diskin.parallel import run_parallel
from soil_diskin.powerlaw_calibration import WIDTH_GRID, PowerLawAtmosphere
from soil_diskin.radiocarbon_utils import default_atmosphere

SAME = 1e-6  # two widths within this relative distance are one root
EXACT = 1e-6  # the pipeline's exact_tol for the power law, Weibull and log-uniform; the experiments' own 1e-6
RATIOS = (.5, 1 / 1.5, 1., 1.5, 2.)  # the turnover sensitivity's factors (06a_turnover_sensitivity.py)
SCENARIOS = (('central', 'turnover', ''), ('q05', 'turnover_q05', '_05'), ('q95', 'turnover_q95', '_95'))


# ---------------------------------------------------------------- the counter

OUTER = 8  # steps of the piece between a run's last allowed sample and the allowed set's end


END = 1e-12  # how close (relative) the allowed end is found: well inside it, so that all_roots' solve in log x,
#            whose exp(log(x)) can round a double past x, never lands outside


def allowed_end(scalar, inside, outside):
    """The allowed x nearest `outside` on the segment from an allowed sample `inside` (scalar finite) to `outside`
    (scalar NaN), by bisection to END (relative), and scalar there (its one-sided limit at the end, to END)."""
    value = scalar(inside)
    while True:
        middle = (inside + outside) / 2
        if middle in (inside, outside) or abs(outside - inside) <= END * max(1., abs(inside)):
            return inside, value
        at = scalar(middle)
        if np.isfinite(at):
            inside, value = middle, at
        else:
            outside = middle


def outer_piece(scalar, sample, beyond):
    """The points from an allowed sample (excluded) to the allowed set's end toward `beyond`, a sample outside it:
    OUTER steps, as fine as the mesh or finer, ending on the end itself."""
    end, end_value = allowed_end(scalar, sample, beyond)
    if end == sample:
        return [], []
    xs = list(np.linspace(sample, end, OUTER + 1)[1:-1])
    values = [scalar(x) for x in xs]
    keep = [k for k, v in enumerate(values) if np.isfinite(v)]
    return [xs[k] for k in keep] + [end], [values[k] for k in keep] + [end_value]


def roots_on(scalar, mesh, targets, values=None):
    """Every x on mesh's span with scalar(x) = target, for each target: the census's all_roots on each run of mesh
    points where scalar is finite (a width outside a fit's bounds, or one its Fm cannot resolve, is NaN).

    A run that meets a NaN sample is extended to the allowed set's real end on that side (allowed_end), through a
    piece of OUTER steps, so a root between the last allowed sample and the end counts, and so does a run of one
    sample. An allowed stretch that holds no mesh sample at all is not seen. Two roots closer than SAME (relative)
    are one, and two roots inside one step count only where the mesh's values turn there (all_roots).

    Returns (roots per target, ascending; the number of turns of scalar the mesh shows)."""
    mesh = np.asarray(mesh, dtype=float)
    values = np.array([scalar(x) for x in mesh], dtype=float) if values is None else np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    found, turns = [[] for _ in targets], 0
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False].astype(int)))
    for start, stop in zip(edges[::2], edges[1::2]):
        below, below_values = outer_piece(scalar, mesh[start], mesh[start - 1]) if start > 0 else ([], [])
        above, above_values = outer_piece(scalar, mesh[stop - 1], mesh[stop]) if stop < len(mesh) else ([], [])
        run = np.r_[below[::-1], mesh[start:stop], above]
        run_values = np.r_[below_values[::-1], values[start:stop], above_values]
        if len(run) < 2:
            continue
        roots, n_turns, _ = all_roots(lambda _, v=run_values: v, run, targets, scalar)
        turns += n_turns
        for k, r in enumerate(roots):
            found[k] += r
    out = []
    for r in found:
        r = sorted(r)
        out.append([x for i, x in enumerate(r) if i == 0 or x - r[i - 1] > SAME * max(1., abs(x))])
    return out, turns


def match(roots, width, exact, broadest_is_lowest=False):
    """The saved fit against the roots: n_roots, nearest, broadest, and whether it took a narrower width."""
    roots = np.asarray(roots, dtype=float)
    if not len(roots) or not np.isfinite(width):
        return dict(n_roots=len(roots), roots=' '.join(repr(float(r)) for r in roots), nearest=np.nan,
                    broadest=roots.min() if broadest_is_lowest and len(roots) else roots.max() if len(roots) else np.nan,
                    took_narrower=False, missed_every_root=bool(len(roots)))
    nearest = roots[np.argmin(np.abs(roots - width))]
    broadest = roots.min() if broadest_is_lowest else roots.max()
    on_broadest = abs(nearest - broadest) <= SAME * max(1., abs(broadest))
    return dict(n_roots=len(roots), roots=' '.join(repr(float(r)) for r in roots), nearest=nearest,
                broadest=broadest, took_narrower=bool(exact and len(roots) > 1 and not on_broadest),
                missed_every_root=bool(not exact))


# ---------------------------------------------------------------- smooth Fm

@cache
def atmosphere():
    return default_atmosphere()


@cache
def powerlaw_sum():
    """The power law's Fm as an exact sum over the atmosphere's steps (the census's evaluator)."""
    return PowerLawAtmosphere(atmosphere())


@cache
def rate_integral():
    """The log-rate response I(u) = Laplace(R)(e^u + lambda) on AtmC14.LOG_RATE_GRID, as a cubic spline and its
    antiderivative. I is smooth in u; beyond the grid's top (k = e^70 per year) it is below e^-70 and taken as 0."""
    u, response = atmosphere().log_rate_response()
    spline = CubicSpline(u, response)
    return u[0], u[-1], spline, spline.antiderivative(), response[0]


def _antiderivative(x):
    lo, hi, _, integral, first = rate_integral()
    x = np.asarray(x, dtype=float)
    return np.where(x > hi, integral(hi), np.where(x < lo, integral(lo) + (x - lo) * first,
                                                    integral(np.clip(x, lo, hi))))


_GL16 = np.polynomial.legendre.leggauss(16)


def loguniform_fm(k_min, log_width):
    """Fm of LogUniformDisKin(k_min, log_width): (1/T) times the integral of p(k) I(k + lambda) over its rates, with p
    uniform in u = ln k on [ln k_min, ln k_min + log_width] (AbstractDiskinModel._radiocarbon_ratio_from_rates)."""
    k_min, width = np.broadcast_arrays(np.asarray(k_min, dtype=float), np.asarray(log_width, dtype=float))
    a = np.log(k_min)
    b = a + width
    whole = _antiderivative(b) - _antiderivative(a)
    # A narrow interval: 16 Gauss-Legendre nodes, free of the antiderivative's cancellation.
    lo, hi, spline, _, _ = rate_integral()
    nodes, weights = _GL16
    mid, half = (a + b) / 2, (b - a) / 2
    narrow = half * np.sum(weights * spline(np.clip(mid[..., None] + half[..., None] * nodes, lo, hi)), axis=-1)
    integral = np.where(width < .05, narrow, whole)
    out = k_min * integral / -np.expm1(-width)
    return float(out) if out.ndim == 0 else out


@cache
def age_rule():
    """Fixed Gauss-Legendre nodes over ages and their weights w R(a) exp(-lambda a): Fm = sum(W pA(a)).

    The atmosphere is constant between its knots, so each interval between knots holds a smooth integrand. Below 16
    years the intervals are also cut geometrically from 1e-14 (8 nodes each), where a power law's or a stretched
    exponential's age density changes fastest; beyond, 4 nodes per interval, and geometric intervals to 1e6 years."""
    atm = atmosphere()
    knots = atm.ages[atm.ages > 0]
    edges = np.unique(np.r_[0., np.geomspace(1e-14, 16., 800), knots, np.geomspace(knots[-1], 1e6, 300)])
    left, right = edges[:-1], edges[1:]
    ages, weights = [], []
    for order, chosen in ((8, right <= 16.), (4, right > 16.)):
        nodes, w = np.polynomial.legendre.leggauss(order)
        lo, hi = left[chosen, None], right[chosen, None]
        ages.append(((lo + hi) / 2 + (hi - lo) / 2 * nodes).ravel())
        weights.append(((hi - lo) / 2 * w * atm.R((lo + hi) / 2)).ravel())
    ages, weights = np.concatenate(ages), np.concatenate(weights)
    return ages, weights * np.exp(-LAMBDA_14C * ages)


def rule_fm(model):
    ages, weights = age_rule()
    with np.errstate(all='ignore'):
        return float(weights @ model.pA(ages))


def pipeline_exact_fm(model):
    """The pipeline's own Fm (calibration.exact_fm: adaptive quad over ages)."""
    return exact_fm(model)


# ---------------------------------------------------------------- families: the model at a turnover and a width

def powerlaw_at(turnover, width):
    """PowerLawDisKin with ln(t_max / t_min) = width and the turnover (calibration._timescale_width)."""
    ratio = np.exp(-width)
    t_min = turnover / (np.exp(ratio) * exp1(ratio))
    return PowerLawDisKin(t_min, t_min * np.exp(width), atm=atmosphere())


def powerlaw_allowed(turnover, width):
    """Within power_law_spec's bounds: log10 t_min and log10(t_max - t_min) in [-8, 8]."""
    model = powerlaw_at(turnover, width)
    return -8 <= np.log10(model.t_min) <= 8 and -8 <= np.log10(model.t_max - model.t_min) <= 8


def loguniform_k_min(turnover, log_width):
    """k_min that gives LogUniformDisKin(k_min, log_width) the turnover (calibration.loguniform_spec's starts)."""
    return -np.expm1(-log_width) / (turnover * log_width)


def weibull_at(turnover, alpha):
    return WeibullDisKin(gamma(1 + 1 / alpha) / turnover, alpha, atm=atmosphere())


def fixed_tmin_alpha(turnover, t_min, width):
    """The exponent in (0, 1) that gives GeneralPowerLawDisKin(t_min, t_min e^width, alpha) the turnover, or NaN.

    T = t_min e^r E_alpha(r), r = e^-width, falls strictly with alpha (E_alpha does), so there is one at most."""
    r = np.exp(-width)

    def gap(alpha):
        return t_min * np.exp(r) * expint(alpha, r) - turnover

    lo, hi = 1e-8, 1 - 1e-9  # 03e's lower bound on alpha; GeneralPowerLawDisKin needs alpha < 1
    with np.errstate(all='ignore'):
        a, b = gap(lo), gap(hi)
        if not (np.isfinite(a) and np.isfinite(b) and a > 0 > b):
            return np.nan
        return brentq(gap, lo, hi, xtol=1e-15, rtol=1e-14, maxiter=200)


# ---------------------------------------------------------------- row 1 and 7: log-uniform

def loguniform_roots(turnover, fm, log_width_lo, log_width_hi, k_min_bounds):
    """Every exact log_width of the log-uniform model at this turnover, over a mesh of step 0.002 in ln(log_width)."""
    mesh = np.exp(np.r_[np.arange(np.log(log_width_lo), np.log(log_width_hi), .002), np.log(log_width_hi)])
    k_min = loguniform_k_min(turnover, mesh)
    lo, hi = k_min_bounds
    values = np.where((k_min >= lo) & (k_min <= hi), loguniform_fm(k_min, mesh), np.nan)

    def scalar(width):
        k = loguniform_k_min(turnover, width)
        return loguniform_fm(k, width) if lo <= k <= hi else np.nan

    (roots,), turns = roots_on(scalar, mesh, [fm], values)
    return dict(turns=turns, roots=roots)


# ---------------------------------------------------------------- row 2: the turnover sensitivity

def _sensitivity_objective(params, fm, turnover):
    """06a_turnover_sensitivity.objective_function, for one row, as it is written there."""
    model = PowerLawDisKin(*params)
    predicted = quad(model.radiocarbon_age_integrand, 0, np.inf, limit=1500, epsabs=1e-3)[0]
    return 1 * np.nansum((predicted - fm) ** 2) + 1 * np.nansum((model.T - turnover) ** 2)


def sensitivity_simplex(fm, turnover):
    """06a_turnover_sensitivity.generate_prediction's fit: Nelder-Mead from (0.5, 10000), refit with bounds when it
    ends invalid. Returns the parameters and the simplex's own status (06a uses the result without reading it)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(_sensitivity_objective, [0.5, 10000], args=(fm, turnover), method='Nelder-Mead')
        refit = not PowerLawDisKin(*res.x).params_valid()
        if refit:
            res = minimize(_sensitivity_objective, [0.5, 10000], args=(fm, turnover), method='Nelder-Mead',
                           bounds=[(0, None), (0, None)])
    return res.x, dict(simplex_success=bool(res.success), simplex_nfev=int(res.nfev), simplex_nit=int(res.nit),
                       simplex_message=str(res.message), simplex_objective=float(res.fun), simplex_refit=refit)


def sensitivity_input(turnover, fm, duration):
    """One input of the turnover sensitivity: its simplex fit, every exact width, and the run's exact fit."""
    (t_min, t_max), status = sensitivity_simplex(fm, turnover)
    simplex = PowerLawDisKin(t_min, t_max, atm=atmosphere())
    out = dict(simplex_t_min=t_min, simplex_t_max=t_max, simplex_valid=simplex.params_valid(),
               simplex_fnew=float(simplex.cdfA(duration))) | status
    if simplex.params_valid():
        out |= dict(simplex_width=np.log(t_max / t_min), simplex_T=simplex.T,
                    simplex_fm_error=powerlaw_sum().exact(simplex) - fm,
                    simplex_relative_T_error=simplex.T / turnover - 1)
    found = powerlaw_roots(powerlaw_sum(), 1e-8, 60., turnover, [fm])[0]
    out |= dict(turns=found['n_turns'], roots=found['roots'])
    fit = fit_observation(power_law_spec(), turnover, fm, atm=atmosphere())
    out |= dict(exact_t_min=fit['t_min'], exact_t_max=fit['t_max'], exact_status=fit['calibration_status'],
                exact_fm_error=fit['model_fm'] - fm)
    if np.isfinite(fit['t_min']):
        out['exact_fnew'] = float(PowerLawDisKin(fit['t_min'], fit['t_max']).cdfA(duration))
        out['exact_width'] = np.log(fit['t_max'] / fit['t_min'])
    return out


# ---------------------------------------------------------------- row 3: the Fm jump

def jump_scan(model_at, centre, fm, tol, half_width, smooth_roots=()):
    """The pipeline's own Fm (exact_fm, stepped: adaptive quadrature) along a family on 2,001 widths across `centre`,
    apart from the smooth model's roots.

    Each crossing of the target between two neighbouring widths is narrowed by bisection on exact_fm itself to two
    widths a double apart (or 60 halvings), and its residual is the smaller |exact_fm - target| at the two: a crossing
    whose residual meets `tol` is an exact width of the pipeline's Fm, any other is a jump over the target."""
    widths = np.linspace(centre - half_width, centre + half_width, 2001)

    def error(w):
        try:
            return pipeline_exact_fm(model_at(w)) - fm
        except (ArithmeticError, ValueError):
            return np.nan

    errors = np.array([error(w) for w in widths])
    steps = np.abs(np.diff(errors))
    at, residuals, jumps = [], [], []
    for j in np.flatnonzero(errors[:-1] * errors[1:] < 0):
        a, b, ea, eb = widths[j], widths[j + 1], errors[j], errors[j + 1]
        for _ in range(60):
            m = (a + b) / 2
            if m in (a, b):
                break
            em = error(m)
            if not np.isfinite(em):
                break
            if em == 0:
                a = b = m
                ea = eb = em
                break
            if em * ea < 0:
                b, eb = m, em
            else:
                a, ea = m, em
        at.append((a + b) / 2)
        residuals.append(min(abs(ea), abs(eb)))
        jumps.append(abs(eb - ea))
    valid = [r <= tol for r in residuals]
    lo, hi = widths[0], widths[-1]
    return dict(scan_min_abs_error=np.nanmin(np.abs(errors)), scan_meets_tol=bool(np.nanmin(np.abs(errors)) <= tol),
                scan_crossings=len(at), scan_exact_crossings=int(sum(valid)), scan_jump_crossings=len(at) - sum(valid),
                scan_crossing_widths=' '.join(repr(float(x)) for x in at),
                scan_crossing_residuals=' '.join(repr(float(x)) for x in residuals),
                scan_crossing_jumps=' '.join(repr(float(x)) for x in jumps),
                scan_largest_crossing_residual=float(max(residuals)) if at else np.nan,
                scan_crossing_step=float(max(jumps)) if at else np.nan,
                scan_smooth_roots=int(sum(lo <= r <= hi for r in smooth_roots)),
                scan_largest_step=float(np.nanmax(steps)), scan_step=float(widths[1] - widths[0]),
                scan_lo=float(lo), scan_hi=float(hi))


def jump_powerlaw(turnover, fm, t_min, t_max, status):
    model = PowerLawDisKin(t_min, t_max, atm=atmosphere())
    width = np.log(t_max / t_min)
    out = dict(width=width, smooth_fm_error=powerlaw_sum().exact(model) - fm)
    found = powerlaw_roots(powerlaw_sum(), WIDTH_GRID[0], WIDTH_GRID[-1], turnover, [fm])[0]
    roots = [w for w in found['roots'] if powerlaw_allowed(turnover, w)]
    out['roots'] = roots
    if roots:
        nearest = min(roots, key=lambda w: abs(w - width))
        out |= dict(nearest_root=nearest) | jump_scan(lambda w: powerlaw_at(turnover, w), nearest, fm, EXACT,
                                                       max(.01, 2 * abs(width - nearest)), roots)
    return out


def jump_weibull(turnover, fm, k, alpha, status):
    """A Weibull fit (weibull_spec: log10 k in [-8, 6], alpha in [0.01, 5]); its width is alpha (the smallest is the
    broadest)."""
    model = WeibullDisKin(k, alpha, atm=atmosphere())
    out = dict(width=alpha, smooth_fm_error=rule_fm(model) - fm)
    mesh = np.exp(np.r_[np.arange(np.log(.01), np.log(5.), .002), np.log(5.)])

    def scalar(a):
        m = weibull_at(turnover, a)
        return rule_fm(m) if -8 <= np.log10(m.k) <= 6 else np.nan

    (roots,), turns = roots_on(scalar, mesh, [fm])
    out |= dict(roots=roots, turns=turns)
    if roots:
        nearest = min(roots, key=lambda a: abs(a - alpha))
        out |= dict(nearest_root=nearest) | jump_scan(lambda a: weibull_at(turnover, a), nearest, fm, EXACT,
                                                       max(.01 * nearest, 2 * abs(alpha - nearest)), roots)
    return out


def jump_loguniform(turnover, fm, k_min, log_width, status):
    out = dict(width=log_width, smooth_fm_error=rule_fm(LogUniformDisKin(k_min, log_width, atm=atmosphere())) - fm)
    found = loguniform_roots(turnover, fm, 1e-3, 5000., (1e-10, 1e4))
    out |= found
    roots = found['roots']
    if roots:
        nearest = min(roots, key=lambda w: abs(w - log_width))

        def at(w):
            return LogUniformDisKin(loguniform_k_min(turnover, w), w, atm=atmosphere())

        out |= dict(nearest_root=nearest) | jump_scan(at, nearest, fm, EXACT,
                                                       max(.01 * nearest, 2 * abs(log_width - nearest)), roots)
    return out


def jump_label(kind, t_min, t_max, alpha, fm):
    """The general (hard-cutoff) or soft-cutoff power law's Fm on fixed nodes at a saved fit's parameters."""
    model_class = GeneralPowerLawDisKin if kind == 'general' else SoftCutoffPowerLawDisKin
    return rule_fm(model_class(t_min, t_max, alpha, atm=atmosphere())) - fm


# ---------------------------------------------------------------- row 4: the generalized lognormal scan

@cache
def genlognormal_response():
    from notebooks.experimental.generalized_lognormal_scan import AtmosphericResponse
    from soil_diskin.radiocarbon_utils import load_atm14c
    return AtmosphericResponse(load_atm14c('data/14C_atm_annot.csv'))


def genlognormal_roots(turnover, fms, beta):
    """Every exact scale at this turnover and shape, on 1,281 geometric scales over the scan's range (20 times its
    65), with its own Fm at 192 nodes (generalized_lognormal_scan.fit_site's residual)."""
    from notebooks.experimental.generalized_lognormal_scan import SCALE_GRID
    from soil_diskin.experimental.generalized_lognormal import GeneralizedLognormalDisKin
    response = genlognormal_response()

    def scalar(scale):
        return response.fm(GeneralizedLognormalDisKin.from_turnover(turnover, scale, beta, n=192))

    mesh = np.geomspace(SCALE_GRID[0], SCALE_GRID[-1], 1281)
    roots, turns = roots_on(scalar, mesh, fms)
    return [dict(turns=turns, roots=r) for r in roots]


# ---------------------------------------------------------------- row 5: the soft-cutoff (GIG) power law

@cache
def gig_quadrature():
    """soft_cutoff_powerlaw.main's atmosphere and its RateQuadrature."""
    from notebooks.experimental.soft_cutoff_powerlaw import RateQuadrature
    from soil_diskin import constants
    from soil_diskin.radiocarbon_utils import AtmC14
    table = constants.C14_DATA.sort_values('years_before_2000')
    table = table[table.years_before_2000.ge(0)]
    atm = AtmC14(table.years_before_2000.to_numpy(), table.R_14C.to_numpy(), table.R_14C.iloc[-1])
    return RateQuadrature(atm)


def gig_at(turnover, width, alpha):
    """(beta, epsilon) of GIGPowerLawDisKin with ln(1 / (beta epsilon)) = width and the turnover: at
    z = 2 sqrt(beta epsilon), T = sqrt(beta / epsilon) K_(alpha-1)(z) / K_alpha(z)."""
    half = np.exp(-width / 2)  # z / 2
    ratio = turnover * kve(alpha, 2 * half) / kve(alpha - 1, 2 * half)  # sqrt(beta / epsilon)
    return half * ratio, half / ratio


def gig_roots(turnover, fms, alpha, log10_beta_lo):
    """Every exact width of the GIG power law within its bounds (log10 beta in [log10_beta_lo, 4], log10 epsilon in
    [-12, 0]) and where its quadrature resolves the density, on a mesh of step 0.01 in the width."""
    from soil_diskin.experimental.soft_cutoff import GIGPowerLawDisKin
    quadrature = gig_quadrature()

    def scalar(width):
        beta, epsilon = gig_at(turnover, width, alpha)
        if not (log10_beta_lo <= np.log10(beta) <= 4 and -12 <= np.log10(epsilon) <= 0):
            return np.nan
        try:
            return quadrature.fm(GIGPowerLawDisKin(beta, epsilon, alpha))
        except (ArithmeticError, ValueError):
            return np.nan

    mesh = np.r_[np.arange(-np.log(1e4), 120., .01), 120.]
    with np.errstate(all='ignore'):
        roots, turns = roots_on(scalar, mesh, fms)
    return [dict(turns=turns, roots=r) for r in roots]


# ---------------------------------------------------------------- row 6: the power law with a fixed shortest age

def fixed_tmin_roots(turnover, fm, t_min):
    """Every exact width ln(t_max / t_min) of 03e's fit at this turnover and t_min (t_max in (t_min + 1e-8, 1e8]),
    on a mesh of step 0.01, with Fm on fixed nodes."""
    def scalar(width):
        alpha = fixed_tmin_alpha(turnover, t_min, width)
        if not np.isfinite(alpha):
            return np.nan
        return rule_fm(GeneralPowerLawDisKin(t_min, t_min * np.exp(width), alpha, atm=atmosphere()))

    lo, hi = np.log1p(1e-8 / t_min), np.log(1e8 / t_min)
    mesh = np.r_[lo, np.arange(np.ceil(lo / .01) * .01, hi, .01), hi]
    (roots,), turns = roots_on(scalar, mesh, [fm])
    return dict(turns=turns, roots=roots, alphas=[fixed_tmin_alpha(turnover, t_min, w) for w in roots])


# ---------------------------------------------------------------- row 8: the hockey stick of the log-rate shuffle

@cache
def hockey():
    from notebooks.experimental.bulk_log_rate_shuffle import hockey_evaluator
    return hockey_evaluator()


def hockey_roots(turnover, fms):
    """Every exact shape alpha in [0.08, 1] at this turnover, on 2,301 values (step 0.0004, its own grid's 121
    values at step 0.00767), with its own evaluator (bulk_log_rate_shuffle.fit_hockey_row's predict)."""
    evaluator = hockey()

    def scalar(alpha):
        return evaluator(np.exp(gammaln(1 + 1 / alpha) - np.log(turnover)), alpha, turnover)

    roots, turns = roots_on(scalar, np.linspace(.08, 1., 2301), fms)
    return [dict(turns=turns, roots=r) for r in roots]


# ---------------------------------------------------------------- rows

def parallel(function, calls, args, **options):
    """run_parallel over the row's calls; --limit keeps the first few (a smoke run), and the row's zip of inputs with
    results stops there."""
    calls = list(calls)
    return run_parallel(function, calls[:args.limit] if args.limit else calls, args.n_jobs, **options)


def read(path):
    """A saved table, with the experiments' column names (pipeline_tables.read_output: fm_obs is read as fm, and a
    calibration table's model_fm as modeled_14C, for a table under this repository's results folder)."""
    return read_output(path, low_memory=False)


def fm_column(saved, i, suffix):
    """A calibration table's computed Fm: model_fm, or modeled_14C where read_output renamed it (it renames only the
    pipeline's tables under this repository's results folder)."""
    return saved.at[i, ('model_fm' if 'model_fm' + suffix in saved else 'modeled_14C') + suffix]


def sites(results):
    table = read(os.path.join(results, 'all_sites_14C_turnover.csv'))
    observed = read(os.path.join(results, 'processed_balesdent_2018.csv'))
    assert len(table) == len(observed)
    np.testing.assert_allclose(table[['Latitude', 'Longitude']], observed[['Latitude', 'Longitude']])
    return table.join(observed[['Duration_labeling', 'total_fnew', 'C_data_source', 'site_id']])


def row_loguniform(args):
    """Row 1: the bulk pipeline's log-uniform fits (Figure S8)."""
    table = sites(args.results)
    path = os.path.join(args.results, '03_calibrate_models/loguniform_model_optimization_results.csv')
    saved = read(path)
    assert len(saved) == len(table)
    inputs = [(i, name, suffix, float(table.at[i, column]), float(table.fm[i]))
              for i in table.index for name, column, suffix in SCENARIOS if np.isfinite(table.at[i, column])]
    found = parallel(loguniform_roots, [(t, f, 1e-3, 5000., (1e-10, 1e4)) for _, _, _, t, f in inputs], args)
    rows = []
    for (i, name, suffix, turnover, fm), result in zip(inputs, found):
        status = saved.at[i, 'calibration_status' + suffix]
        width = saved.at[i, 'log_width' + suffix]
        rows.append(dict(row=i, site_id=table.site_id[i], scenario=name, turnover=turnover, fm=fm,
                         saved_k_min=saved.at[i, 'k_min' + suffix], saved_log_width=width, saved_status=status,
                         duration=table.Duration_labeling[i], turns=result['turns'])
                    | match(result['roots'], width, status == 'calibrated'))
    return pd.DataFrame(rows), [path]


def row_exp_loguniform(args):
    """Row 7: the experimental log-uniform fits (03g)."""
    table = sites(args.results)
    path = os.path.join(args.exp_results, '03_calibrate_models/loguniform_rate_model_optimization_results.csv')
    saved = read(path)
    assert len(saved) == len(table)
    inputs = [(i, name, suffix, float(table.at[i, column]), float(table.fm[i]))
              for i in table.index for name, column, suffix in SCENARIOS if np.isfinite(table.at[i, column])]
    lo, hi = np.log(1 + 1e-9), 300 * np.log(10)  # 03g: log10 k_ratio in [log10(1 + 1e-9), 300]
    found = parallel(loguniform_roots, [(t, f, lo, hi, (0., np.inf)) for _, _, _, t, f in inputs], args)
    rows = []
    for (i, name, suffix, turnover, fm), result in zip(inputs, found):
        k_min, k_max = saved.at[i, 'k_min' + suffix], saved.at[i, 'k_max' + suffix]
        errors = [saved.at[i, 'relative_turnover_error' + suffix], saved.at[i, 'relative_14C_error' + suffix]]
        exact = bool(np.all(np.abs(errors) < EXACT))
        width = np.log(k_max / k_min)
        rows.append(dict(row=i, site_id=table.site_id[i], scenario=name, turnover=turnover, fm=fm,
                         saved_k_min=k_min, saved_k_max=k_max, saved_log_width=width, saved_exact=exact,
                         saved_relative_14C_error=errors[1], duration=table.Duration_labeling[i],
                         turns=result['turns']) | match(result['roots'], width, exact))
    return pd.DataFrame(rows), [path]


def row_sensitivity(args):
    """Row 2: the turnover sensitivity (Figure S4)."""
    table = sites(args.results)
    paths = {name: os.path.join(args.results, '06_sensitivity_analysis/powerlaw_turnover_sensitivity_results'
                                + ('' if name == 'central' else '_' + name) + '.csv') for name, _, _ in SCENARIOS}
    saved = {name: read(path) for name, path in paths.items()}
    inputs = []
    for name, column, _ in SCENARIOS:
        assert len(saved[name]) == len(table) and len(saved[name].columns) == len(RATIOS)
        for i in table.index:
            if not np.isfinite(table.at[i, column]):
                continue
            for k, ratio in enumerate(RATIOS):
                inputs.append((i, name, k, ratio, float(table.at[i, column]) * ratio))
    found = parallel(sensitivity_input, [(t, float(table.fm[i]), float(table.Duration_labeling[i]))
                                         for i, _, _, _, t in inputs], args, batch_size=1)
    rows = []
    for (i, name, k, ratio, turnover), result in zip(inputs, found):
        saved_fnew = saved[name].iloc[i, k]
        width = result.get('simplex_width', np.nan)
        rows.append(dict(row=i, site_id=table.site_id[i], scenario=name, ratio=ratio, turnover=turnover,
                         fm=table.fm[i], duration=table.Duration_labeling[i], total_fnew=table.total_fnew[i],
                         soilgrids=table.C_data_source[i] == 'SoilGrids backfill', saved_fnew=saved_fnew,
                         reproduced=bool(abs(saved_fnew - result['simplex_fnew']) <= 1e-9),
                         reproduced_difference=result['simplex_fnew'] - saved_fnew)
                    | {key: value for key, value in result.items() if key != 'roots'}
                    | match(result['roots'], width, True))
    return pd.DataFrame(rows), list(paths.values())


def row_jump(args):
    """Row 3: the jump in the run's computed Fm."""
    table = sites(args.results)
    folder = os.path.join(args.results, '03_calibrate_models')
    tasks, keys, paths = [], [], []
    for model, name, params in (('powerlaw', 'powerlaw_model_optimization_results.csv', ('t_min', 't_max')),
                                ('weibull', 'weibull_model_optimization_results.csv', ('k', 'alpha')),
                                ('loguniform', 'loguniform_model_optimization_results.csv', ('k_min', 'log_width'))):
        paths.append(os.path.join(folder, name))
        saved = read(paths[-1])
        assert len(saved) == len(table)
        for i in table.index:
            for scenario, column, suffix in SCENARIOS:
                status = saved.at[i, 'calibration_status' + suffix]
                if not np.isfinite(table.at[i, column]) or status not in ('calibrated', 'approximate_fit'):
                    continue
                p = [float(saved.at[i, name + suffix]) for name in params]
                tasks.append(('jump_' + model, (float(table.at[i, column]), float(table.fm[i]), *p, status)))
                keys.append(dict(model=model, table=name, row=i, site_id=table.site_id[i], scenario=scenario,
                                 turnover=table.at[i, column], fm=table.fm[i], saved_status=status,
                                 saved_fm_error=fm_column(saved, i, suffix) - table.fm[i],
                                 **{'saved_' + n: v for n, v in zip(params, p)}))
    # The general and soft-cutoff power laws: the label under a smooth Fm.
    for kind, name in (('general', 'general_powerlaw_model_optimization_results.csv'),
                       ('general', 'general_powerlaw_model_optimization_results_alpha_half.csv'),
                       ('general', 'general_powerlaw_model_alpha_sweep.csv'),
                       ('soft', 'soft_cutoff_powerlaw_model_alpha_sweep.csv')):
        paths.append(os.path.join(folder, name))
        saved = read(paths[-1])
        for j in saved.index:
            for scenario, _, suffix in SCENARIOS:
                status = saved.at[j, 'calibration_status' + suffix]
                if status not in ('calibrated', 'approximate_fit'):
                    continue
                alpha = saved.at[j, 'alpha' + suffix] if 'alpha' + suffix in saved else saved.at[j, 'alpha']
                p = (float(saved.at[j, 't_min' + suffix]), float(saved.at[j, 't_max' + suffix]), float(alpha))
                fm = float(saved.at[j, 'fm'])
                tasks.append(('jump_label', (kind, *p, fm)))
                keys.append(dict(model=kind, table=name, row=j, scenario=scenario, alpha=alpha, fm=fm,
                                 saved_status=status, saved_fm_error=fm_column(saved, j, suffix) - fm,
                                 saved_relative_turnover_error=saved.at[j, 'relative_turnover_error' + suffix],
                                 saved_t_min=p[0], saved_t_max=p[1]))
    found = parallel(_apply, tasks, args, batch_size=1)
    rows = []
    for key, result in zip(keys, found):
        if not isinstance(result, dict):
            result = dict(smooth_fm_error=result)
        row = key | {k: v for k, v in result.items() if k != 'roots'}
        if 'roots' in result:
            exact = key['saved_status'] == 'calibrated'
            row |= match(result['roots'], result['width'], exact, broadest_is_lowest=key['model'] == 'weibull')
        rows.append(row)
    frame = pd.DataFrame(rows)
    # A general or soft-cutoff fit's label (tolerance 1e-3, calibration._power_law_spec) under the smooth Fm.
    labelled = frame.model.isin(['general', 'soft'])
    frame['label_flips'] = False
    if labelled.any():  # a smoke run's --limit can stop before the labels
        smooth_exact = (frame.saved_relative_turnover_error.abs() < 1e-3) & (frame.smooth_fm_error.abs() < 1e-3)
        frame.loc[labelled, 'smooth_status'] = np.where(smooth_exact[labelled], 'calibrated', 'approximate_fit')
        frame['label_flips'] = labelled & (frame.smooth_status != frame.saved_status)
    return frame, paths


def _apply(name, arguments):
    """One call of the jump row, by the function's name: a worker imports this module by its name, where the
    function objects of a `python -m` run belong to __main__, which a worker cannot look up (soil_diskin.parallel)."""
    return globals()[name](*arguments)


def row_genlognormal(args):
    """Row 4: the generalized lognormal scan."""
    path = os.path.join(args.exp_results, 'experimental/generalized_lognormal_scan/fits_and_predictions.csv')
    saved = read(path)
    groups = list(saved.groupby(['turnover', 'beta'], sort=False))
    found = parallel(genlognormal_roots, [(t, rows.fm.to_numpy(), b) for (t, b), rows in groups], args)
    rows = []
    for ((turnover, beta), group), results in zip(groups, found):
        for (j, fit), result in zip(group.iterrows(), results):
            rows.append(dict(saved_row=j, site_row=fit.site_row, beta=beta, turnover=turnover, fm=fit.fm,
                             saved_scale=fit.scale, saved_n_roots=fit.n_roots, saved_calibrated=fit.calibrated,
                             duration=fit.Duration_labeling, total_fnew=fit.total_fnew,
                             saved_fnew=fit.predicted_fnew, turns=result['turns'])
                        | match(result['roots'], fit.scale, bool(fit.calibrated)))
    return pd.DataFrame(rows), [path]


def row_gig(args):
    """Row 5: the soft-cutoff (GIG) power law: its own fits and the sweep over 19 exponents."""
    paths = [os.path.join(args.exp_results, 'experimental/soft_cutoff_powerlaw/fits.csv'),
             os.path.join(args.exp_results, 'experimental/soft_cutoff_alpha_sweep_interior/fits_and_predictions.csv')]
    frames = []
    for source, path, lo in (('soft_cutoff_powerlaw', paths[0], -12.), ('soft_cutoff_alpha_sweep', paths[1], -300.)):
        saved = read(path).assign(source=source)
        if 'scenario' not in saved:
            saved['scenario'] = 'central'
        frames.append((saved, lo))
    rows = []
    for saved, lo in frames:
        groups = list(saved.groupby(['turnover', 'alpha'], sort=False))
        found = parallel(gig_roots, [(t, g.fm.to_numpy(), a, lo) for (t, a), g in groups], args)
        for ((turnover, alpha), group), results in zip(groups, found):
            for (j, fit), result in zip(group.iterrows(), results):
                width = -np.log(fit.beta * fit.epsilon)
                rows.append(dict(source=fit.source, saved_row=j, site_row=fit.site_row, scenario=fit.scenario,
                                 alpha=alpha, turnover=turnover, fm=fit.fm, saved_beta=fit.beta,
                                 saved_epsilon=fit.epsilon, saved_width=width, saved_calibrated=fit.calibrated,
                                 saved_at_bound=fit.at_bound, turns=result['turns'])
                            | match(result['roots'], width, bool(fit.calibrated)))
    return pd.DataFrame(rows), paths


def row_fixed_tmin(args):
    """Row 6: the power law with a fixed shortest age (03e), at each of its 10 shortest ages."""
    folder = os.path.join(args.exp_results, '03_calibrate_models')
    paths = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                   if f.startswith('general_powerlaw_model_optimization_results_fixed_tmin_'))
    inputs = []
    for path in paths:
        saved = read(path)
        for j, fit in saved.iterrows():
            inputs.append((path, j, fit))
    found = parallel(fixed_tmin_roots, [(float(f.site_turnover), float(f.site_fm), float(f.t_min))
                                            for _, _, f in inputs], args)
    rows = []
    for (path, j, fit), result in zip(inputs, found):
        exact = bool(abs(fit.relative_turnover_error) < EXACT and abs(fit.relative_14C_error) < EXACT)
        width = np.log(fit.t_max / fit.t_min)
        rows.append(dict(table=os.path.basename(path), row=j, t_min=fit.t_min, turnover=fit.site_turnover,
                         fm=fit.site_fm, saved_t_max=fit.t_max, saved_alpha=fit.alpha, saved_width=width,
                         saved_exact=exact, saved_relative_turnover_error=fit.relative_turnover_error,
                         saved_relative_14C_error=fit.relative_14C_error, turns=result['turns'],
                         root_alphas=' '.join(repr(float(a)) for a in result['alphas']))
                    | match(result['roots'], width, exact))
    return pd.DataFrame(rows), paths


def row_hockey(args):
    """Row 8: the hockey-stick fits of the log-rate shuffle."""
    path = os.path.join(args.exp_results, 'experimental/bulk_log_rate_shuffle_completed/hockey_stick_pair_fits.csv')
    saved = read(path)
    groups = list(saved.groupby('turnover', sort=False))
    found = parallel(hockey_roots, [(t, g.fm.to_numpy()) for t, g in groups], args)
    rows = []
    for (turnover, group), results in zip(groups, found):
        for (j, fit), result in zip(group.iterrows(), results):
            rows.append(dict(saved_row=j, turnover=turnover, fm=fit.fm, saved_alpha=fit.alpha,
                             saved_root_count=fit.root_count, turns=result['turns'])
                        | match(result['roots'], fit.alpha, True, broadest_is_lowest=True))
    return pd.DataFrame(rows), [path]


def row_shared_alpha(args):
    """Row 9: the shared-alpha power law. One t_max per record at the shared alpha; the turnover rises strictly
    with t_max, so it is met at one t_max at most, and the record's Fm only by the two residuals' compromise."""
    path = os.path.join(args.exp_results,
                        '03_calibrate_models/general_powerlaw_model_optimization_results_shared_alpha_fixed_tmin.csv')
    saved = read(path)
    alpha = float(saved.alpha.iloc[0])
    t_max = np.geomspace(saved.t_min.iloc[0] * (1 + 1e-6), 1e8, 2000)
    turnovers = np.array([GeneralPowerLawDisKin(float(saved.t_min.iloc[0]), t, alpha).T for t in t_max])
    frame = saved[['t_min', 't_max', 'alpha', 'turnover', 'fm', 'relative_turnover_error', 'relative_14C_error']].copy()
    frame['exact'] = (frame.relative_turnover_error.abs() < EXACT) & (frame.relative_14C_error.abs() < EXACT)
    frame.attrs['turnover_rises_with_t_max'] = bool(np.all(np.diff(turnovers) > 0))
    return frame, [path]


ROWS = dict(loguniform=row_loguniform, sensitivity=row_sensitivity, jump=row_jump, genlognormal=row_genlognormal,
            gig=row_gig, fixed_tmin=row_fixed_tmin, exp_loguniform=row_exp_loguniform, hockey=row_hockey,
            shared_alpha=row_shared_alpha)


def counts(name, frame):
    """The row's counts: inputs, inputs with two or more exact widths, saved fits that took a narrower width."""
    out = dict(row=name, inputs=len(frame))
    if 'n_roots' in frame:
        out |= dict(with_root=int((frame.n_roots > 0).sum()), two_or_more=int((frame.n_roots > 1).sum()),
                    max_roots=int(frame.n_roots.max()), took_narrower=int(frame.took_narrower.sum()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('row', choices=list(ROWS))
    parser.add_argument('--results', required=True, help="the bulk pipeline's results folder")
    parser.add_argument('--exp-results', required=True, help="the experiments' results folder")
    parser.add_argument('--out', required=True)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--limit', type=int, help='a smoke run: only the first LIMIT parallel calls of the row')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frame, paths = ROWS[args.row](args)
    frame.to_csv(os.path.join(args.out, f'{args.row}.csv'), index=False)
    summary = counts(args.row, frame) | dict(compared=paths) | dict(frame.attrs)
    if args.row == 'jump':
        approximate = frame[frame.saved_status.eq('approximate_fit') & frame.model.isin(['powerlaw', 'weibull',
                                                                                          'loguniform'])]
        summary |= dict(approximate=int(len(approximate)),
                        approximate_with_root=int((approximate.n_roots > 0).sum()),
                        stalled_beside_jump=int((approximate.n_roots.gt(0) & ~approximate.scan_meets_tol.astype(bool)
                                                 & approximate.scan_crossings.gt(0)).sum()),
                        label_flips=int(frame.label_flips.sum()),
                        max_abs_saved_minus_smooth=float((frame.saved_fm_error - frame.smooth_fm_error).abs().max()))
    if args.row == 'sensitivity':
        summary |= dict(reproduced=int(frame.reproduced.sum()),
                        reproduced_bit_for_bit=int((frame.reproduced_difference == 0).sum()),
                        max_abs_reproduced_difference=float(frame.reproduced_difference.abs().max()),
                        max_abs_simplex_fm_error=float(frame.simplex_fm_error.abs().max()),
                        max_abs_fnew_move=float((frame.exact_fnew - frame.saved_fnew).abs().max()))
    if args.row == 'shared_alpha':
        summary |= dict(exact=int(frame.exact.sum()))
    with open(os.path.join(args.out, f'{args.row}.json'), 'w') as handle:
        json.dump(summary, handle, indent=1, default=str)
    print(json.dumps(summary, default=str))
    # The row's own check: every saved fit was read and matched (and the sensitivity reproduced).
    if args.row == 'sensitivity' and summary['reproduced'] < len(frame):
        print(f"!! the simplex reproduced {summary['reproduced']} of {len(frame)} saved predictions")
        raise SystemExit(1)


if __name__ == '__main__':
    main()
