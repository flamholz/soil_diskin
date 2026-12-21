"""Profile the shared generalized power-law exponent on Figure 4B's sampled layers.

Run from the repository root with
    python -m notebooks.experimental.depth_powerlaw_alpha_rmse

At each alpha, infer local timescales from central turnover and radiocarbon.
Retain the broadest radiocarbon root, also of two inside one grid step
(soil_diskin.exact_width), or minimize the two relative calibration errors
when no root exists, following the alpha=1 depth analysis.
Score each eligible Balesdent interval once at its actual labeling duration.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BarycentricInterpolator
from scipy.optimize import least_squares, minimize_scalar
from scipy.optimize.elementwise import find_root
from scipy.special import exp1, gamma, gammaincc

from notebooks.depth_resolved_powerlaw import ATMOSPHERE, LAYERS, PREDICTIONS
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.exact_width import exact_roots, pick
from soil_diskin.powerlaw_calibration import PowerLawAtmosphere, WIDTH_GRID
from soil_diskin.radiocarbon_utils import load_atm14c
from soil_diskin.experimental.pipeline_tables import read_output

OUTPUT = Path("results/experimental/generalized_powerlaw_alpha_sweep/depth.csv")


def scaled_expint(alpha, z):
    """exp(z) E_alpha(z), including the exponential-integral limit at alpha=1."""
    # Beyond 500 the direct product overflows. The relative remainder of this
    # expansion is below 1e-12 over the displayed exponent range.
    q = np.minimum(z, 500.)
    if alpha == 1.:
        normal = np.exp(q) * exp1(q)
    else:
        base = alpha if alpha < 1 else alpha - 1
        normal = np.exp(q + (base - 1) * np.log(q)) * gammaincc(1-base, q) * gamma(1-base)
        if alpha > 1:
            normal = (1 - q * normal) / base
    if np.any(z > 500.):
        inv = 1 / np.maximum(z, 500.)
        series = np.ones_like(inv)
        for k in reversed(range(5)):
            series = 1 - (alpha + k) * inv * series
        return np.where(z > 500., inv * series, normal)
    return normal


def fit_alpha(alpha, layers, atmosphere, *, return_fits=False):
    """Return metrics and predictions, or an index-aligned table of site parameters and predictions."""
    tau, target, duration, observation = layers[["turnover", "fm", "Duration_labeling", "fnew_obs"]].to_numpy().T

    def parameters(width, turnover):
        ratio = np.exp(-width)
        short = turnover / scaled_expint(alpha, ratio)
        return short, short / ratio

    def tail(ages, short, long, turnover, decay):
        elapsed = short + ages
        rate = 1 / long + decay
        return (np.exp(-rate * ages - alpha * np.log1p(ages / short))
                * elapsed * scaled_expint(alpha, rate * elapsed) / turnover)

    def fm(width, turnover):
        short, long = parameters(width, turnover)
        tails = tail(atmosphere.fit_ages, short[..., None], long[..., None],
                     turnover[..., None], LAMBDA_14C)
        return np.sum(tails * atmosphere.fit_jumps, axis=-1)

    # Find all crossings on the same width grid as the alpha=1 layer fit. The
    # calibration targets alone choose the broad root in the bomb-pulse region.
    # At fixed width the timescales scale linearly with turnover. Interpolate
    # this smooth curve in log turnover to bracket roots on all layer records.
    # Refine close sign tests and each selected root with the direct integral.
    log_tau = np.log(tau)
    angles = (np.arange(48) + .5) * np.pi / 48
    tau_nodes = (log_tau.min() + log_tau.max())/2 + np.ptp(log_tau)/2 * np.cos(angles)
    basis = BarycentricInterpolator(tau_nodes, np.eye(48),
                                    wi=(-1.)**np.arange(48) * np.sin(angles))
    sampled = np.stack([fm(w, np.exp(tau_nodes)) for w in WIDTH_GRID])
    errors = np.einsum("wi,si->ws", sampled, basis(log_tau)) - target
    near_w, near_i = np.nonzero(np.abs(errors) < 1e-8)
    errors[near_w, near_i] = fm(WIDTH_GRID[near_w], tau[near_i]) - target[near_i]
    crossing = errors[:-1] * errors[1:] <= 0
    has_root = np.any(crossing, axis=0)
    last = len(crossing) - 1 - np.argmax(crossing[::-1], axis=0)
    lower = WIDTH_GRID[last[has_root]]
    upper = WIDTH_GRID[last[has_root]+1]
    exact = find_root(lambda width, tau_i, target_i: fm(width, tau_i) - target_i,
                      (lower, upper), args=(tau[has_root], target[has_root]),
                      tolerances={"xatol": 2e-12, "xrtol": 1e-13,
                                  "fatol": 1e-14, "frtol": 0.})
    if not np.all(exact.success):
        raise ArithmeticError(f"Failed to refine a radiocarbon root at alpha={alpha}")
    widths = np.zeros_like(tau)
    widths[has_root] = exact.x
    turnovers = tau.copy()
    misfits = np.zeros_like(tau)

    for i in np.flatnonzero(~has_root):
        def residual(params):
            scale = np.exp(params[0])
            modeled = fm(params[1], np.asarray(scale * tau[i]))
            return [scale - 1, modeled / target[i] - 1]

        starts = np.unique([WIDTH_GRID[np.argmin(np.abs(errors[:, i]))], .1, 5., 15., 35.])
        fits = [least_squares(residual, [0., start], bounds=([-20., WIDTH_GRID[0]],
                              [20., WIDTH_GRID[-1]]), ftol=1e-12, xtol=1e-12, gtol=1e-12)
                for start in starts]
        solution = min(fits, key=lambda result: (not result.success, result.cost))
        if not solution.success:
            raise ArithmeticError(f"Calibration failed at alpha={alpha}, layer index={i}")
        widths[i] = solution.x[1]
        turnovers[i] = tau[i] * np.exp(solution.x[0])
        misfits[i] = np.max(np.abs(solution.fun))

    # The broadest exact width of each layer, also of two inside one grid step; the scan's or the fallback's own
    # value is kept when it lies on that root (pick), so a layer without such a pair is fitted as before.
    rootless = np.zeros(len(tau), dtype=bool)
    for i in range(len(tau)):
        found = exact_roots(lambda width: float(fm(np.asarray(width), np.asarray(tau[i]))) - target[i],
                            WIDTH_GRID, errors[:, i], tol=1e-6 * target[i])  # exact: relative misfit < 1e-6
        if pick(found, [(widths[i], misfits[i] < 1e-6, misfits[i])]) is None:
            widths[i], turnovers[i] = found[-1].x, tau[i]
        rootless[i] = not found

    short, long = parameters(widths, turnovers)
    prediction = 1 - tail(duration, short, long, turnovers, 0.)
    if not np.isfinite(prediction).all() or np.any((prediction < -1e-10) | (prediction > 1+1e-10)):
        raise ArithmeticError(f"Invalid layer predictions at alpha={alpha}")
    modeled_turnover = short * scaled_expint(alpha, short / long)
    modeled_fm = fm(widths, modeled_turnover)
    relative_error = np.maximum(np.abs(modeled_turnover / tau - 1), np.abs(modeled_fm / target - 1))
    metrics = dict(alpha=alpha, rmse=np.sqrt(np.mean((prediction-observation)**2)),
                   n=len(layers), approximate_fits=int(np.sum(rootless)),
                   n_exact=int(np.count_nonzero(relative_error < 1e-6)))
    if return_fits:
        return metrics, pd.DataFrame({"t_min": short, "t_max": long, "predicted_fnew": prediction},
                                     index=layers.index)
    return metrics, prediction


def main():
    data = read_output(LAYERS)
    columns = ["turnover", "fm", "Duration_labeling", "fnew_obs"]
    layers = data.loc[np.isfinite(data[columns]).all(axis=1) & (data.turnover > 0)
                      & (data.fm > 0) & (data.Duration_labeling >= 0), columns]
    atmosphere = PowerLawAtmosphere(load_atm14c(ATMOSPHERE))
    baseline = read_output(PREDICTIONS)
    baseline = baseline.loc[np.isfinite(baseline[["predicted_fnew", "fnew_obs"]]).all(axis=1)]
    if not layers.index.equals(baseline.index):
        raise ValueError("Scored intervals differ from the saved alpha=1 cohort.")

    scores = []

    @lru_cache(maxsize=None)
    def score(alpha):
        row, prediction = fit_alpha(alpha, layers, atmosphere)
        if alpha == 1:
            np.testing.assert_allclose(prediction, baseline.predicted_fnew, atol=1e-9, rtol=0.)
        scores.append(row)
        print(f"alpha={alpha:.7f} rmse={row['rmse']:.9f} n={row['n']} "
              f"approximate={row['approximate_fits']} n_exact={row['n_exact']}", flush=True)
        return row["rmse"]

    grid = np.arange(1, 27) / 20
    rmse = np.array([score(a) for a in grid])
    for i in np.flatnonzero((rmse[1:-1] < rmse[:-2]) & (rmse[1:-1] < rmse[2:])) + 1:
        minimize_scalar(score, method="bounded", bounds=(grid[i-1], grid[i+1]),
                        options={"xatol": 1e-7})
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(scores).sort_values("alpha").to_csv(OUTPUT, index=False)


if __name__ == "__main__":
    main()
