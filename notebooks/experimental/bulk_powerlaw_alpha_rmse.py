"""Score the generalized power law on all bulk Balesdent observations.

From the repository root, run .venv/bin/python notebooks/experimental/bulk_powerlaw_alpha_rmse.py
The site fits use 03c's turnover/Fm residuals, radiocarbon grid, and time bounds.
Observed F_new enters only the RMSE and the final selection of a shared exponent.
The low-alpha sensitivity lowers only the t_min floor from 1e-8 to 1e-80 years.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.optimize.elementwise import find_root
from scipy.special import exp1

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from soil_diskin.continuum_models import expint  # noqa: E402

from soil_diskin.calibration import FAST_AGES, POWER_LAW_STARTS  # noqa: E402
from soil_diskin.constants import INTERP_R_14C, LAMBDA_14C  # noqa: E402
from soil_diskin.exact_width import exact_roots, pick  # noqa: E402

# Script 03c's settings when this experiment was written; Avi's refactor moved
# them into soil_diskin.calibration, so they are restated here.
DATA_PATH = "results/all_sites_14C_turnover.csv"
LOWER_BOUNDS = np.array([-8.0, -8.0])
UPPER_BOUNDS = np.array([8.0, 8.0])
DEFAULT_INITIAL_GUESSES = POWER_LAW_STARTS
AGES = FAST_AGES
half_widths = np.diff(AGES) / 2
FM_WEIGHTS = (np.r_[0., half_widths] + np.r_[half_widths, 0.]) * INTERP_R_14C(AGES) * np.exp(-LAMBDA_14C * AGES)
OUTPUT = ROOT / "results/experimental/generalized_powerlaw_alpha_sweep/bulk.csv"


def exponential_integral(alpha, x):
    """E_alpha(x), extending the model's real-order formula through alpha=1."""
    if alpha == 1:
        return exp1(x)
    if alpha > 1:
        return (np.exp(-x) - x * exponential_integral(alpha - 1, x)) / (alpha - 1)
    return expint(alpha, x)


def predict_fm(alpha, t_min, t_max, turnover):
    survival = np.exp(-AGES / t_max[..., None] - alpha * np.log1p(AGES / t_min[..., None]))
    return np.sum(survival * FM_WEIGHTS, axis=-1) / turnover


def fit_records(alpha, turnover, fm, *, lower_bounds=LOWER_BOUNDS):
    """Solve at the measured turnover first, then jointly fit infeasible targets.

    At fixed turnover, width = ln(t_max/t_min) sets both timescales. Scan all
    feasible widths for roots and choose the broadest in case of a tie, also
    when the two lie inside one step of the scan (soil_diskin.exact_width). A
    bomb peak can also produce a narrow root. F_new never chooses between roots.
    """
    lower, upper = 10. ** np.asarray(lower_bounds), 10. ** UPPER_BOUNDS

    def times(width, target):
        ratio = np.exp(-width)
        t_min = target / (np.exp(ratio) * exponential_integral(alpha, ratio))
        return t_min, t_min * np.expm1(width)

    def fm_error(width, target, measured):
        t_min, gap = times(width, target)
        return predict_fm(alpha, t_min, t_min + gap, target) - measured

    def upper_limit(width, target):
        t_min, gap = times(width, target)
        return max(lower[0] / t_min, gap / upper[1]) - 1

    # The data's turnover times are well inside the physical time bounds.
    # t_min decreases and t_max-t_min increases as width increases.
    max_width = np.log1p(upper[1] / lower[0]) + .01
    start = np.array([brentq(lambda w: times(w, t)[1] - lower[1], 0., 1.) for t in turnover])
    stop = np.array([brentq(upper_limit, lo, max_width, args=(t,)) for lo, t in zip(start, turnover)])
    widths = np.linspace(start, stop, 81)
    errors = np.array([fm_error(w, turnover, fm) for w in widths])
    crossings = errors[:-1] * errors[1:] <= 0
    root_count = crossings.sum(axis=0)
    exact = root_count > 0
    t_min = np.empty_like(turnover)
    gap = np.empty_like(turnover)
    if exact.any():
        cols = np.flatnonzero(exact)
        rows = len(crossings) - 1 - np.argmax(crossings[::-1, exact], axis=0)
        roots = find_root(fm_error, (widths[rows, cols], widths[rows + 1, cols]),
                          args=(turnover[cols], fm[cols]), tolerances={"xatol": 1e-12, "fatol": 1e-13})
        if not roots.success.all():
            raise RuntimeError("Bracketed turnover/radiocarbon fit failed")
        t_min[cols], gap[cols] = times(roots.x, turnover[cols])

    for i in np.flatnonzero(~exact):
        target, measured = turnover[i], fm[i]

        def residual(params):
            short, diff = 10. ** params
            long = short + diff
            ratio = short / long
            modeled = short * np.exp(ratio) * exponential_integral(alpha, ratio)
            return [modeled / target - 1, predict_fm(alpha, short, long, modeled) / measured - 1]

        best_width = widths[np.argmin(np.abs(errors[:, i])), i]
        initial = np.clip(np.log10(times(best_width, target)), lower_bounds,
                          UPPER_BOUNDS)
        starts = [initial, (np.log10(target), -8.), *DEFAULT_INITIAL_GUESSES]
        fits = [least_squares(residual, x, bounds=(lower_bounds, UPPER_BOUNDS),
                              ftol=1e-12, gtol=1e-12, xtol=1e-12, max_nfev=150) for x in starts]
        best = min(fits, key=lambda fit: fit.cost)
        if not best.success:
            raise RuntimeError(f"Calibration failed at alpha={alpha}, turnover={target}")
        t_min[i], gap[i] = 10. ** best.x

    # The broadest exact width of each record, also of two inside one step; the scan's or the fallback's own
    # value is kept when it lies on that root (pick), so a record without such a pair is fitted as before.
    for i in range(len(turnover)):
        found = exact_roots(lambda w: float(fm_error(w, turnover[i], fm[i])), widths[:, i], errors[:, i],
                            tol=1e-6 * fm[i])  # the relative misfit below which a fit is exact here
        width = np.log1p(gap[i] / t_min[i])
        if exact[i]:
            own = (width, True, 0.)
        else:
            short, diff = t_min[i], gap[i]
            ratio = short / (short + diff)
            modeled = short * np.exp(ratio) * exponential_integral(alpha, ratio)
            misfit = max(abs(modeled / turnover[i] - 1), abs(predict_fm(alpha, short, short + diff, modeled) / fm[i] - 1))
            own = (width, misfit < 1e-6, misfit)
        if pick(found, [own]) is None:
            t_min[i], gap[i] = times(found[-1].x, turnover[i])
        root_count[i] = max(root_count[i], len(found))

    return t_min, gap, root_count


def score(alpha, *, records, lower_bounds=LOWER_BOUNDS):
    inputs, inverse = np.unique(records[:, :2], axis=0, return_inverse=True)
    t_min, gap, roots = fit_records(alpha, *inputs.T, lower_bounds=lower_bounds)
    t_min, gap, roots = t_min[inverse], gap[inverse], roots[inverse]
    t_max = t_min + gap
    turnover, fm, duration, observed = records.T
    ratio = t_min / t_max
    normalization = exponential_integral(alpha, ratio)
    modeled_turnover = t_min * np.exp(ratio) * normalization
    modeled_fm = predict_fm(alpha, t_min, t_max, modeled_turnover)
    # Integral of the resident age distribution up to the labeling duration.
    predicted = 1 - (1 + duration / t_min) ** (1 - alpha) * (
        exponential_integral(alpha, (t_min + duration) / t_max) / normalization)
    if not np.all((predicted >= 0) & (predicted <= 1)):
        raise ValueError(f"Invalid F_new prediction at alpha={alpha}")

    errors = np.maximum(abs(modeled_turnover / turnover - 1), abs(modeled_fm / fm - 1))
    log_times = np.log10(np.column_stack((t_min, gap)))
    on_bound = np.any(np.minimum(log_times - lower_bounds,
                                 UPPER_BOUNDS - log_times) < 1e-5, axis=1)
    return dict(alpha=alpha, rmse=np.sqrt(np.mean((predicted - observed)**2)), n=len(predicted),
                min_t_min_years=t_min.min(),
                n_exact=np.count_nonzero(errors < 1e-6), n_at_bound=on_bound.sum(),
                n_multiple_roots=np.sum(roots > 1), max_relative_calibration_error=errors.max())


def main(workers, output):
    data = read_output(DATA_PATH)
    observations = read_output(ROOT / "results/processed_balesdent_2018.csv")
    alignment = ["Latitude", "Longitude", "Ctotal_0-100estim"]
    np.testing.assert_allclose(data[alignment], observations[alignment])
    records = np.column_stack((data[["turnover", "fm"]], observations[["Duration_labeling", "total_fnew"]]))
    if not np.isfinite(records).all():
        raise ValueError("Every record needs finite calibration and evaluation data")
    evaluate = partial(score, records=records)
    alphas = np.round(np.arange(.05, 1.301, .025), 3)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(evaluate, alphas))
    best = np.argmin([row["rmse"] for row in rows])
    if 0 < best < len(rows) - 1:
        fit = minimize_scalar(lambda a: evaluate(a)["rmse"], method="bounded",
                              bounds=(alphas[best - 1], alphas[best + 1]), options={"xatol": 1e-8})
        rows.append(evaluate(fit.x))
    result = pd.DataFrame(rows).sort_values("alpha")
    # Change only the short-time floor across the low-alpha region of interest.
    relaxed_bounds = (-80., LOWER_BOUNDS[1])
    for i, row in result.loc[result.alpha.le(.30)].iterrows():
        relaxed = evaluate(row.alpha, lower_bounds=relaxed_bounds)
        for key in ("rmse", "n_exact", "min_t_min_years"):
            result.loc[i, f"{key}_relaxed_floor"] = relaxed[key]
    result["n_exact_relaxed_floor"] = result.n_exact_relaxed_floor.astype("Int64")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.loc[result.rmse.idxmin()].to_string())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(**vars(parser.parse_args()))
