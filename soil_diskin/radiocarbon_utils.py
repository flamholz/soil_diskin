"""Radiocarbon utilities.

Small helper container types for atmospheric 14C data used by the
lognormal/Diskin ports in `notebooks/experimental`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from soil_diskin.constants import LAMBDA_14C

__all__ = ["AtmC14", "load_atm14c", "decayed_atmospheric_peak", "scaled_fraction_modern"]


class AtmC14:
    """Piecewise-constant atmospheric 14C lookup with a constant tail.

    Replicates the behavior of prior Mathematica code. 

    Attributes
    ----------
    ages : np.ndarray
        Ascending non-negative ages (years before 2000).
    fm : np.ndarray
        Corresponding R_14C (fraction modern) values at the knots.
    mean_R : float
        Mean R used for the constant tail beyond the last knot.
    """

    __slots__ = ("ages", "fm", "mean_R")

    def __init__(self, ages: np.ndarray, fm: np.ndarray, mean_R: float):
        self.ages = np.ascontiguousarray(ages, dtype=np.float64)
        self.fm = np.ascontiguousarray(fm, dtype=np.float64)
        self.mean_R = float(mean_R)


def decayed_atmospheric_peak(atmosphere: AtmC14) -> float:
    """Highest fraction modern that a single input year can retain in 2000."""
    # Within each interval the atmosphere is constant and decay decreases with age.
    levels = np.r_[atmosphere.fm[:-1], atmosphere.mean_R]
    return float(np.max(levels * np.exp(-LAMBDA_14C * atmosphere.ages)))


def scaled_fraction_modern(fm, factors, reference_fm=1.):
    """Scale each log-distance ln(reference_fm/Fm) and return (factor, record) targets."""
    fm = np.asarray(fm, dtype=float)
    factors = np.asarray(factors, dtype=float)
    for name, values in (("Fm", fm), ("age multiplier", factors)):
        if values.ndim != 1 or not values.size or not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"Expected a nonempty vector of positive finite {name} values")
    if not np.isscalar(reference_fm) or not np.isfinite(reference_fm) or reference_fm <= 0:
        raise ValueError("Expected a positive finite reference Fm")
    targets = reference_fm * (fm / reference_fm)**factors[:, None]
    targets[factors == 1.] = fm
    if not np.all(np.isfinite(targets) & (targets > 0)):
        raise ValueError("Scaled Fm targets exceed the representable range")
    return targets


def load_atm14c(path: str = "data/14C_atm_annot.csv", reference_year: int = 2000) -> AtmC14:
    """Load atmospheric 14C CSV and return an `AtmC14`.

    This replicates the behavior of the experimental port:
    - read CSV with header
    - take columns 4 (`years_before_2000`) and 5 (`R_14C`)
    - mean_R = mean of R_14C over the LAST 50 000 rows (in original file order)
    - keep only ages >= 0, sorted ascending

    Ages count back from `reference_year` (the sampling year), 2000 by default;
    a later year must lie within the record.
    """
    df = pd.read_csv(path)
    # years_before_2000, shifted so that age zero is the reference year
    raw_age = df.iloc[:, 3].to_numpy(dtype=np.float64) + (reference_year - 2000)
    raw_fm = df.iloc[:, 4].to_numpy(dtype=np.float64)   # R_14C
    # Unclear why the limit of 50k rows is here. 
    # TODO: Discuss with Yinon and document the rationale if we keep it.
    mean_R = float(raw_fm[-50_000:].mean())
    perm = np.argsort(raw_age)
    a = raw_age[perm]
    f = raw_fm[perm]
    mask = a >= 0.0
    return AtmC14(a[mask], f[mask], mean_R)
