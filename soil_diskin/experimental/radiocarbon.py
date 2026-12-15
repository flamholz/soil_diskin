"""Radiocarbon helpers used only by experiments (Yinon's additions to radiocarbon_utils).

See docs/decisions/0001-organize-experimental-and-merge-main.md.
"""
import numpy as np

from soil_diskin.constants import LAMBDA_14C
from soil_diskin.radiocarbon_utils import AtmC14

__all__ = ["decayed_atmospheric_peak", "scaled_fraction_modern"]


def decayed_atmospheric_peak(atmosphere: AtmC14) -> float:
    """Highest fraction modern that a single input year can retain in 2000."""
    # Within each interval the atmosphere is constant and decay decreases with age.
    levels = np.r_[atmosphere.fm[:-1], atmosphere.tail_fm]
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
