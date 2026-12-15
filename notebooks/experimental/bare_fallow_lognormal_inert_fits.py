"""Lognormal plus an inert share, fitted unweighted to every bare-fallow series.

Run: python notebooks/experimental/bare_fallow_lognormal_inert_fits.py  (a few minutes)
Writes results/experimental/bare_fallow_lognormal_inert_fits.csv, with the
column names of bare_fallow_rate_fits.csv so the two can be compared.

Carbon left after t years: C0 * (f * (1 - cdfA(t)) + 1 - f), with cdfA from
LognormalDisKin; four parameters, C0, f, mu and sigma. The fit and its 95%
ranges follow bare_fallow_rate_fits.py: unweighted least squares on stock /
first stock, and every parameter set with SSE <= SSE_min * (1 + F(1, n-4) / (n-4)).
The grid and its re-centring are those of bare_fallow_weighted_fits.py, run
with a constant error equal to the residual scatter of a first pass.

Turnover: the inert share receives no input, so turnover = lognormal turnover / f.
Radiocarbon in 2000: f * Fm(lognormal) + (1 - f) * Fm(inert). The fallow does
not constrain the inert share's age, so only a range is given: from an inert
share without radiocarbon (fm_lo) to one with the radiocarbon of a pool with
a 1,000-year turnover (fm_hi), over all accepted parameter sets; fm itself is
left empty. fm_decaying_part is the lognormal part's own fraction modern.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import load_series  # noqa: E402
from notebooks.experimental.bare_fallow_pool_plus_inert import POOL_TAUS, pool_radiocarbon  # noqa: E402
from notebooks.experimental.bare_fallow_weighted_fits import FRACTIONS, OUTER, derived, search  # noqa: E402
from soil_diskin.continuum_models import LognormalDisKin  # noqa: E402
from soil_diskin.experimental.lognormal import cached_radiocarbon  # noqa: E402
from soil_diskin.radiocarbon_utils import load_atm14c  # noqa: E402

RESULTS = ROOT / 'results/experimental'
OUTPUT = RESULTS / 'bare_fallow_lognormal_inert_fits.csv'
YEAR = 2000
INERT_MIN_TURNOVER = 1000.  # years; youngest pool counted as inert for the radiocarbon range


def fit(series, atmosphere, fm_evaluator, inert_fm_max):
    years, ratio = series['years'], series['stocks'] / series['stocks'][0]
    dof = len(years) - 4
    # First pass for the scatter, second pass with that scatter as a constant error.
    _, first, _, _ = search(years, ratio, np.full(len(years), .01), FRACTIONS, rounds=2)
    scatter = np.sqrt(first.min() * .01**2 / dof)
    pairs, chi2_grid, c0, _ = search(years, ratio, np.full(len(years), scatter), FRACTIONS)
    inside = chi2_grid <= chi2_grid.min() * (1 + f_dist.ppf(.95, 1, dof) / dof)
    best = np.unravel_index(chi2_grid.argmin(), chi2_grid.shape)

    quantities = derived(pairs, FRACTIONS)
    rows_used = np.unique(np.nonzero(inside)[0])
    fm_lognormal = np.full(len(pairs), np.nan)
    for i in np.r_[best[0], rows_used]:
        mu, sigma = quantities['mu'][i, 0], pairs[i, 1]
        try:
            fm_lognormal[i] = fm_evaluator(mu, sigma)
        except ValueError:  # outside the cached grid
            fm_lognormal[i] = LognormalDisKin(mu, sigma, atmosphere).calc_radiocarbon_ratio_ss()[0]
    share = FRACTIONS[None, :]
    fm_dead = share * fm_lognormal[:, None]
    fm_young = fm_dead + (1 - share) * inert_fm_max

    # Grid edges that are search bounds rather than real limits (sigma's floor is a single pool).
    m, s = pairs[:, 0, None] + 0 * share, pairs[:, 1, None] + 0 * share
    open_edge = (np.isclose(m, OUTER['resident_mean'][0]) | np.isclose(m, OUTER['resident_mean'][1])
                 | np.isclose(s, OUTER['sigma'][1]))
    row = dict(name=series['name'], model='lognormal + inert', n=len(years),
               rmse=np.sqrt(chi2_grid.min() * scatter**2 / dof), scale=c0[best])
    open_ends = []
    for key, values in quantities.items():
        accepted = values[inside]
        row |= {key: values[best], key + '_lo': accepted.min(), key + '_hi': accepted.max()}
        edge = open_edge[inside]
        open_ends += [f'{key}_{end}' for end, extreme in [('lo', accepted.argmin()), ('hi', accepted.argmax())]
                      if edge[extreme]]
    row |= dict(fm=np.nan, fm_lo=fm_dead[inside].min(), fm_hi=fm_young[inside].max(),
                fm_decaying_part=fm_lognormal[best[0]], open_ends='; '.join(open_ends))
    return row


def main():
    atmosphere = load_atm14c(str(ROOT / 'data/14C_atm_annot.csv'), reference_year=YEAR)
    fm_evaluator = cached_radiocarbon(atmosphere)
    inert_fm_max = float(np.interp(np.log(INERT_MIN_TURNOVER), np.log(POOL_TAUS), pool_radiocarbon(YEAR)))
    rows = []
    for series in load_series():
        rows.append(fit(series, atmosphere, fm_evaluator, inert_fm_max))
        r = rows[-1]
        print(f"{r['name']:15s} inert {r['inert_share']:.2f} [{r['inert_share_lo']:.2f}, {r['inert_share_hi']:.2f}] "
              f"mu {r['mu']:.2f} [{r['mu_lo']:.2f}, {r['mu_hi']:.2f}] sigma {r['sigma']:.2f} "
              f"[{r['sigma_lo']:.2f}, {r['sigma_hi']:.2f}] T {r['turnover_years']:.1f} "
              f"[{r['turnover_years_lo']:.1f}, {r['turnover_years_hi']:.1f}] fm [{r['fm_lo']:.3f}, {r['fm_hi']:.3f}] "
              f"rmse {r['rmse']:.4f} {r['open_ends']}", flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(f'Saved {OUTPUT}; inert fraction modern ranges from 0 to {inert_fm_max:.3f} '
          f'(a {INERT_MIN_TURNOVER:.0f}-year pool in {YEAR})')


if __name__ == '__main__':
    main()
