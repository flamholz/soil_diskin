"""Why the Rothamsted site calibration misses the fallow: one distribution, three averages.

Run: python notebooks/experimental/rothamsted_calibration_diagnosis.py
Writes figures/experimental/rothamsted_calibration_diagnosis.{png,svg} and prints the numbers.

Turnover, radiocarbon and the fallow decline are all averages over the same
steady-state distribution of the stock over turnover times tau = 1/k:
  turnover T          1 / (stock-averaged k), dominated by the fastest carbon
  fraction modern     stock average of H(tau), the 1999 radiocarbon of a pool
                      with turnover tau (k * inner_integral(atmosphere, k + lambda))
  left after t years  stock average of exp(-t / tau)
Compared here: the lognormal calibrated to T = 24 years and fraction modern
0.977 (rothamsted_site_calibration.py, central values), the lognormal fitted
to the fallow (bare_fallow_rate_fits.py), and two discrete pools fitted to the
fallow alone with the slow pool's turnover set to match fraction modern 0.977.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_rate_fits import GRID, INK, MUTED, save  # noqa: E402
from notebooks.experimental.rothamsted_site_calibration import atmosphere_at, fallow_data  # noqa: E402
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE, inner_integral  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

RESULTS = ROOT / 'results/experimental'
FM_SITE = .977
TAU = np.geomspace(1e-4, 1e7, 3000)  # turnover times, years; wide, because T is set by the fast tail
COLORS = {'site': '#257de0', 'fallow': '#0f4a96', 'pools': '#f47230'}


def main():
    atmosphere = atmosphere_at(1999)
    radiocarbon = np.array([1 / tau * inner_integral(atmosphere, 1 / tau + 1 / C14_MEAN_LIFE) for tau in TAU])
    data = fallow_data()

    fits = read_output(RESULTS / 'bare_fallow_rate_fits.csv').set_index(['name', 'model'])
    site = read_output(RESULTS / 'rothamsted_site_calibration_summary.csv')
    site = site[(site.scenario == 'coal-corrected') & (site.model == 'lognormal')].set_index('parameter').central
    # Resident ln tau of a lognormal input-rate distribution is Normal(sigma^2 - mu, sigma).
    lognormals = {'site': (site['mu'], site['sigma']),
                  'fallow': tuple(fits.loc[('Rothamsted', 'lognormal'), ['mu', 'sigma']])}

    # Two pools fitted to the fallow; the slow pool barely decays in 64 years, so radiocarbon sets it.
    t, y = data.years.to_numpy(float), data.remaining.to_numpy()

    def two_pools(tau_slow):
        fit = least_squares(lambda p: y - p[0] * (p[1] * np.exp(-t / p[2]) + (1 - p[1]) * np.exp(-t / tau_slow)),
                            [1, .6, 15], bounds=([.5, 0, .5], [1.5, 1, 1e3]))
        _, fast_share, tau_fast = fit.x
        fm = np.interp(np.log(tau_fast), np.log(TAU), radiocarbon) * fast_share \
            + np.interp(np.log(tau_slow), np.log(TAU), radiocarbon) * (1 - fast_share)
        return fast_share, tau_fast, fm

    tau_slow = brentq(lambda s: two_pools(s)[2] - FM_SITE, 300, 2e4)
    fast_share, tau_fast, _ = two_pools(tau_slow)

    summaries = {}
    for name, (mu, sigma) in lognormals.items():
        weights = norm.pdf(np.log(TAU), sigma**2 - mu, sigma)
        weights /= weights.sum()
        summaries[name] = dict(weights=weights, cdf=np.cumsum(weights))
    pools = dict(tau=np.array([tau_fast, tau_slow]), share=np.array([fast_share, 1 - fast_share]))

    print(f'two pools: {fast_share:.2f} of the stock at {tau_fast:.1f} yr, {1 - fast_share:.2f} at {tau_slow:.0f} yr')
    for name, s in summaries.items():
        w = s['weights']
        print(f"{name:7s} lognormal: T = {1 / np.sum(w / TAU):5.1f} yr, fraction modern = {np.sum(w * radiocarbon):.3f}, "
              f"left after 49 yr = {np.sum(w * np.exp(-49 / TAU)):.2f}, share with tau < 100 yr = {w[TAU < 100].sum():.2f}, "
              f"100-1000 yr = {w[(TAU >= 100) & (TAU < 1000)].sum():.2f}, > 1000 yr = {w[TAU >= 1000].sum():.2f}")
    print(f"two pools: T = {1 / np.sum(pools['share'] / pools['tau']):5.1f} yr, fraction modern = {FM_SITE}, "
          f"left after 49 yr = {np.sum(pools['share'] * np.exp(-49 / pools['tau'])):.2f}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, layout='constrained')
    labels = {'site': f'lognormal from site T and radiocarbon (μ {lognormals["site"][0]:.2f}, σ {lognormals["site"][1]:.2f})',
              'fallow': f'lognormal fitted to the fallow (μ {lognormals["fallow"][0]:.2f}, σ {lognormals["fallow"][1]:.2f})'}
    for name, s in summaries.items():
        left.plot(TAU, s['cdf'], color=COLORS[name], linewidth=2, label=labels[name],
                  linestyle='-' if name == 'site' else '--')
    steps = np.r_[0, np.cumsum(pools['share'])]
    left.step(np.r_[TAU[0], pools['tau'], TAU[-1]], np.r_[steps, 1], where='post', color=COLORS['pools'],
              linewidth=2, label=f'two pools fitted to the fallow ({fast_share:.0%} at {tau_fast:.0f} yr, '
                                 f'{1 - fast_share:.0%} at {tau_slow:,.0f} yr)')
    lost = 1 - data.remaining[data.years >= 41].mean()
    left.axhline(lost, color=MUTED, linewidth=.9, linestyle=':')
    left.annotate(f'share lost from the fallow by 1999-2023 ({lost:.0%})', (.15, lost), xytext=(0, 4),
                  textcoords='offset points', fontsize=8.5, color=MUTED)
    left.set(ylim=(0, 1.02), ylabel='share of the 1959 stock with turnover time below τ')
    left.set_title('How the stock is spread over turnover times', loc='left', fontsize=10.5, color=INK)
    left.legend(loc='upper left', fontsize=8, frameon=False)

    right.plot(TAU, radiocarbon, color=INK, linewidth=2)
    right.annotate('fraction modern in 1999\nof a pool with turnover τ', (TAU[np.argmax(radiocarbon)], radiocarbon.max()),
                   xytext=(12, 4), textcoords='offset points', fontsize=8.5, color=INK)
    remaining = np.exp(-64 / TAU)
    right.plot(TAU, remaining, color=MUTED, linewidth=2, linestyle='--')
    right.annotate('share of that pool still there\nafter 64 years of fallow', (50, np.exp(-64 / 50)),
                   xytext=(-8, 0), textcoords='offset points', ha='right', va='center', fontsize=8.5, color=MUTED)
    right.axhline(FM_SITE, color=COLORS['pools'], linewidth=.9, linestyle=':')
    right.annotate(f'Park Grass, coal-corrected: {FM_SITE}', (.15, FM_SITE), xytext=(0, 4),
                   textcoords='offset points', fontsize=8.5, color=COLORS['pools'])
    right.set(ylim=(0, 1.3), ylabel='value for a single pool')
    right.set_title('What each observation weighs', loc='left', fontsize=10.5, color=INK)
    for ax in (left, right):
        ax.set_xscale('log')
        ax.set_xlim(.1, 1e5)
        ax.set_xlabel('turnover time τ = 1/k (years)', fontsize=9.5)
        ax.grid(color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, ROOT / 'figures/experimental/rothamsted_calibration_diagnosis')


if __name__ == '__main__':
    main()
