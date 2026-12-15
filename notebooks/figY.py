"""Figure Y: model parameters fit to the real data and to the permutation null.

Three figures with the same layout: the lognormal (figY.png: mu vs. sigma), the
power law with alpha = 1 (figY_powerlaw.png: t_min vs. t_max, log-log), and the
two compared (figY_sigma_vs_ratio.png: lognormal sigma vs. power-law
t_max/t_min). The comparison pairs the two models' fits to the same site, and
for the permuted data to the same replicate, so both fit the same data. Its dashed
line is the exact relation between sigma and t_max/t_min for two models with the
same turnover and mean age (see sigma_for_equal_mean_age).
Panel A: the fitted parameters for each site, calibrated to its observed turnover
and fm, colored by dataset: circles for the Balesdent sites, triangles for the
ISRaD pseudo-bulk 0-100 cm profiles (results/03_calibrate_models/israd, fit with
the atmosphere of each profile's sampling year; profiles sampled after the
atmospheric record ends are not fit and not shown). Panels B and C: the Balesdent
permutation nulls (02b_permute_data.py), colored by permutation replicate. In B
turnover is shuffled across sites and each site keeps its own radiocarbon; in C
(Snakefile rule permute_fm) fm is shuffled and each site keeps its own turnover.
All panels share axes. Open markers flag fits that are not exact
(calibration_status other than 'calibrated').

TODO: add the ISRaD permuted-turnover null (load_israd(prefix, permuted=True))
back to panel B. It is left out for now, so B and C both show Balesdent only.

Run from the project root directory:
    PYTHONPATH=notebooks python notebooks/figY.py
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.special import exp1

import viz

CALIBRATION_DIR = 'results/03_calibrate_models'


def load(prefix):
    """(real, turnover-shuffled, fm-shuffled) Balesdent calibration tables for one model."""
    return tuple(pd.read_csv(f'{CALIBRATION_DIR}/{prefix}_model_optimization_results{suffix}.csv')
                 for suffix in ['', '_permuted_turnover', '_permuted_fm'])


def load_israd(prefix, permuted=False):
    """ISRaD calibration table for one model, in profile order (unfit rows included);
    with permuted, the permuted-turnover null, one row per (replicate, site_index)."""
    suffix = '_permuted_turnover' if permuted else ''
    return pd.read_csv(f'{CALIBRATION_DIR}/israd/{prefix}_model_optimization_results{suffix}.csv')


def load_sigma_and_ratio():
    """Lognormal sigma and power-law t_max/t_min fit to the same data.

    Real and ISRaD fits pair by row (both models keep the input order); permuted
    fits pair by (replicate, site_index). A pair is exact only if both fits are.

    Returns
    -------
    list of pd.DataFrame
        Four tables, in order: Balesdent fit to the real data (one row per site),
        Balesdent turnover-shuffled null and fm-shuffled null (one row per
        replicate and site each), and ISRaD fit to the real turnover (one row per
        profile and sampling year, unfit profiles included). Each has columns:
          * replicate, site_index: the permuted tables only.
          * sigma: lognormal sigma.
          * t_min, t_max: power-law timescales (yr).
          * timescale_ratio: t_max/t_min.
          * calibration_status_lognormal, calibration_status_powerlaw: each
            model's calibration_status.
          * calibration_status: 'calibrated' if both fits are exact,
            'no_atmosphere' if the profile was sampled after the atmospheric
            record ends (not fit), else 'approximate_fit'.
    """
    (lognormal, lognormal_permuted, lognormal_permuted_fm), (powerlaw, powerlaw_permuted, powerlaw_permuted_fm) = \
        load('lognormal'), load('powerlaw')
    by_replicate = ['replicate', 'site_index']
    pairs = []
    for ln, pl, keys in [(lognormal, powerlaw, None), (lognormal_permuted, powerlaw_permuted, by_replicate),
                         (lognormal_permuted_fm, powerlaw_permuted_fm, by_replicate),
                         (load_israd('lognormal'), load_israd('powerlaw'), None)]:
        # TODO: pair the ISRaD permuted-turnover null as well, once it is back in panel B.
        ln = ln[(keys or []) + ['sigma', 'calibration_status']]
        pl = pl[(keys or []) + ['t_min', 't_max', 'calibration_status']]
        merged = ln.merge(pl, on=keys, suffixes=('_lognormal', '_powerlaw')) if keys else \
            ln.join(pl, lsuffix='_lognormal', rsuffix='_powerlaw')
        assert len(merged) == len(ln) == len(pl)
        merged['timescale_ratio'] = merged.t_max / merged.t_min
        exact = (merged.calibration_status_lognormal == 'calibrated') & (merged.calibration_status_powerlaw == 'calibrated')
        merged['calibration_status'] = exact.map({True: 'calibrated', False: 'approximate_fit'})
        merged.loc[merged.calibration_status_lognormal.eq('no_atmosphere'), 'calibration_status'] = 'no_atmosphere'
        pairs.append(merged)
    return pairs


def sigma_for_equal_mean_age(ratio):
    """Lognormal sigma with the same A/T as a power law (alpha = 1) with t_max/t_min = ratio.

    Derivation. Lognormal model, ln k ~ N(mu, sigma):
        T = exp(-mu + sigma^2/2),  A = T exp(sigma^2),  so  A/T = exp(sigma^2).
    Power law (PowerLawDisKin), with r = t_min/t_max = 1/ratio and E1 the
    exponential integral:
        T = t_min e^r E1(r),  A = t_max e^-r / E1(r) - t_min,
    so, dividing and using t_max/t_min = 1/r,
        A/T = e^(-2r) / (r E1(r)^2) - e^(-r) / E1(r),
    which depends only on the ratio: the overall timescale cancels. Setting the
    two models' A/T equal gives
        sigma^2 = ln[ e^(-2r) / (r E1(r)^2) - e^(-r) / E1(r) ].
    For ratio >> 1, E1(1/ratio) ~ ln(ratio) - gamma (Euler's constant), so
        sigma^2 ~ ln(ratio) - 2 ln(ln(ratio) - gamma),
    i.e. exp(sigma^2) ~ ratio / (ln(ratio) - gamma)^2.

    The calibrations match turnover and fm, not A. Because both A/T identities
    hold exactly for any parameters, each pair of fits satisfies
        sigma^2 = ln(A/T)_power law + ln(A_lognormal / A_power law),
    so a point's height above this curve (in sigma^2) is the log of the two
    models' mean-age ratio. fm barely constrains carbon older than a few
    radiocarbon mean lives, so the lognormal's heavy old tail can raise its
    mean age without changing fm.
    """
    r = 1 / np.asarray(ratio, dtype=float)
    return np.sqrt(np.log(np.exp(-2 * r) / (r * exp1(r) ** 2) - np.exp(-r) / exp1(r)))


def plot_equal_mean_age(ax, ratios):
    """The analytic sigma vs. t_max/t_min for equal turnover and mean age."""
    grid = np.geomspace(ratios.min() / 2, ratios.max() * 2, 200)
    ax.plot(grid, sigma_for_equal_mean_age(grid), '--', color=pal['dark_grey'], lw=1,
            label='same mean age\n(analytic)', zorder=0)


def scatter(ax, fits, x, y, color, label=None, marker='o'):
    """y vs. x; open markers for fits that are not exact."""
    exact = fits.calibration_status == 'calibrated'
    ax.scatter(fits[x][exact], fits[y][exact], color=color, s=8, linewidths=0.5,
               edgecolors='k', label=label, marker=marker)
    ax.scatter(fits[x][~exact], fits[y][~exact], color='white', s=8, linewidths=0.8,
               edgecolors=color, marker=marker)


def fitted(fits):
    """Rows that were fit (not, e.g., ISRaD profiles sampled after the atmospheric record ends)."""
    return fits[~fits.calibration_status.isin(['no_atmosphere', 'invalid_input', 'fit_failed'])]


def plot_real_and_permuted(real, permuted, permuted_fm, israd, x, y, xlabel, ylabel, xlog, ylog,
                           output, overlay=None):
    """Panel A: real fits (circle: Balesdent, triangle: ISRaD); panel B: the turnover-shuffled
    null; panel C: the fm-shuffled null. B and C are Balesdent only, colored by replicate.
    overlay(ax) draws on every panel."""
    fig, axs = plt.subplot_mosaic([['A', 'B', 'C']], figsize=(8, 2.4), dpi=300, constrained_layout=True,
                                  sharex=True, sharey=True)
    israd = fitted(israd)
    scatter(axs['A'], real, x, y, pal['dark_blue'], label=f'Balesdent (N = {len(real)})')
    scatter(axs['A'], israd, x, y, pal['red'], label=f'ISRaD (N = {len(israd)})', marker='^')
    axs['A'].set_title('observed turnover and fm')

    # One color per replicate, shared by panels B and C.
    # TODO: add the ISRaD permuted-turnover null to panel B (triangles, ISRaD drawn first so
    # Balesdent is on top) and its marker key to the legend; left out for now.
    permuted_fm = fitted(permuted_fm)
    replicates = sorted(set(permuted.replicate) | set(permuted_fm.replicate))
    cmap = plt.get_cmap('tab10' if len(replicates) <= 10 else 'viridis')
    colors = {r: cmap(i) if len(replicates) <= 10 else cmap(i / max(1, len(replicates) - 1))
              for i, r in enumerate(replicates)}
    for key, fits in [('B', permuted), ('C', permuted_fm)]:
        for replicate, group in fits.groupby('replicate'):
            scatter(axs[key], group, x, y, colors[replicate])
    axs['B'].set_title('balesdent sites, shuffled turnover')
    axs['C'].set_title('balesdent sites, shuffled fm')
    handles = [Line2D([], [], ls='', marker='s', markersize=4, color=colors[r], label=str(r)) for r in replicates]
    axs['C'].legend(handles=handles, title='replicate', loc='center left', bbox_to_anchor=(1.02, .5),
                    frameon=False, fontsize=5, title_fontsize=6, handletextpad=.2, labelspacing=.3)

    for key, ax in axs.items():
        if xlog:
            ax.set_xscale('log')
        if ylog:
            ax.set_yscale('log')
        ax.set_xlabel(xlabel)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.text(-0.2, 1.08, key, transform=ax.transAxes, fontsize=7, va='top', ha='left')
    axs['A'].set_ylabel(ylabel)
    if overlay:
        for ax in axs.values():
            overlay(ax)
    axs['A'].legend(loc='lower right', frameon=False, fontsize=5)

    fig.savefig(output, dpi=300, bbox_inches='tight')
    print(f'wrote {output}')
    for label, fits in [('observed', real), ('turnover shuffled', permuted), ('fm shuffled', permuted_fm),
                        ('ISRaD', israd)]:
        print(f'  {label}: {x} [{fits[x].min():.3g}, {fits[x].max():.3g}], {y} [{fits[y].min():.3g}, {fits[y].max():.3g}], '
              f'status {fits.calibration_status.value_counts().to_dict()}')


plt.style.use('notebooks/style.mpl')
pal = viz.color_palette()
plot_real_and_permuted(*load('lognormal'), load_israd('lognormal'), 'mu', 'sigma', 'lognormal $\\mu$',
                       'lognormal $\\sigma$', False, False, 'figures/figY.png')
plot_real_and_permuted(*load('powerlaw'), load_israd('powerlaw'), 't_min', 't_max', '$\\tau_\\mathrm{min}$ (yr)',
                       '$\\tau_\\mathrm{max}$ (yr)', True, True, 'figures/figY_powerlaw.png')
pairs = load_sigma_and_ratio()
plot_real_and_permuted(*pairs, 'timescale_ratio', 'sigma',
                       'power law $\\tau_\\mathrm{max} / \\tau_\\mathrm{min}$', 'lognormal $\\sigma$',
                       True, False, 'figures/figY_sigma_vs_ratio.png',
                       overlay=lambda ax: plot_equal_mean_age(ax, fitted(pd.concat(pairs)).timescale_ratio))
