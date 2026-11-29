"""Soil carbon changes linearly in log time: new carbon accumulates and old carbon is lost as ln(t).

Both are the log-uniform part of the age distribution (p(age) ~ 1/age), seen from
opposite sides: the fraction of carbon younger than t grows as ln(t), and the
fraction older than t shrinks as ln(t).

Inputs:
    results/processed_balesdent_2018.csv (01_preprocess_balesdent_data.py)
    results/fujisaki2026/bare_fallow_soc.csv (01_preprocess_fujisaki2026.py)

Main output (--output, figures/fig_log_time.png), sized and styled like Figs. 1
and 2 (1.7 in tall, 6 pt text, small edged markers, 300 dpi):
  A: the fraction of new carbon (total_fnew, 0-100 cm) at each Balesdent et al.
     (2018) site against the time since the C3/C4 vegetation change
     (Duration_labeling), on a log time axis, with a least-squares fit of
     F_new = a + b ln(t) to all sites. The Loess Plateau chronosequence (Wei et
     al. 2012: cropland afforested with Pinus tabuliformis 18-200 yr earlier, five
     stands at one location, 0-80 cm) is highlighted with its own fit, a
     space-for-time series within the global trend.
  B: the grassland-prior bare fallows of Fujisaki et al. (2026): SOC stock
     relative to the stock at the start of the fallow against the time since the
     fallow started (as in bare_fallow_grassland_prior.png below).

Secondary outputs, bare fallows only:
  --output-grassland-prior and --output-arable-prior
  (figures/bare_fallow_grassland_prior.png and bare_fallow_arable_prior.png): every
  bare-fallow treatment, in two single-panel figures by the land use before the
  fallow (grassland, arable), one color and marker per treatment, styled like the
  main output. They share the y-axis and the end of the time axis; each time axis
  starts at X_MIN_YR, or just below its earliest point if that is earlier (the
  arable series have samples at 1 yr). Their key, inside the panel, names only
  the sites; they have no caption note or depths, since a paper figure's legend
  is separate (the note on t = 0 and the fits applies to them too). Error bars
  are +/- one standard deviation (frac_remaining_sd) where the dataset reports
  one. Lines are least-squares fits of frac_remaining = a + b ln(t) to each
  treatment's samples with t > 0 (ln of t + 1 yr over all samples with
  --time-offset 1), drawn over the fitted range.
  --output-grassland (figures/bare_fallow_grassland.png): the four
  grassland-prior sites (Versailles, Rothamsted, Grignon, Fagnieres), one panel
  each, with a shared y-axis.
  --output-grassland-linear (figures/bare_fallow_grassland_linear.png): the
  previous figure on a linear time axis, including the t = 0 sample (1 by
  construction), with the same fits to ln(t) over t > 0, extended (dashed) back to
  t = FIT_EPSILON_YR. The y-axis is that of the data, so the extensions, which
  diverge as t -> 0, leave the panels at the top. These two figures give each
  fit's equation, a light horizontal line at half the initial stock, and the
  site, sampled depth and "ESM" (equivalent-soil-mass stocks) in each title.

Every bare-fallow series equals 1 at t = 0 by construction: stocks are divided
by the stock at the start of the fallow. A log time axis cannot show t = 0, so
by default (--time-offset 0) the log-time bare-fallow panels plot only t > 0;
--time-offset 1 plots them against t + 1 yr instead, which shows t = 0 at 1 yr.
The setting is fujisaki2026.plot_time_offset_yr in config.yaml.

Usage: python -m notebooks.fig_log_time [--balesdent CSV] [--bare-fallow CSV] [--time-offset {0,1}]
                                        [--output PNG] [--output-grassland-prior PNG]
                                        [--output-arable-prior PNG] [--output-grassland PNG]
                                        [--output-grassland-linear PNG]
"""
import argparse
from pathlib import Path
import sys
import textwrap

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Support direct execution.

from notebooks.viz import color_palette

ROOT = Path(__file__).resolve().parents[1]
BALESDENT_PATH = 'results/processed_balesdent_2018.csv'
# Loess Plateau, China (Wei et al. 2012, PLoS ONE 7): workbook Identifier_1 of its five stands.
LOESS_PLATEAU = ['N027', 'N028', 'N029', 'N030', 'N031']
BARE_FALLOW_PATH = 'results/fujisaki2026/bare_fallow_soc.csv'
DPI = 150
PAPER_DPI = 300  # the main output and single-panel figures, as Figs. 1 and 2
# The single-panel bare-fallow time axes start here (yr), or just below their earliest point if that is earlier.
X_MIN_YR = 2
# The linear-time figure extends the ln(t) fits back to this small t > 0 (yr); ln(t) diverges at t = 0.
FIT_EPSILON_YR = 0.1
# Plot label of each treatment (site, and the plot where a site has two).
TREATMENT_LABELS = {
    'S7_Versailles': 'Versailles', 'S5_Rothamsted': 'Rothamsted', 'S3_Grignon': 'Grignon',
    'FAG_L06': 'Fagnières', 'ULT_A': 'Ultuna', 'S1_Askov_B3': 'Askov B3', 'S2_Askov_B4': 'Askov B4',
    'BL_MBF': 'Bad Lauchstädt, tilled', 'BL_CBF': 'Bad Lauchstädt, untilled', 'COL_SN_TEM': 'Colmar',
}
GRASSLAND_SITES = ['S7_Versailles', 'S5_Rothamsted', 'S3_Grignon', 'FAG_L06']
COLORS = ['dark_blue', 'red', 'green', 'dark_orange', 'purple', 'blue', 'dark_brown', 'dark_green',
          'light_red', 'dark_grey']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '<', '>', 'h']
LOG_TICKS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]


def label(series):
    """Legend label: site, sampled depth with units, and ESM where applicable."""
    first = series.iloc[0]
    esm = ', ESM' if first.esm else ''
    return f'{TREATMENT_LABELS[first.treatment]} ({first.depth_top_cm:g}–{first.depth_bot_cm:g} cm{esm})'


def plot_series(ax, series, offset, color, marker, with_label=True, log_time=True, markersize=4, mew=0.4,
                elinewidth=0.6, site_only=False):
    """frac_remaining against t_years (+ offset) with +/- 1 sd error bars where reported.

    On a log time axis, only points with t_years + offset > 0 are drawn. The
    legend label is label(series), or with site_only just the site (TREATMENT_LABELS).
    """
    shown = series[series.t_years + offset > 0] if log_time else series
    ax.errorbar(shown.t_years + offset, shown.frac_remaining, yerr=shown.frac_remaining_sd.fillna(0).to_numpy(),
                color=color, marker=marker, markersize=markersize, mec='black', mew=mew, ls='none',
                elinewidth=elinewidth, capsize=0, zorder=2,
                label=None if not with_label else TREATMENT_LABELS[series.treatment.iloc[0]] if site_only
                else label(series))


def fit_log(t, y):
    """Least-squares fit of y = a + b ln(t); returns a, b."""
    b, a = np.polyfit(np.log(t), y, 1)
    return a, b


def fit_log_time(series, offset=0):
    """Least-squares fit of frac_remaining = a + b ln(t_years + offset) over samples with t_years + offset > 0.

    Returns the intercept a, the slope b (per unit ln time) and the smallest and
    largest t_years + offset fitted.
    """
    fitted = series[series.t_years + offset > 0]
    x = fitted.t_years + offset
    return (*fit_log(x, fitted.frac_remaining), x.min(), x.max())


def plot_fit(ax, series, offset, color, annotate=False, lw=1):
    """The fit_log_time line over the fitted range; with annotate, its equation in the corner."""
    a, b, lo, hi = fit_log_time(series, offset)
    x = np.geomspace(lo, hi, 200)
    ax.plot(x, a + b*np.log(x), color=color, lw=lw, zorder=1)
    if annotate:
        ax.text(.97, .97, f'{a:.2f} {"−" if b < 0 else "+"} {abs(b):.3f} ln({"t + 1" if offset else "t"})',
                transform=ax.transAxes, ha='right', va='top', fontsize=6)


def plot_fit_extension(ax, series, start, color):
    """The fit_log_time line (no offset), dashed, from t = start back to its first fitted sample."""
    a, b, lo, _ = fit_log_time(series)
    x = np.geomspace(start, lo, 200)
    ax.plot(x, a + b*np.log(x), '--', color=color, lw=1, zorder=1)


def format_axes(ax, offset, log_time=True, lw=1, half_line=True):
    """Log or linear time axis and its label; with half_line, a light line at half the initial stock."""
    if log_time:
        ax.set_xscale('log')
    if half_line:
        ax.axhline(0.5, color=color_palette()['light_grey'], lw=lw, zorder=0)
    ax.set_xlabel('years since fallow start' + (' + 1' if offset else ''))


def set_log_ticks(ax, x_min, x_max, ticks=LOG_TICKS):
    """Time axis from x_min to x_max with plain tick labels at `ticks` (by default 1-2-5 steps, since an
    axis spanning few decades would otherwise get a single label)."""
    ax.set_xticks([x for x in ticks if x_min <= x <= x_max])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.set_xlim(x_min, x_max)


def footnote(fig, offset, fontsize=6, width=None):
    """The caption note on t = 0 and the fits, wrapped to `width` characters if given."""
    text = ('Every series equals 1 at t = 0 by construction (stocks divided by the stock at the start of the '
            'fallow); ' + ('plotted against t + 1 yr, so t = 0 appears at 1 yr. Lines: least-squares fits to '
                           'ln(t + 1).' if offset else
                           't = 0 is not shown on the log time axis. Lines: least-squares fits to ln(t), t > 0.'))
    if width:
        text = textwrap.fill(text, width)
    fig.text(0.5, -0.02, text, ha='center', va='top', fontsize=fontsize)


def plot_bare_fallow_panel(ax, series, style, previous, offset):
    """One previous land use's bare fallows, in the compact paper style, with a key of site names.

    Returns the smallest time plotted (t + offset).
    """
    shown = []
    for treatment, data in series.items():
        if data.previous_lu.iloc[0] == previous:
            plot_series(ax, data, offset, *style[treatment], markersize=3, mew=0.3, elinewidth=0.4, site_only=True)
            plot_fit(ax, data, offset, style[treatment][0], lw=0.75)
            shown.append((data.t_years + offset)[data.t_years + offset > 0].min())
    format_axes(ax, offset, half_line=False)
    ax.set_title(f'{previous} before the fallow')
    ax.set_ylabel('SOC stock / initial stock')
    ax.legend(loc='lower left', fontsize=5, frameon=False, handlelength=0.8, handletextpad=0.3,
              labelspacing=0.25, borderaxespad=0.3)
    return min(shown)


def sites_with_identifiers(sites, identifiers):
    """Boolean mask of the processed Balesdent sites made from the workbook rows with these Identifier_1 values.

    Raises unless each identifier is found and is a site of its own, not averaged
    with other workbook rows.
    """
    mask = sites.Identifier_1.isin(identifiers)
    if set(sites.Identifier_1[mask]) != set(identifiers):
        raise ValueError(f'{sorted(set(identifiers) - set(sites.Identifier_1[mask]))} are not sites of their own')
    return mask


def plot_balesdent_panel(ax, sites, highlight):
    """F_new at each Balesdent site against the time since the vegetation change, with a log-time fit.

    Sites in the boolean mask `highlight` (the Loess Plateau) are drawn on top in a
    contrasting color, with their own fit. Returns the fits (a, b) to all sites and
    to the highlighted ones.
    """
    palette = color_palette()
    t, fnew = sites.Duration_labeling, sites.total_fnew
    ax.scatter(t[~highlight], fnew[~highlight], color=palette['light_blue'], edgecolor='black', linewidth=0.3, s=8,
               alpha=0.8, zorder=2, label='all sites')
    ax.scatter(t[highlight], fnew[highlight], color=palette['red'], edgecolor='black', linewidth=0.3, s=12,
               zorder=3, label='Loess Plateau')
    fits = []
    # The highlighted fit goes above the other sites, which would otherwise hide it where they cluster
    # (18-24 yr for the Loess Plateau), and below its own points.
    for mask, color, zorder in [(t.notna(), palette['dark_grey'], 1), (highlight, palette['red'], 2.5)]:
        a, b = fit_log(t[mask], fnew[mask])
        x = np.geomspace(t[mask].min(), t[mask].max(), 200)
        ax.plot(x, a + b*np.log(x), color=color, lw=0.75, zorder=zorder)
        fits.append((a, b))
    ax.legend(loc='upper left', fontsize=5, frameon=False, handlelength=0.8, handletextpad=0.3,
              labelspacing=0.25, borderaxespad=0.3)
    ax.set_xscale('log')
    set_log_ticks(ax, 0.8*t.min(), 1.25*t.max(), ticks=[1, 10, 100, 1000, 10000])  # three decades: label each
    ax.set_xlabel('years since vegetation change')
    ax.set_ylabel(r'fraction new carbon, F$_{new}$')
    ax.set_title('C3/C4 vegetation changes')
    ax.set_ylim(0, 1)
    return fits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--balesdent', default=ROOT/BALESDENT_PATH, help='Balesdent sites from step 01')
    parser.add_argument('-i', '--bare-fallow', default=ROOT/BARE_FALLOW_PATH, help='bare-fallow table from step 01')
    parser.add_argument('--time-offset', type=int, choices=[0, 1], default=0,
                        help='bare fallows: 0 plots t > 0 only; 1 plots against t + 1 yr, including t = 0')
    parser.add_argument('--output', default=ROOT/'figures/fig_log_time.png')
    parser.add_argument('--output-grassland-prior', default=ROOT/'figures/bare_fallow_grassland_prior.png')
    parser.add_argument('--output-arable-prior', default=ROOT/'figures/bare_fallow_arable_prior.png')
    parser.add_argument('--output-grassland', default=ROOT/'figures/bare_fallow_grassland.png')
    parser.add_argument('--output-grassland-linear', default=ROOT/'figures/bare_fallow_grassland_linear.png')
    args = parser.parse_args(argv)
    offset = args.time_offset
    table = pd.read_csv(args.bare_fallow)
    plt.style.use(ROOT/'notebooks/style.mpl')
    palette = color_palette()
    treatments = list(TREATMENT_LABELS)
    if set(table.treatment) != set(treatments):
        raise ValueError(f'unexpected treatments: {sorted(set(table.treatment) ^ set(treatments))}')
    style = {treatment: (palette[color], marker) for treatment, color, marker in zip(treatments, COLORS, MARKERS)}
    series = {treatment: table[table.treatment == treatment] for treatment in treatments}

    # Main output: A, Balesdent F_new; B, the grassland-prior bare fallows.
    fig, axs = plt.subplot_mosaic('AB', figsize=(4.8, 1.7), layout='constrained')
    sites = pd.read_csv(args.balesdent)
    loess = sites_with_identifiers(sites, LOESS_PLATEAU)
    (a, b), (a_loess, b_loess) = plot_balesdent_panel(axs['A'], sites, loess)
    x_min = plot_bare_fallow_panel(axs['B'], series, style, 'grassland', offset)
    axs['B'].set_title('bare-fallow experiments')
    set_log_ticks(axs['B'], min(X_MIN_YR, 0.9*x_min), axs['B'].get_xlim()[1])
    for key, ax in axs.items():
        ax.text(-0.3, 1.1, key, transform=ax.transAxes, fontsize=7, va='top', ha='left')
    fig.savefig(args.output, dpi=PAPER_DPI, bbox_inches='tight')
    print(f'wrote {args.output}')
    print(f'  Balesdent, all {len(sites)} sites: F_new = {a:.3f} + {b:.4f} ln(t)')
    print(f'  Loess Plateau, {loess.sum()} sites ({sites.Duration_labeling[loess].astype(int).tolist()} yr): '
          f'F_new = {a_loess:.3f} + {b_loess:.4f} ln(t)')

    # Single-panel bare-fallow figures, one per previous land use, with a shared y-axis and the end of the
    # time axis; the axes have a fixed size, so the two figures' panels match.
    figures = {}
    for previous, output in [('grassland', args.output_grassland_prior), ('arable', args.output_arable_prior)]:
        fig = plt.figure(figsize=(2.4, 1.7))
        ax = fig.add_axes((0.19, 0.22, 0.77, 0.68))
        x_min = plot_bare_fallow_panel(ax, series, style, previous, offset)
        figures[previous] = (fig, ax, output, min(X_MIN_YR, 0.9*x_min))
    x_max = max(ax.get_xlim()[1] for _, ax, _, _ in figures.values())
    ylims = [ax.get_ylim() for _, ax, _, _ in figures.values()]
    for fig, ax, output, x_min in figures.values():
        set_log_ticks(ax, x_min, x_max)
        ax.set_ylim(min(y[0] for y in ylims), max(y[1] for y in ylims))
        fig.savefig(output, dpi=PAPER_DPI, bbox_inches='tight')
        print(f'wrote {output}')

    # The grassland-prior sites, one panel each.
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, treatment in zip(axs, GRASSLAND_SITES):
        plot_series(ax, series[treatment], offset, *style[treatment])
        plot_fit(ax, series[treatment], offset, style[treatment][0], annotate=True)
        format_axes(ax, offset)
        ax.set_title(label(series[treatment]), fontsize=8)
    axs[0].set_ylabel('SOC stock / initial stock')
    footnote(fig, offset)
    fig.savefig(args.output_grassland, dpi=DPI, bbox_inches='tight')
    print(f'wrote {args.output_grassland}')

    # The same on a linear time axis, including t = 0.
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, treatment in zip(axs, GRASSLAND_SITES):
        plot_series(ax, series[treatment], 0, *style[treatment], log_time=False)
        plot_fit(ax, series[treatment], 0, style[treatment][0], annotate=True)
        format_axes(ax, 0, log_time=False)
        ax.set_title(label(series[treatment]), fontsize=8)
    # Keep the data's y-range; the extensions toward t = 0 diverge and leave the panels at the top.
    ylim = axs[0].get_ylim()
    for ax, treatment in zip(axs, GRASSLAND_SITES):
        plot_fit_extension(ax, series[treatment], FIT_EPSILON_YR, style[treatment][0])
    axs[0].set_ylim(ylim)
    axs[0].set_xlim(left=-3)
    axs[0].set_ylabel('SOC stock / initial stock')
    fig.text(0.5, -0.02, 'Stocks divided by the stock at the start of the fallow, so every series starts at 1 at '
             f't = 0. Lines: least-squares fits to ln(t) over t > 0; dashed: extended back to t = {FIT_EPSILON_YR:g} yr.',
             ha='center', va='top', fontsize=6)
    fig.savefig(args.output_grassland_linear, dpi=DPI, bbox_inches='tight')
    print(f'wrote {args.output_grassland_linear}')
    for treatment in treatments:
        last = series[treatment].iloc[-1]
        a, b, _, _ = fit_log_time(series[treatment], offset)
        print(f'  {label(series[treatment])}: {len(series[treatment])} samples, '
              f'{last.frac_remaining:.2f} of the initial stock in {last.sampling_year}; '
              f'fit {a:.3f} + {b:.4f} ln({"t + 1" if offset else "t"})')


if __name__ == '__main__':
    main()
