"""Bare-fallow SOC remaining on standardized log time for the lognormal model.

Run .venv/bin/python notebooks/experimental/bare_fallow_lognormal_collapse.py
to write figures/experimental/bare_fallow_lognormal_collapse.{png,svg} and the corresponding
_points.csv and _series.csv tables under results/experimental.

As in bare_fallow_fl_collapse.py, every panel shows stock divided by its
first measurement. Only positive times enter the plot and the equal-series
RMSE. The decline panel uses the fitted input log-rate parameters directly
to preserve the fitted solution if multiple (mu, sigma) pairs imply the
same turnover and fraction modern. Independent estimates use the standard
03b calibration. No fitted vertical scale is applied.

With no further inputs, the remaining fraction is 1 - cdfA(t). Following
docs/notes/modeling/lognormal_time_renormalization.md, the common reference
is 1 - Phi(z). Shading spans the exact survival curves for all series in
each panel. Exact RMSE compares each series to its own model curve.
"""

from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_fl_collapse import (  # noqa: E402
    RESULTS, plot_observations, site_marker_key, sources_of_t_and_fm)
from notebooks.experimental.bare_fallow_log_time import load_series  # noqa: E402
from notebooks.experimental.bare_fallow_rate_fits import ATMOSPHERE, INK, save  # noqa: E402
from notebooks.experimental.plot_lognormal_age_collapse import standardized_age_cdf  # noqa: E402
from soil_diskin.experimental.lognormal import cached_radiocarbon  # noqa: E402

FIGURE = ROOT / 'figures/experimental/bare_fallow_lognormal_collapse'
TITLES = {
    'fallow fit': 'Lognormal parameters fitted to each decline',
    'products': 'T and Fm from MODIS NPP and Shi et al. (2020)',
    'site data': 'Site T and Fm where available, products otherwise',
}
Z_LABEL = r'$z=(\ln t + \mu - \sigma^2 + \gamma)\,/\,\sqrt{\sigma^2 + \pi^2/6}$'


def standardized_time(years, mu, sigma):
    """Standardize ln(years) by the mean and SD of ln(stock age)."""
    return (np.log(years) + mu - sigma**2 + np.euler_gamma) / np.sqrt(sigma**2 + np.pi**2 / 6)


def collapse(all_series):
    fit_observation = import_module('soil_diskin.experimental.lognormal').fit_observation
    fm_evaluator = cached_radiocarbon(ATMOSPHERE)
    series_rows, point_rows = [], []
    for source, table in sources_of_t_and_fm('lognormal').items():
        for series in all_series:
            name = series['name']
            row = table.loc[name]
            if source == 'fallow fit':
                mu, sigma = row.mu, row.sigma
            else:
                fit = fit_observation(ATMOSPHERE, fm_evaluator, row.turnover_years, row.fm)
                if fit['calibration_status'] != 'calibrated':
                    raise ArithmeticError(f'{source}, {name}: {fit["calibration_status"]}')
                mu, sigma = fit['mu'], fit['sigma']

            years = series['years'][1:]
            ratio = series['stocks'][1:] / series['stocks'][0]
            z = standardized_time(years, mu, sigma)
            approx = ndtr(-z)
            exact = 1 - standardized_age_cdf(z, sigma)
            series_rows.append(dict(
                source=source, name=name, previous_lu=series['previous_lu'], used=row.note,
                turnover_years=row.turnover_years, fm=row.fm, mu=mu, sigma=sigma,
                n=len(years), z_min=z.min(), z_max=z.max(),
                rmse_approx=np.sqrt(np.mean((ratio - approx)**2)),
                rmse_exact=np.sqrt(np.mean((ratio - exact)**2)),
                max_approximation_error=np.max(np.abs(exact - approx))))
            point_rows.append(pd.DataFrame(dict(
                source=source, name=name, years=years, ratio=ratio, z=z,
                survival_approx=approx, survival_exact=exact)))
    return pd.DataFrame(series_rows), pd.concat(point_rows, ignore_index=True)


def draw(all_series, by_series, points):
    fig, panels, baseline_rmse = plot_observations(all_series, points, by_series, 'z', TITLES)
    print(f'Unscaled log-time line, RMSE {baseline_rmse:.3f}')
    grid = np.linspace(points.z.min() - .12, points.z.max() + .12, 400)
    for source, ax in panels.items():
        rows = by_series[by_series.source == source]
        curves = 1 - standardized_age_cdf(grid, rows.sigma.to_numpy()[:, None])
        ax.fill_between(grid, curves.min(axis=0), curves.max(axis=0), color='#586c81',
                        alpha=.24, linewidth=0, label=f'Min–max of {len(rows)} exact curves')
        ax.plot(grid, ndtr(-grid), color=INK, linewidth=1.3, linestyle='--', zorder=4,
                label=r'$1 - \Phi(z)$')
        ax.set(xlim=(grid[0], grid[-1]), xlabel=Z_LABEL)
        handles = ax.get_legend_handles_labels()[0][::-1]
        if source == 'site data':
            handles.append(site_marker_key())
        ax.legend(handles=handles, loc='upper right', frameon=False, fontsize=8.5)
        # Each series contributes equally, regardless of its sampling frequency.
        approx, exact = np.sqrt((rows[['rmse_approx', 'rmse_exact']]**2).mean())
        ax.text(.03, .05, f'RMSE {approx:.3f} for 1 − Φ(z)\nRMSE {exact:.3f} for the exact model',
                transform=ax.transAxes, fontsize=8.5, color=INK)
        print(f'{source}, RMSE {approx:.3f} for 1 − Φ(z), {exact:.3f} for the exact model')
    return fig


def main():
    all_series = load_series()
    by_series, points = collapse(all_series)
    by_series.to_csv(RESULTS / f'{FIGURE.name}_series.csv', index=False)
    points.to_csv(RESULTS / f'{FIGURE.name}_points.csv', index=False)
    save(draw(all_series, by_series, points), FIGURE)


if __name__ == '__main__':
    main()
