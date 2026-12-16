"""Export saved central lognormal fits; no models are fitted or evaluated.

Run: python notebooks/experimental/20261016_rothman_results.py
Writes results/20261016_rothman_{bulk,depth_resolved}.csv.
Also saves figures/experimental/20261016_rothman_bulk_fnew.{png,svg} with KGE (2012).
mu and sigma describe ln(k), with k in yr^-1. Turnover is the saved
stock/input ratio in years; A_r is -ln(fm)/LAMBDA_14C, also in years.
Negative A_r values (fm > 1) are retained. source_row is the one-based
data-row number in the calibration CSV. Bulk rows sharing coordinates
remain separate; depth rows require successful central fits and observed
f_new (fnew_reported) in [0, 1], including both endpoints.
Time since transition is Duration_labeling in years. Measured Fnew is
total_fnew for bulk and fnew_reported for layers; predicted Fnew comes
from the saved central lognormal predictions in results/04_model_predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from matplotlib.figure import Figure
from permetrics.regression import RegressionMetric

from soil_diskin.constants import LAMBDA_14C

RESULTS = Path(__file__).resolve().parents[2] / 'results'
FIT_FILE = '03b_lognormal_predictions_calcurve_python.csv'


def plot_bulk(data):
    """Plot predicted versus measured Fnew using the repository's CV-based KGE."""
    pairs = data[['measured_fnew', 'predicted_fnew']]
    pairs = pairs.loc[np.isfinite(pairs).all(axis=1)]
    measured, predicted = pairs.to_numpy().T
    kge = float(RegressionMetric(measured, predicted).kling_gupta_efficiency(force_finite=False))
    assert np.isfinite(kge), 'KGE requires nonconstant, finite observations and predictions.'
    fig = Figure(figsize=(5.8, 5.8), layout='constrained')
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], '--', color='#777777', linewidth=1, label='1:1 line', zorder=1)
    points = ax.scatter(measured, predicted, s=36, color='#226b88',
                        edgecolors='white', linewidths=.5, alpha=.85, zorder=2)
    assert len(points.get_offsets()) == len(pairs)
    ax.text(.05, .95, f'n = {len(pairs)}\nKGE (2012) = {kge:.3f}',
            transform=ax.transAxes, va='top', fontsize=11,
            bbox={'facecolor': 'white', 'edgecolor': '#dddddd', 'boxstyle': 'round,pad=.5'})
    ax.set(title='Bulk lognormal model', xlabel=r'Measured $F_{\mathrm{new}}$',
           ylabel=r'Predicted $F_{\mathrm{new}}$', xlim=(-.02, 1.02),
           ylim=(-.02, 1.02), aspect='equal')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=False)
    destination = RESULTS.parent / 'figures/experimental/20261016_rothman_bulk_fnew'
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'svg']:
        fig.savefig(destination.with_suffix('.' + extension), dpi=300)
    print(f'Bulk Fnew: n={len(pairs)}, KGE (2012)={kge:.9f}; saved {destination}.{{png,svg}}')


def main():
    # Every bulk record is fitted, so the bulk fits must match the turnover table row for row.
    n_bulk = len(read_output(RESULTS / 'all_sites_14C_turnover.csv'))
    for analysis, folder in [('bulk', ''), ('depth_resolved', 'depth_resolved')]:
        source = RESULTS / '03_calibrate_models' / folder / FIT_FILE
        fits = read_output(source, dtype={'profile_id': str}).rename(
            columns={'Latitude': 'latitude', 'Longitude': 'longitude'})
        fits.insert(0, 'source_row', np.arange(1, len(fits) + 1))
        valid = (fits.calibration_status.isin(['calibrated', 'approximate_fit'])
                 & np.isfinite(fits[['mu', 'sigma', 'turnover', 'fm']]).all(axis=1)
                 & fits[['sigma', 'turnover', 'fm']].gt(0).all(axis=1))
        if analysis == 'depth_resolved':
            valid &= fits.fnew_reported.between(0, 1)
        if analysis == 'bulk' and (len(fits) != n_bulk or not valid.all()):
            raise ValueError(f'Expected {n_bulk} valid bulk fits, one per row of all_sites_14C_turnover.csv; '
                             f'{source} has {valid.sum()} valid of {len(fits)}.')
        if not valid.any():
            raise ValueError(f'No valid {analysis} fits in {source}')
        identifiers = ['source_row', 'latitude', 'longitude']
        if analysis == 'depth_resolved':
            identifiers += ['profile_id', 'source_excel_row', 'z_top_cm', 'z_bottom_cm']
        output = fits.loc[valid, identifiers + ['mu', 'sigma', 'turnover', 'fm']].copy()
        output['A_r'] = -np.log(output.fm) / LAMBDA_14C
        predictions = read_output(
            RESULTS / '04_model_predictions' / folder / 'lognormal_model_predictions.csv',
            dtype={'profile_id': str}).rename(
                columns={'Latitude': 'latitude', 'Longitude': 'longitude'})
        # Script 04 preserves calibration row order; coordinates alone are not unique.
        shared = fits.columns.intersection(predictions.columns)
        pd.testing.assert_frame_equal(fits[shared], predictions[shared])
        measured = 'total_fnew' if analysis == 'bulk' else 'fnew_reported'
        output['time_since_transition_years'] = predictions.loc[valid, 'Duration_labeling']
        output['measured_fnew'] = predictions.loc[valid, measured]
        output['predicted_fnew'] = predictions.loc[valid, 'predicted_fnew']
        destination = RESULTS / f'20261016_rothman_{analysis}.csv'
        output.to_csv(destination, index=False)
        print(f'{destination}: {len(output)} rows ({len(fits) - len(output)} excluded)')
        if analysis == 'bulk':
            plot_bulk(output)


if __name__ == '__main__':
    main()
