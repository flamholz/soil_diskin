"""Turnover time sensitivity analysis for the power-law model (the top row of Figure S4).

Scales the turnover time of every site by a set of ratios and fits the power-law model (PowerLawDisKin,
alpha = 1) to each scaled turnover and the site's measured fm with the shared calibration
(calibration.power_law_spec), as script 03a does, then predicts F_new at the site's labeling duration. At
ratio 1 the fits are those of 03a. The SoilGrids-backfilled sites are also fit with their scaled q05/q95
turnover estimates, which give their error bars in figS4.

Until decision note 0009 this script fit each input with an unbounded Nelder-Mead simplex and used its result
without reading whether it converged; 32 of 615 fits stopped on the simplex's evaluation cap, and 22 of
those missed their fm by more than 1e-3, up to 0.24 (note 0008). calibrate() labels each fit 'calibrated' when
it meets the turnover and fm to the pipeline's tolerance and 'approximate_fit' when it does not; both are kept,
as in the pipeline's own figures, and the labels are written out. The script stops, before writing anything,
on any 'fit_failed'.

Outputs (in --output-dir):
  powerlaw_turnover_sensitivity_results.csv      F_new with the central turnover, a column per ratio (figS4)
  powerlaw_turnover_sensitivity_results_q05.csv  with the q05 turnover; NaN rows for sites without one (figS4)
  powerlaw_turnover_sensitivity_results_q95.csv  with the q95 turnover; likewise (figS4)
  powerlaw_turnover_sensitivity_fits.csv         every fit: site, scenario, ratio, target, parameters, errors,
                                                 calibration_status and F_new (docs/decisions/0009-exit-check.py)

Run from the project root directory:
    python notebooks/06a_turnover_sensitivity.py [--n-jobs -1]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soil_diskin.calibration import FIT_COLUMNS, calibrate, power_law_spec
from soil_diskin.continuum_models import PowerLawDisKin

TURNOVER_PATH = 'results/all_sites_14C_turnover.csv'
SITES_PATH = 'results/processed_balesdent_2018.csv'
OUTPUT_DIR = 'results/06_sensitivity_analysis'

# Ratios by which the turnover time of each site is scaled.
RATIOS = [0.5, 1/1.5, 1.0, 1.5, 2.0]
# (scenario, its turnover column, calibrate's suffix, the F_new table)
SCENARIOS = [('central', 'turnover', '', 'powerlaw_turnover_sensitivity_results.csv'),
             ('q05', 'turnover_q05', '_05', 'powerlaw_turnover_sensitivity_results_q05.csv'),
             ('q95', 'turnover_q95', '_95', 'powerlaw_turnover_sensitivity_results_q95.csv')]
FITS_NAME = 'powerlaw_turnover_sensitivity_fits.csv'


def predict_fnew(t_min, t_max, duration):
    """F_new at the labeling duration from a fitted model (NaN without one)."""
    return PowerLawDisKin(t_min, t_max).cdfA(duration) if np.isfinite([t_min, t_max]).all() else np.nan


def main(turnover_path=TURNOVER_PATH, sites_path=SITES_PATH, output_dir=OUTPUT_DIR, ratios=RATIOS, n_jobs=-1):
    sites = pd.read_csv(sites_path)
    turnover_14C = pd.read_csv(turnover_path)

    # Every site at every ratio is one row of a single calibration, so the sites of all ratios share the
    # workers. Sites without a q05/q95 turnover get 'invalid_input' and NaN there.
    scaled = pd.concat([turnover_14C[['fm_obs']].assign(
                            **{column: turnover_14C[column]*ratio for _, column, _, _ in SCENARIOS},
                            row=turnover_14C.index, ratio=ratio)
                        for ratio in ratios], ignore_index=True)
    print(f'Calibrating {len(turnover_14C)} sites at {len(ratios)} ratios...')
    fits = calibrate(power_law_spec(), scaled, n_jobs=n_jobs)

    records = []
    for scenario, column, suffix, _ in SCENARIOS:
        fit = fits[['t_min'+suffix, 't_max'+suffix] + [name+suffix for name in FIT_COLUMNS]]
        fit.columns = ['t_min', 't_max'] + FIT_COLUMNS
        duration = sites['Duration_labeling'].to_numpy()[scaled.row]
        records.append(pd.concat([
            pd.DataFrame({'row': scaled.row, 'site_id': sites['site_id'].to_numpy()[scaled.row],
                          'scenario': scenario, 'ratio': scaled.ratio, 'turnover': scaled[column],
                          'fm_obs': scaled.fm_obs, 'duration': duration}),
            fit,
            pd.DataFrame({'fnew': [predict_fnew(a, b, d) for a, b, d in zip(fit.t_min, fit.t_max, duration)]})],
            axis=1))
    record = pd.concat(records, ignore_index=True)
    print(record.groupby(['scenario', 'ratio']).calibration_status.value_counts().unstack(fill_value=0).to_string())

    failed = record[record.calibration_status == 'fit_failed']
    if len(failed):
        raise RuntimeError(f'{len(failed)} fits are fit_failed; nothing written:\n'
                           + failed[['site_id', 'scenario', 'ratio', 'turnover', 'fm_obs']].to_string(index=False))
    approximate = record[record.calibration_status == 'approximate_fit']
    if len(approximate):
        print('approximate fits, kept:')
        print(approximate[['site_id', 'scenario', 'ratio', 'relative_turnover_error', 'relative_fm_error']]
              .to_string(index=False))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for scenario, _, _, name in SCENARIOS:
        fnew = record[record.scenario == scenario].pivot(index='row', columns='ratio', values='fnew')
        fnew.reindex(index=turnover_14C.index, columns=ratios).to_csv(output_dir/name, index=False)
    record.to_csv(output_dir/FITS_NAME, index=False)
    print(f'wrote results to {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', default=TURNOVER_PATH, help='Turnover and fm table from script 02.')
    parser.add_argument('--sites', default=SITES_PATH, help='Processed sites, for the site ids and labeling durations.')
    parser.add_argument('--output-dir', default=OUTPUT_DIR, help='Directory for the outputs.')
    parser.add_argument('--ratios', type=float, nargs='+', default=RATIOS, help='Turnover ratios (default: all five).')
    parser.add_argument('--n-jobs', type=int, default=-1, help='Parallel jobs over sites (-1 uses all cores).')
    args = parser.parse_args()
    main(args.input, args.sites, args.output_dir, args.ratios, args.n_jobs)
