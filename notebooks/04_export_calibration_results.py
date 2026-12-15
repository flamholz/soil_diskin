"""Export calibrated lognormal and power-law results as one tidy CSV per model and dataset.

Files are named {model}_calibration_results[_permuted_{column}]_{dataset}.csv,
with dataset balesdent or israd, all in results/04_calibration_exports. For the
permutation null, {column} names the observation that was shuffled (turnover or
fm).

Each row is a processed Balesdent site. Columns are the site identifiers and
observations (source_row, site_id, latitude, longitude, turnover, fm_obs, A_r), the
site's 13C labeling observations (fnew_obs, the 0-100 cm fraction of new carbon,
total_fnew in the processed sites, after labeling_duration years), the
calibrated parameters, and the model's steady-state turnover (model_T)
and mean age (model_A). fnew_obs is not used in calibration.

A_r is the apparent radiocarbon age, -ln(fm)/LAMBDA_14C, computed from the
observed fm_obs with the project's 14C decay constant. It is not the model's mean
age and is negative where fm_obs > 1 (post-bomb carbon).

source_row is the 0-based row of results/processed_balesdent_2018.csv. Rows are
site-level means of workbook rows with one location, labeling duration and land
use; site_id is the workbook Identifier_1 of the site's first row, and the
processed table lists all of its rows (Identifier_1, workbook_rows).

Each model is also exported for the permutation null (02b_permute_data.py) as
{model}_calibration_results_permuted_turnover_balesdent.csv, with the same columns plus a
leading replicate column and the shuffled column's original value: turnover is
shuffled across sites, so turnover is the shuffled value the model was calibrated
to and turnover_original the site's own, while fm_obs, A_r and fnew_obs are the site's own.
The reverse null, with fm_obs shuffled instead (Snakefile rule permute_fm), is
exported as {model}_calibration_results_permuted_fm_balesdent.csv with
--suffixes _permuted_fm; it carries fm_obs_original, and A_r is the apparent age
of the shuffled fm.

With --dataset israd, the ISRaD calibrations (results/03_calibrate_models/israd)
are exported the same way, as {model}_calibration_results[_permuted_turnover]_israd.csv. Each row is a
pseudo-bulk profile and sampling year, identified by entry_name, site_name,
pro_name and sampling_year as in ISRaD; source_row is the 0-based row of
results/israd/israd_turnover.csv. fm_obs refers to the sampling year, and so does
A_r, which is therefore not comparable across years. calibration_status is kept:
profiles sampled after the atmospheric record ends are 'no_atmosphere', with no
parameters. The permutation null is exported as for Balesdent, with
turnover_original.

With --dataset balesdent_depth_resolved, the lognormal layer calibrations
(results/03_calibrate_models/depth_resolved; no other model is fit to layers) are
exported as lognormal_calibration_results[_permuted_{column}]_balesdent_depth_resolved.csv,
for the real data and the profile-swap nulls of 02d_permute_layer_profiles.py,
with {column} turnover, fm or turnover_fm. Each row is a reported Balesdent
layer, identified by profile_id, layer, coordinates, depth bounds (z_top_cm,
z_bottom_cm) and land_use; source_row is the 0-based row of
results/all_sites_14C_turnover_depth_resolved.csv. Like the bulk export, rows
carry the layer's fnew_obs and labeling_duration, which are never shuffled. The
nulls carry the _original value of each shuffled column and the profile it was
taken from (turnover_donor_profile_id, fm_donor_profile_id).
calibration_status is kept: layers without turnover or fm (mostly below 100 cm,
or with a donor too shallow to cover them) are 'invalid_input', with no
parameters.

Run from the project root directory:
    python notebooks/04_export_calibration_results.py [--dataset israd|balesdent_depth_resolved] [--suffixes _permuted_fm]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soil_diskin.constants import LAMBDA_14C

SITES_PATH = Path('results/processed_balesdent_2018.csv')
CALIBRATION_DIR = Path('results/03_calibrate_models')
OUT_DIR = Path('results/04_calibration_exports')
ISRAD_CALIBRATION_DIR = CALIBRATION_DIR/'israd'
ISRAD_IDENTIFIERS = ['entry_name', 'site_name', 'pro_name', 'sampling_year', 'latitude', 'longitude']
DEPTH_CALIBRATION_DIR = CALIBRATION_DIR/'depth_resolved'
DEPTH_IDENTIFIERS = ['profile_id', 'layer', 'latitude', 'longitude', 'z_top_cm', 'z_bottom_cm', 'land_use']
DEPTH_SUFFIXES = ['', '_permuted_turnover', '_permuted_fm', '_permuted_turnover_fm']
DONOR_COLUMNS = ['turnover_donor_profile_id', 'fm_donor_profile_id']

# name: (calibration file, {output column: input column})
MODELS = {
    'powerlaw': ('powerlaw_model_optimization_results.csv',
                 {'t_min': 't_min', 't_max': 't_max',
                  'model_T': 'model_T', 'model_A': 'model_A'}),
    'lognormal': ('lognormal_model_optimization_results.csv',
                  {'mu': 'mu', 'sigma': 'sigma',
                   'model_T': 'model_T', 'model_A': 'model_A'}),
}
OBSERVATIONS = ['turnover', 'fm_obs']
# Balesdent 13C labeling observations, {output column: processed sites column}; never shuffled.
LABELING = {'fnew_obs': 'total_fnew', 'labeling_duration': 'Duration_labeling'}
DEPTH_LABELING = {'fnew_obs': 'fnew_obs', 'labeling_duration': 'Duration_labeling'}  # the layer tables' names


def observation_columns(calibration):
    """OBSERVATIONS, each followed by its original value where the permutation null shuffled it."""
    return [c for name in OBSERVATIONS for c in [name, f'{name}_original'] if c in calibration]


def apparent_radiocarbon_age(fm):
    """Apparent radiocarbon age in years; NaN unless fm is positive and finite."""
    fm = pd.to_numeric(fm, errors='coerce').astype(float)
    return -np.log(fm.where(fm > 0)) / LAMBDA_14C


def export_model(sites, calibration_path, columns):
    """Combine site identifiers with one model's calibration results.

    Long-format calibrations (permutation replicates) give each row's site in
    site_index; otherwise rows follow the processed sites in order.
    """
    calibration = pd.read_csv(calibration_path)
    if 'site_index' in calibration:
        rows = calibration['site_index'].to_numpy()
    else:
        # Calibration scripts preserve the order of the processed sites.
        if len(calibration) != len(sites):
            raise ValueError(f'{calibration_path} has {len(calibration)} rows; '
                             f'{SITES_PATH} has {len(sites)}')
        rows = sites.index.to_numpy()
    for name, source in [('Latitude', 'latitude'), ('Longitude', 'longitude')]:
        if name in calibration and not np.allclose(calibration[name], sites.loc[rows, name], equal_nan=True):
            raise ValueError(f'{calibration_path} {name} does not match {SITES_PATH} row order')
    out = pd.DataFrame({'source_row': rows, 'site_id': sites.loc[rows, 'site_id'].to_numpy(),
                        'latitude': sites.loc[rows, 'Latitude'].to_numpy(),
                        'longitude': sites.loc[rows, 'Longitude'].to_numpy()})
    if 'replicate' in calibration:
        out.insert(0, 'replicate', calibration['replicate'])
    for name in observation_columns(calibration):
        out[name] = calibration[name]
    out['A_r'] = apparent_radiocarbon_age(out.fm_obs)
    for name, source in LABELING.items():
        out[name] = sites.loc[rows, source].to_numpy()
    for name, source in columns.items():
        out[name] = calibration[source]
    return out


def export_with_identifiers(calibration_path, columns, identifiers, row_column='site_index', labeling=None):
    """One model's calibration with the identifiers it carries (ISRaD profiles, Balesdent layers).

    These calibrations carry every column of their input table, so no join is
    needed. Permutation replicates give each row's source row in row_column.
    labeling, {output column: input column}, adds the 13C labeling observations;
    the donor profiles of the layer nulls are added where present.
    """
    calibration = pd.read_csv(calibration_path, dtype={name: str for name in ['profile_id', *DONOR_COLUMNS]})
    out = pd.DataFrame(index=calibration.index)
    if 'replicate' in calibration:
        out['replicate'] = calibration['replicate']
        out['source_row'] = calibration[row_column]
    else:
        out['source_row'] = calibration.index
    donors = [name for name in DONOR_COLUMNS if name in calibration]
    for name in identifiers + observation_columns(calibration) + donors:
        out[name] = calibration[name]
    out['A_r'] = apparent_radiocarbon_age(out.fm_obs)
    for name, source in (labeling or {}).items():
        out[name] = calibration[source]
    for name, source in columns.items():
        out[name] = calibration[source]
    out['calibration_status'] = calibration['calibration_status']
    return out


def main_israd(calibration_dir=ISRAD_CALIBRATION_DIR, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model, (filename, columns) in MODELS.items():
        for suffix in ['', '_permuted_turnover']:
            out = export_with_identifiers(Path(calibration_dir)/filename.replace('.csv', f'{suffix}.csv'), columns,
                                          ISRAD_IDENTIFIERS)
            path = out_dir/f'{model}_calibration_results{suffix}_israd.csv'
            out.to_csv(path, index=False)
            print(f'Wrote {path} ({len(out)} rows)')


def main_depth_resolved(calibration_dir=DEPTH_CALIBRATION_DIR, out_dir=OUT_DIR, suffixes=DEPTH_SUFFIXES):
    """Export the lognormal layer calibrations for each suffix ('' is the real data)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename, columns = MODELS['lognormal']
    for suffix in suffixes:
        out = export_with_identifiers(Path(calibration_dir)/filename.replace('.csv', f'{suffix}.csv'), columns,
                                      DEPTH_IDENTIFIERS, row_column='layer_index', labeling=DEPTH_LABELING)
        path = out_dir/f'lognormal_calibration_results{suffix}_balesdent_depth_resolved.csv'
        out.to_csv(path, index=False)
        print(f'Wrote {path} ({len(out)} rows)')


def main(sites_path=SITES_PATH, calibration_dir=CALIBRATION_DIR, out_dir=OUT_DIR, suffixes=('', '_permuted_turnover')):
    """Export each model's calibration file for each suffix ('' is the real data)."""
    sites = pd.read_csv(sites_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model, (filename, columns) in MODELS.items():
        for suffix in suffixes:
            calibration_path = Path(calibration_dir)/filename.replace('.csv', f'{suffix}.csv')
            out = export_model(sites, calibration_path, columns)
            path = out_dir/f'{model}_calibration_results{suffix}_balesdent.csv'
            out.to_csv(path, index=False)
            print(f'Wrote {path} ({len(out)} rows)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=['balesdent', 'israd', 'balesdent_depth_resolved'], default='balesdent')
    parser.add_argument('--sites', type=Path, default=SITES_PATH, help='Balesdent sites (bulk balesdent only)')
    parser.add_argument('--calibration-dir', type=Path, help='default: by dataset')
    parser.add_argument('--output-dir', type=Path, default=OUT_DIR)
    parser.add_argument('--suffixes', nargs='+',
                        help="calibration file suffixes to export, '' for the real data (not used for israd); "
                             "default: the real data and every null of the dataset")
    args = parser.parse_args()
    if args.dataset == 'israd':
        main_israd(args.calibration_dir or ISRAD_CALIBRATION_DIR, args.output_dir)
    elif args.dataset == 'balesdent_depth_resolved':
        main_depth_resolved(args.calibration_dir or DEPTH_CALIBRATION_DIR, args.output_dir,
                            args.suffixes or DEPTH_SUFFIXES)
    else:
        main(args.sites, args.calibration_dir or CALIBRATION_DIR, args.output_dir,
             args.suffixes or ['', '_permuted_turnover'])
