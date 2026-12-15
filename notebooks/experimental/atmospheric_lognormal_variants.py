"""Refit Figure 4 with Hua/Graven atmospheric forcing and the existing fitter.

Run: snakemake --snakefile notebooks/experimental/Snakefile.atmospheric --cores 4
Uses the prepared Figure 4 observations, stock scenarios and input allocation.
Only atmospheric forcing changes; original results are read, never overwritten.
"""
import argparse
from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from joblib import Parallel, delayed

from notebooks.fig3 import plot_panel
from notebooks.plot_atmospheric_radiocarbon_comparison import load_hua, load_graven
from notebooks.viz import color_palette
from soil_diskin.continuum_models import LognormalDisKin
from soil_diskin.experimental.lognormal import cached_radiocarbon, lognormal_radiocarbon
from soil_diskin.radiocarbon_utils import load_atm14c
from soil_diskin.run_output import run_record
from soil_diskin.utils import file_digest
from notebooks.experimental.figure_paths import add_figure_arguments, claim_figure_files, figure_dir_for

ROOT = Path(__file__).resolve().parents[2]
fit_observation = import_module('soil_diskin.experimental.lognormal').fit_observation
generate_predictions = import_module('notebooks.04_collect_continuum_model_predictions').generate_predictions
OUTPUT = ROOT / 'results/atmospheric_lognormal'
# The default run's figure (Snakefile.atmospheric's output); another --output-dir gets its own folder.
FIGURE = ROOT / 'figures/experimental/fig4_atmospheric_forcing'
RAW = ROOT / 'data/atmospheric_radiocarbon'
INPUTS = {'bulk': ROOT / 'results/all_sites_14C_turnover.csv',
          'layered': ROOT / 'results/all_sites_14C_turnover_depth_resolved.csv'}
BASELINES = {'bulk': ROOT / 'results/04_model_predictions/lognormal_model_predictions.csv',
             'layered': ROOT / 'results/04_model_predictions/depth_resolved/lognormal_model_predictions.csv'}
TITLES = {'original': 'Original atmosphere', 'hua_2022': 'Hua et al. 2022', 'graven_2017': 'Graven et al. 2017'}
REGIONS = {'hua_2022': ['nh', 'sh'], 'graven_2017': ['nh', 'tropics', 'sh']}
FIT_COLUMNS = ['mu', 'sigma', 'pred', 'model_turnover_years', 'fm_pred',
               'turnover_relative_residual', 'fm_residual', 'objective']


def atmospheric_regions(latitude, source):
    latitude = np.asarray(latitude, dtype=float)
    if not np.isfinite(latitude).all() or np.any(np.abs(latitude) > 90):
        raise ValueError('Every observation needs a finite latitude in [-90, 90]')
    if source == 'hua_2022':
        return np.where(latitude >= 0, 'nh', 'sh')
    if source == 'graven_2017':
        return np.where(latitude > 30, 'nh', np.where(latitude < -30, 'sh', 'tropics'))
    raise ValueError(f'Unknown atmospheric source: {source}')


def splice_history(original, modern):
    """Preserve the ancient record; use annual source Delta14C from its first year."""
    modern = modern.dropna().sort_index()
    if (not len(modern) or modern.index.duplicated().any()
            or not np.isfinite(modern.to_numpy()).all()
            or not np.all(np.diff(modern.index) == 1) or 2000 not in modern.index):
        raise ValueError('Modern atmosphere must have consecutive annual values including 2000')
    old = original.loc[original.year < modern.index.min(), ['year', 'Delta_14C']]
    new = modern.rename('Delta_14C').rename_axis('year').reset_index()
    combined = pd.concat([old, new], ignore_index=True).sort_values('year', ascending=False)
    if combined.year.duplicated().any() or not np.all(np.diff(combined.year) == -1):
        raise ValueError('Spliced atmosphere must have unique consecutive years')
    combined['years_before_present'] = combined.year.max() - combined.year
    combined['years_before_2000'] = 2000 - combined.year
    combined['R_14C'] = 1 + combined.Delta_14C / 1000
    return combined.reset_index(drop=True)


def prepare_atmospheres(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    original = read_output(ROOT / 'data/14C_atm.csv', header=0, names=['year', 'Delta_14C'])
    if source == 'hua_2022':
        values = load_hua(RAW / 'hua_2022_monthly.xls')
        curves = {region: values[f'hua_{region}_mean'] for region in REGIONS[source]}
    else:
        values = load_graven(RAW / 'graven_2017_supplement.zip')
        curves = {region: values[f'graven_{region}'] for region in REGIONS[source]}
    metadata = {}
    baseline = load_atm14c(ROOT / 'data/14C_atm_annot.csv')
    for region, curve in curves.items():
        history = splice_history(original, curve)
        path = destination / f'atmosphere_{region}.csv'
        history.to_csv(path, index=False)
        atmosphere = load_atm14c(path)
        # Existing ancient-tail normalization must not move when recent years are added.
        np.testing.assert_allclose(atmosphere.tail_fm, baseline.tail_fm, rtol=0, atol=1e-14)
        ancient = atmosphere.ages > 2000 - curve.index.min()
        np.testing.assert_array_equal(atmosphere.ages[ancient], baseline.ages[ancient])
        np.testing.assert_allclose(atmosphere.fm[ancient], baseline.fm[ancient], rtol=0, atol=1e-14)
        metadata[region] = {'path': str(path), 'sha256': file_digest(path),
                            'new_source_start_year': int(curve.index.min()),
                            'new_source_end_year': int(curve.index.max()),
                            'oldest_calendar_year': int(history.year.min()),
                            'ancient_tail_R': atmosphere.tail_fm}
    return metadata


def refit_group(sites, atmosphere, evaluator, n_jobs):
    """Reuse 03b's optimizer and all three stock scenarios without changing selection."""
    out = sites.copy()
    for column, suffix in [('turnover', ''), ('turnover_q05', '_05'), ('turnover_q95', '_95')]:
        out[[name + suffix for name in FIT_COLUMNS]] = np.nan
        out['calibration_status' + suffix] = 'invalid_input'
        if column not in sites:
            continue
        valid = np.isfinite(sites[[column, 'fm']]).all(axis=1) & sites[column].gt(0) & sites.fm.gt(0)
        print(f'  {column}: {valid.sum()} fits', flush=True)
        if valid.any():
            fits = Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(fit_observation)(atmosphere, evaluator, tau, fm)
                for tau, fm in sites.loc[valid, [column, 'fm']].itertuples(index=False, name=None))
            fitted = pd.DataFrame(fits, index=sites.index[valid]).add_suffix(suffix)
            out.loc[valid, fitted.columns] = fitted
    return out


def validate_forward(fits, atmosphere):
    """Check representative final fits against the independent adaptive integrator."""
    valid = fits.dropna(subset=['mu', 'sigma'])
    if valid.empty:
        return 0.
    indices = {valid.index[0], valid.sigma.idxmin(), valid.sigma.idxmax(),
               valid.model_turnover_years.idxmin(), valid.model_turnover_years.idxmax()}
    errors = []
    for index in sorted(indices):
        row = valid.loc[index]
        adaptive = lognormal_radiocarbon(atmosphere, row.model_turnover_years, row.pred, rtol=1e-9)
        errors.append(abs(adaptive - row.fm_pred))
    if max(errors) > 1e-6:
        raise ArithmeticError(f'Cached/adaptive forward discrepancy: {max(errors):.3g}')
    return float(max(errors))


def draw_results(tables, output):
    """Same Figure 4 scatter, stock uncertainty and scores, with common rows per model."""
    metrics = []
    with plt.style.context(ROOT / 'notebooks/style.mpl'):
        plt.rcParams.update({'axes.titlesize': 10, 'axes.labelsize': 9,
                             'xtick.labelsize': 8, 'ytick.labelsize': 8,
                             'pdf.fonttype': 42, 'svg.fonttype': 'none'})
        sources = list(tables)
        fig, axes = plt.subplots(2, len(sources), figsize=(3.45 * len(sources), 6.9),
                                  squeeze=False, sharex=True, sharey=True)
        for row, (dataset, observed, stock, name, color) in enumerate([
            ('bulk', 'total_fnew', 'C_data_source', 'Bulk soil', color_palette()['dark_blue']),
            ('layered', 'fnew_obs', 'stock_source', 'Depth-resolved', color_palette()['blue']),
        ]):
            common = np.logical_and.reduce([
                np.isfinite(tables[source][dataset][[observed, 'predicted_fnew']]).all(axis=1).to_numpy()
                for source in sources])
            if common.sum() < 2:
                raise ValueError(f'Fewer than two common evaluation pairs for {dataset}')
            reference = tables[sources[0]][dataset]
            for col, source in enumerate(sources):
                table = tables[source][dataset]
                np.testing.assert_allclose(table[observed], reference[observed], equal_nan=True)
                panel = plot_panel(axes[row, col], table.loc[common], observed, stock,
                                   f'{TITLES[source]}\n{name}', color)
                # Show the small differences that Figure 4's two-digit scores hide.
                axes[row, col].texts[-1].set_text(
                    f'N = {panel["N"]}\nRMSE = {panel["RMSE"]:.4f}\nKGE = {panel["KGE"]:.4f}')
                finite = np.isfinite(table[[observed, 'predicted_fnew']]).all(axis=1)
                metrics.append({'source': source, 'model': dataset, 'available_pairs': int(finite.sum()), **panel})
                axes[row, col].text(-.12, 1.08, chr(65 + row * len(sources) + col),
                                    transform=axes[row, col].transAxes, fontsize=11, fontweight='bold')
                if col == 0:
                    axes[row, col].set_ylabel(r'predicted F$_{new}$')
        fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.91, wspace=.15, hspace=.43)
        output.parent.mkdir(parents=True, exist_ok=True)
        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(output.with_suffix('.' + extension), dpi=300, bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(metrics).to_csv(output.with_suffix('.csv'), index=False)
    print(pd.DataFrame(metrics)[['source', 'model', 'N', 'RMSE', 'KGE']].to_string(index=False), flush=True)


def fit_variant(source, output_dir, n_jobs):
    destination = output_dir / source
    destination.mkdir(parents=True, exist_ok=True)
    tables = {name: read_output(path, dtype={'profile_id': str}) for name, path in INPUTS.items()}
    bulk_observations = read_output(ROOT / 'results/processed_balesdent_2018.csv')
    np.testing.assert_allclose(tables['bulk'][['Latitude', 'Longitude']], bulk_observations[['Latitude', 'Longitude']])
    for name, sites in tables.items():
        sites['source_row'] = np.arange(len(sites))
        sites['atmospheric_source'] = source
        sites['atmospheric_region'] = atmospheric_regions(sites['Latitude' if name == 'bulk' else 'latitude'], source)
    inputs = [*INPUTS.values(), ROOT / 'results/processed_balesdent_2018.csv',
              ROOT / 'data/14C_atm.csv', ROOT / 'data/14C_atm_annot.csv',
              RAW / ('hua_2022_monthly.xls' if source == 'hua_2022' else 'graven_2017_supplement.zip'),
              Path(__file__), ROOT / 'soil_diskin/experimental/lognormal.py',
              ROOT / 'notebooks/04_collect_continuum_model_predictions.py',
              ROOT / 'soil_diskin/experimental/lognormal.py', ROOT / 'soil_diskin/continuum_models.py']
    metadata = {
        'atmospheric_source': source, 'reference_year': 2000,
        'inputs': {str(path.relative_to(ROOT)): file_digest(path) for path in inputs},
        'conversion': 'R_14C = 1 + Delta14C/1000, matching the existing target and model convention.',
        'interpolation': 'Existing piecewise-constant interpolation in years before 2000; years after 2000 excluded by loader.',
        'ancient_history': 'Original CSV before the source starts; unchanged constant ancient tail.',
        'hua_aggregation': 'Annual mean of available months, then equal-weight mean of 3 NH or 2 SH zones, as in the comparison figure; not area weighted.',
        'region_assignment': 'Hua: latitude >=0 NH, <0 SH. Graven: >30 NH, <-30 SH, otherwise tropics.',
        'calibration': 'Existing three-start optimizer, bounds and higher-sigma exact-solution preference. Observed f_new is not fitted.',
        'datasets': {},
    }
    with run_record(destination / 'run.json', metadata):
        metadata['atmospheres'] = prepare_atmospheres(source, destination / 'atmospheres')
        fitted = {name: [] for name in tables}
        errors = []
        for region in REGIONS[source]:
            if not any(sites.atmospheric_region.eq(region).any() for sites in tables.values()):
                continue
            print(f'{source}, {region}: preparing atmospheric quadrature', flush=True)
            atmosphere = load_atm14c(destination / 'atmospheres' / f'atmosphere_{region}.csv')
            evaluator = cached_radiocarbon(atmosphere)
            for name, sites in tables.items():
                group = sites.loc[sites.atmospheric_region.eq(region)]
                if group.empty:
                    continue
                print(f'{source}, {region}, {name}: {len(group)} observations', flush=True)
                result = refit_group(group, atmosphere, evaluator, n_jobs)
                errors.append(validate_forward(result, atmosphere))
                fitted[name].append(result)
        for name, groups in fitted.items():
            fits = pd.concat(groups).sort_index()
            np.testing.assert_array_equal(fits.source_row, np.arange(len(tables[name])))
            fits.to_csv(destination / f'{name}_fits.csv', index=False)
            if name == 'bulk':
                for column in bulk_observations:
                    if column not in fits:
                        fits[column] = bulk_observations[column]
            predictions = generate_predictions(LognormalDisKin, fits, ['mu', 'sigma'], fits)
            predictions.to_csv(destination / f'{name}_predictions.csv', index=False)
            metadata['datasets'][name] = {
                'rows': len(fits), 'regions': fits.atmospheric_region.value_counts().to_dict(),
                'status': {suffix or 'central': fits['calibration_status' + suffix].value_counts().to_dict()
                           for suffix in ['', '_05', '_95']},
            }
        metadata['max_sampled_cached_vs_adaptive_fm_error'] = max(errors)


def plot_variants(output_dir, overwrite_figures=False):
    output_dir = Path(output_dir)
    figure = FIGURE if output_dir.resolve() == OUTPUT.resolve() else figure_dir_for(output_dir) / FIGURE.name
    claim_figure_files([figure.with_suffix('.' + extension) for extension in ('png', 'pdf', 'svg', 'csv')],
                       overwrite_figures)
    tables = {'original': {name: read_output(path) for name, path in BASELINES.items()}}
    for source in REGIONS:
        tables[source] = {name: read_output(output_dir / source / f'{name}_predictions.csv') for name in INPUTS}
    for name, baseline in tables['original'].items():
        keys = ['Latitude', 'Longitude', 'Duration_labeling'] if name == 'bulk' else ['profile_id', 'z_top_cm', 'z_bottom_cm', 'Duration_labeling']
        for source in REGIONS:
            pd.testing.assert_frame_equal(baseline[keys], tables[source][name][keys], check_dtype=False)
    draw_results(tables, figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fit', 'plot'])
    parser.add_argument('--source', choices=list(REGIONS))
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--n-jobs', type=int, default=4)
    add_figure_arguments(parser, figure_dir=False)
    args = parser.parse_args()
    if args.action == 'fit':
        if args.source is None:
            parser.error('fit requires --source')
        fit_variant(args.source, args.output_dir, args.n_jobs)
    else:
        plot_variants(args.output_dir, args.overwrite_figures)
