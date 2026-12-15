"""Experimental Figure 4 without a depth cutoff; constant Shi radiocarbon below 1 m.

Run from the repository root:
    .venv/bin/python -m notebooks.experimental.depth_no_cutoff --n-jobs 4

Reuses saved stocks/NPP and the existing lognormal fitter and Figure 4 scoring.
The exponential input component is normalized over 0–infinity. No new stocks
are imputed. Observed f_new is used only for evaluation.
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
import xarray as xr

from notebooks.fig3 import plot_panel
from notebooks.viz import color_palette
from soil_diskin.continuum_models import LognormalDisKin
from soil_diskin.experimental.lognormal import lognormal_radiocarbon
from soil_diskin.radiocarbon_utils import load_atm14c
from soil_diskin.run_output import require_empty_output, run_record
from notebooks.experimental.figure_paths import add_figure_arguments, run_figure_dir
from soil_diskin.utils import file_digest

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'results/all_sites_14C_turnover_depth_resolved.csv'
BASELINE = ROOT / 'results/04_model_predictions/depth_resolved/lognormal_model_predictions.csv'
BULK = ROOT / 'results/04_model_predictions/lognormal_model_predictions.csv'
SHI = ROOT / 'data/shi_2020/global_delta_14C.nc'
OUTPUT = ROOT / 'results/experimental/depth_no_cutoff'
from soil_diskin.experimental import lognormal as calibration  # noqa: E402
from soil_diskin.experimental import site_inputs as turnover  # noqa: E402
generate_predictions = import_module('notebooks.04_collect_continuum_model_predictions').generate_predictions


def prepare_layers(layers, delta, filled):
    """Integrate full intervals, with a constant 99–100 cm radiocarbon tail."""
    out = layers.copy()
    top, bottom = layers[['z_top_cm', 'z_bottom_cm']].to_numpy(float).T
    valid = np.isfinite([top, bottom]).all(axis=0) & (top >= 0) & (bottom > top)
    depth = np.arange(100)
    overlap = np.maximum(0, np.minimum(bottom[:, None], depth+1)-np.maximum(top[:, None], depth))
    tail = np.maximum(0, bottom-np.maximum(top, 100))
    thickness = np.where(valid, bottom-top, np.nan)
    integral = (np.where(overlap > 0, delta, 0)*overlap).sum(axis=1)
    integral += np.where(tail > 0, delta[:, -1], 0)*tail
    out['14C'] = integral/thickness
    out['fm'] = out['14C']/1000+1
    out['radiocarbon_depth_extrapolated'] = valid & (tail > 0)
    out['radiocarbon_extrapolated_fraction'] = tail/thickness
    out['radiocarbon_spatially_filled'] = valid & (
        (filled & (overlap > 0)).any(axis=1) | (filled[:, -1] & (tail > 0)))

    npp, h, surface, fraction = layers[
        ['npp_kg_m2_yr', 'input_depth_cm', 'surface_fraction', 'soil_npp_fraction']].to_numpy(float).T
    valid_input = (valid & np.isfinite([npp, h, surface, fraction]).all(axis=0)
                   & (npp > 0) & (h > 0) & (surface >= 0) & (surface < 1)
                   & (fraction > 0) & (fraction <= 1))
    weights = (1-surface)*np.exp(-top/h)*-np.expm1(-(bottom-top)/h)
    weights += surface*np.maximum(0, np.minimum(bottom, 10)-top)/10
    out['input_kg_m2_yr'] = np.where(valid_input, npp*fraction*weights, np.nan)
    out['npp_distribution'] = 'surface_plus_exponential_0_to_infinity'
    for suffix in ['', '_q05', '_q95']:
        if 'stock_kg_m2'+suffix in out:
            out['turnover'+suffix] = out['stock_kg_m2'+suffix]/out.input_kg_m2_yr.where(out.input_kg_m2_yr.gt(0))
    return out


def draw_results(baseline, experiment, bulk, output, figures):
    """Use Figure 4's scoring/bars; identify the added intervals in orange."""
    palette = color_palette()
    deep = experiment.z_bottom_cm.gt(100)
    def finite(table):
        return np.isfinite(table[['fnew_obs', 'predicted_fnew']]).all(axis=1)

    common = finite(baseline) & finite(experiment) & ~deep
    groups = [
        ('bulk_reference', bulk, 'total_fnew', 'C_data_source', 'Bulk soil reference'),
        ('baseline_cutoff', baseline, 'fnew_obs', 'stock_source', 'Current: intervals within 0–100 cm'),
        ('no_cutoff_all', experiment, 'fnew_obs', 'stock_source', 'Experimental: all depths'),
        ('baseline_common_shallow', baseline.loc[common], 'fnew_obs', 'stock_source', 'Current: matched shallow intervals'),
        ('no_cutoff_common_shallow', experiment.loc[common], 'fnew_obs', 'stock_source', 'Experimental: matched shallow intervals'),
        ('no_cutoff_deep', experiment.loc[deep], 'fnew_obs', 'stock_source', 'Added intervals extending below 1 m'),
        ('no_cutoff_crossing', experiment.loc[deep & experiment.z_top_cm.lt(100)], 'fnew_obs', 'stock_source', 'Crossing 1 m'),
        ('no_cutoff_wholly_deep', experiment.loc[experiment.z_top_cm.ge(100)], 'fnew_obs', 'stock_source', 'Starting at or below 1 m'),
    ]
    metrics = []
    with plt.style.context(ROOT / 'notebooks/style.mpl'):
        plt.rcParams.update({'axes.titlesize': 10, 'axes.labelsize': 9,
                             'xtick.labelsize': 8, 'ytick.labelsize': 8,
                             'pdf.fonttype': 42, 'svg.fonttype': 'none'})
        fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.5), sharex=True, sharey=True)
        for index, (name, table, observed, stock, title) in enumerate(groups):
            if index < 6:
                ax = axes.flat[index]
            else:
                scratch, ax = plt.subplots()
            color = palette['dark_blue'] if index == 0 else palette['blue']
            values = plot_panel(ax, table, observed, stock, title, color, metric_digits=4)
            metrics.append({'comparison': name, **values})
            if index == 2:
                added = table.loc[deep & finite(table)]
                ax.scatter(added.fnew_obs, added.predicted_fnew, s=28, marker='o',
                           facecolors='none', edgecolors='#d25e00', linewidths=1.1,
                           label=f'Extends below 1 m (n={len(added)})', zorder=3)
                ax.legend(loc='lower right', fontsize=7, frameon=False)
            if index < 6:
                ax.text(-.14, 1.06, 'ABCDEF'[index], transform=ax.transAxes,
                        fontsize=11, fontweight='bold')
                if index % 3 == 0:
                    ax.set_ylabel(r'predicted F$_{new}$')
            else:
                plt.close(scratch)
        fig.suptitle('Experimental depth extension — lognormal model', fontsize=13, y=.985)
        fig.text(.5, .018, 'Below 1 m: Shi 99–100 cm radiocarbon held constant. Inputs normalized over 0–∞.\n'
                 'Full sampled intervals; equal weight per interval. Pooled descriptive scores.',
                 ha='center', fontsize=9)
        fig.subplots_adjust(left=.065, right=.985, bottom=.13, top=.90, wspace=.19, hspace=.38)
        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(figures / f'fig4_depth_no_cutoff.{extension}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(metrics).to_csv(output / 'metrics.csv', index=False)
    print(pd.DataFrame(metrics)[['comparison', 'N', 'RMSE', 'KGE']].to_string(index=False), flush=True)


def validate_fits(fits):
    """Independently check deep/shallow extremes against adaptive quadrature."""
    atmosphere = load_atm14c(calibration.ATM_PATH)
    diagnostics = []
    for suffix in ['', '_05', '_95']:
        valid = fits.dropna(subset=['mu'+suffix, 'sigma'+suffix])
        if valid.empty:
            continue
        indices = {valid['sigma'+suffix].idxmin(), valid['sigma'+suffix].idxmax(),
                   valid['model_turnover_years'+suffix].idxmax(), valid.z_bottom_cm.idxmax()}
        for index in sorted(indices):
            row = valid.loc[index]
            fm = lognormal_radiocarbon(atmosphere, row['model_turnover_years'+suffix],
                                      row['pred'+suffix], rtol=1e-9)
            error = abs(fm-row['fm_pred'+suffix])
            if error > 1e-6:
                raise ArithmeticError(f'Adaptive radiocarbon discrepancy at row {index}: {error}')
            diagnostics.append({'source_row': int(index), 'scenario': suffix or 'central', 'fm_error': float(error)})
    return diagnostics


def main(output_dir=OUTPUT, n_jobs=4, figure_dir=None, overwrite_figures=False):
    output_dir = Path(output_dir)
    require_empty_output(output_dir)
    figures = run_figure_dir(output_dir, figure_dir, overwrite_figures)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [INPUT, INPUT.with_suffix('.json'), BASELINE, BULK, SHI,
             ROOT / calibration.ATM_PATH, Path(__file__), Path(calibration.__file__),
             Path(turnover.__file__), ROOT / 'notebooks/fig3.py',
             ROOT / 'notebooks/04_collect_continuum_model_predictions.py',
             ROOT / 'soil_diskin/experimental/lognormal.py', ROOT / 'soil_diskin/continuum_models.py']
    metadata = {
        'sources': {str(path.relative_to(ROOT)): file_digest(path) for path in paths},
        'radiocarbon_tail': 'Hold each site 99–100 cm Shi delta14C constant below 100 cm; full-interval thickness mean.',
        'input_allocation': 'Saved h/surface fraction/soil NPP fraction; exponential normalized over 0–infinity.',
        'stocks_npp_observations': 'Reused unchanged from current depth-resolved input; no additional stock imputation.',
        'calibration': '03b optimizer as before the refactor (soil_diskin.experimental.lognormal.calibrate_table), three starts, bounds, atmosphere and independent stock scenarios. f_new evaluation only.',
        'evaluation': 'Existing Figure 4 pooled equal-interval RMSE/KGE; shallow matched cohort and newly included intervals also scored.',
    }
    with run_record(output_dir / 'run.json', metadata):
        if file_digest(SHI, 'md5') != turnover.SHI_MD5:
            raise ValueError('Unexpected Shi radiocarbon source')
        layers = read_output(INPUT, dtype={'profile_id': str}, float_precision='round_trip')
        baseline = read_output(BASELINE, dtype={'profile_id': str}, float_precision='round_trip')
        keys = ['profile_id', 'layer', 'z_top_cm', 'z_bottom_cm', 'Duration_labeling', 'fnew_obs']
        pd.testing.assert_frame_equal(layers[keys], baseline[keys])
        print('Sampling the existing Shi raster, preserving its spatial filling', flush=True)
        sites = layers[['latitude', 'longitude']].drop_duplicates().reset_index(drop=True)
        rows = layers[['latitude', 'longitude']].merge(
            sites.assign(site_index=sites.index), how='left', validate='many_to_one').site_index.to_numpy()
        with xr.open_dataset(SHI) as shi:
            delta, filled = turnover.sample_radiocarbon(shi, sites)
        prepared = prepare_layers(layers, delta[rows], filled[rows])
        shallow = layers.z_top_cm.ge(0) & layers.z_bottom_cm.le(100) & layers.z_bottom_cm.gt(layers.z_top_cm)
        np.testing.assert_allclose(prepared.loc[shallow, 'fm'], layers.loc[shallow, 'fm'],
                                   rtol=0, atol=1e-14, equal_nan=True)
        fixed = keys + ['stock_kg_m2', 'stock_kg_m2_q05', 'stock_kg_m2_q95', 'npp_kg_m2_yr']
        pd.testing.assert_frame_equal(prepared[fixed], layers[fixed])
        source = output_dir / 'all_sites_14C_turnover.csv'
        prepared.to_csv(source, index=False)
        metadata['input_fraction_below_1m'] = sorted(set(
            ((1-layers.surface_fraction)*np.exp(-100/layers.input_depth_cm)).tolist()))
        calibration.calibrate_table(n_jobs=n_jobs, sites_path=source, out_dir=output_dir / 'calibration')
        fits = read_output(output_dir / 'calibration/03b_lognormal_predictions_calcurve_python.csv', dtype={'profile_id': str})
        metadata['adaptive_forward_checks'] = validate_fits(fits)
        predictions = generate_predictions(LognormalDisKin, fits, ['mu', 'sigma'], fits)
        predictions.to_csv(output_dir / 'lognormal_model_predictions.csv', index=False)
        deep = predictions.radiocarbon_depth_extrapolated
        for name, mask in [('all', np.ones(len(fits), dtype=bool)), ('within_1m', ~deep), ('extends_below_1m', deep)]:
            group = fits.loc[mask]
            metadata[name] = {'rows': len(group),
                'statuses': {suffix or 'central': group['calibration_status'+suffix].value_counts().to_dict()
                             for suffix in ['', '_05', '_95']},
                'max_abs_turnover_relative_residual': float(group.turnover_relative_residual.abs().max()),
                'max_abs_fm_residual': float(group.fm_residual.abs().max())}
        predictions.loc[deep].to_csv(output_dir / 'deeper_intervals.csv', index=False)
        figures.mkdir(parents=True, exist_ok=True)
        draw_results(baseline, predictions, read_output(BULK), output_dir, figures)
        metadata['outputs'] = {str(path.relative_to(output_dir)): file_digest(path)
                               for path in output_dir.rglob('*') if path.is_file() and path.name != 'run.json'}
    print(f'Completed experimental run: {output_dir}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--n-jobs', type=int, default=4)
    add_figure_arguments(parser)
    main(**vars(parser.parse_args()))
