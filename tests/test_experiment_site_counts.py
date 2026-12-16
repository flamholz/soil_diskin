"""Experiments count the records of their tables instead of expecting a number written in the code.

October's step 01 kept 99 bulk records; main's keeps 101 (two land uses apart at two
locations). An experiment that asserted 99, or wrote 99 into a label or a file name,
failed or mislabelled on the new table. Each loader here runs on synthetic tables of
SEVEN records, a count no code expects, and must still refuse tables that disagree.
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from notebooks.experimental import (
    npp_scaling_sensitivity, plot_age_vs_radiocarbon_age, plot_lognormal_age_collapse,
    plot_median_mode_illustration, plot_sigma_vs_powerlaw_ratio,
)
from soil_diskin.continuum_models import PowerLawDisKin
from soil_diskin.experimental.pipeline_tables import ROOT

N = 7
EXPERIMENTS = sorted((ROOT / 'notebooks/experimental').glob('*.py'))


def sites(n=N):
    """Bulk records; the first two share coordinates, as the split land uses do."""
    rng = np.random.default_rng(n)
    lat = np.r_[-28.67, -28.67, rng.uniform(-40, 50, n - 2)]
    lon = np.r_[153.33, 153.33, rng.uniform(-100, 150, n - 2)]
    return pd.DataFrame({'Latitude': lat, 'Longitude': lon, 'fm': rng.uniform(.8, 1.05, n),
                         'turnover': rng.uniform(5, 40, n), 'Duration_labeling': rng.uniform(5, 100, n),
                         'total_fnew': rng.uniform(.05, .6, n)})


def write(root, relative, table):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def lognormal_fits(table):
    rng = np.random.default_rng(1)
    sigma = rng.uniform(1.5, 3, len(table))
    # mu so that exp(-mu + sigma^2/2) is the record's turnover.
    return table.assign(mu=sigma**2 / 2 - np.log(table.turnover), sigma=sigma,
                        calibration_status='calibrated')


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A repository root holding only synthetic tables; each module reads from it."""
    for module in (plot_sigma_vs_powerlaw_ratio, plot_median_mode_illustration,
                   plot_lognormal_age_collapse, plot_age_vs_radiocarbon_age):
        monkeypatch.setattr(module, 'ROOT', tmp_path)
    for module in (plot_sigma_vs_powerlaw_ratio, plot_median_mode_illustration):
        monkeypatch.setattr(module, 'FITS', tmp_path / 'results/03_calibrate_models')
    monkeypatch.setattr(plot_sigma_vs_powerlaw_ratio, 'STEM',
                        tmp_path / 'figures/experimental' / plot_sigma_vs_powerlaw_ratio.STEM.name)
    (tmp_path / 'figures/experimental').mkdir(parents=True)
    return tmp_path


def fl_fits(table, ratio=50.):
    """FL fits with t_max/t_min = ratio whose T is each record's turnover (T scales with t_min)."""
    t_min = table.turnover / PowerLawDisKin(1., ratio).T
    return table.assign(t_min=t_min, t_max=t_min * ratio)


def loguniform_fits(table, width=10.):
    """Loguniform fits whose T = (1 - exp(-width)) / (width k_min) is each record's turnover."""
    return table.assign(k_min=-np.expm1(-width) / (width * table.turnover), log_width=width)


def bulk_tables(root, n=N, short=None, loguniform=None):
    """Write the bulk tables the loaders read; `short` names one written a record short.

    `loguniform` replaces the loguniform fit table (main's format, for instance)."""
    table = sites(n)
    fits = lognormal_fits(table)
    tables = {
        'results/all_sites_14C_turnover.csv': table,
        'results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv': fits,
        'results/03_calibrate_models/powerlaw_model_optimization_results.csv':
            fl_fits(table).assign(params_valid=True),
        'results/03_calibrate_models/loguniform_model_optimization_results.csv':
            loguniform_fits(table).assign(params_valid=True) if loguniform is None else loguniform,
    }
    z = ((np.log(table.Duration_labeling) + fits.mu - fits.sigma**2 + np.euler_gamma)
         / np.sqrt(fits.sigma**2 + np.pi**2 / 6))
    tables['results/04_model_predictions/lognormal_model_predictions.csv'] = table.assign(
        predicted_fnew=plot_lognormal_age_collapse.standardized_age_cdf(z, fits.sigma))
    for relative, data in tables.items():
        write(root, relative, data.iloc[:-1] if relative == short else data)


def test_sigma_vs_powerlaw_ratio_plots_every_record(root):
    bulk_tables(root)
    plot_sigma_vs_powerlaw_ratio.main()
    saved = pd.read_csv(plot_sigma_vs_powerlaw_ratio.STEM.with_suffix('.csv'))
    assert len(saved) == N
    # New outputs carry no record count in their names.
    assert plot_sigma_vs_powerlaw_ratio.STEM.name == 'sigma_vs_powerlaw_ratio'
    assert plot_age_vs_radiocarbon_age.STEM.name == 'age_vs_radiocarbon_age'


def test_median_mode_and_age_collapse_load_every_record(root):
    bulk_tables(root)
    assert len(plot_median_mode_illustration.load_data()) == N
    assert len(plot_lognormal_age_collapse.load_data()) == N


@pytest.mark.parametrize('short', ['results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv',
                                   'results/04_model_predictions/lognormal_model_predictions.csv'])
def test_a_table_one_record_short_is_still_refused(root, short):
    """Control: counting the table must not loosen the check that every table has every record."""
    bulk_tables(root, short=short)
    with pytest.raises(AssertionError):
        plot_median_mode_illustration.load_data()
    with pytest.raises(AssertionError):
        plot_lognormal_age_collapse.load_data()


def general_powerlaw_inputs(root, n=N, short=False):
    table = sites(n).rename(columns={'fm': 'observed_fm'})
    table.insert(0, 'site_row', range(n))
    for filename, exponent in plot_age_vs_radiocarbon_age.GENERAL_POWERLAWS.values():
        fits = pd.DataFrame({'fm': table.observed_fm, 'turnover': table.turnover, 'beta': exponent,
                             't_min': 1., 't_max': table.turnover * 30, 'params_valid': True, 'fit_success': True})
        write(root, f'results/03_calibrate_models/{filename}', fits.iloc[:-1] if short else fits)
    return table


def test_age_vs_radiocarbon_age_aligns_every_record(root):
    table = general_powerlaw_inputs(root)
    loaded = plot_age_vs_radiocarbon_age.load_general_powerlaws(table)
    assert loaded.groupby('model').size().eq(N).all()


def test_age_vs_radiocarbon_age_refuses_fits_a_record_short(root):
    table = general_powerlaw_inputs(root, short=True)
    with pytest.raises(AssertionError):
        plot_age_vs_radiocarbon_age.load_general_powerlaws(table)


def rothman_tables(results, n=N):
    table = sites(n)
    fits = lognormal_fits(table)
    layers = fits.assign(profile_id=[f'p{i}' for i in range(n)], source_excel_row=range(n),
                         z_top_cm=0., z_bottom_cm=10., fnew_reported=table.total_fnew)
    for folder, data in [('', fits), ('depth_resolved', layers)]:
        write(results, f'03_calibrate_models/{folder}/03b_lognormal_predictions_calcurve_python.csv', data)
        write(results, f'04_model_predictions/{folder}/lognormal_model_predictions.csv',
              data.assign(predicted_fnew=np.linspace(.1, .5, n)))
    write(results, 'all_sites_14C_turnover.csv', table)


def test_rothman_export_takes_every_bulk_record(tmp_path, monkeypatch):
    from importlib import import_module
    rothman = import_module('notebooks.experimental.20261016_rothman_results')
    monkeypatch.setattr(rothman, 'RESULTS', tmp_path / 'results')
    rothman_tables(tmp_path / 'results')
    rothman.main()
    assert len(pd.read_csv(tmp_path / 'results/20261016_rothman_bulk.csv')) == N


def test_rothman_export_refuses_fewer_bulk_fits_than_records(tmp_path, monkeypatch):
    from importlib import import_module
    rothman = import_module('notebooks.experimental.20261016_rothman_results')
    monkeypatch.setattr(rothman, 'RESULTS', tmp_path / 'results')
    rothman_tables(tmp_path / 'results')
    write(tmp_path / 'results', 'all_sites_14C_turnover.csv', sites(N + 1))
    with pytest.raises(ValueError, match=f'Expected {N + 1} valid bulk fits'):
        rothman.main()


def kinetics(n=N, depth=False):
    """The refit at multiplier 1, and the kinetics table its baseline check reads."""
    table = sites(n).rename(columns={'Latitude': 'latitude', 'Longitude': 'longitude',
                                     'turnover': 'turnover_years', 'total_fnew': 'observed'})
    table = table.assign(mu=1., sigma=2., x=np.linspace(-1, 1, n))
    if depth:
        table['source_excel_row'] = np.arange(10, 10 + n)
    return table, table.rename(columns={'x': 'z'})


@pytest.mark.parametrize('cohort', ['bulk', 'depth_resolved'])
def test_npp_baseline_check_passes_on_a_baseline_remade_from_the_current_table(tmp_path, monkeypatch, cohort):
    monkeypatch.setattr(npp_scaling_sensitivity, 'ROOT', tmp_path)
    data, saved = kinetics(depth=cohort == 'depth_resolved')
    # Layers are matched by source_excel_row, so their saved order is free; bulk records by position.
    write(tmp_path, f'figures/experimental/lognormal_kinetics_{cohort}.csv',
          saved.iloc[::-1] if cohort == 'depth_resolved' else saved)
    npp_scaling_sensitivity.verify_baseline(data, 'lognormal', cohort)


@pytest.mark.parametrize('cohort', ['bulk', 'depth_resolved'])
@pytest.mark.parametrize('model, maker', [('lognormal', 'plot_lognormal_kinetics'), ('fl', 'plot_powerlaw_kinetics')])
def test_npp_baseline_from_other_records_names_the_command_that_remakes_it(tmp_path, monkeypatch, cohort, model, maker):
    """October's baselines have 99 bulk records and 635 layers; main's tables have more."""
    monkeypatch.setattr(npp_scaling_sensitivity, 'ROOT', tmp_path)
    data, saved = kinetics(depth=cohort == 'depth_resolved')
    prefix = 'lognormal_kinetics' if model == 'lognormal' else 'powerlaw_alpha1_kinetics'
    write(tmp_path, f'figures/experimental/{prefix}_{cohort}.csv', saved.iloc[:-2])
    with pytest.raises(ValueError, match=f'python -m notebooks.experimental.{maker}'):
        npp_scaling_sensitivity.verify_baseline(data, model, cohort)


def test_npp_baseline_check_still_compares_values(tmp_path, monkeypatch):
    """Control: same records, a different fitted value is still caught."""
    monkeypatch.setattr(npp_scaling_sensitivity, 'ROOT', tmp_path)
    data, saved = kinetics()
    write(tmp_path, 'figures/experimental/lognormal_kinetics_bulk.csv', saved.assign(sigma=2.1))
    with pytest.raises(AssertionError):
        npp_scaling_sensitivity.verify_baseline(data, 'lognormal', 'bulk')


# A count of records written into a label: "99 records", "101 bulk fits", "74 locations".
COUNTED = re.compile(r'\b\d{2,3}[ -](?:(?:bulk|site|measured|complete|full|historical|original|Balesdent|'
                     r'bulk-soil|standardized|turnover/Fm)[ -])*(?:records?|sites?|fits|fractions|predictions|model curves|'
                     r'parameter sets|inputs|locations|coordinate pairs|site summaries|layers|systems|pairs)\b'
                     # the last zero-based record of a table of a written size
                     r'|\bbetween 0 and \d{2,3}\b')


def written_counts(source):
    """Record counts written into an experiment: a len() or group size compared with a number,
    a count in a string (labels, titles, file names), and a count in an output name."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            counted = any('len(' in ast.unparse(side) or '.size()' in ast.unparse(side) for side in sides)
            if counted and any(isinstance(s, ast.Constant) and type(s.value) is int and s.value >= 50 for s in sides):
                found.append((node.lineno, ast.unparse(node)))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ('eq', 'ne')
              and '.size()' in ast.unparse(node.func.value) and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int)):
            found.append((node.lineno, ast.unparse(node)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found += [(node.lineno, match) for match in COUNTED.findall(node.value)]
            found += [(node.lineno, match) for match in re.findall(r'_\d+_(?:sites|records)\b', node.value)]
    return found


def test_the_count_finder_tells_counts_from_other_numbers():
    flagged = '''
assert len(fits) == len(sites) == 99
assert data.groupby("model").size().eq(99).all()
label = "99 bulk records"
STEM = "figures/experimental/age_vs_radiocarbon_age_99_sites"
title = f"{count:,} shuffles · 99 bulk records"
parser.error("Choose one to four distinct zero-based records between 0 and 98")
note = "Only 11 of 99 systems carry CI data"
doc = "Fits the 99 original turnover/Fm pairs of the shuffle run"
'''
    kept = '''
assert len(fits) == len(sites)
assert data.groupby("model").size().eq(n_records).all()
label = f"{len(data)} bulk records"
AGES = np.logspace(3.0, 5.5, 101)
note = "Shi 99–100 cm radiocarbon held constant"
for percent in (50, 90, 95, 99): pass
assert grid_size >= 101
assert len(result) == 38
'''
    assert len(written_counts(flagged)) == 8
    assert written_counts(kept) == []


def test_no_experiment_writes_a_record_count_into_its_code():
    found = {path.name: hits for path in EXPERIMENTS if (hits := written_counts(path.read_text()))}
    assert found == {}


def test_age_distribution_quintiles_read_the_frozen_fits_row_for_row(tmp_path, monkeypatch):
    """The quintile figure reads the frozen fitter's bulk fits (made by this run), not the archived
    03b table, and only when they follow the processed table row for row."""
    from notebooks.experimental import fig_age_distributions_fnew_quintiles as quintiles
    assert quintiles.LOGNORMAL.name == '03b_lognormal_predictions_calcurve_python.csv'
    table = sites()
    path = tmp_path / quintiles.LOGNORMAL.name
    monkeypatch.setattr(quintiles, 'LOGNORMAL', path)
    lognormal_fits(table).assign(pred=100.).to_csv(path, index=False)
    assert len(quintiles.lognormal_fits(table)) == N
    lognormal_fits(table).iloc[::-1].to_csv(path, index=False)  # the same fits, in another order
    with pytest.raises(ValueError, match='row for row'):
        quintiles.lognormal_fits(table)
