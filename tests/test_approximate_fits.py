"""Experiments accept the approximate fits the pipeline keeps, and check them against their own T.

A fitter that stops short of a record's targets labels the fit 'approximate_fit', and the
pipeline counts it as valid. On main's 101-record table (code-path check j_izdaip on oort,
made-up NPP) the loguniform fit of one record (zero-based row 64, 26.75°N 115.07°E; the same
record as October's row 62, not one of the four split ones) was approximate, its T 4.7e-6
from the turnover; plot_lognormal_age_collapse and plot_median_mode_illustration accepted that fit
and then required T to match the turnover to 3e-8, so both stopped. plot_soft_cutoff_scan_rates
and age_moment_scaling_surface made the same demand. Calibrated fits must still be exact, and an
approximate fit must reach the T its own table reports; a table that reports none is refused.
"""
import numpy as np
import pandas as pd
import pytest

from notebooks.experimental import age_moment_scaling_surface, plot_lognormal_age_collapse, \
    plot_median_mode_illustration
from soil_diskin.continuum_models import LogUniformDisKin, PowerLawDisKin
from soil_diskin.experimental.pipeline_tables import check_fit_turnover, fit_statuses
from tests.test_experiment_site_counts import (  # noqa: F401 (root is a fixture)
    N, bulk_tables, fl_fits, loguniform_fits, root, sites, write,
)

APPROXIMATE_ROW, ERROR = 3, -4.7e-6
UNIT = plot_lognormal_age_collapse.UNIT_ATMOSPHERE


def main_loguniform(status):
    """Main's loguniform table as read_output returns it: one fit ERROR off its turnover, labelled `status`."""
    table = sites()
    fits = loguniform_fits(table)
    fits.loc[APPROXIMATE_ROW, 'k_min'] /= 1 + ERROR  # T scales as 1/k_min at fixed width
    reached = [LogUniformDisKin(k, w, atm=UNIT).T for k, w in zip(fits.k_min, fits.log_width)]
    statuses = ['calibrated'] * N
    statuses[APPROXIMATE_ROW] = status
    return fits.assign(modeled_tau=reached, calibration_status=statuses, params_valid=True)


# The shared check.

def test_a_calibrated_fit_must_reproduce_its_turnover():
    with pytest.raises(AssertionError, match='calibrated fit'):
        check_fit_turnover([10 * (1 + ERROR)], [10.], ['calibrated'])


def test_an_approximate_fit_is_kept_at_the_T_it_reports():
    approximate = check_fit_turnover([10., 10 * (1 + ERROR)], [10., 10.], ['calibrated', 'approximate_fit'],
                                     reached=[10., 10 * (1 + ERROR)])
    assert approximate.tolist() == [False, True]


def test_an_approximate_fit_away_from_the_T_it_reports_is_refused():
    """Control: the check still catches parameters read wrongly from an approximate fit."""
    with pytest.raises(AssertionError, match='T it reported'):
        check_fit_turnover([10 * (1 + 1e-3)], [10.], ['approximate_fit'], reached=[10 * (1 + ERROR)])


def test_an_approximate_fit_without_a_reported_T_is_refused():
    for reached in (None, [np.nan]):
        with pytest.raises(ValueError, match='without a finite reported T'):
            check_fit_turnover([11.], [10.], ['approximate_fit'], reached=reached)


def test_exact_fits_need_no_reported_T():
    """Control: a table of calibrated fits only (the pre-merge fitters') is checked as before."""
    assert not check_fit_turnover([10., 20.], [10., 20.], ['calibrated'] * 2).any()


def test_a_failed_fit_is_refused():
    with pytest.raises(ValueError, match='fit_failed'):
        check_fit_turnover([10.], [10.], ['fit_failed'])


def test_a_pre_merge_table_counts_its_valid_fits_as_calibrated():
    table = pd.DataFrame({'params_valid': [True, False]})
    assert fit_statuses(table).tolist() == ['calibrated', 'fit_failed']
    assert fit_statuses(table.assign(calibration_status=['approximate_fit', 'calibrated'])).tolist() == \
        ['approximate_fit', 'calibrated']


# The experiments.

def test_median_mode_keeps_an_approximate_loguniform_fit(root, capsys):
    bulk_tables(root, loguniform=main_loguniform('approximate_fit'))
    assert len(plot_median_mode_illustration.load_data()) == N
    assert f'row {APPROXIMATE_ROW} (-4.7e-06)' in capsys.readouterr().out


def test_median_mode_still_refuses_a_calibrated_fit_off_its_turnover(root):
    """Control: the same fit labelled calibrated is a fit read wrongly."""
    bulk_tables(root, loguniform=main_loguniform('calibrated'))
    with pytest.raises(AssertionError, match='calibrated fit'):
        plot_median_mode_illustration.load_data()


def collapse_inputs(root, status):
    bulk_tables(root, loguniform=main_loguniform(status))
    data = plot_lognormal_age_collapse.load_data()
    tables = {'powerlaw': fl_fits(sites()), 'loguniform': main_loguniform(status)}
    for name, model_class, keys, prediction in (
            ('powerlaw', PowerLawDisKin, ['t_min', 't_max'], 'power_law_model_predictions.csv'),
            ('loguniform', LogUniformDisKin, ['k_min', 'log_width'], 'loguniform_model_predictions.csv')):
        fits = tables[name]
        predicted = [float(model_class(*params, atm=UNIT).cdfA(duration))
                     for params, duration in zip(fits[keys].to_numpy(), data.Duration_labeling)]
        write(root, f'results/04_model_predictions/{prediction}',
              data[['Latitude', 'Longitude', 'Duration_labeling', 'total_fnew']].assign(predicted_fnew=predicted))
    write(root, 'results/03_calibrate_models/powerlaw_model_optimization_results.csv',
          tables['powerlaw'].assign(params_valid=True))
    return data


def test_age_collapse_draws_an_approximate_loguniform_fit(root, capsys):
    data = collapse_inputs(root, 'approximate_fit')
    curves = plot_lognormal_age_collapse.alternative_model_curves(data, np.linspace(-2, 2, 5))
    assert curves['loguniform'].shape == (N, 5)
    assert f'row {APPROXIMATE_ROW} (-4.7e-06)' in capsys.readouterr().out


def test_age_collapse_still_refuses_a_calibrated_fit_off_its_turnover(root):
    data = collapse_inputs(root, 'calibrated')
    with pytest.raises(AssertionError, match='calibrated fit'):
        plot_lognormal_age_collapse.alternative_model_curves(data, np.linspace(-2, 2, 5))


def kinetics_fl(status):
    """npp_scaling_sensitivity's FL records at one multiplier, one fit ERROR off its turnover."""
    table = sites()
    fits = fl_fits(table).rename(columns={'turnover': 'turnover_years', 'total_fnew': 'observed'})
    fits.loc[APPROXIMATE_ROW, ['t_min', 't_max']] *= 1 + ERROR  # T scales with the cutoffs
    statuses = ['calibrated'] * N
    statuses[APPROXIMATE_ROW] = status
    residual = np.zeros(N)
    residual[APPROXIMATE_ROW] = ERROR
    saved = [float(PowerLawDisKin(row.t_min, row.t_max).cdfA(row.Duration_labeling)) for row in fits.itertuples()]
    return fits.assign(calibration_status=statuses, turnover_relative_residual=residual, predicted_fnew=saved)


def test_age_moment_surface_keeps_an_approximate_fl_fit(capsys):
    fits = kinetics_fl('approximate_fit')
    points, _ = age_moment_scaling_surface.surface(fits, 'fl', fits.predicted_fnew.to_numpy(),
                                                   logs=np.array([0.]), fits=fits)
    assert len(points) == 1 and np.isfinite(points.rmse_fnew).all()
    assert f'row {APPROXIMATE_ROW} (-4.7e-06)' in capsys.readouterr().out


def test_age_moment_surface_still_refuses_a_calibrated_fit_off_its_turnover():
    fits = kinetics_fl('calibrated')
    with pytest.raises(AssertionError, match='calibrated fit'):
        age_moment_scaling_surface.surface(fits, 'fl', fits.predicted_fnew.to_numpy(),
                                           logs=np.array([0.]), fits=fits)
