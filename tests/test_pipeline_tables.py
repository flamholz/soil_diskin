"""Experiments read pipeline outputs through soil_diskin.experimental.pipeline_tables."""
import shutil

import numpy as np
import pandas as pd
import pytest

from soil_diskin.experimental import pipeline_tables
from soil_diskin.experimental.pipeline_tables import ROOT, producer, read_output, to_experiment_names

BULK = ROOT / 'results/all_sites_14C_turnover.csv'
GENERAL = ROOT / 'results/03_calibrate_models/general_powerlaw_model_optimization_results.csv'


def test_rules_are_found_for_pipeline_outputs():
    assert producer(BULK) == 'turnover_14C'
    assert producer(ROOT / 'results/all_sites_14C_turnover_depth_resolved.csv') == 'turnover_14C_layered'
    assert producer(ROOT / 'results/experimental/anything.csv') is None
    # Outputs the Snakefile builds with expand() or directory(), and downloads under data/.
    assert producer(ROOT / 'data/fujisaki2026/soc.csv') == 'download_fujisaki2026'
    assert producer(ROOT / 'data/worldclim/wc2.1_30s_bio_1.tif') == 'download_worldclim'
    assert producer(ROOT / 'data/fujisaki2026/not_a_member.csv') is None


def test_main_step02_table_gets_the_experiments_fm():
    table = to_experiment_names(pd.DataFrame({'turnover': [10.], 'fm_obs': [.9]}), BULK)
    assert table.fm.tolist() == [.9] and 'fm_obs' not in table


def test_pre_merge_step02_table_is_read_with_a_warning_naming_its_rule():
    old = pd.DataFrame({'turnover': [10.], 'fm': [.9]})
    with pytest.warns(UserWarning, match='fm where main writes fm_obs.*turnover_14C'):
        table = to_experiment_names(old, BULK)
    pd.testing.assert_frame_equal(table, old)


def test_main_calibration_table_gets_the_experiments_columns():
    main = pd.DataFrame({'t_min': [1.], 't_max': [9.], 'alpha': [.56], 'model_T': [5.], 'model_fm': [.9],
                         'objective': [0.], 'calibration_status': ['approximate_fit'], 'fm_obs': [.9],
                         'calibration_status_05': ['invalid_input']})
    table = to_experiment_names(main, GENERAL)
    assert table.beta.tolist() == [.56] and table.modeled_tau.tolist() == [5.] and table.modeled_14C.tolist() == [.9]
    assert table.objective_value.tolist() == [0.] and table.fm.tolist() == [.9]
    assert table.params_valid.tolist() == [True] and table.fit_success.tolist() == [True]
    assert table.params_valid_05.tolist() == [False]


@pytest.fixture
def unrun_repository(tmp_path, monkeypatch):
    """A repository root with the real Snakefile and its config and nothing made yet, so a file
    a rule makes is absent however far the real pipeline has run."""
    root = tmp_path / 'repo'
    root.mkdir()
    for name in ('Snakefile', 'config.yaml'):
        shutil.copy(ROOT / name, root / name)
    pipeline_tables._rules.cache_clear()
    monkeypatch.setattr(pipeline_tables, 'ROOT', root)
    yield root
    pipeline_tables._rules.cache_clear()


def test_renamed_and_missing_files_name_their_source(tmp_path, unrun_repository):
    root = unrun_repository
    with pytest.raises(FileNotFoundError, match='alpha_half'):
        read_output(root / 'results/03_calibrate_models/general_powerlaw_model_optimization_results_beta_half.csv')
    # One of the pipeline's default targets, so the real results/ may hold it.
    with pytest.raises(FileNotFoundError, match='rule export_calibration_results_depth_resolved'):
        read_output(root / 'results/04_calibration_exports/'
                    'lognormal_calibration_results_permuted_fm_balesdent_depth_resolved.csv')
    # The rule's wildcard allows only turnover, fm and turnover_fm, so no rule makes this one.
    with pytest.raises(FileNotFoundError, match='no pipeline rule makes it'):
        read_output(root / 'results/03_calibrate_models/depth_resolved/lognormal_model_optimization_results_permuted_x.csv')
    with pytest.raises(FileNotFoundError, match='python -m soil_diskin.experimental.lognormal'):
        read_output(tmp_path / '03b_lognormal_predictions_calcurve_python.csv')


def test_experiment_table_with_old_names_is_read_unchanged(tmp_path):
    """Control: a table no rule makes (e.g. the frozen fitter's) keeps fm and is not refused."""
    path = tmp_path / 'fits.csv'
    pd.DataFrame({'turnover': [10.], 'fm': [.9]}).to_csv(path, index=False)
    pd.testing.assert_frame_equal(read_output(path), pd.read_csv(path))


def test_experiments_read_tables_only_through_the_reader():
    """A direct read_csv in an experiment misses main's renames when its path is an imported
    constant (depth_powerlaw_alpha_rmse read LAYERS from notebooks.depth_resolved_powerlaw),
    so no experiment calls pandas' reader itself."""
    import re
    direct = {path.name: n for path in sorted((ROOT / 'notebooks/experimental').glob('*.py'))
              if (n := len(re.findall(r'\b(?:pd|pandas)\.read_csv\(', path.read_text())))}
    assert direct == {}


def test_a_rule_table_that_is_not_a_calibration_table_gets_no_calibration_names():
    """The depth power-law predictions carry calibration_status and objective (powerlaw_calibration's
    names, unchanged by the merge); the reader must not add params_valid, fit_success or
    objective_value, which experiments would then write into their own tables."""
    path = ROOT / 'results/04_model_predictions/depth_resolved/power_law_model_predictions.csv'
    assert producer(path) == 'depth_resolved_powerlaw'
    table = pd.DataFrame({'fm_obs': [.9], 'turnover': [10.], 'fm_pred': [.9], 'objective': [0.],
                          'calibration_status': ['calibrated'], 'predicted_fnew': [.3]})
    translated = to_experiment_names(table, path)
    assert sorted(set(translated) - set(table)) == ['fm']


def test_a_table_whose_two_names_for_one_quantity_disagree_is_refused(tmp_path):
    """A table saved after a change to only one of fm_obs and fm holds two answers for one layer."""
    path = tmp_path / 'layers.csv'
    pd.DataFrame({'fm_obs': [.955, np.nan], 'fm': [.955, .0325]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match='fm_obs and fm disagree in 1 row'):
        read_output(path)
    # Control: names that agree, NaN included, are read as the one experiments' name.
    pd.DataFrame({'fm_obs': [.955, np.nan], 'fm': [.955, np.nan]}).to_csv(path, index=False)
    table = read_output(path)
    assert 'fm_obs' not in table and table.fm.iloc[0] == .955 and np.isnan(table.fm.iloc[1])


def test_a_changed_calibration_column_leaves_no_stale_second_name():
    """Sibling of the depth layers' fm: an experiment rescales the modeled Fm of main's calibration
    table under its own name; no column may keep the old value under main's name."""
    main = pd.DataFrame({'t_min': [1.], 't_max': [9.], 'alpha': [.56], 'model_T': [5.], 'model_fm': [.9],
                         'objective': [0.], 'calibration_status': ['calibrated']})
    table = to_experiment_names(main, GENERAL)
    table['modeled_14C'] = table['modeled_14C']/2
    table['beta'] = .28
    for names, value in [(('model_fm', 'modeled_14C'), .45), (('alpha', 'beta'), .28)]:
        assert [table[n].iloc[0] for n in names if n in table] == [value]


def earlier_reader_table(**changes):
    """A main-format calibration row as the reader before 04ec725 saved it: main's names, the
    experiments' names and modeled_T beside modeled_tau, all for the same quantities."""
    row = {'t_min': 1., 't_max': 9., 'calibration_status': 'calibrated'}
    for s, tau in (('', 5.), ('_05', 3.), ('_95', 7.)):
        row.update({f'alpha{s}': .56, f'beta{s}': .56, f'objective{s}': 0., f'objective_value{s}': 0.,
                    f'model_T{s}': tau, f'modeled_tau{s}': tau, f'modeled_T{s}': tau,
                    f'model_fm{s}': .9, f'modeled_14C{s}': .9, f'model_A{s}': 20., f'modeled_age{s}': 20.,
                    f'relative_fm_error{s}': 0., f'relative_14C_error{s}': 0.})
    row.update(changes)
    return pd.DataFrame([row])


def test_every_name_an_earlier_reader_wrote_for_turnover_is_compared():
    """Review round 3's fixture: an experiment doubled the turnover it reads (model_T and
    modeled_tau, both scenarios) in a table the earlier reader saved, leaving modeled_T at the old
    value. The reader must refuse it, not return modeled_tau=10 beside modeled_T=5."""
    doubled = earlier_reader_table(model_T=10., modeled_tau=10., model_T_95=14., modeled_tau_95=14.)
    with pytest.raises(ValueError, match=r'model_T and modeled_T disagree in 1 row'):
        to_experiment_names(doubled, GENERAL)
    only_95 = earlier_reader_table(model_T_95=14., modeled_tau_95=14.)
    with pytest.raises(ValueError, match=r'model_T_95 and modeled_T_95 disagree'):
        to_experiment_names(only_95, GENERAL)
    # Control: when every name agrees, each quantity comes back under the experiments' name alone.
    table = to_experiment_names(earlier_reader_table(), GENERAL)
    for s, tau in (('', 5.), ('_05', 3.), ('_95', 7.)):
        assert table[f'modeled_tau{s}'].tolist() == [tau]
        assert f'model_T{s}' not in table and f'modeled_T{s}' not in table
        assert table[f'modeled_age{s}'].tolist() == [20.] and f'model_A{s}' not in table
        assert table[f'beta{s}'].tolist() == [.56] and f'alpha{s}' not in table


def test_an_experiment_table_keeps_its_own_modeled_T():
    """03e writes its own modeled_T beside objective_value and modeled_14C into
    results/03_calibrate_models/; no rule makes that file, so nothing is renamed or dropped."""
    path = ROOT / 'results/03_calibrate_models/general_powerlaw_model_optimization_results_fixed_tmin_1.csv'
    assert producer(path) is None
    own = pd.DataFrame({'t_min': [1.], 't_max': [9.], 'alpha': [.5], 'objective_value': [0.], 'modeled_T': [5.],
                        'modeled_14C': [.9], 'params_valid': [True], 'turnover': [5.], 'fm': [.9]})
    pd.testing.assert_frame_equal(to_experiment_names(own, path), own)
