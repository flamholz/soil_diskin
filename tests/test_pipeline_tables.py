"""Experiments read pipeline outputs through soil_diskin.experimental.pipeline_tables."""
from pathlib import PurePosixPath
import shutil
import subprocess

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


# Calls that write their target to disk, and the argument that names it (None: the receiver).
WRITERS = {'to_csv': 0, 'to_json': 0, 'to_parquet': 0, 'to_excel': 0, 'to_pickle': 0, 'to_netcdf': 0,
           'savefig': 0, 'save': 0, 'savez': 0, 'savez_compressed': 0, 'savetxt': 0,
           'write_text': None, 'write_bytes': None}


def written_paths(source):
    """(line, path) for each file a script writes, as far as its path can be read from the source.

    A path is rebuilt from string literals, f-strings, `/`, os.path.join, Path(), with_suffix and
    the names it is assigned from; the repository root (anything built from __file__) is ''. A part
    that cannot be read (a loop variable, a dict entry) becomes '*'. Paths whose folder or file name
    is unknown are left out, since they could be anywhere.
    """
    import ast
    import itertools
    tree = ast.parse(source)
    assigned = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.setdefault(target.id, []).append(node.value)

    def render(node, seen=frozenset()):
        if '__file__' in ast.unparse(node) and not isinstance(node, ast.BinOp):
            return {''}
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        if isinstance(node, ast.JoinedStr):
            parts = [render(v.value if isinstance(v, ast.FormattedValue) else v, seen) for v in node.values]
            return {''.join(p) for p in itertools.islice(itertools.product(*parts), 50)}
        if isinstance(node, ast.Name) and node.id in assigned and node.id not in seen:
            return set().union(*(render(value, seen | {node.id}) for value in assigned[node.id]))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
            glue = '/' if isinstance(node.op, ast.Div) else ''
            return {a + glue + b if a else b for a in render(node.left, seen) for b in render(node.right, seen)}
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Attribute, ast.Name)):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            if name == 'join' and node.args:
                return {'/'.join(p.rstrip('/') for p in parts if p)
                        for parts in itertools.product(*(render(a, seen) for a in node.args))}
            if name == 'Path' and node.args:
                return render(node.args[0], seen)
            if name == 'with_suffix' and node.args:
                return {str(PurePosixPath(p).with_name(PurePosixPath(p).stem + s)) if PurePosixPath(p).name else p
                        for p in render(node.func.value, seen) for s in render(node.args[0], seen)}
        return {'*'}

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in WRITERS:
            index = WRITERS[node.func.attr]
            target = node.func.value if index is None else (node.args[0] if node.args else None)
            for path in render(target) if target is not None else ():
                path = path.replace('//', '/').removeprefix('./')
                parts = path.split('/')
                if '*' not in parts[0] and parts[-1].strip('*.'):
                    found.append((node.lineno, path))
    return found


def rule_outputs_written(source):
    """The files a script writes that a Snakemake rule declares as its output."""
    import fnmatch
    outputs = [str(output) for rule in pipeline_tables._rules() for output in rule.output]
    hits = []
    for line, path in written_paths(source):
        if '*' not in path:
            if producer(ROOT / path):
                hits.append((line, path))
        elif any(len(o.split('/')) == len(path.split('/'))
                 and all(fnmatch.fnmatchcase(a, b) for a, b in zip(o.split('/'), path.split('/')))
                 for o in outputs):
            hits.append((line, path))
    return hits


def test_the_write_finder_tells_pipeline_files_from_an_experiments_own():
    pipeline = '''
merged.to_csv(path.join('results/03_calibrate_models', 'weibull_model_optimization_results.csv'), index=False)
result.to_csv('results/04_model_predictions/weibull_model_predictions.csv', index=False)
ROOT = Path(__file__).resolve().parents[2]
for ext in ("png", "svg"):
    fig.savefig(ROOT / "figures" / f"figS3.{ext}")
'''
    own = '''
prepared.to_csv(output_dir / 'all_sites_14C_turnover.csv', index=False)
result.to_csv('results/experimental/03h_weibull_model_optimization_results.csv', index=False)
table.to_csv('results/04_model_predictions/power_law_model_predictions_julia.csv', index=False)
pd.read_csv('results/04_model_predictions/weibull_model_predictions.csv')
STEM = ROOT / "figures/experimental/sigma_vs_powerlaw_ratio"
fig.savefig(STEM.with_suffix(".png"))
'''
    assert [path for _, path in rule_outputs_written(pipeline)] == [
        'results/03_calibrate_models/weibull_model_optimization_results.csv',
        'results/04_model_predictions/weibull_model_predictions.csv', 'figures/figS3.*']
    assert rule_outputs_written(own) == []


def test_no_experiment_writes_a_file_a_pipeline_rule_makes():
    """Run after the pipeline, such an experiment silently replaces the pipeline's file
    (03h wrote the Weibull fit table, 04c the Weibull predictions)."""
    scripts = sorted((ROOT / 'notebooks/experimental').glob('*.py')) + sorted(
        (ROOT / 'soil_diskin/experimental').glob('*.py'))
    found = {path.name: hits for path in scripts if (hits := rule_outputs_written(path.read_text()))}
    assert found == {}


# Tracked figures directly under figures/ that no Snakefile rule makes. A rerun leaves each as
# committed (October's, at 99 sites where it draws sites); decision note 0002 says why for each.
NO_PRODUCER = {
    'eppendorf_tube_reference_style.svg', 'eppendorf_tube_similar.svg', 'layered_tree.svg',
    'maize-corn-stalk.svg', 'figure_2.svg', 'figure_3.png', 'figure_3.svg', 'figure_S3_v2.svg',
    'fig1_presentation.png', 'fig1_presentation2.png', 'fig1_tmp.png', 'fig3.svg',
    'fig3_presentation.png', 'fig3_presentation_colored_by_labeling_duration.png',
    'fig3_src_models.png', 'fig3_with_src_models.png', 'fig3_with_src_models.svg',
    'fig4_presentation.png', 'fig4_presentation_colored_by_labeling_duration.png', 'gen_powerlaw.png',
    # Old numbering: the same figure is fig3 since 7d5493b.
    'fig4.png', 'fig4.pdf', 'fig4.svg', 'fig4.csv',
}


def test_every_tracked_figure_is_made_by_a_rule_or_named_as_made_by_none():
    """A tracked figure no rule makes stays as committed on a rerun (Figure 4 stayed at 99 sites)."""
    tracked = subprocess.run(['git', '-C', str(ROOT), 'ls-files', 'figures'], capture_output=True,
                             text=True, check=True).stdout.split()
    top = [PurePosixPath(path) for path in tracked if PurePosixPath(path).parent.name == 'figures']
    assert {path.name for path in top if producer(ROOT / path) is None} == NO_PRODUCER


def write_sites(root, sites):
    (root / 'results').mkdir(parents=True, exist_ok=True)
    sites.to_csv(root / 'results/processed_balesdent_2018.csv', index=False)


SITES = pd.DataFrame({'site_id': ['N100', 'N101', 'N002', 'N004'], 'Latitude': [-28.67, -28.67, -26.0, -26.58],
                      'Longitude': [153.33, 153.33, 151.0, 151.83], 'Duration_labeling': [35., 83., 20., 30.]})


def test_example_sites_stay_the_same_records_when_the_site_table_changes_its_rows(unrun_repository):
    root = unrun_repository
    write_sites(root, SITES)
    before = SITES.iloc[pipeline_tables.site_rows(['N004', 'N100'])]
    reordered = SITES.iloc[[2, 3, 0, 1]].reset_index(drop=True)  # a record added before them shifts every row
    write_sites(root, reordered)
    rows = pipeline_tables.site_rows(['N004', 'N100'], reordered.drop(columns='site_id'))
    assert rows == [1, 2]
    pd.testing.assert_frame_equal(reordered.iloc[rows].reset_index(drop=True), before.reset_index(drop=True))
    with pytest.raises(ValueError, match='row order'):  # a table in October's order is refused, not misread
        pipeline_tables.site_rows(['N004'], SITES)
    with pytest.raises(KeyError, match='N999'):
        pipeline_tables.site_rows(['N999'])


# October's records, read from its 99-record table (~/soil_diskin, rows 22 52 76 41 60, 3 8 54 and 0)
# by location, labeling duration and total_fnew: each figure's example sites must still be these.
OCTOBER_EXAMPLES = {
    'fig4_new': [(-4.8, 11.85, 18), (18.016667, -66.083333, 60), (38.116667, -84.483333, 23),
                 (5.343833, -52.933667, 129), (20.066667, -155.466667, 50)],
    'plot_rate_approximations': [(-26.583333, 151.833333, 30), (-21.294758, 55.566142, 15),
                                 (18.016667, -66.083333, 100)],
    'single_site': [(-28.666667, 153.333333, 35)],
}


def test_each_figure_example_sites_are_the_records_october_showed():
    from tests.conftest import require_inputs
    require_inputs('results/processed_balesdent_2018.csv')
    sites = read_output(ROOT / 'results/processed_balesdent_2018.csv')
    assert pipeline_tables.EXAMPLE_SITES.keys() == OCTOBER_EXAMPLES.keys()
    for figure, ids in pipeline_tables.EXAMPLE_SITES.items():
        found = sites.iloc[pipeline_tables.site_rows(ids)][['Latitude', 'Longitude', 'Duration_labeling']]
        np.testing.assert_allclose(found.to_numpy(float), OCTOBER_EXAMPLES[figure], atol=1e-5, err_msg=figure)
