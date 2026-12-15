"""Each experiment run gets its own figure folder, guarded like its table folder.

The scripts run through their command lines (runpy) from a copy whose ROOT is a
temporary folder, so figures/ and results/ of the repository are never touched.
"""
import re
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import notebooks
import soil_diskin.radiocarbon_utils as radiocarbon_utils
from soil_diskin.radiocarbon_utils import AtmC14

REPO = Path(notebooks.__file__).resolve().parents[1]
EXPERIMENTS = REPO / 'notebooks/experimental'
RECOVERY = 'lognormal_recovery_experiment_direct.py'
RANDOMIZATION = 'lognormal_randomization_experiment.py'


def redirect_figure_paths(monkeypatch, root):
    """Point the shared helper at a repository root in tmp_path."""
    from notebooks.experimental import figure_paths
    monkeypatch.setattr(figure_paths, 'ROOT', root)
    monkeypatch.setattr(figure_paths, 'RESULTS', root / 'results/experimental')
    monkeypatch.setattr(figure_paths, 'FIGURES', root / 'figures/experimental')


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A repository layout in tmp_path, with a constant atmosphere for cheap fits."""
    root = tmp_path / 'repo'
    (root / 'notebooks/experimental').mkdir(parents=True)
    shutil.copy(REPO / 'notebooks/style.mpl', root / 'notebooks/style.mpl')
    redirect_figure_paths(monkeypatch, root)
    atmosphere = AtmC14(np.array([0.]), np.array([1.]), 1.)
    monkeypatch.setattr(radiocarbon_utils, 'load_atm14c', lambda path: atmosphere)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(sys, 'argv', list(sys.argv))
    return root


def run_cli(root, script, *arguments):
    """Run a copy of an experiment script as `python script arguments` with ROOT = root."""
    copy = root / 'notebooks/experimental' / script
    shutil.copy(EXPERIMENTS / script, copy)
    sys.argv = [str(copy), *map(str, arguments)]
    runpy.run_path(str(copy), run_name='__main__')


def recovery(root, *arguments):
    run_cli(root, RECOVERY, '--n-draws', 2, '--n-jobs', 1, *arguments)


def randomization(root, *arguments):
    source = pd.DataFrame({'profile_id': ['001', '002', '003', '004'],
                           'turnover': [4., 8., 16., 32.], 'fm': [.82, .86, .90, .94]})
    bulk, layered = root / 'bulk.csv', root / 'layered.csv'
    source.to_csv(bulk, index=False)
    source.rename(columns={'turnover': 'implied_turnover_years', 'fm': 'fm_obs'}).assign(
        z_top_cm=0., z_bottom_cm=10.).to_csv(layered, index=False)
    run_cli(root, RANDOMIZATION, '--bulk-input', bulk, '--layered-input', layered, '--n-jobs', 1, *arguments)


# The example: two recovery runs with their own output folders.
def test_recovery_runs_with_different_output_dirs_write_different_figures(sandbox):
    results, figures = sandbox / 'results/experimental', sandbox / 'figures/experimental'
    for seed in (1, 2):
        recovery(sandbox, '--output-dir', results / f'seed{seed}', '--seed', seed)
    for seed in (1, 2):
        assert (results / f'seed{seed}/recovery.csv').stat().st_size > 0
        for extension in ('png', 'pdf', 'svg'):
            assert (figures / f'seed{seed}/true_vs_fitted.{extension}').stat().st_size > 0
    assert not (figures / 'lognormal_recovery_direct').exists()


def test_recovery_run_into_a_used_figure_dir_is_refused(sandbox):
    results, shared = sandbox / 'results/experimental', sandbox / 'figures/experimental/shared'
    recovery(sandbox, '--output-dir', results / 'first', '--figure-dir', shared, '--seed', 1)
    first = (shared / 'true_vs_fitted.png').read_bytes()
    with pytest.raises(FileExistsError):
        recovery(sandbox, '--output-dir', results / 'second', '--figure-dir', shared, '--seed', 2)
    assert (shared / 'true_vs_fitted.png').read_bytes() == first
    assert not (results / 'second').exists()


def test_recovery_overwrites_figures_only_when_asked(sandbox):
    results, shared = sandbox / 'results/experimental', sandbox / 'figures/experimental/shared'
    recovery(sandbox, '--output-dir', results / 'first', '--figure-dir', shared, '--seed', 1)
    first = (shared / 'true_vs_fitted.png').read_bytes()
    recovery(sandbox, '--output-dir', results / 'second', '--figure-dir', shared, '--seed', 2,
             '--overwrite-figures')
    assert (shared / 'true_vs_fitted.png').read_bytes() != first


# A fresh sibling through the same helper.
def test_randomization_runs_keep_their_own_figures_and_refuse_a_used_folder(sandbox):
    results, figures = sandbox / 'results/experimental', sandbox / 'figures/experimental'
    for seed in (1, 2):
        randomization(sandbox, '--output-dir', results / f'seed{seed}', '--seed', seed)
        assert (figures / f'seed{seed}/mu_vs_sigma.png').stat().st_size > 0
    with pytest.raises(FileExistsError):
        randomization(sandbox, '--output-dir', results / 'seed3', '--figure-dir', figures / 'seed1', '--seed', 3)
    assert not (results / 'seed3').exists()


# The control: one fresh default run keeps its usual table and figure folders.
def test_single_default_recovery_run_writes_figures_where_expected(sandbox):
    recovery(sandbox)
    assert (sandbox / 'results/experimental/lognormal_recovery_direct/recovery.csv').stat().st_size > 0
    for extension in ('png', 'pdf', 'svg'):
        figure = sandbox / f'figures/experimental/lognormal_recovery_direct/true_vs_fitted.{extension}'
        assert figure.stat().st_size > 0


# Every script that writes figures through the mapping guards them: a run's own folder is checked
# whole (run_figure_dir), a folder shared with other runs file by file (claim_figure_files). Only a
# script with one fixed figure location, which no argument moves, rewrites its figures unchecked.
MAPPED = sorted(path.name for path in EXPERIMENTS.glob('*.py')
                if path.name != 'figure_paths.py' and 'figure_paths import' in path.read_text())
FIXED_LOCATION = {'fig4_bulk_layers.py', 'fig4_stock_ratio.py'}


@pytest.mark.parametrize('script', MAPPED)
def test_every_script_writing_through_the_mapping_guards_its_figures(script):
    text = (EXPERIMENTS / script).read_text()
    if script in FIXED_LOCATION:
        assert not re.search(r"add_argument\(['\"]-(-output|-input|i\b|-figure)", text)
    else:
        assert 'run_figure_dir(' in text or 'claim_figure_files(' in text
        assert 'add_figure_arguments(' in text


def test_figure_dir_follows_the_output_dir(tmp_path, monkeypatch):
    from notebooks.experimental import figure_paths
    root = tmp_path / 'repo'
    redirect_figure_paths(monkeypatch, root)
    figures = (root / 'figures/experimental').resolve()
    assert figure_paths.figure_dir_for(root / 'results/experimental/run_a') == figures / 'run_a'
    assert figure_paths.figure_dir_for(root / 'results/experimental/sweeps/run_b') == figures / 'sweeps/run_b'
    assert figure_paths.figure_dir_for(root / 'results/experimental') == figures
    assert figure_paths.figure_dir_for(root / 'results/fig4_stock_ratio') == figures / 'fig4_stock_ratio'
    # The whole path below results/ (or the repository) is kept, so runs that differ above the last folder stay apart.
    assert figure_paths.figure_dir_for(root / 'results/seed1/trial') == figures / 'seed1/trial'
    assert figure_paths.figure_dir_for(root / 'scratch/seed2/trial') == figures / 'scratch/seed2/trial'
    outside = tmp_path / 'scratch/run'
    assert figure_paths.figure_dir_for(outside) == outside.resolve()


# Fixed experimental figures also stay under figures/experimental/.
def test_fig4_bulk_layers_saves_under_figures_experimental(monkeypatch):
    from notebooks.experimental import fig4_bulk_layers as wrapper
    stems = []
    monkeypatch.setattr(wrapper, 'generate_figure', lambda exclude, output_stem: stems.append(output_stem))
    wrapper.main(False)
    wrapper.main(True)
    for stem in stems:
        assert (REPO / 'figures' / stem).resolve().is_relative_to(REPO / 'figures/experimental')


def input_variability(root, monkeypatch, input, seed, **options):
    """calibrate_lognormal_input_variability.main on a stub fit; its figures carry the seed."""
    from notebooks.experimental import calibrate_lognormal_input_variability as script
    import matplotlib.pyplot as plt

    def figure(*args):
        fig = plt.figure(figsize=(1, 1))
        fig.text(.5, .5, str(seed))
        return fig
    reference = root / 'calibration.csv'
    pd.DataFrame({'calibration_status': ['calibrated']}).to_csv(reference, index=False)
    monkeypatch.setattr(script, 'CALIBRATION', reference)
    monkeypatch.setattr(script, 'calibrate', lambda sims, n_jobs: sims)
    monkeypatch.setattr(script, 'plot', figure)
    monkeypatch.setattr(script, 'plot_observed_range', figure)
    monkeypatch.setattr(script, 'in_observed_range', lambda result, reference: result.mu_true.notna())
    input.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'mu_true': [1.], 'sigma_true': [1.], 'mu': [1.], 'sigma': [1.], 'turnover': [10.], 'fm': [.9],
                  'calibration_status': ['calibrated']}).to_csv(input, index=False)
    script.main(input=input, n_jobs=1, **options)


VARIABILITY_FIGURES = ('_calibration.png', '_calibration_observed_range.png')


# Round 2's example: two runs whose inputs differ only above the last folder.
def test_input_variability_runs_in_different_folders_keep_their_own_figures(sandbox, monkeypatch):
    for seed in (1, 2):
        input_variability(sandbox, monkeypatch, sandbox / f'results/seed{seed}/trial/sims.csv', seed)
    for seed in (1, 2):
        for name in VARIABILITY_FIGURES:
            assert (sandbox / f'figures/experimental/seed{seed}/trial/sims{name}').stat().st_size > 0
    assert not (sandbox / 'figures/experimental/trial').exists()


def test_input_variability_refuses_another_run_s_figure_files(sandbox, monkeypatch):
    input = sandbox / 'results/experimental/trial/sims.csv'
    input_variability(sandbox, monkeypatch, input, 1)
    figures = [sandbox / f'figures/experimental/trial/sims{name}' for name in VARIABILITY_FIGURES]
    first = [path.read_bytes() for path in figures]
    with pytest.raises(FileExistsError, match='sims_calibration.png'):
        input_variability(sandbox, monkeypatch, input, 2)
    assert [path.read_bytes() for path in figures] == first
    input_variability(sandbox, monkeypatch, input, 2, overwrite_figures=True)
    assert [path.read_bytes() for path in figures] != first


# Control: runs on different inputs of one folder share its figure folder, file by file.
def test_input_variability_runs_share_a_folder_when_their_files_differ(sandbox, monkeypatch):
    for seed, stem in [(1, 'cv0.05'), (2, 'cv0.10')]:
        input_variability(sandbox, monkeypatch, sandbox / f'results/experimental/trial/{stem}.csv', seed)
    for stem in ('cv0.05', 'cv0.10'):
        for name in VARIABILITY_FIGURES:
            assert (sandbox / f'figures/experimental/trial/{stem}{name}').stat().st_size > 0


# A fresh sibling: the atmospheric variants' plot took its tables from --output-dir but always
# wrote the default run's figure.
def test_atmospheric_variants_plot_of_another_run_keeps_the_default_figure(sandbox, monkeypatch):
    from notebooks.experimental import atmospheric_lognormal_variants as script
    keys = pd.DataFrame({'Latitude': [0.], 'Longitude': [0.], 'Duration_labeling': [1.], 'profile_id': ['1'],
                         'z_top_cm': [0.], 'z_bottom_cm': [1.]})
    monkeypatch.setattr(script, 'read_output', lambda path, **options: keys)
    default_stem = sandbox / 'figures/experimental/fig4_atmospheric_forcing'
    monkeypatch.setattr(script, 'OUTPUT', sandbox / 'results/atmospheric_lognormal')
    monkeypatch.setattr(script, 'FIGURE', default_stem, raising=False)

    def draw(tables, output):
        assert output.is_relative_to(sandbox), f'would write {output}'
        output.parent.mkdir(parents=True, exist_ok=True)
        for extension in ('png', 'pdf', 'svg', 'csv'):
            output.with_suffix('.' + extension).write_text(str(output))
    monkeypatch.setattr(script, 'draw_results', draw)
    script.plot_variants(sandbox / 'results/atmospheric_lognormal')
    default = default_stem.with_suffix('.png').read_text()
    script.plot_variants(sandbox / 'results/atmospheric_other')
    assert default_stem.with_suffix('.png').read_text() == default
    assert (sandbox / 'figures/experimental/atmospheric_other/fig4_atmospheric_forcing.png').exists()
    with pytest.raises(FileExistsError):
        script.plot_variants(sandbox / 'results/atmospheric_other')
