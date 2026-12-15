"""Each experiment run gets its own figure folder, guarded like its table folder.

The scripts run through their command lines (runpy) from a copy whose ROOT is a
temporary folder, so figures/ and results/ of the repository are never touched.
"""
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


# Every run-style experiment (its tables are guarded) guards its figures the same way.
GUARDED = sorted(path.name for path in EXPERIMENTS.glob('*.py')
                 if path.name != 'figure_paths.py' and 'require_empty_output(' in path.read_text())


@pytest.mark.parametrize('script', GUARDED)
def test_every_guarded_run_derives_and_checks_its_figure_dir(script):
    text = (EXPERIMENTS / script).read_text()
    assert 'run_figure_dir(' in text and 'add_figure_arguments(' in text


def test_figure_dir_follows_the_output_dir(tmp_path, monkeypatch):
    from notebooks.experimental import figure_paths
    root = tmp_path / 'repo'
    redirect_figure_paths(monkeypatch, root)
    figures = (root / 'figures/experimental').resolve()
    assert figure_paths.figure_dir_for(root / 'results/experimental/run_a') == figures / 'run_a'
    assert figure_paths.figure_dir_for(root / 'results/experimental/sweeps/run_b') == figures / 'sweeps/run_b'
    assert figure_paths.figure_dir_for(root / 'results/experimental') == figures
    assert figure_paths.figure_dir_for(root / 'results/fig4_stock_ratio') == figures / 'fig4_stock_ratio'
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
