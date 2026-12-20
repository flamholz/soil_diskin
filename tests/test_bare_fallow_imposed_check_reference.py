"""The imposed check's RMSE summary figure takes Balesdent's reference lines only from --balesdent.

notebooks/experimental/bare_fallow_imposed_check.py writes balesdent.csv only when --balesdent names a
pipeline results folder. The summary figure must then draw the reference lines from that folder, and draw none
without it: a clean folder has no balesdent.csv, and an old one on disk is stale. The saved tables are made up
here, and the other summary figures are left out, so no pipeline output is needed.
"""
import sys

import numpy as np
import pandas as pd
import pytest

import notebooks.experimental.bare_fallow_imposed_check as check

NAMES = ['Rothamsted', 'Versailles', 'Grignon', 'Fagnières', 'Ultuna']
STALE_RMSE = .9
SITES = 7  # a count no code expects (the pipeline's run has 101)


def write_series(results, names=NAMES):
    rows = [dict(name=name, model=model_name, source=source, rmse=.05 + .01 * i, used='products')
            for i, name in enumerate(names) for model_name in check.MODELS for source in check.SOURCES]
    pd.DataFrame(rows).to_csv(results / 'bare_fallow_imposed_check_series.csv', index=False)


def write_stale_balesdent(results):
    """An old balesdent.csv, as a run with --balesdent leaves it, with a value no reference line may take."""
    pd.DataFrame([dict(model=model_name, source='Balesdent, all sites', n=101, rmse=STALE_RMSE, mean_error=0.)
                  for model_name in check.MODELS]).to_csv(results / 'bare_fallow_imposed_check_balesdent.csv',
                                                          index=False)


def write_predictions(folder):
    """A pipeline results folder with SITES sites' predictions; returns the RMSE per model."""
    rng = np.random.default_rng(0)
    expected = {}
    for model_name, file in check.BALESDENT_FILES.items():
        observed, predicted = rng.uniform(0, 1, SITES), rng.uniform(0, 1, SITES)
        (folder / '04_model_predictions').mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dict(total_fnew=observed, predicted_fnew=predicted)).to_csv(
            folder / f'04_model_predictions/{file}_model_predictions.csv', index=False)
        expected[model_name] = np.sqrt(np.mean((observed - predicted)**2))
    return expected


@pytest.fixture
def summary(tmp_path, monkeypatch):
    """Runs `--summary-only [args]` on made-up saved tables; returns the RMSE figure's axes and the files read."""
    results = tmp_path / 'results'
    results.mkdir()
    write_series(results)
    pd.DataFrame(dict(group=['all'])).to_csv(results / 'bare_fallow_imposed_check_pooled.csv', index=False)
    monkeypatch.setattr(check, 'RESULTS', results)
    monkeypatch.setattr(check, 'series_data', lambda: dict.fromkeys(NAMES))
    # Every other summary figure, so one added later needs no line here.
    for other in [name for name in dir(check) if name.startswith('summary_') and name not in ('summary_rmse',
                                                                                              'summary_figures')]:
        monkeypatch.setattr(check, other, lambda *args: None)
    figures, read = {}, []
    monkeypatch.setattr(check, 'save', lambda fig, stem: figures.__setitem__(stem.name, fig))
    original = check.read_output
    monkeypatch.setattr(check, 'read_output', lambda path, *a, **k: read.append(path.name) or original(path, *a, **k))

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['bare_fallow_imposed_check', '--summary-only', *args])
        check.main()
        return figures['bare_fallow_imposed_check_summary_rmse'].axes[0], read
    run.results = results
    return run


def reference_lines(ax):
    """The horizontal reference lines' values, by legend label (the unlabelled group divider is left out)."""
    return {line.get_label(): line.get_ydata()[0] for line in ax.get_lines()
            if len(line.get_ydata()) and not line.get_label().startswith('_')}


def legend_texts(ax):
    """The texts of the figure's legend (drawn below the axes, for the whole figure)."""
    return [text.get_text() for legend in ax.figure.legends for text in legend.get_texts()]


def test_clean_folder_without_balesdent_draws_no_reference(summary):
    """No --balesdent and no balesdent.csv on disk: the figure is drawn, without reference lines, and says so."""
    ax, read = summary()
    assert reference_lines(ax) == {}
    assert 'no Balesdent reference (run without --balesdent)' in legend_texts(ax)
    assert 'bare_fallow_imposed_check_balesdent.csv' not in read


def test_stale_balesdent_table_is_not_read_without_the_flag(summary):
    """An old balesdent.csv on disk is neither read nor drawn when --balesdent is off."""
    write_stale_balesdent(summary.results)
    ax, read = summary()
    assert 'bare_fallow_imposed_check_balesdent.csv' not in read
    assert reference_lines(ax) == {}
    assert not any(f'{STALE_RMSE:.3f}' in text for text in legend_texts(ax))


def test_supplied_balesdent_folder_sets_the_reference(summary, tmp_path):
    """With --balesdent DIR the lines are DIR's all-site RMSE per model, not an old balesdent.csv's, and their
    labels count DIR's sites."""
    write_stale_balesdent(summary.results)
    expected = write_predictions(tmp_path / 'pipeline')
    ax, read = summary('--balesdent', str(tmp_path / 'pipeline'))
    lines = reference_lines(ax)
    assert len(lines) == 2
    for model_name, value in expected.items():
        label = f'Balesdent {SITES} sites, {check.MODEL_LABELS[model_name]}: {value:.3f}'
        assert lines[label] == pytest.approx(value, rel=1e-12)
    assert 'bare_fallow_imposed_check_balesdent.csv' not in read
    assert not any('no Balesdent reference' in text for text in legend_texts(ax))


def test_partial_saved_tables_are_refused(summary):
    """Saved tables left by a run with --only (one series) are not drawn as if they were the whole check."""
    write_series(summary.results, NAMES[:1])
    with pytest.raises(ValueError, match='not every series'):
        summary()
