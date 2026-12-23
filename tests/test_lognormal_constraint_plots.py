"""Both constraint plots run from a populated copy of the bulk shuffle run.

The slopes figure refits the run's observations (original_inputs.csv) under main's
atmosphere. The isolines figure reads the run's own fits
(original_refits.csv: model, mean_log_k, sd_log_k), as it did before the merge.
Each is drawn into a scratch folder. The slopes tables are compared with the committed
ones byte for byte; the figures' texts now name the shuffle run's inputs instead of
calling them October's, so their images differ from the committed (October) ones, and
the test checks that each figure is drawn and says which inputs it shows. The count it
expects is the agreed cohort's (experiment_run.cohort()), never a number written here:
the tests asserted October's 99 after item 68 committed the 101-site figures.
"""
import filecmp
import shutil
from pathlib import Path

import pytest

from soil_diskin.experimental.experiment_run import cohort

ROOT = Path(__file__).resolve().parents[1]
RUN = 'results/experimental/bulk_log_rate_shuffle_completed'
FILES = ('original_inputs.csv', 'original_refits.csv')


@pytest.fixture
def scratch_root(tmp_path):
    """A scratch repository root holding a copy of the shuffle run's two tables."""
    missing = [name for name in FILES if not (ROOT / RUN / name).exists()]
    if missing:
        pytest.skip(f'needs {RUN}/{", ".join(missing)} (made by '
                    '`python -m notebooks.experimental.bulk_log_rate_shuffle`, then moved to that folder), '
                    'which is not in git')
    (tmp_path / RUN).mkdir(parents=True)
    for name in FILES:
        shutil.copy2(ROOT / RUN / name, tmp_path / RUN / name)
    for tracked in ('data/14C_atm_annot.csv', 'notebooks/style.mpl'):  # the slopes script reads these through ROOT
        (tmp_path / tracked).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / tracked, tmp_path / tracked)
    (tmp_path / 'figures/experimental').mkdir(parents=True)
    return tmp_path


def test_isolines_read_the_run_fits_and_redraw_the_committed_figure(scratch_root, monkeypatch):
    from notebooks.experimental import plot_lognormal_constraint_isolines as isolines
    monkeypatch.setattr(isolines, 'ROOT', scratch_root)
    monkeypatch.setattr(isolines, 'REFITS', scratch_root / RUN / 'original_refits.csv', raising=False)
    labels = []
    monkeypatch.setattr(isolines.plt.Figure, 'legend', lambda self, handles, texts, **kw: labels.extend(texts))
    isolines.main()
    assert (scratch_root / 'figures/experimental/lognormal_constraint_isolines.png').stat().st_size > 0
    assert f'{len(cohort())} shuffle-run fits' in labels


def test_slopes_refit_the_run_inputs_and_redraw_the_committed_figure(scratch_root, monkeypatch):
    from notebooks.experimental import plot_lognormal_constraint_slopes as slopes
    stem = scratch_root / 'figures/experimental/lognormal_constraint_slopes'
    monkeypatch.setattr(slopes, 'ROOT', scratch_root)
    monkeypatch.setattr(slopes, 'INPUTS', scratch_root / RUN / 'original_inputs.csv', raising=False)
    monkeypatch.setattr(slopes, 'STEM', stem)
    texts = []
    original_text = slopes.plt.Figure.text
    monkeypatch.setattr(slopes.plt.Figure, 'text', lambda self, x, y, t, **kw: texts.append(t) or original_text(self, x, y, t, **kw))
    slopes.main()
    for suffix in ('.csv', '.json'):
        committed = ROOT / 'figures/experimental' / f'lognormal_constraint_slopes{suffix}'
        assert filecmp.cmp(stem.with_suffix(suffix), committed, shallow=False), suffix
    assert stem.with_suffix('.png').stat().st_size > 0
    assert any(t.startswith(f'The {len(cohort())} bulk-soil inputs of the log-rate shuffle run,') for t in texts)
