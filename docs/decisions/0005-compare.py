"""Compare the outputs remade at this commit with item 27's, and stage them (decision note 0005).

Remade means written by a step of this checkout's experiment run (its traces) or, under figures/
outside figures/experimental, newer than the pipeline stage's start (`--since`). Each remade file is
compared with item 27's uncommitted copy: $RUN/repo-exp for the experiments, $RUN/repo for the
pipeline's figures. Tables and JSON are compared by value, PNGs by pixel; a PDF or SVG embeds its
date and random ids, so it is reported with its PNG.

With --stage: `git add` every remade file that is tracked, and every renamed output in RENAMED whose
new files were all remade, with `git rm` of the tracked files it replaces. Nothing else is staged.

    python docs/decisions/0005-compare.py --run RUN --logs LOGS --since MARKER [--stage]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(subprocess.run(['git', 'rev-parse', '--show-toplevel'], capture_output=True, text=True,
                           check=True).stdout.strip())
sys.path.insert(0, str(ROOT))
from soil_diskin.experimental.experiment_run import read_trace  # noqa: E402

FE = 'figures/experimental'
# Tracked outputs a scheduled script now writes under another name, as (old stems, new stems).
# The site count left the names (decision 0002, class 1); records are named by site_id (56dc569);
# the median-mode figure picks its records by quantile, which on 101 rows are other rows.
RENAMED = [
    ((f'{FE}/age_vs_radiocarbon_age_99_sites', f'{FE}/age_vs_radiocarbon_age_99_sites_fits'),
     (f'{FE}/age_vs_radiocarbon_age', f'{FE}/age_vs_radiocarbon_age_fits')),
    ((f'{FE}/sigma_vs_powerlaw_ratio_99_sites',), (f'{FE}/sigma_vs_powerlaw_ratio',)),
    ((f'{FE}/site_rate_distributions_0',), (f'{FE}/site_rate_distributions_N100',)),
    ((f'{FE}/site_log_rate_distributions_0',), (f'{FE}/site_log_rate_distributions_N100',)),
    ((f'{FE}/site_log_rate_distributions_0_loglog',), (f'{FE}/site_log_rate_distributions_N100_loglog',)),
    ((f'{FE}/site_soft_cutoff_alpha_scan_rates_0_kge', f'{FE}/site_soft_cutoff_alpha_scan_rates_0_kge_kpk_loglog',
      f'{FE}/site_soft_cutoff_alpha_scan_rates_0_kge_pdf_loglog'),
     (f'{FE}/site_soft_cutoff_alpha_scan_rates_N100_kge', f'{FE}/site_soft_cutoff_alpha_scan_rates_N100_kge_kpk_loglog',
      f'{FE}/site_soft_cutoff_alpha_scan_rates_N100_kge_pdf_loglog')),
    (tuple(f'{FE}/median_mode/rate_approximations_record_{n}' for n in (3, 8, 54)),
     tuple(f'{FE}/median_mode/rate_approximations_record_{n}' for n in ('N004', 'N062', 'N073'))),
    (tuple(f'{FE}/median_mode/median_mode_record_{n}' for n in (3, 8, 54)),
     tuple(f'{FE}/median_mode/median_mode_record_{n}' for n in (16, 55, 71))),
]


def git(*args):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def remade(logs, since):
    """Paths (relative) this checkout's runs wrote under figures/."""
    paths = set()
    for folder in (Path(logs) / 'trace').glob('*'):
        for kind, path in read_trace(folder):
            path = Path(path)
            if kind == 'w' and path.exists() and path.is_relative_to(ROOT / 'figures'):
                paths.add(path.relative_to(ROOT).as_posix())
    marker = Path(since).stat().st_mtime
    for path in (ROOT / 'figures').rglob('*'):
        relative = path.relative_to(ROOT).as_posix()
        if path.is_file() and not relative.startswith(FE + '/') and path.stat().st_mtime > marker:
            paths.add(relative)
    return paths


def same_values(a, b):
    """'' when two tables or JSON documents agree to 1e-9 relative, else what differs."""
    if a.suffix == '.json':
        x, y = json.loads(a.read_text()), json.loads(b.read_text())
        x, y = pd.json_normalize(x if isinstance(x, list) else [x]), pd.json_normalize(y if isinstance(y, list) else [y])
    else:
        x, y = pd.read_csv(a, low_memory=False), pd.read_csv(b, low_memory=False)
    if x.shape != y.shape or list(x.columns) != list(y.columns):
        return f'shape {y.shape} -> {x.shape}' + (', columns differ' if list(x.columns) != list(y.columns) else '')
    differ = []
    for column in x.columns:
        p, q = x[column], y[column]
        if pd.api.types.is_numeric_dtype(p) and pd.api.types.is_numeric_dtype(q):
            p, q = p.to_numpy(float), q.to_numpy(float)
            close = np.isclose(p, q, rtol=1e-9, atol=1e-12, equal_nan=True)
            if not close.all():
                rel = np.nanmax(np.abs(p - q)[~close] / np.maximum(np.abs(q[~close]), 1e-300))
                differ.append(f'{column} ({(~close).sum()} rows, max rel {rel:.2g})')
        elif not (p.astype(str) == q.astype(str)).all():
            differ.append(f'{column} ({(p.astype(str) != q.astype(str)).sum()} rows)')
    return '; '.join(differ)


def compare(path, other):
    """How `path` (this run) differs from `other` (item 27's copy)."""
    a, b = ROOT / path, Path(other)
    if not b.exists():
        return 'no item-27 copy', ''
    if a.read_bytes() == b.read_bytes():
        return 'identical', ''
    if a.suffix in ('.csv', '.gz', '.json'):
        detail = same_values(a, b)
        return ('same values', '') if not detail else ('DIFFERS', detail)
    if a.suffix == '.png':
        from matplotlib.image import imread
        x, y = imread(a), imread(b)
        if x.shape != y.shape:
            return 'DIFFERS', f'size {y.shape[:2]} -> {x.shape[:2]}'
        changed = np.any(np.abs(x - y) > 1e-6, axis=-1).mean()
        return ('same pixels', '') if changed == 0 else ('DIFFERS', f'{changed:.2%} of pixels')
    return 'vector', 'embeds its date and ids; see its PNG'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--since', type=Path, required=True)
    parser.add_argument('--stage', action='store_true')
    args = parser.parse_args()
    tracked = set(git('ls-files', 'figures').split('\n')) - {''}
    made = remade(args.logs, args.since)
    replaced, replacing = set(), set()
    for old, new in RENAMED:
        new_files = {p for p in made if any(p.startswith(s + '.') for s in new)}
        old_files = {p for p in tracked if any(p.startswith(s + '.') for s in old)}
        if {Path(p).with_suffix('').as_posix() for p in new_files} == set(new) and old_files:
            replacing |= new_files
            replaced |= old_files
    rows = []
    for path in sorted(made & tracked | replacing):
        source = args.run / ('repo-exp' if path.startswith(FE + '/') else 'repo') / path
        status, detail = compare(path, source)
        changed = path in replacing or (ROOT / path).read_bytes() != subprocess.run(
            ['git', '-C', str(ROOT), 'show', f'HEAD:{path}'], capture_output=True, check=True).stdout
        rows.append((path, 'new name' if path in replacing else ('changed' if changed else 'unchanged'), status, detail))
    print(f'# Remade outputs against item 27\'s\n\nCommit `{git("rev-parse", "HEAD").strip()}`.\n')
    counts = pd.Series([r[2] for r in rows]).value_counts()
    print(', '.join(f'{n} {k}' for k, n in counts.items()), '\n')
    print('| File | Against HEAD | Against item 27 | Detail |\n|---|---|---|---|')
    for row in rows:
        print('| ' + ' | '.join(row) + ' |')
    print(f'\n## Tracked files replaced by a new name ({len(replaced)})\n')
    print('\n'.join(f'- {p}' for p in sorted(replaced)) or '- none')
    stale = sorted(p for p in tracked - made - replaced if p.startswith(FE + '/'))
    print(f'\n## Tracked experiment outputs not remade ({len(stale)})\n')
    print('\n'.join(f'- {p}' for p in stale) or '- none')
    untracked = sorted(made - tracked - replacing)
    print(f'\n## Remade files never tracked, left out ({len(untracked)})\n')
    print('\n'.join(f'- {p}' for p in untracked) or '- none')
    if args.stage:
        changed = [r[0] for r in rows if r[1] != 'unchanged']
        if changed:
            git('add', '--', *changed)
        if replaced:
            git('rm', '-q', '--', *sorted(replaced))
        print(f'\nstaged {len(changed)} files and the removal of {len(replaced)}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
