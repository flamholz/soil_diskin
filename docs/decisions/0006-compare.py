"""Compare a stage's outputs between two runs of docs/decisions/0006-broadest-exact-width.sh, or with the record.

    python docs/decisions/0006-compare.py OLD NEW [--out FOLDER]

NEW is a folder of collected outputs (OUT/<commit>/<stage>, files under their paths in the repository). OLD is
another such folder, or `record`: then each file's record is, first found,
  - the file at --base in git (a committed output), or
  - item 27's 101-site run, --run/repo/<path> (the pipeline's results), or
  - item 45's records of the bare-fallow check and scan, --wave2/{wave2_round12,scan62_caps_round4}[/figures]/<name>.

One line per file: byte-identical; for a table, the cells that differ beyond rtol 1e-9 and atol 1e-12 (note 0005's
tolerance) and those that differ at all, with the largest change; for a PNG, the pixels that differ; for an SVG,
whether it is identical once matplotlib's date and salted ids are removed; for a PDF, once its dates are. The rows of a table that differ go to
--out/<path>.csv, old and new side by side. Exit 1 when anything differs beyond the tolerance.
"""
import argparse
import io
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pandas as pd

RTOL, ATOL = 1e-9, 1e-12
HOME = Path('/home/yinonmb/projects')


def record(path, base, run, wave2, repo):
    """The record of one output (bytes), and where it came from; (None, None) when there is none."""
    shown = subprocess.run(['git', '-C', str(repo), 'show', f'{base}:{path}'], capture_output=True)
    if shown.returncode == 0:
        return shown.stdout, f'git {base}'
    if (run / 'repo' / path).is_file():
        return (run / 'repo' / path).read_bytes(), 'item 27'
    sub = 'figures' if path.suffix in ('.png', '.svg') else ''
    for folder in ('wave2_round12', 'scan62_caps_round4'):
        candidate = wave2 / folder / sub / path.name
        if candidate.is_file():
            return candidate.read_bytes(), folder
    return None, None


def plain_svg(text):
    text = re.sub(r'<dc:date>.*?</dc:date>', '', text, flags=re.S)
    return re.sub(r'\b(image|[mp]|C[0-9]+_[0-9]+_)[0-9a-f]{10}\b', r'\1', text)


def compare_tables(old, new, name, out):
    a, b = (pd.read_csv(io.BytesIO(x), low_memory=False) for x in (old, new))
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return f'DIFFERENT shape or columns: {a.shape} {list(a.columns)[:6]} against {b.shape} {list(b.columns)[:6]}', 1
    beyond = pd.DataFrame(False, index=a.index, columns=a.columns)
    at_all = beyond.copy()
    largest = {}
    for column in a.columns:
        x, y = a[column], b[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            x, y = x.to_numpy(float), y.to_numpy(float)
            same_nan = np.isnan(x) & np.isnan(y)
            exact = (x == y) | same_nan
            close = np.isclose(y, x, rtol=RTOL, atol=ATOL) | same_nan
            at_all[column], beyond[column] = ~exact, ~close
            if (~exact).any():
                with np.errstate(all='ignore'):
                    d = np.abs(y - x)[~exact]
                    r = (np.abs(y - x) / np.maximum(np.abs(x), ATOL))[~exact]
                largest[column] = (np.nanmax(d) if np.isfinite(d).any() else np.inf,
                                   np.nanmax(r) if np.isfinite(r).any() else np.inf)
        else:
            differ = ~((x.astype(str) == y.astype(str)) | (x.isna() & y.isna()))
            at_all[column] = beyond[column] = differ
            if differ.any():
                largest[column] = ('text', 'text')
    n_beyond, n_any = int(beyond.values.sum()), int(at_all.values.sum())
    if not n_any:
        return 'identical values, bytes differ', 0
    rows = at_all.any(axis=1)
    columns = [c for c in a.columns if at_all[c].any()]
    target = out / f'{name}.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    a[rows].join(b[rows][columns].add_suffix('_new')).to_csv(target, index=False)
    sizes = '; '.join(f'{c} {k}/{v}' if isinstance(k, str) else f'{c} abs {k:.3g} rel {v:.3g}'
                      for c, (k, v) in largest.items())
    verdict = 'DIFFERENT' if n_beyond else 'within tolerance'
    return (f'{verdict}: {n_beyond} cells beyond tolerance, {n_any} differ at all, in {int(rows.sum())} of {len(a)} '
            f'rows; largest change {sizes}'), int(n_beyond > 0)


def compare(old, new, name, out):
    if old == new:
        return 'byte-identical', 0
    suffix = Path(name).suffix
    if suffix == '.csv':
        return compare_tables(old, new, name, out)
    if suffix == '.png':
        a, b = (mpimg.imread(io.BytesIO(x), format='png') for x in (old, new))
        if a.shape != b.shape:
            return f'DIFFERENT size {a.shape} against {b.shape}', 1
        pixels = int(np.any(a != b, axis=-1).sum()) if a.ndim == 3 else int((a != b).sum())
        return ('pixel-identical, bytes differ', 0) if not pixels else (f'DIFFERENT: {pixels} pixels changed', 1)
    if suffix == '.svg':
        same = plain_svg(old.decode()) == plain_svg(new.decode())
        return ('identical but for date and salted ids', 0) if same else ('DIFFERENT', 1)
    if suffix == '.pdf':
        dated = re.compile(rb'/(CreationDate|ModDate) \(D:[^)]*\)')
        same = dated.sub(b'', old) == dated.sub(b'', new)
        return ('identical but for the creation date', 0) if same else ('DIFFERENT', 1)
    return 'DIFFERENT bytes', 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('old')
    parser.add_argument('new', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--base', default='9c17c52')
    parser.add_argument('--run', type=Path, default=HOME / 'soil_diskin_rerun_101_20261216')
    parser.add_argument('--wave2', type=Path, default=HOME / 'item45_wave2')
    args = parser.parse_args()
    out = args.out or args.new.parent / f'diff_{args.new.name}'
    repo = Path(__file__).resolve().parents[2]
    failed = 0
    for path in sorted(p for p in args.new.rglob('*') if p.is_file()):
        name = path.relative_to(args.new)
        if args.old == 'record':
            old, source = record(name, args.base, args.run, args.wave2, repo)
        else:
            other = Path(args.old) / name
            old, source = (other.read_bytes(), 'old') if other.is_file() else (None, None)
        if old is None:
            print(f'{name}: no counterpart')
            continue
        verdict, bad = compare(old, path.read_bytes(), str(name), out)
        failed += bad
        print(f'{name} ({source}): {verdict}', flush=True)
    print(f'{failed} file(s) differ beyond tolerance')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
