"""Recount note 0005's comparison with item 27's outputs from the files themselves (review round 1).

Takes only the list of paths from 0005-compare.py's report (its first table's first column), and
compares each committed file (`git show HEAD:path`) with item 27's copy ($RUN/repo-exp for
figures/experimental, $RUN/repo for the pipeline's figures) on its own: bytes; for a table or JSON,
values read exactly (round-trip floats), then the largest relative difference; for a PNG, pixels;
for a PDF or SVG, bytes only, and for an SVG what is left once its date and generated ids are blanked.

    python docs/decisions/0005-recount.py --run RUN --report compare.md
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

FE = 'figures/experimental/'


def committed(path):
    return subprocess.run(['git', 'show', f'HEAD:{path}'], capture_output=True, check=True).stdout


def table(data, suffix):
    if suffix == '.json':
        document = json.loads(data)
        return pd.json_normalize(document if isinstance(document, list) else [document])
    return pd.read_csv(io.BytesIO(data), float_precision='round_trip', low_memory=False,
                       compression='gzip' if suffix == '.gz' else None)


def values(a, b, suffix):
    """('same values' | 'differ', the largest relative difference or what differs)."""
    x, y = table(a, suffix), table(b, suffix)
    if x.shape != y.shape or list(x.columns) != list(y.columns):
        return 'differ', f'shape {y.shape} -> {x.shape}'
    worst, text = 0.0, []
    for column in x.columns:
        p, q = x[column], y[column]
        if pd.api.types.is_numeric_dtype(p) and pd.api.types.is_numeric_dtype(q):
            p, q = p.to_numpy(float), q.to_numpy(float)
            both = ~(np.isnan(p) & np.isnan(q))
            if (np.isnan(p) != np.isnan(q)).any():
                text.append(f'{column}: NaN differs')
            d = np.abs(p - q)[both & ~np.isnan(p - q)]
            scale = np.abs(q)[both & ~np.isnan(p - q)]
            if len(d) and d.max() > 0:
                worst = max(worst, float(np.max(d / np.maximum(scale, 1e-300))))
        elif not (p.astype(str) == q.astype(str)).all():
            text.append(f'{column}: {(p.astype(str) != q.astype(str)).sum()} cells')
    if text or worst > 1e-9:
        return 'differ', '; '.join(text + [f'max rel {worst:.2g}'] * (worst > 0))
    return ('same values' if worst == 0 else 'within 1e-9'), (f'max rel {worst:.2g}' if worst else 'exact')


def pixels(a, b):
    from PIL import Image
    x, y = (np.asarray(Image.open(io.BytesIO(d)).convert('RGBA')) for d in (a, b))
    if x.shape != y.shape:
        return 'differ', f'size {y.shape[:2]} -> {x.shape[:2]}'
    changed = (x != y).any(axis=-1).mean()
    return ('same pixels', 'exact') if changed == 0 else ('differ', f'{changed:.3%} of pixels')


def svg_body(data):
    text = data.decode()
    text = re.sub(r'<dc:date>[^<]*</dc:date>', '', text)
    for name in sorted(set(re.findall(r'id="([^"]+)"', text)), key=len, reverse=True):
        if re.fullmatch(r'[A-Za-z0-9_]*[0-9a-f]{10}', name):  # matplotlib's hashed ids: p…, m…, C0_0_…
            text = text.replace(name, 'ID')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    paths = [line.split(' | ')[0].removeprefix('| ') for line in args.report.read_text().splitlines()
             if line.startswith('| figures/')]
    rows = []
    for path in paths:
        a = committed(path)
        other = args.run / ('repo-exp' if path.startswith(FE) else 'repo') / path
        if not other.exists():
            rows.append((path, 'no item-27 copy', ''))
            continue
        b = other.read_bytes()
        suffix = Path(path).suffix
        if a == b:
            rows.append((path, 'bytes', ''))
        elif suffix in ('.csv', '.gz', '.json'):
            rows.append((path, *values(a, b, suffix)))
        elif suffix == '.png':
            rows.append((path, *pixels(a, b)))
        elif suffix == '.svg':
            same = svg_body(a) == svg_body(b)
            rows.append((path, 'vector', 'svg same once date and ids are blanked' if same else 'svg drawing differs'))
        else:
            rows.append((path, 'vector', suffix))
    print(f'{len(paths)} paths ({len(set(paths))} distinct)')
    print('by status:', dict(Counter(r[1] for r in rows)))
    print('by status and suffix:', dict(sorted(Counter((r[1], Path(r[0]).suffix) for r in rows).items())))
    print('vector detail:', dict(Counter(r[2] for r in rows if r[1] == 'vector')))
    for row in rows:
        if row[1] not in ('bytes',) and not (row[1] == 'vector' and row[2].startswith('svg same')):
            print(' | '.join(row))
    return 0


if __name__ == '__main__':
    sys.exit(main())
