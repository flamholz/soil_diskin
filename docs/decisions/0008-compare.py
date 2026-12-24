"""Note 0008 (item 83): each row's roots before and after the review's fix, input by input.

    python docs/decisions/0008-compare.py OLD NEW

OLD and NEW are two runs' table folders (the counter's <row>.csv): OLD the run at 329438f (the tables committed at
6d721f0), NEW the rerun. A row's inputs come in the same order in every run; each line is checked to be the same
input (its turnover and Fm) before it is compared. Prints, per row, the inputs, the inputs with a root, with two or
more, and every input whose roots changed, and writes NEW/compare.json. Light: it runs on the Mac.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = ['loguniform', 'exp_loguniform', 'sensitivity', 'jump', 'genlognormal', 'gig', 'fixed_tmin', 'hockey']
KEYS = ['table', 'source', 'model', 'site_id', 'row', 'saved_row', 'site_row', 'scenario', 'ratio', 'beta', 'alpha',
        't_min', 'turnover', 'fm']


def counts(frame):
    roots = frame.n_roots.dropna()
    return dict(inputs=len(frame), searched=len(roots), with_root=int(roots.gt(0).sum()),
                two_or_more=int(roots.gt(1).sum()), took_narrower=int(frame.took_narrower.eq(True).sum()))


def main(old, new):
    out = {}
    for name in ROWS:
        a = pd.read_csv(Path(old) / f'{name}.csv', low_memory=False)
        b = pd.read_csv(Path(new) / f'{name}.csv', low_memory=False)
        assert len(a) == len(b), (name, len(a), len(b))
        for column in ('turnover', 'fm'):
            if column in a:
                same = np.isclose(a[column], b[column], rtol=0, atol=0, equal_nan=True)
                assert same.all(), (name, column, np.flatnonzero(~same)[:5])
        changed = a.n_roots.fillna(-1).ne(b.n_roots.fillna(-1))
        keys = [k for k in KEYS if k in a]
        out[name] = dict(before=counts(a), after=counts(b), changed=[
            {k: (v.item() if hasattr(v, 'item') else v) for k, v in row.items()}
            for _, row in a.loc[changed, keys].assign(roots_before=a.roots[changed],
                                                       roots_after=b.roots[changed]).iterrows()])
        print(name, out[name]['before'], '->', out[name]['after'], f"{int(changed.sum())} changed")
        for row in out[name]['changed']:
            print('   ', row)
    (Path(new) / 'compare.json').write_text(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main(*sys.argv[1:3])
