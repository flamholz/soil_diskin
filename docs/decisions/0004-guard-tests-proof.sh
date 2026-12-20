#!/usr/bin/env bash
# Proof that the guard-test fixes (note 0004, "The repo-wide guard tests") move no output of the imposed check or
# of the caps check. Run on oort, in item45_wave2/repo checked out at the commit that holds this file:
#   bash docs/decisions/0004-guard-tests-proof.sh WORK
# WORK is the folder above repo/. It holds wave2_round12/ (the check's 7 CSVs and 17 PNGs of record),
# scan62_caps_round0/ (the scan's grids before the caps) and scan62_caps_round4/ (the grids after, and the caps
# check's CSV of record). The check's SVGs as they are before the first run are kept in WORK/guard_round0/ (a later
# run keeps that copy) and compared with the rerun's after matplotlib's per-save date and salted ids are removed.
set -euo pipefail
W=$(realpath "$1")
V=/home/yinonmb/projects/soil_diskin_rerun_101_20261216/repo-exp/.venv
export MPLBACKEND=Agg
git log --oneline -1
git diff --quiet HEAD || { echo 'tracked files differ from HEAD'; exit 3; }

echo '== ruff'
$V/bin/ruff check notebooks/experimental/bare_fallow_imposed_check.py \
  notebooks/experimental/bare_fallow_ar_turnover_scan_caps_check.py tests/test_bare_fallow_imposed_check_reference.py
echo '== tests'
$V/bin/python -m pytest -q -p no:cacheprovider tests/test_experiment_site_counts.py tests/test_pipeline_tables.py \
  tests/test_bare_fallow_imposed_check_reference.py tests/test_bare_fallow_imposed_check_regime.py \
  tests/test_bare_fallow_ar_turnover_scan.py 2>&1 | tail -1

echo '== the scan grids here are those of record'
for f in "$W"/scan62_caps_round4/bare_fallow_ar_turnover_scan*_grid.csv; do
  cmp "$f" "results/experimental/$(basename "$f")" && echo "identical $(basename "$f")"
done

echo '== each grid the caps check reads: read_output against pd.read_csv'
$V/bin/python - "$W" <<'EOF'
import sys
from pathlib import Path
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from notebooks.experimental.bare_fallow_ar_turnover_scan import RESULTS, SCAN, VARIANTS
for folder in (Path(sys.argv[1]) / 'scan62_caps_round0', RESULTS):
    for suffix in VARIANTS.values():
        path = folder / f'{SCAN}{suffix}_grid.csv'
        before, after = pd.read_csv(path), read_output(path)
        pd.testing.assert_frame_equal(after, before, check_exact=True)
        assert before.equals(after) and list(before.dtypes) == list(after.dtypes)
        print('identical frame', path, before.shape)
EOF

echo '== the caps check, rerun, against its CSV of record'
start=$(date +%s)
$V/bin/python -m notebooks.experimental.bare_fallow_ar_turnover_scan_caps_check "$W/scan62_caps_round0" --n-jobs 22 \
  | tail -1
echo "caps check: $(( $(date +%s) - start )) s"
cmp "$W/scan62_caps_round4/bare_fallow_ar_turnover_scan_caps_check.csv" \
  results/experimental/bare_fallow_ar_turnover_scan_caps_check.csv && echo 'identical caps_check.csv'

echo '== the imposed check, rerun as note 0004 runs it'
mkdir -p "$W/guard_round0"
for f in figures/experimental/bare_fallow_imposed_check*.svg; do
  [ -e "$W/guard_round0/$(basename "$f")" ] || cp "$f" "$W/guard_round0/"
done
start=$(date +%s)
$V/bin/python -m notebooks.experimental.bare_fallow_imposed_check --n-jobs 12 \
  --wave1 /home/yinonmb/projects/item45_wave1/wave1_table.csv \
  --balesdent /home/yinonmb/projects/soil_diskin_rerun_101_20261216/repo/results > "$W/check_guard.log"
echo "imposed check: $(( $(date +%s) - start )) s"
$V/bin/python - "$W" <<'EOF'
import filecmp, re, sys
from pathlib import Path
import matplotlib.image as mpimg
import numpy as np
work, failed = Path(sys.argv[1]), 0
record = work / 'wave2_round12'
for old in sorted(record.glob('*.csv')) + sorted((record / 'figures').glob('*.png')):
    folder = 'results/experimental' if old.suffix == '.csv' else 'figures/experimental'
    new = Path(folder) / old.name
    same = filecmp.cmp(old, new, shallow=False)
    if not same and old.suffix == '.png':
        a, b = mpimg.imread(old), mpimg.imread(new)
        verdict = 'pixel-identical, bytes differ' if a.shape == b.shape and np.array_equal(a, b) else 'DIFFERENT'
    else:
        verdict = 'byte-identical' if same else 'DIFFERENT'
    failed += verdict == 'DIFFERENT'
    print(verdict, old.name)


def plain(path):
    """An SVG without what matplotlib changes on every save: the date and the salted ids of clip paths (p),
    markers (m) and embedded images (image). The images themselves are compared, as base64 PNG."""
    text = re.sub(r'<dc:date>.*?</dc:date>', '', path.read_text(), flags=re.S)
    return re.sub(r'\b(image|[mp])[0-9a-f]{10}\b', r'\1', text)


for old in sorted((work / 'guard_round0').glob('*.svg')):
    same = plain(old) == plain(Path('figures/experimental') / old.name)
    failed += not same
    print('identical but for date and clip ids' if same else 'DIFFERENT', old.name)
sys.exit(1 if failed else 0)
EOF
grep -h -o 'Balesdent [0-9]* sites[^<]*' figures/experimental/bare_fallow_imposed_check_summary_rmse.svg | sort -u
