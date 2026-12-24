#!/usr/bin/env bash
# Proof of note 0008 (item 83): count the exact widths of the fits the bomb-peak fix left alone. Run on oort from a
# copy of one commit (git archive, with the commit in its COMMIT file) after `uv sync --frozen` there:
#
#   bash docs/decisions/0008-left-alone-count.sh OUT [ROW ...] [-- EXTRA ...]       (cwd: the copy)
#
# ROW defaults to every row of note 0008, after the counter's tests. EXTRA goes to each row (--limit 3 for a smoke
# run). Each row writes OUT/<row>.csv and OUT/<row>.json, its log OUT/<row>.log; the tests' log is OUT/tests.log.
# The script exits non-zero when the tests or a row fail (a row's own check fails it, as the sensitivity's
# reproduction of its saved predictions does).
set -euo pipefail

RUN=/home/yinonmb/projects/soil_diskin_rerun_101_20261216  # item 27's 101-site run, read only
RESULTS=${RESULTS:-$RUN/repo/results}
EXP=${EXP:-$RUN/repo-exp/results}
CORES=${CORES:-22}
OUT=${1:?usage: $0 OUT [ROW ...] [-- EXTRA ...]}
shift
ROWS=() EXTRA=()
while (($#)); do
  if [[ $1 == -- ]]; then shift; EXTRA=("$@"); break; fi
  ROWS+=("$1"); shift
done
((${#ROWS[@]})) || ROWS=(tests loguniform exp_loguniform hockey shared_alpha genlognormal gig fixed_tmin jump sensitivity)
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
echo "== commit $(cat COMMIT 2>/dev/null || git rev-parse HEAD) on $(hostname), $(TZ=Asia/Jerusalem date)"
echo "== results $RESULTS, experiments $EXP, ${CORES} cores, rows ${ROWS[*]}, extra ${EXTRA[*]:-none}"
status=0
for row in "${ROWS[@]}"; do
  start=$(date +%s)
  if [[ $row == tests ]]; then
    # The counter's tests. The guard tests that read every experiment's source run on the Mac's git checkout:
    # one of them lists tracked files with git, and this copy is not a git checkout.
    uv run --no-sync pytest -q -p no:cacheprovider -rsfE tests/test_left_alone_count.py \
      > "$OUT/tests.log" 2>&1 || { s=$?; echo "!! tests exit $s"; status=$s; }
    tail -1 "$OUT/tests.log"
  else
    uv run --no-sync python -m notebooks.experimental.left_alone_count "$row" --results "$RESULTS" \
      --exp-results "$EXP" --out "$OUT" --n-jobs "$CORES" "${EXTRA[@]}" > "$OUT/$row.log" 2>&1 \
      || { s=$?; echo "!! $row exit $s ($OUT/$row.log)"; status=$s; }
    tail -1 "$OUT/$row.log"
  fi
  echo "$row: $(( $(date +%s) - start )) s"
done
exit "$status"
