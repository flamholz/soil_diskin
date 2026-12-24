#!/bin/bash
# Refit Figure S4's power-law row at this commit, on oort (decision note 0009, item 83).
#
# Runs in a fresh folder that holds this commit's whole tree (git archive, with the commit in COMMIT), as
# note 0005 did. Item 27's run folder is only read. Stages, in order:
#
#   setup  copy item 27's pipeline results/ and data/ (dates kept), uv sync --frozen, and dry runs of what
#          item 27's command (--rerun-triggers mtime) would remake for Figure S4: with this commit's Snakefile,
#          and with f330c5c's when Snakefile.f330c5c is in the folder
#   run    both halves of step 06a and plot_figS4 (Snakemake, only those three rules, forced)
#   check  the exit check on the new tables (exit 1 when it fails), then the comparison with item 27's
#          tables into compare.json and compare.md (exit 1 when its own checks fail)
#
#   bash docs/decisions/0009-refit-figS4.sh STAGE      (from the folder, on oort)
set -euo pipefail

RUN=${RUN:-/home/yinonmb/projects/soil_diskin_rerun_101_20261216}  # item 27's run folder, read only
CORES=${CORES:-12}
RULES=(turnover_sensitivity_analysis_powerlaw_gamma turnover_sensitivity_analysis_lognormal plot_figS4)
cd "$(dirname "$0")/../.."
echo "commit $(cat COMMIT)"

case "${1:-}" in
setup)
  rsync -a "$RUN/repo/results/" results/
  rsync -a "$RUN/repo/data/" data/
  uv sync --frozen
  echo "== dry run, this commit's Snakefile, item 27's triggers"
  uv run --no-sync snakemake -n --cores "$CORES" --rerun-triggers mtime --allowed-rules "${RULES[@]}" -- figures/figS4.png
  if [ -f Snakefile.f330c5c ]; then
    echo "== dry run, f330c5c's Snakefile, item 27's triggers"
    uv run --no-sync snakemake -n --snakefile Snakefile.f330c5c --cores "$CORES" --rerun-triggers mtime \
      --allowed-rules "${RULES[@]}" -- figures/figS4.png
  fi
  ;;

run)
  uv run --no-sync snakemake --cores "$CORES" --allowed-rules "${RULES[@]}" --forcerun "${RULES[@]}" -- figures/figS4.png
  ;;

check)
  uv run --no-sync python docs/decisions/0009-exit-check.py results --n-jobs "$CORES"
  uv run --no-sync python docs/decisions/0009-compare.py "$RUN/repo/results" results \
    docs/decisions/0008-tables/sensitivity.csv --json compare.json | tee compare.md
  ;;

*)
  echo "usage: $0 setup|run|check" >&2
  exit 2
  ;;
esac
