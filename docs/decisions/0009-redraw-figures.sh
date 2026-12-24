#!/bin/bash
# Redraw every pipeline figure whose error bars are built from the scenarios, on oort (decision note 0009).
#
# Runs in a fresh folder that holds this commit's whole tree (git archive, with the commit in COMMIT). Item 27's
# run folder and the refit's are only read. Stages, in order:
#
#   setup  copy item 27's pipeline results/ and data/ (dates kept) and, over them, the refit's four power-law
#          tables of step 06a (its fits: that script's code is unchanged since), then uv sync --frozen
#   run    the lognormal half of step 06a, then the figures (Snakemake, only those rules, forced)
#   check  the exit check on the results (exit 1 when it fails), the comparison with item 27's tables into
#          compare.json and compare.md (exit 1 when its own checks fail), and the exit check on item 27's own
#          tables, bare and with note 0008's fits, which must fail (exit 1 when either passes)
#
#   bash docs/decisions/0009-redraw-figures.sh STAGE      (from the folder, on oort)
set -euo pipefail

RUN=${RUN:-/home/yinonmb/projects/soil_diskin_rerun_101_20261216}          # item 27's run folder, read only
REFIT=${REFIT:-/home/yinonmb/projects/item83_figS4_refit_caf333e}          # the refit's run folder, read only
CORES=${CORES:-8}
RULES=(turnover_sensitivity_analysis_lognormal plot_figS4 plot_figS8 plot_figS7 plot_fig3 plot_fig4b_powerlaw
       fig4b_powerlaw_vegetation_age)
FIGURES=(figures/figS4.png figures/figS8.png figures/figS7.png figures/fig3.png figures/fig4b_powerlaw_alpha1.png
         figures/fig4b_powerlaw_alpha1_vegetation_age.png)
SENSITIVITY=docs/decisions/0008-tables/sensitivity.csv
cd "$(dirname "$0")/../.."
echo "commit $(cat COMMIT)"

case "${1:-}" in
setup)
  rsync -a "$RUN/repo/results/" results/
  rsync -a "$RUN/repo/data/" data/
  rsync -a "$REFIT"/results/06_sensitivity_analysis/powerlaw_turnover_sensitivity_*.csv results/06_sensitivity_analysis/
  uv sync --frozen
  uv run --no-sync snakemake -n --cores "$CORES" --rerun-triggers mtime --allowed-rules "${RULES[@]}" \
    --forcerun "${RULES[@]}" -- "${FIGURES[@]}"
  ;;

run)
  uv run --no-sync snakemake --cores "$CORES" --rerun-triggers mtime --allowed-rules "${RULES[@]}" \
    --forcerun "${RULES[@]}" -- "${FIGURES[@]}"
  md5sum "${FIGURES[@]}" figures/figS8_parameters.png results/06_sensitivity_analysis/06a_lognormal_fnew*.csv \
    results/06_sensitivity_analysis/powerlaw_turnover_sensitivity_*.csv
  ;;

check)
  uv run --no-sync python docs/decisions/0009-exit-check.py results --n-jobs "$CORES"
  uv run --no-sync python docs/decisions/0009-compare.py "$RUN/repo/results" results "$SENSITIVITY" \
    --json compare.json > compare.md || { cat compare.md; exit 1; }
  cat compare.md
  for more in "" "--fits-from-0008 $SENSITIVITY"; do
    echo "== the exit check on item 27's tables $more"
    code=0
    # shellcheck disable=SC2086
    uv run --no-sync python docs/decisions/0009-exit-check.py "$RUN/repo/results" $more --n-jobs "$CORES" || code=$?
    echo "exit code: $code"
    if [ "$code" -ne 1 ]; then
      echo "the exit check should fail (exit 1) on item 27's tables" >&2
      exit 1
    fi
  done
  ;;

*)
  echo "usage: $0 setup|run|check" >&2
  exit 2
  ;;
esac
