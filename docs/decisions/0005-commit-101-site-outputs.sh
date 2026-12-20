#!/bin/bash
# Remake, at this commit, every committed output that still shows October's 99 sites, and stage it
# for a commit (decision note 0005, item 68).
#
# Item 27 (decision note 0002) ran the pipeline in $RUN/repo and every experiment in $RUN/repo-exp
# on main's 101 sites, but no stage of its script carried the outputs into git: they stayed in
# oort's working trees, and every branch kept October's 99-site figures and tables.
#
# Stages, each run on oort in the checkout $DIR/repo-exp (a clone at this commit), in order:
#
#   setup        copy the 101-site pipeline's results/ and data/ from $RUN/repo (dates kept, so the
#                experiments' tables stay newer than their inputs) and the ISRaD NPP cache from $RUN/repo-exp
#   experiments  every scheduled experiment that reads the Balesdent cohort (experiment_run run --only)
#   pipeline     the pipeline's figures under figures/, from the copied results (Snakemake, plot rules
#                only), and the old-numbering Figure 4 (figures/fig4.*) with its script from 2ae24a3
#   compare      each remade output against item 27's uncommitted one (docs/decisions/0005-compare.py)
#   collect      stage the remade tracked outputs, the renamed outputs that replace tracked ones, and
#                the removal of the tracked files they replace
#
#   bash docs/decisions/0005-commit-101-site-outputs.sh STAGE      (from the checkout, on oort)
set -euo pipefail

RUN=${RUN:-/home/yinonmb/projects/soil_diskin_rerun_101_20261216}  # item 27's run folder, read only
DIR=${DIR:-/home/yinonmb/projects/item68_kinetics_101}
LOGS=$DIR/logs
CORES=12
cd "$(git rev-parse --show-toplevel)"

# Steps that do not read the Balesdent cohort (bare fallow, Rothamsted, synthetic recoveries, the
# matched CENTURY perturbation), and the calibrations whose tables are not committed (03b, 03e, 03f,
# 03h and 04c write only under results/experimental, which git ignores).
NOT_COHORT='^(bare_fallow_|rothamsted_|lognormal_recovery_experiment|matched_century_perturbation|03[befh]_|04c_)'

# The pipeline's tracked figures that read the cohort, and the rules that make them.
FIGURES=(figures/fig1.png figures/fig2.png figures/fig3.png figures/figS1.png figures/figS2.png figures/figS3.png
         figures/figS4.png figures/figS5.png figures/figS6.png figures/figS7.png figures/figS8.png
         figures/fig4b_powerlaw_alpha1.png figures/fig4b_powerlaw_alpha1_vegetation_age.png)
RULES=(plot_fig1 plot_fig2 plot_fig3 plot_figS1 plot_figS2 plot_figS3 plot_figS4 plot_figS5 plot_figS6 plot_figS7
       plot_figS8 plot_fig4b_powerlaw fig4b_powerlaw_vegetation_age)

case "${1:-}" in
setup)
  echo "commit $(git rev-parse HEAD)"
  rsync -a "$RUN/repo/results/" results/
  rsync -a "$RUN/repo/data/" data/
  cp -p "$RUN"/repo-exp/results/experimental/israd_npp.{csv,json} results/experimental/
  uv sync --frozen
  uv run --no-sync python -m soil_diskin.experimental.experiment_run check-inputs --after-pipeline
  ;;

experiments)
  echo "commit $(git rev-parse HEAD)"
  mapfile -t steps < <(uv run --no-sync python -m soil_diskin.experimental.experiment_run list | cut -f1 \
                       | grep -Ev "$NOT_COHORT")
  echo "${#steps[@]} steps: ${steps[*]}"
  uv run --no-sync python -m soil_diskin.experimental.experiment_run run --logs "$LOGS/experiments" --only "${steps[@]}"
  ;;

pipeline)
  echo "commit $(git rev-parse HEAD)"
  touch "$DIR/pipeline.start"  # 0005-compare.py takes what is newer under figures/ as this stage's
  # Only the rules that draw these figures may run; every table they read is the 101-site pipeline's.
  uv run --no-sync snakemake --cores $CORES --allowed-rules "${RULES[@]}" --forcerun "${RULES[@]}" -- "${FIGURES[@]}"
  # Figure 4 in the old numbering: main draws it as fig3.py now (1bfd1e6), but figures/fig4.* stay
  # tracked; item 44 remade them with the script restored in 2ae24a3, run the same way here.
  rm -f notebooks/fig4.py && git show 2ae24a3:notebooks/fig4.py > notebooks/fig4.py  # untracked, as item 44 ran it; it finds the root by its path
  uv run --no-sync python -m notebooks.fig4
  rm notebooks/fig4.py
  ;;

compare)
  uv run --no-sync python docs/decisions/0005-compare.py --run "$RUN" --logs "$LOGS/experiments" \
    --since "$DIR/pipeline.start" | tee "$DIR/compare.md"
  ;;

collect)
  uv run --no-sync python docs/decisions/0005-compare.py --run "$RUN" --logs "$LOGS/experiments" \
    --since "$DIR/pipeline.start" --stage
  git status --short -- figures | sort | uniq -c | head
  ;;

*)
  echo "usage: $0 setup|experiments|pipeline|compare|collect" >&2
  exit 2
  ;;
esac
