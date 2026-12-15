"""Give every experiment its figure folder under figures/experimental/.

A run-style experiment keeps its tables in a run folder, usually
results/experimental/<run>. Its figures go to figures/experimental/<run>,
derived from that folder, and get the same emptiness check as the tables, so no
run writes over another run's figures. `--figure-dir` names another folder;
`--overwrite-figures` allows one that already holds files. A run folder outside
the repository (scratch space, tests) keeps its figures beside its tables.
"""
import argparse
from pathlib import Path

from soil_diskin.run_output import require_empty_output

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/experimental'
FIGURES = ROOT / 'figures/experimental'


def figure_dir_for(output_dir) -> Path:
    """Return the figure folder that matches a table folder.

    results/experimental/<run> -> figures/experimental/<run>; any other folder in
    the repository -> figures/experimental/<its name>; a folder outside the
    repository -> that folder itself.
    """
    output = Path(output_dir).resolve()
    if output.is_relative_to(RESULTS.resolve()):
        return FIGURES.resolve() / output.relative_to(RESULTS.resolve())
    if output.is_relative_to(ROOT.resolve()):
        return FIGURES.resolve() / output.name
    return output


def run_figure_dir(output_dir, figure_dir=None, overwrite=False) -> Path:
    """Return a run's figure folder after the check its table folder gets.

    Call before the run writes anything. figure_dir=None derives the folder from
    output_dir. A folder that already holds files is refused unless overwrite.
    """
    figures = figure_dir_for(output_dir) if figure_dir is None else Path(figure_dir)
    if not overwrite:
        try:
            require_empty_output(figures)
        except FileExistsError as error:
            raise FileExistsError(f'{figures} already holds figures; use a new --output-dir or '
                                  '--figure-dir, or pass --overwrite-figures') from error
    return figures


def add_figure_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --figure-dir and --overwrite-figures, the options run_figure_dir takes."""
    parser.add_argument('--figure-dir', type=Path, default=None,
                        help='Folder for the figures (default: figures/experimental/<output folder>). '
                             'It must be new or empty; the tables stay in the output folder.')
    parser.add_argument('--overwrite-figures', action='store_true',
                        help='Allow a --figure-dir that already holds files.')
