"""Give every experiment its figure folder under figures/experimental/.

A run-style experiment keeps its tables in a run folder, usually
results/experimental/<run>. Its figures go to figures/experimental/<run>,
derived from that folder, and get the same emptiness check as the tables, so no
run writes over another run's figures. `--figure-dir` names another folder;
`--overwrite-figures` allows one that already holds files. A run folder outside
the repository (scratch space, tests) keeps its figures beside its tables.

A script whose figures share a folder with other runs' figures (named by the
input's stem, or a fixed name) checks its exact files instead, with
claim_figure_files: the folder may hold other files, these may not exist.
"""
import argparse
from pathlib import Path

from soil_diskin.run_output import require_empty_output

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/experimental'
FIGURES = ROOT / 'figures/experimental'


def figure_dir_for(output_dir) -> Path:
    """Return the figure folder that matches a table folder.

    results/experimental/<run> -> figures/experimental/<run>; another folder in
    results/ -> figures/experimental/<its path below results/>; any other folder
    in the repository -> figures/experimental/<its path in the repository>; a
    folder outside the repository -> that folder itself. The whole path is kept,
    so runs in results/seed1/trial and results/seed2/trial stay apart.
    """
    output = Path(output_dir).resolve()
    for base in (RESULTS, ROOT / 'results', ROOT):
        if output.is_relative_to(base.resolve()):
            return FIGURES.resolve() / output.relative_to(base.resolve())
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


def claim_figure_files(paths, overwrite=False) -> list:
    """Return the figure files a run will write, after checking that none exists yet.

    Call before the run writes anything. For a folder shared with other runs:
    an existing file there was made by another run (or this one, earlier) and
    is refused unless overwrite.
    """
    paths = [Path(path) for path in paths]
    taken = [str(path) for path in paths if path.exists()]
    if taken and not overwrite:
        raise FileExistsError(f'{", ".join(taken)} already exist(s), from an earlier run; use another input '
                              'or --output-dir, or pass --overwrite-figures')
    return paths


def add_figure_arguments(parser: argparse.ArgumentParser, figure_dir=True) -> None:
    """Add --overwrite-figures and, unless figure_dir=False, --figure-dir (run_figure_dir's options)."""
    if figure_dir:
        parser.add_argument('--figure-dir', type=Path, default=None,
                            help='Folder for the figures (default: figures/experimental/<output folder>). '
                                 'It must be new or empty; the tables stay in the output folder.')
    parser.add_argument('--overwrite-figures', action='store_true',
                        help='Allow figure files (or a --figure-dir) that already exist.')
