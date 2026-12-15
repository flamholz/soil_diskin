"""Compatibility command for the previous bulk/layer Figure 4 output names.

Writes figures/experimental/fig4_bulk_layers[_no_layered_soilgrids].{png,csv}.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from notebooks.fig3 import ROOT as ROOT, plot_panel as plot_panel, main as generate_figure
from notebooks.experimental.figure_paths import FIGURES


def main(exclude_layered_soilgrids=False):
    # fig3 saves to figures/<output_stem>; this stem keeps the copy under figures/experimental/.
    stem = (FIGURES / 'fig4_bulk_layers').relative_to(ROOT / 'figures')
    generate_figure(exclude_layered_soilgrids, output_stem=str(stem))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclude-layered-soilgrids', action='store_true',
                        help='Exclude SoilGrids-filled layers and save a separate figure; keep bulk unchanged.')
    main(**vars(parser.parse_args()))
