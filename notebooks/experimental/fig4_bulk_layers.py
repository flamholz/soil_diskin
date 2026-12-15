"""Compatibility command for the previous bulk/layer Figure 4 output names."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from notebooks.fig4 import ROOT as ROOT, plot_panel as plot_panel, main as generate_figure


def main(exclude_layered_soilgrids=False):
    generate_figure(exclude_layered_soilgrids, output_stem='fig4_bulk_layers')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclude-layered-soilgrids', action='store_true',
                        help='Exclude SoilGrids-filled layers and save a separate figure; keep bulk unchanged.')
    main(**vars(parser.parse_args()))
