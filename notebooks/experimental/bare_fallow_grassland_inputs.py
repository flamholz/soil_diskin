"""Pre-fallow grassland NPP and the carbon input to the sampled layer, from local herbage yields.

Run: python notebooks/experimental/bare_fallow_grassland_inputs.py
Reads the herbage yields in data/bare_fallow_literature/site_measurements.csv
(quantity herbage_yield_t_dm_ha) and the grass-ley allometry of Fujisaki et
al. (2026) in data/fujisaki2026/crop_allom.csv; writes
results/experimental/bare_fallow_grassland_inputs.csv, one row per yield and
series. Only sites with a measured local yield appear.

The conversion is the dataset's own (its code/c_input_calculation.R), with
the herbage yield as the harvested product, all in t C/ha/yr:
  shoot          yield / HI x 0.45       (HI = 0.83: a fifth as much again stays as stubble)
  root           yield / (shoot:root x HI) x 0.40      (shoot:root = 1.5)
  rhizodeposits  0.65 x root
  NPP            shoot + root + rhizodeposits
  in the layer   (root + rhizodeposits) x (1 - Beta^depth), Beta = 0.953,
                 plus the shoot carbon that returns to the soil
What returns above ground depends on management:
  unmanaged  all shoot carbon (this column is also the NPP delivered to the layer)
  grazed     stubble, the quarter of the herbage left uneaten (Rothamsted Report
             for 1961, p. 176), and EXCRETA_RETURN of what is eaten (assumed)
  cut        stubble only
The depth is that of the pre-fallow stock: where that stock is on an
equivalent soil mass reaching below the sampling depth (Rothamsted, 0-30.7 cm
in 1959; Barre et al. 2010, section 2.2), the input is taken to that depth.
The allometry is for sown grass leys; old permanent grass may put more below
ground, which these numbers would then understate.
"""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import DATA, fujisaki_table, load_series  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

LITERATURE = ROOT / 'data/bare_fallow_literature/site_measurements.csv'
OUTPUT = ROOT / 'results/experimental/bare_fallow_grassland_inputs.csv'
SHOOT_C, ROOT_C, RHIZODEPOSITION = .45, .40, .65  # the dataset's carbon contents and extra-root factor
EATEN = .75           # share of the herbage used by the grazing animal
EXCRETA_RETURN = .30  # share of eaten carbon returned in dung; an assumption, roughly 70% digestibility
# Management of the sward before it was ploughed. Highfield: "permanent grass, mainly grazed,
# for more than a century" (Details of the Classical and Long-term Experiments up to 1967, p. 78).
PREFALLOW_MANAGEMENT = {'rothamsted_ltbf': 'grazed'}
# Depth that held the first (pre-fallow) stock when it is on an equivalent soil mass.
PREFALLOW_STOCK_DEPTH_CM = {'rothamsted_ltbf': 30.7}


def main():
    allometry = read_output(DATA / 'crop_allom.csv')
    ley = allometry[(allometry.crop_name == 'grass ley') & (allometry.crop_type == 'main crop')].iloc[0]
    literature = read_output(LITERATURE)
    yields = literature[literature.quantity == 'herbage_yield_t_dm_ha']
    soc = fujisaki_table('soc.csv').set_index(['site_name', 'treatment']).sort_index()

    rows = []
    for series in load_series():
        depth = soc.loc[(series['site_name'], series['treatment']), 'lower_sampling_depth'].iloc[0]
        stock_depth = PREFALLOW_STOCK_DEPTH_CM.get(series['site_name'], depth)
        root_share = 1 - ley.Beta**stock_depth
        for record in yields[yields.site_name == series['site_name']].itertuples():
            herbage = record.value * SHOOT_C
            shoot = herbage / ley.HI
            root = record.value / (ley.shoot_root * ley.HI) * ROOT_C
            below = root * (1 + RHIZODEPOSITION)
            stubble = shoot - herbage
            inputs = dict(
                unmanaged=shoot + below * root_share,
                grazed=stubble + herbage * (1 - EATEN + EATEN * EXCRETA_RETURN) + below * root_share,
                cut=stubble + below * root_share)
            row = dict(name=series['name'], site_name=series['site_name'], yield_plot=record.plot,
                       yield_years=record.year, herbage_yield_t_dm_ha=record.value,
                       npp_t_c_ha_yr=shoot + below, shoot_t_c_ha_yr=shoot, below_ground_t_c_ha_yr=below,
                       layer_bottom_cm=depth, prefallow_stock_depth_cm=stock_depth,
                       below_ground_share_in_layer=root_share,
                       prefallow_stock_t_c_ha=series['stocks'][0])
            for management, value in inputs.items():
                row[f'layer_input_{management}_t_c_ha_yr'] = value
                row[f'turnover_{management}_years'] = series['stocks'][0] / value
            row['prefallow_management'] = PREFALLOW_MANAGEMENT[series['site_name']]
            row['turnover_prefallow_years'] = row[f"turnover_{row['prefallow_management']}_years"]
            rows.append(row)

    table = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)
    print(f'Saved {OUTPUT}')
    print(table.drop(columns=['site_name', 'yield_plot']).T.to_string(float_format=lambda value: f'{value:.3g}'))


if __name__ == '__main__':
    main()
