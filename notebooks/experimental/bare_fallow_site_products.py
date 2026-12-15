"""Independent turnover and radiocarbon estimates at the bare-fallow sites.

Run from the repository root (needs Earth Engine credentials, like
02_get_turnover_14C.py): python notebooks/experimental/bare_fallow_site_products.py
Writes results/experimental/bare_fallow_site_products.csv (one row per
series of bare_fallow_log_time.py) and bare_fallow_site_inputs.csv (cropped
treatments with measured carbon inputs).

Two depth supports are kept apart:

Sampled layer (0-20 to 0-30 cm, the layer the fallow fits describe).
  stock      first measurement of the fallow series, i.e. the pre-fallow stock
  input      MODIS NPP times the share DEFAULT_ALLOCATION sends to the layer
  turnover   stock / input
  14C        Shi et al. (2020) delta-14C, thickness-weighted over the layer

0-100 cm (the support of the bulk calibration sites).
  stock      SoilGrids 0-100 cm (get_soc_with_bulk_density)
  turnover   stock / NPP, all NPP entering the column
  14C        Shi delta-14C averaged over SoilGrids layers, weighted by each
             layer's organic carbon concentration times thickness
             (column_delta14c_depth_mean is the unweighted mean, for reference)
SoilGrids masks built-up pixels; where the site's own pixel is masked the
nearest unmasked point on a 0.5 km lattice is used (soilgrids_shift_km).

NPP, the Shi sampling and the input allocation are the functions of
02_get_turnover_14C.py; fm = 1 + delta-14C/1000 with the repository's
reference year 2000. NPP is today's vegetation at 10 km (2001 onward), not
the pre-fallow grassland or crop, and it is total NPP: harvest exports are
not removed, so on arable land the true soil input is smaller.

Site inputs: for cropped treatments without organic amendments in the same
experiments (Ultuna, Colmar), Fujisaki et al. (2026) give carbon inputs per
crop cycle, already scaled to the sampled layer. Their turnover is the mean
stock divided by the mean annual input; these plots are not at steady state.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_log_time import DATA, fujisaki_table, load_series  # noqa: E402
from soil_diskin import soilgrids_utils  # noqa: E402

from soil_diskin.experimental import site_inputs as prepare  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

RESULTS = ROOT / 'results/experimental'
SOILGRIDS_LAYERS = {'0-5cm': (0, 5), '5-15cm': (5, 15), '15-30cm': (15, 30),
                    '30-60cm': (30, 60), '60-100cm': (60, 100)}


def soilgrids_near(latitude, longitude, step_km=.5, rings=4):
    """SoilGrids at the nearest lattice point whose layers to 100 cm are all unmasked.

    Returns the 0-100 cm stock (kg/m2), the layer concentrations (g/kg) and the shift (km).
    """
    lattice = sorted(((i, j) for i in range(-rings, rings + 1) for j in range(-rings, rings + 1)),
                     key=lambda shift: np.hypot(*shift))
    for north, east in lattice:
        lat = latitude + north * step_km / 111.2
        lon = longitude + east * step_km / (111.2 * np.cos(np.radians(latitude)))
        layers = soilgrids_utils.get_soc_at_point(lat, lon)
        if None in [layers[name] for name in SOILGRIDS_LAYERS]:
            continue
        stock = soilgrids_utils.get_soc_with_bulk_density(lat, lon)
        if stock is not None:
            return stock, layers, step_km * np.hypot(north, east)
    raise LookupError(f'no unmasked SoilGrids pixel within {rings * step_km} km of {latitude}, {longitude}')


def product_table():
    series = pd.DataFrame(load_series())
    metadata = fujisaki_table('site_metadata.csv').set_index('site_name')
    soc = fujisaki_table('soc.csv').set_index(['site_name', 'treatment'])
    table = series[['name', 'site_name', 'treatment', 'previous_lu']].copy()
    table[['latitude', 'longitude']] = metadata.loc[table.site_name, ['latitude', 'longitude']].to_numpy()
    table['layer_bottom_cm'] = [soc.loc[key, 'lower_sampling_depth'].iloc[0]
                                for key in zip(table.site_name, table.treatment)]
    table['layer_stock_t_ha'] = [stocks[0] for stocks in series.stocks]

    places = table[['latitude', 'longitude']].drop_duplicates().reset_index(drop=True)
    places['npp_g_m2_yr'] = prepare.fetch_npp(
        places.rename(columns={'latitude': 'Latitude', 'longitude': 'Longitude'}))
    with xr.open_dataset(ROOT / 'data/shi_2020/global_delta_14C.nc') as shi:
        delta, filled = prepare.sample_radiocarbon(shi, places)  # per one-cm depth
    columns = []
    for place, profile in zip(places.itertuples(), delta):
        # Earth Engine is already initialised by fetch_npp.
        stock, concentration, shift = soilgrids_near(place.latitude, place.longitude)
        weights = np.array([concentration[layer] * (bottom - top)
                            for layer, (top, bottom) in SOILGRIDS_LAYERS.items()])
        layer_delta = [profile[top:bottom].mean() for top, bottom in SOILGRIDS_LAYERS.values()]
        columns.append(dict(column_stock_t_ha=stock * 10,  # kg/m2 to t/ha
                            soilgrids_shift_km=shift,
                            column_delta14c=weights @ layer_delta / weights.sum(),
                            column_delta14c_depth_mean=profile.mean()))
    places = places.join(pd.DataFrame(columns))
    places['column_turnover_years'] = places.column_stock_t_ha / (places.npp_g_m2_yr / 100)
    places['shi_filled_from_neighbour'] = filled.any(axis=1)
    table = table.merge(places.assign(place=places.index), on=['latitude', 'longitude'])

    # Sampled layer: the allocation's share of NPP, and Shi over the same depths.
    table['layer_input_share'] = prepare.DEFAULT_ALLOCATION.layer_input(1., 0, table.layer_bottom_cm)
    table['layer_input_t_ha_yr'] = table.npp_g_m2_yr / 100 * table.layer_input_share
    table['layer_turnover_years'] = table.layer_stock_t_ha / table.layer_input_t_ha_yr
    table['layer_delta14c'] = [delta[place, :bottom].mean()
                               for place, bottom in zip(table.place, table.layer_bottom_cm)]
    for support in ['layer', 'column']:
        table[f'{support}_fm'] = 1 + table[f'{support}_delta14c'] / 1000
    return table.drop(columns='place')


def site_input_table():
    """Stock / measured carbon input for cropped treatments without organic amendments."""
    series = pd.DataFrame(load_series())
    treatments = read_output(DATA / 'treatments_info.csv')
    cropped = treatments[treatments.site_name.isin(series.site_name)
                         & (treatments.bare_fallow == 'no') & (treatments.eom == 'no')]
    crops = read_output(DATA / 'c_inputs_crop.csv', low_memory=False)
    crops['year'] = crops.harvest_date.astype(str).str[:4].astype(int)
    soc = fujisaki_table('soc.csv')
    rows = []
    for site, treatment in zip(cropped.site_name, cropped.treatment):
        cycles = crops[(crops.site_name == site) & (crops.treatment == treatment)]
        stocks = soc[(soc.site_name == site) & (soc.treatment == treatment)].sort_values('sampling_date')
        years = cycles.year.max() - cycles.year.min() + 1
        annual_input = cycles.total_c_crop_input.sum() / years
        rows.append(dict(
            site_name=site, treatment=treatment, mineral_n=cropped.min_N_fert[cropped.treatment == treatment].iloc[0],
            layer_bottom_cm=stocks.lower_sampling_depth.iloc[0],
            first_year=cycles.year.min(), last_year=cycles.year.max(),
            first_stock_t_ha=stocks.soc_stock.iloc[0], last_stock_t_ha=stocks.soc_stock.iloc[-1],
            mean_stock_t_ha=stocks.soc_stock.mean(), input_t_ha_yr=annual_input,
            aboveground_share=cycles.abg_c_input.sum() / cycles.total_c_crop_input.sum(),
            turnover_years=stocks.soc_stock.mean() / annual_input))
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, table in [('bare_fallow_site_products', product_table()),
                        ('bare_fallow_site_inputs', site_input_table())]:
        table.to_csv(RESULTS / f'{name}.csv', index=False)
        print(f'Saved {RESULTS / name}.csv')
        print(table.drop(columns=['latitude', 'longitude', 'treatment'], errors='ignore')
              .to_string(index=False, float_format=lambda value: f'{value:.3g}'))


if __name__ == '__main__':
    main()
