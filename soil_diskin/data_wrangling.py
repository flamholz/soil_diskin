# TODO: in process_balesdent_data, np.nansum counts layers without an f measurement as f = 0.
# Two of the sites without carbon data (which get mean depth weights) have f only to 80 cm,
# so 80-100 cm (~10% of the weight) counts as no new carbon, a small low bias in total_fnew.
# Decide whether to keep this or renormalize the weights over the measured depths.
import pandas as pd
import numpy as np
import rioxarray  # noqa: F401 -- registers the .rio accessor
import xarray as xr
from soil_diskin.constants import DAYS_PER_YEAR, SECS_PER_DAY, T_MELT


model_names = {'CESM':'CESM1','IPSL':'IPSL-CM5A-LR','MRI':'MRI-ESM1'}
file_names = {'CESM':'areacella_fx_CESM1-BGC_1pctCO2_r0i0p0',
              'IPSL':'areacella_fx_IPSL-CM5A-LR_historicalNat_r0i0p0',
              'MRI':'areacella_fx_MRI-ESM1_esmControl_r0i0p0'}


# One bulk record of the Balesdent table: a location, a labeling duration and a land use
# (process_balesdent_data averages the workbook rows that share all four).
BULK_RECORD_KEYS = ['Latitude', 'Longitude', 'Duration_labeling', 'Land_Use']


def parse_he_data(model='CESM', file_names=None) -> xr.DataArray:
    """
    Reads the He et al. 2016 parameter values into an xarray DataArray.
    """
    grid = xr.open_dataset(f'data/CMIP5/{model_names[model]}/{file_names[model]}.nc')['areacella']
    params_raster = xr.zeros_like(grid).T
    params_raster = params_raster.where(params_raster!=0)
    
    params_fname = f'data/he_2016/Persistence-master/CodeData/He/{model}/compartmentalParameters.txt'
    params_df = pd.read_csv(params_fname, sep=' ')
    ds = []
    for par in params_df.columns[1:]:
        x = params_raster.values.flatten()
        x[params_df['id']] = params_df[par]
        x2 = x.reshape(params_raster.shape)
        tmp_ds = params_raster.copy()
        tmp_ds.values = np.fliplr(x2)
        ds.append(tmp_ds.T)

    ds = xr.concat(ds,dim='parameter')
    ds['parameter'] = params_df.columns[1:]
    ds.name = model
    ds['lon'] = ds['lon']-180
    return ds


# How the other models' gridded inputs are sampled at a site: the pipeline (04_JSBACH_model_predictions,
# 04_RC_model_predictions) and the experiments both call these, so a site whose own cell is a gap (an
# ocean cell, such as Reunion's) gets the same values everywhere.
JSBACH_FORCING = 'data/model_params/JSBACH/JSBACH_S3_{}.nc'


def fill_gaps(da, x, y):
    """`da` with each gap (NaN cell) filled from the nearest cell with data, the nearest measured in
    degrees (rioxarray's interpolate_na); x and y name its longitude and latitude dimensions."""
    return da.rio.write_nodata(np.nan).rio.set_spatial_dims(x, y).rio.write_crs(4326).rio.interpolate_na()


def jsbach_forcing():
    """JSBACH S3's monthly-mean NPP, air temperature and precipitation maps ('npp', 'tas', 'pr'), gaps filled."""
    return {name: fill_gaps(xr.open_dataarray(JSBACH_FORCING.format(name)).groupby('time.month').mean(),
                            'longitude', 'latitude') for name in ('npp', 'tas', 'pr')}


def jsbach_site_forcing(forcing, latitude, longitude):
    """A site's monthly NPP (gC/m2/yr), air temperature (C) and precipitation (m/yr): the cell of each
    jsbach_forcing map nearest the site."""
    at = lambda name: forcing[name].sel(longitude=longitude, latitude=latitude, method='nearest').values
    return (at('npp') * SECS_PER_DAY * DAYS_PER_YEAR * 1000,  # kgC/m2/s to gC/m2/yr
            at('tas') - T_MELT,  # K to C
            at('pr') * SECS_PER_DAY * DAYS_PER_YEAR / 1000)  # kg/m2/s to m/yr


def he_parameters(model):
    """He et al. (2016)'s parameter map for `model` ('CESM', 'IPSL' or 'MRI'), gaps filled."""
    mod = parse_he_data(model=model, file_names=file_names)
    return xr.concat([fill_gaps(mod.sel(parameter=p), 'lon', 'lat') for p in mod.parameter], dim='parameter')


def he_site_parameters(parameters, latitude, longitude):
    """A site's He et al. (2016) parameters: the cell of a he_parameters map nearest the site."""
    return parameters.sel(lat=latitude, lon=longitude, method='nearest')


def balesdent_sampled_layers(profiles: pd.DataFrame, sampled: pd.DataFrame) -> pd.DataFrame:
    """Use the Layers sheet's summary observations and reported depth intervals.

    Read Profiles with skiprows=7 and Layers with header=9. Only profile IDs are
    forward-filled; blank stocks and observations never borrow adjacent values.
    Invalid/out-of-domain rows remain available for the downstream exclusion log.
    """
    columns = {'z1': 'z_top_cm', 'z2': 'z_bottom_cm', 'zmid': 'zmid_cm',
               'Cstock': 'stock_kg_m2', 'ratio_newCtoC': 'fnew_reported'}
    layers = sampled[list(columns)].apply(pd.to_numeric, errors='coerce').rename(columns=columns)
    layers['Identifier_1'] = sampled.Identifier_1.ffill()
    layers['source_excel_row'] = np.arange(len(sampled)) + 11
    layers = layers[layers[['z_top_cm', 'z_bottom_cm']].notna().any(axis=1)].copy()
    metadata = {'Internal_profile_ID': 'profile_id', 'Latitude': 'latitude',
                'Longitude': 'longitude',
                'Land_Use': 'land_use', 'Vegetation': 'vegetation'}
    sites = profiles[['Identifier_1', 'Duration_labeling', *metadata]].rename(columns=metadata)
    if sites.profile_id.isna().any() or sites.profile_id.duplicated().any():
        raise ValueError('Internal_profile_ID must be nonmissing and unique')
    layers = layers.merge(sites, on='Identifier_1', how='left', validate='many_to_one')
    if layers.profile_id.isna().any():
        raise ValueError('Layers sheet contains a profile absent from Profiles')
    layers['profile_id'] = layers.profile_id.astype(str)
    for name in ['latitude', 'longitude', 'Duration_labeling']:
        layers[name] = pd.to_numeric(layers[name], errors='coerce')
    layers['layer'] = layers.groupby('profile_id', sort=False).cumcount()
    layers['fnew_observation_valid'] = layers.fnew_reported.between(0, 1)
    layers['fnew_obs'] = layers.fnew_reported.where(layers.fnew_observation_valid)
    return layers


def process_balesdent_data(raw_data: pd.DataFrame, keep_missing_soc: bool = False) -> pd.DataFrame:
    """
    Processes the raw Balesdent et al. 2018 data.

    Args:
        raw_data (pd.DataFrame): The raw data loaded from the Excel file.
        keep_missing_soc (bool): If True, keep sites with missing SOC data for backfilling.
                                If False (default), remove sites with missing SOC data.

    Workbook rows at one location with one labeling duration and land use are
    averaged into one site (e.g. fertilization treatments, cultivars or tree
    species). Different land uses at one location (e.g. a pasture and a cane
    field) are different transitions and are kept apart. Sites are sorted by
    Latitude, Longitude, Duration_labeling and Land_Use; downstream steps pair
    rows by position, so this order is the site order of the pipeline.

    Args:
        raw_data (pd.DataFrame): The raw data loaded from the Excel file (the
            Profiles sheet, read with skiprows=7), including Identifier_1,
            Internal_profile_ID, Bibliographic_reference and Land_Use.
        keep_missing_soc (bool): If True, keep sites with missing SOC data for backfilling.
                                If False (default), remove sites with missing SOC data.

    Returns:
        pd.DataFrame: The processed data, one row per site, with columns:
            - Latitude, Longitude, Duration_labeling, Land_Use: what defines a site
            - site_id: the Identifier_1 of the site's first workbook row; stable
              across changes to the site order
            - total_fnew: total fraction of new carbon in the top 1 meter of soil
            - weight_0, weight_10, ..., weight_90: weights for each 10 cm soil layer
            - Ctotal_0-100estim: estimated total SOC in the top 1 meter of soil
            - Identifier_1, Internal_profile_ID, Bibliographic_reference: those of
              the averaged workbook rows, joined with ';' (references with ' | '),
              in workbook order and without repeats
            - workbook_rows: the 0-based rows of raw_data averaged into the site,
              joined with ';', and n_workbook_rows, their number
    """
    # The Balesdent 2018 dataset has columns with names like Ctotal_0-10,
    # Ctotal_0-20, C_total_0-30, etc. that give the total carbon content in 
    # a depth range of the soil column. We first use these to calculate the
    # density of carbon in each 10 cm layer.
    #
    # Take only the columns with Ctotal_ and end with a digit but can have
    # other characters in between, and calculate the difference between the
    # columns as an estimate of the density of C in each layer
    end_depths = list(range(0, 110, 10))
    cols_of_interest = [f'Ctotal_0-{d}' for d in end_depths]
    C_dens = raw_data[cols_of_interest].apply(pd.to_numeric, errors='coerce').diff(axis=1).iloc[:, 1:]

    # Calculate the weighting for each layer as a fraction of the carbon
    # density in the layer out of the total carbon in the top 1 meter of
    # the specific site. 
    mean_C_weights = (C_dens.mean() / C_dens.mean().sum()).values
    site_C_weights = (C_dens.div(C_dens.sum(axis=1), axis=0)).values

    # For sites with no C density data, we take the mean C density of all
    # sites in each layer divided by the mean C density in the top 1 meter
    # of all sites.
    site_C_weights[np.nansum(site_C_weights,axis=1) == 0,:] = mean_C_weights

    # Add the weights to the raw dataframe, with the layer defined by its 
    # upper depth limit, e.g., weight_0 is the weight for the 0-10 cm layer
    weight_columns = [f'weight_{d}' for d in end_depths[:-1]]
    site_C_weights_df = pd.DataFrame(site_C_weights, columns=weight_columns,
                                     index=raw_data.index)
    all_sites = pd.merge(raw_data, site_C_weights_df, left_index=True, right_index=True)

    # Restrict to columns of the form f_10, f_20, ..., f_100. These columns
    # give the fraction of new C in the soil column at a specific depth after
    # a certain duration of labeling.
    f_columns_of_interest = [f'f_{d}' for d in end_depths]
    f_data = all_sites[f_columns_of_interest]

    # Calculate mean fraction of new C across layers for each site by using
    # the weights. We first take a rolling mean of the fraction of new C
    # across layers, because the fraction of new C is calculated for a
    # specific depth while the C content is calculated for a depth interval. 
    layer_f_data = f_data.T.rolling(2).mean().T.values[:, 1:]
    all_sites.loc[:, 'total_fnew'] = np.nansum(layer_f_data * site_C_weights, axis=1)

    # Filter sites based on whether we want to keep those with missing SOC data
    if not keep_missing_soc:
        # There are 11 sites with entirely missing C density data. 
        # By default, we omit them (can be backfilled from SoilGrids if keep_missing_soc=True)
        all_Ctotal_cols = cols_of_interest + ['Ctotal_0-100estim']
        all_sites = all_sites[~(all_sites[all_Ctotal_cols].isna().all(axis=1))]

        # Note: in the real data, Ctotal_0-100estim is present when there 
        # is some site level C density data, and absent when there is none.
        # So this check will do nothing in practice, but is here for completeness.
        all_sites = all_sites[~all_sites['Ctotal_0-100estim'].isna()]

    # Calculate data for unique sites: average the rows at one location, labeling duration and land use,
    # keeping which workbook rows they were (see the docstring).
    group_cols = BULK_RECORD_KEYS
    output_cols = ['total_fnew'] + weight_columns + ['Ctotal_0-100estim']
    all_sites = all_sites.assign(workbook_row=all_sites.index)
    sites = all_sites.groupby(group_cols, dropna=False)

    def join(values, separator=';'):
        return separator.join(dict.fromkeys(str(value) for value in values))

    identity = sites.agg(site_id=('Identifier_1', 'first'), Identifier_1=('Identifier_1', join),
                         Internal_profile_ID=('Internal_profile_ID', join),
                         Bibliographic_reference=('Bibliographic_reference', lambda refs: join(refs, ' | ')),
                         workbook_rows=('workbook_row', join), n_workbook_rows=('workbook_row', 'size'))
    result = sites[output_cols].mean().join(identity).reset_index()
    return result[group_cols + ['site_id'] + output_cols + list(identity.columns.drop('site_id'))]


def point_in_polygon(x, y, polygon_coords):
    """Check if point (x,y) is inside polygon using ray casting algorithm"""
    n = len(polygon_coords)
    inside = False
    
    p1x, p1y = polygon_coords[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon_coords[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside

def distance_to_polygon(x, y, polygon_coords):
    """Calculate minimum distance from point to polygon boundary"""
    min_dist = float('inf')
    
    for i in range(len(polygon_coords)):
        p1 = polygon_coords[i]
        p2 = polygon_coords[(i + 1) % len(polygon_coords)]
        
        # Distance from point to line segment
        A = x - p1[0]
        B = y - p1[1]
        C = p2[0] - p1[0]
        D = p2[1] - p1[1]
        
        dot = A * C + B * D
        len_sq = C * C + D * D
        
        if len_sq != 0:
            param = dot / len_sq
        else:
            param = -1
        
        if param < 0:
            xx, yy = p1[0], p1[1]
        elif param > 1:
            xx, yy = p2[0], p2[1]
        else:
            xx = p1[0] + param * C
            yy = p1[1] + param * D
        
        dx = x - xx
        dy = y - yy
        dist = np.sqrt(dx * dx + dy * dy)
        min_dist = min(min_dist, dist)
    
    return min_dist

def assign_biome_numpy(row, biome_data):
    """Assign biome using numpy-only approach"""
    x, y = row['MAT_C'], row['PANN_mm']/10  # Convert precipitation to cm
    
    # Check if point is inside any polygon
    for biome, group in biome_data.groupby('biome'):
        coords = group[['x', 'y']].values
        if point_in_polygon(x, y, coords):
            return biome
    
    # If not inside any polygon, find closest
    min_distance = float('inf')
    closest_biome = None
    
    for biome, group in biome_data.groupby('biome'):
        coords = group[['x', 'y']].values
        distance = distance_to_polygon(x, y, coords)
        if distance < min_distance:
            min_distance = distance
            closest_biome = biome
    
    return closest_biome
