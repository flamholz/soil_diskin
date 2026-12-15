"""
Script should be run from the project root directory.

A permutation null for the depth-resolved (layer) calibrations: whole profiles of
turnover, radiocarbon (fm_obs), or both are swapped between Balesdent profiles.

In each replicate the profiles are shuffled, and every (recipient) profile gets
the turnover-with-depth and/or radiocarbon-with-depth profile of another (donor)
profile. Each layer keeps its own 13C labeling observations (fnew_obs,
Duration_labeling), its bounds and identifiers, and whatever was not shuffled.
Both observations change strongly with depth, so shuffling single layers across
profiles would mostly test the depth trend; swapping whole profiles keeps a
realistic depth trend and only breaks the site-level pairing. This is the
depth-resolved analogue of the bulk nulls (02b_permute_data.py).

--shuffle turnover: each layer keeps its own radiocarbon, so the null asks
whether turnover adds skill beyond radiocarbon; --shuffle fm_obs asks the
reverse. --shuffle turnover fm_obs draws the two donors independently, so it
also breaks the pairing of turnover with radiocarbon. Turnover donors are drawn
with np.random.default_rng([seed, r]) and radiocarbon donors with
default_rng([seed, r, 1]), so replicate r of the double shuffle combines the
donors of replicate r of the two single shuffles.

Profiles report different layer bounds, so donor values are recomputed over each
recipient layer [a, b), as in 02c:
  * turnover = S_donor(a, b) / I_donor(a, b). S_donor is the donor's stock,
    assuming even stock within each donor layer (each donor layer contributes
    stock * overlap / thickness; this is also how 02c weights radiocarbon within
    a layer). I_donor is the donor's NPP allocated over [a, b) with the
    InputAllocation recorded in the table. Where the donor's stock does not
    cover [a, b) (its profile is shallower, or a layer in the range has no stock)
    or the input is undefined (below 100 cm), turnover is NaN and 03b reports
    the layer as invalid_input.
  * radiocarbon: the Shi et al. (2020) map at the donor's location, averaged
    over [a, b) exactly as 02c does (one-cm levels, gaps filled with the nearest
    cell, NaN below 100 cm). The map covers every location to 100 cm, so no
    layers are lost.
A profile that is its own donor gets its own values back exactly; main() checks
this on the input before shuffling.

Writes the output in long format, one row per (replicate, layer): replicate,
layer_index (the row in the input table), then the layer's columns with the
shuffled ones replaced. For turnover: turnover_original, turnover_donor_profile_id,
and stock_kg_m2_donor and input_kg_m2_yr_donor (turnover is their ratio; the
layer's own stock_kg_m2 and input_kg_m2_yr are kept). For radiocarbon: 14C,
fm_obs, radiocarbon_spatially_filled and radiocarbon_source_* describe the
donor's radiocarbon, plus fm_obs_original and fm_donor_profile_id. Only central
turnover is calibrated, so turnover_q05/q95 are dropped.

The number of replicates and the seed are in config.yaml under `permutation`, as
for 02b; adding replicates never changes existing ones. A profile can draw
itself; the number that do is printed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from soil_diskin.site_inputs import InputAllocation, radiocarbon_at

INPUT_PATH = 'results/all_sites_14C_turnover_depth_resolved.csv'
SHI_PATH = 'data/shi_2020/global_delta_14C.nc'
ALLOCATION_COLUMNS = ['input_depth_cm', 'surface_fraction', 'soil_npp_fraction']
RADIOCARBON_COLUMNS = ['14C', 'fm_obs', 'radiocarbon_spatially_filled', 'radiocarbon_source_latitude',
                       'radiocarbon_source_longitude', 'radiocarbon_source_km']
# Output file suffix for each choice of shuffled columns, as in the bulk nulls.
SUFFIXES = {('turnover',): '_permuted_turnover', ('fm_obs',): '_permuted_fm',
            ('turnover', 'fm_obs'): '_permuted_turnover_fm'}


def table_allocation(layers):
    """The InputAllocation 02c used for the table, from its allocation columns."""
    settings = layers[ALLOCATION_COLUMNS].drop_duplicates()
    if len(settings) != 1:
        raise ValueError(f'expected one input allocation in the table, found {len(settings)}')
    return InputAllocation(*settings.iloc[0].astype(float))


def donor_values(donor, top, bottom, allocation):
    """The donor profile's stock, input and turnover over each layer [top, bottom).

    Assumes even stock within each donor layer. Stock is NaN unless the donor's
    layers cover [top, bottom) exactly once, each with a stock.

    Returns
    -------
    tuple of np.ndarray
        stock (kg m-2), input (kg m-2 yr-1) and turnover (yr), one value per layer.
    """
    npp = donor.npp_kg_m2_yr.unique()
    if len(npp) != 1:
        raise ValueError(f'profile {donor.profile_id.iloc[0]} has {len(npp)} NPP values')
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    donor_top, donor_bottom, stock = donor[['z_top_cm', 'z_bottom_cm', 'stock_kg_m2']].to_numpy(float).T
    overlap = np.maximum(0, np.minimum(donor_bottom, bottom[:, None]) - np.maximum(donor_top, top[:, None]))
    covered = np.isclose(overlap.sum(axis=1), bottom - top) & ~(np.isnan(stock) & (overlap > 0)).any(axis=1)
    # Some profiles report a 0-0 cm layer; it overlaps nothing, so only divide where layers overlap.
    share = np.divide(overlap, donor_bottom - donor_top, out=np.zeros_like(overlap), where=overlap > 0)
    stocks = (np.where(overlap > 0, stock, 0)*share).sum(axis=1)
    stocks[~covered] = np.nan
    inputs = allocation.layer_input(npp[0], top, bottom)
    turnover = stocks/np.where(inputs > 0, inputs, np.nan)
    return stocks, inputs, turnover


def profile_radiocarbon(layers, shi):
    """Each profile's Delta14C at its location, as 02c samples it.

    Returns
    -------
    dict
        profile_id: (delta, filled, source), with delta and filled the one-cm
        Delta14C profile and gap-filled flags (100 levels) and source a Series of
        the radiocarbon_source_* columns (see site_inputs.radiocarbon_at).
    """
    profiles = layers.drop_duplicates('profile_id').set_index('profile_id')
    delta, filled, source = radiocarbon_at(profiles, shi)
    return {profile_id: (delta[i], filled[i], source.iloc[i]) for i, profile_id in enumerate(profiles.index)}


def donor_radiocarbon(delta, filled, top, bottom):
    """Delta14C, fm and gap-filled flag over each layer [top, bottom) from one location's one-cm profile.

    Same aggregation as 02c's layer_turnover: a thickness-weighted mean over the
    layer's one-cm levels, NaN for bounds outside 0-100 cm.
    """
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    depth = np.arange(100)  # Level z represents [z, z+1) cm.
    overlap = np.maximum(0, np.minimum(bottom[:, None], depth+1)-np.maximum(top[:, None], depth))
    supported = (top >= 0) & (bottom <= 100) & (bottom > top)
    thickness = np.where(supported, bottom-top, np.nan)
    delta14c = (np.where(overlap > 0, delta, 0)*overlap).sum(axis=1)/thickness
    spatially_filled = (filled & (overlap > 0)).any(axis=1) & supported
    return delta14c, delta14c/1000+1, spatially_filled


def check_self_mapping(layers, allocation, radiocarbon=None):
    """Raise unless each profile, as its own donor, reproduces its 02c turnover (and fm, given radiocarbon)."""
    for profile_id, profile in layers.groupby('profile_id', sort=False):
        turnover = donor_values(profile, profile.z_top_cm, profile.z_bottom_cm, allocation)[2]
        if not np.allclose(turnover, profile.turnover, rtol=1e-9, equal_nan=True):
            raise ValueError(f'profile {profile_id} does not reproduce its own turnover; '
                             'the table may not have been made with even stock and its recorded allocation')
        if radiocarbon is not None:
            delta, filled, _ = radiocarbon[profile_id]
            fm = donor_radiocarbon(delta, filled, profile.z_top_cm, profile.z_bottom_cm)[1]
            if not np.allclose(fm, profile.fm_obs, rtol=1e-9, equal_nan=True):
                raise ValueError(f'profile {profile_id} does not reproduce its own fm_obs from the Shi map')


def permute_profiles(layers, replicates, seed, allocation, columns=('turnover',), radiocarbon=None):
    """Long-format copies of the layers, with whole profiles of `columns` swapped between profiles.

    columns holds 'turnover' and/or 'fm_obs'; each gets its own donors (see the
    module docstring). radiocarbon, from profile_radiocarbon, is needed for fm_obs.
    """
    if not set(columns) <= {'turnover', 'fm_obs'}:
        raise ValueError(f'can only shuffle turnover and fm_obs, not {columns}')
    profiles = layers.profile_id.unique()
    by_profile = {profile_id: profile for profile_id, profile in layers.groupby('profile_id', sort=False)}
    frames = []
    for replicate in range(replicates):
        frame = layers.drop(columns=['turnover_q05', 'turnover_q95'], errors='ignore')
        frame.insert(0, 'layer_index', layers.index)
        frame.insert(0, 'replicate', replicate)
        if 'turnover' in columns:
            donors = dict(zip(profiles, np.random.default_rng([seed, replicate]).permutation(profiles)))
            frame['turnover_original'] = layers.turnover
            frame['turnover_donor_profile_id'] = layers.profile_id.map(donors)
            for profile_id, profile in by_profile.items():
                stock, inputs, turnover = donor_values(by_profile[donors[profile_id]], profile.z_top_cm,
                                                       profile.z_bottom_cm, allocation)
                frame.loc[profile.index, 'stock_kg_m2_donor'] = stock
                frame.loc[profile.index, 'input_kg_m2_yr_donor'] = inputs
                frame.loc[profile.index, 'turnover'] = turnover
        if 'fm_obs' in columns:
            donors = dict(zip(profiles, np.random.default_rng([seed, replicate, 1]).permutation(profiles)))
            frame['fm_obs_original'] = layers.fm_obs
            frame['fm_donor_profile_id'] = layers.profile_id.map(donors)
            for profile_id, profile in by_profile.items():
                delta, filled, source = radiocarbon[donors[profile_id]]
                delta14c, fm, spatially_filled = donor_radiocarbon(delta, filled, profile.z_top_cm,
                                                                   profile.z_bottom_cm)
                frame.loc[profile.index, ['14C', 'fm_obs']] = np.column_stack([delta14c, fm])
                frame.loc[profile.index, 'radiocarbon_spatially_filled'] = spatially_filled
                frame.loc[profile.index, source.index] = source.to_numpy()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', default=INPUT_PATH, help='depth-resolved turnover and fm table from step 02c')
    parser.add_argument('--shuffle', nargs='+', choices=['turnover', 'fm_obs'], default=['turnover'],
                        help='observations to swap between profiles, each with its own donors')
    parser.add_argument('--output', help='permuted table; default: the input path with the suffix for --shuffle')
    parser.add_argument('--shi', default=SHI_PATH, help='Shi et al. (2020) Delta14C map, for --shuffle fm_obs')
    parser.add_argument('--config', default='config.yaml', help='config with permutation replicates and seed')
    args = parser.parse_args(argv)
    columns = tuple(c for c in ['turnover', 'fm_obs'] if c in args.shuffle)
    output = args.output or args.input.replace('.csv', f'{SUFFIXES[columns]}.csv')
    config = yaml.safe_load(Path(args.config).read_text())['permutation']
    # Read as 02c does, so the self-mapping check compares like with like.
    layers = pd.read_csv(args.input, dtype={'profile_id': str}, float_precision='round_trip')
    allocation = table_allocation(layers)
    radiocarbon = None
    if 'fm_obs' in columns:
        with xr.open_dataset(args.shi) as shi:
            radiocarbon = profile_radiocarbon(layers, shi)
    check_self_mapping(layers, allocation, radiocarbon)
    permuted = permute_profiles(layers, config['replicates'], config['seed'], allocation, columns, radiocarbon)

    print(f"{config['replicates']} replicate(s) of {layers.profile_id.nunique()} profiles ({len(layers)} layers, "
          f"{(layers.turnover.notna() & layers.fm_obs.notna()).sum()} with turnover and fm)")
    for column in columns:
        own = permuted.drop_duplicates(['replicate', 'profile_id']).eval(f'profile_id == {column.split("_")[0]}_donor_profile_id')
        lost = permuted[f'{column}_original'].notna() & permuted[column].isna()
        print(f'  {column}: profiles drawing themselves {own.groupby(permuted.replicate).sum().tolist()}; '
              f'layers whose donor does not cover them {lost.groupby(permuted.replicate).sum().tolist()}')
    fittable = permuted.turnover.notna() & permuted.fm_obs.notna()
    print(f'  layers with turnover and fm per replicate: {fittable.groupby(permuted.replicate).sum().tolist()}')
    permuted.to_csv(output, index=False)
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
