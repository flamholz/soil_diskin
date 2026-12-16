"""Step 01 (Fujisaki et al. 2026): SOC stocks of the long-term bare fallows.

Reads the Fujisaki et al. (2026) compilation of long-term experiments in
temperate croplands (doi:10.57745/WKQHW2; rule download_fujisaki2026) and keeps
the continuous bare-fallow treatments (bare_fallow = yes in treatments_info.csv)
without organic inputs. S3_Grignon_straw is flagged bare fallow but receives
straw (eom = yes), so it is not a true fallow and is left out. The treatments
kept, their sites, start years and previous land use are listed in BARE_FALLOWS;
start years and previous land use are taken from site_metadata.csv and checked
against that list.

YEAR_CORRECTIONS then replaces the start year and the first sampling year where the
literature contradicts the dataset. Only Versailles is corrected, from 1928 to 1929:
its plots have been sampled since 1929 (Barré et al. 2010, section 2.1.6) and
uncropped since 1929, "year 0" of the bare fallow (Lutfalla et al. 2019); 1928 is when
the experiment was set up. Corrections are listed by hand, not derived from the first
sampling years in Table 1 of Barré et al., since a first sample can be taken after a
fallow starts. The dataset's own years are kept in the dataset_* columns.

Each treatment's SOC stocks are divided by its stock at the start of the fallow
(t = 0), which every series has. The script checks this, that sampling years
increase, and that each treatment has one sampling depth, and logs (without
dropping data) the known oddities: Rothamsted's stocks rise again in 2014 and
2023, and the Askov series end in 1985.

Site characteristics from Table 1 of Barré et al. (2010) (data/barre2010/table1.csv)
are added for the six series it covers (BARRE2010_SITES). The script checks that
their experiment start years and previous land use agree with the dataset's, and logs
first sampling years (after YEAR_CORRECTIONS) that differ and initial and final stocks that differ by more than
BARRE2010_STOCK_TOLERANCE.

Outputs:
  --output (default results/fujisaki2026/bare_fallow_soc.csv): one row per
  site, treatment and sampling year, with columns
    site, treatment: site_name and treatment as in the dataset;
    previous_lu: land use before the fallow (grassland or arable);
    start_year, sampling_year (both after YEAR_CORRECTIONS), t_years (sampling_year -
      start_year);
    dataset_start_year, dataset_sampling_year: the same years as in the dataset;
    depth_top_cm, depth_bot_cm: sampled layer (cm);
    soc_stock_tC_ha, soc_stock_sd: SOC stock and its standard deviation (t C/ha;
      sd missing where not reported); n_replicates;
    esm: True when stocks are on an equivalent-soil-mass basis, else fixed depth;
    stock_method: how the stock was computed (soc_stock_calculation, the ESM
      method if any, and the bulk density source, bd_status);
    frac_remaining, frac_remaining_sd: soc_stock_tC_ha and soc_stock_sd divided
      by the treatment's stock at t = 0;
    barre2010_*: every column of data/barre2010/table1.csv (see the README there), repeated for each sample
      of the series; blank for Fagnières, Bad Lauchstädt and Colmar, which are not in
      that table. Its stocks are for its own sampling years.
  The same path with .json: the sources and their checksums, the dataset DOI and
  version, the excluded treatments, the year corrections and the warnings.

Run from the project root directory:
    python notebooks/01_preprocess_fujisaki2026.py [--soc SOC] [--sites SITES] [--treatments TREATMENTS]
                                                     [--barre2010 TABLE1] [-o OUTPUT]
"""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from soil_diskin.site_inputs import source_entry
from soil_diskin.utils import file_digest

log = logging.getLogger(__name__)

DATA_DIR = Path('data/fujisaki2026')
BARRE2010_PATH = 'data/barre2010/table1.csv'
OUTPUT_PATH = 'results/fujisaki2026/bare_fallow_soc.csv'
# The bare-fallow treatments kept: treatment -> (site_name, start year in the dataset, previous land use).
BARE_FALLOWS = {
    'S7_Versailles': ('versailles_ltbf', 1928, 'grassland'),
    'S5_Rothamsted': ('rothamsted_ltbf', 1959, 'grassland'),
    'S3_Grignon': ('grignon_ltbf', 1959, 'grassland'),
    'FAG_L06': ('fagnieres_ltbf', 1976, 'grassland'),
    'ULT_A': ('ultuna', 1956, 'arable'),
    'S1_Askov_B3': ('askov_ltbf', 1956, 'arable'),
    'S2_Askov_B4': ('askov_ltbf', 1956, 'arable'),
    'BL_MBF': ('bad_lauchstadt_ltbf', 1988, 'arable'),  # tilled
    'BL_CBF': ('bad_lauchstadt_ltbf', 1988, 'arable'),  # untilled
    'COL_SN_TEM': ('colmar_prospective', 2000, 'arable'),
}
# treatment -> year used for both the start of the fallow and the first sample, the dataset's year, and why.
YEAR_CORRECTIONS = {'S7_Versailles': {
    'year': 1929, 'dataset_year': 1928,
    'reason': 'plots sampled since 1929 (Barré et al. 2010, doi:10.5194/bg-7-3839-2010, section 2.1.6) and uncropped '
              'since 1929, "year 0" of the fallow (Lutfalla et al. 2019, doi:10.5194/bg-16-1401-2019); 1928 is when '
              'the experiment was set up'}}
# Treatments in Table 1 of Barré et al. (2010) -> site there.
BARRE2010_SITES = {'S7_Versailles': 'Versailles', 'S5_Rothamsted': 'Rothamsted', 'S3_Grignon': 'Grignon',
                   'ULT_A': 'Ultuna', 'S1_Askov_B3': 'Askov B3', 'S2_Askov_B4': 'Askov B4'}
BARRE2010_STOCK_TOLERANCE = 0.02  # relative difference between the two sources' stocks that is logged
# Treatments flagged bare_fallow that are left out, with the reason.
EXCLUDED = {'S3_Grignon_straw': 'receives straw (eom = yes), so it is not a true bare fallow'}
COLUMNS = ['site', 'treatment', 'previous_lu', 'start_year', 'sampling_year', 't_years', 'depth_top_cm',
           'depth_bot_cm', 'soc_stock_tC_ha', 'soc_stock_sd', 'n_replicates', 'esm', 'stock_method',
           'frac_remaining', 'frac_remaining_sd', 'dataset_start_year', 'dataset_sampling_year']
ESM = 'equivalent soil mass'


def select_bare_fallows(treatments, expected=BARE_FALLOWS, excluded=EXCLUDED):
    """The (site_name, treatment) pairs flagged bare fallow and without organic inputs (eom).

    Raises unless they are exactly `expected`, at the expected sites, and the
    other bare-fallow treatments are exactly `excluded`.
    """
    flagged = treatments[treatments.bare_fallow.eq('yes')]
    kept = flagged[flagged.eom.eq('no')]
    if set(flagged.treatment) - set(kept.treatment) != set(excluded):
        raise ValueError(f'bare fallows with organic inputs: {sorted(set(flagged.treatment) - set(kept.treatment))}, '
                         f'expected {sorted(excluded)}')
    if set(kept.treatment) != set(expected):
        raise ValueError(f'bare-fallow treatments {sorted(kept.treatment)} differ from the expected {sorted(expected)}')
    sites = kept.set_index('treatment').site_name
    wrong = {treatment: site for treatment, site in sites.items() if site != expected[treatment][0]}
    if wrong:
        raise ValueError(f'bare-fallow treatments at unexpected sites: {wrong}')
    return kept[['site_name', 'treatment']]


def site_settings(sites, kept, expected=BARE_FALLOWS):
    """start_date and previous_lu of each kept treatment's site, checked against `expected`."""
    settings = kept.join(sites.set_index('site_name')[['start_date', 'previous_lu']], on='site_name')
    for row in settings.itertuples():
        _, start, previous = expected[row.treatment]
        if (row.start_date, row.previous_lu) != (start, previous):
            raise ValueError(f'{row.treatment}: site_metadata gives start {row.start_date}, previous use '
                             f'{row.previous_lu}; expected {start}, {previous}')
    return settings.set_index('treatment')


def correct_years(table, corrections=YEAR_CORRECTIONS):
    """Apply `corrections` to start_year and the first sampling_year; the dataset's years go to dataset_* columns.

    Raises if a corrected treatment's start or first sampling year is no longer the
    dataset_year the correction was written for.
    """
    table = table.assign(dataset_start_year=table.start_year, dataset_sampling_year=table.sampling_year)
    for treatment, fix in corrections.items():
        rows = table.treatment == treatment
        if not rows.any():
            continue
        first = rows & (table.sampling_year == table.sampling_year[rows].min())
        if not (table.start_year[rows].eq(fix['dataset_year']).all()
                and table.sampling_year[first].eq(fix['dataset_year']).all()):
            raise ValueError(f'{treatment}: the dataset no longer starts in {fix["dataset_year"]}; review YEAR_CORRECTIONS')
        table.loc[rows, 'start_year'] = fix['year']
        table.loc[first, 'sampling_year'] = fix['year']
        log.info(f'{treatment}: start and first sample moved from {fix["dataset_year"]} to {fix["year"]}')
    return table


def check_series(table):
    """Raise unless each treatment has one t = 0 sample, increasing years from t = 0 and one depth."""
    for treatment, series in table.groupby('treatment', sort=False):
        years = series.sampling_year
        if (series.t_years == 0).sum() != 1:
            raise ValueError(f'{treatment} has {(series.t_years == 0).sum()} samples at t = 0, expected 1')
        if (series.t_years < 0).any():
            raise ValueError(f'{treatment} has samples before the fallow started: {years[series.t_years < 0].tolist()}')
        if not years.is_monotonic_increasing or years.duplicated().any():
            raise ValueError(f'{treatment} sampling years do not strictly increase: {years.tolist()}')
        if len(series[['depth_top_cm', 'depth_bot_cm']].drop_duplicates()) != 1:
            raise ValueError(f'{treatment} has more than one sampling depth')


def known_oddities(table):
    """Messages for the known oddities of the series (not dropped), logged as warnings."""
    messages = []
    rothamsted = table[table.treatment == 'S5_Rothamsted']
    rises = rothamsted[rothamsted.soc_stock_tC_ha.diff() > 0]
    if len(rises):
        messages.append(f'S5_Rothamsted: SOC stock rises in {rises.sampling_year.tolist()} '
                        f'({rises.soc_stock_tC_ha.tolist()} t C/ha) after '
                        f'{rothamsted.soc_stock_tC_ha.min()} t C/ha; kept')
    for treatment, series in table[table.site == 'askov_ltbf'].groupby('treatment'):
        messages.append(f'{treatment}: series ends in {series.sampling_year.max()}, '
                        f'{series.t_years.max()} years after the fallow started; kept')
    for message in messages:
        log.warning(message)
    return messages


def bare_fallow_table(soc, sites, treatments, expected=BARE_FALLOWS, excluded=EXCLUDED,
                      corrections=YEAR_CORRECTIONS):
    """One row per bare-fallow treatment and sampling year, with stocks relative to t = 0 (see module docstring)."""
    kept = select_bare_fallows(treatments, expected, excluded)
    settings = site_settings(sites, kept, expected)
    data = soc.merge(kept, on=['site_name', 'treatment'], validate='many_to_one')
    unknown = set(data.soc_stock_calculation) - {ESM, 'fixed depth'}
    if unknown:
        raise ValueError(f'unknown soc_stock_calculation values: {unknown}')
    table = pd.DataFrame({
        'site': data.site_name, 'treatment': data.treatment,
        'previous_lu': data.treatment.map(settings.previous_lu),
        'start_year': data.treatment.map(settings.start_date).astype(int),
        'sampling_year': data.sampling_date.astype(int),
        'depth_top_cm': data.upper_sampling_depth, 'depth_bot_cm': data.lower_sampling_depth,
        'soc_stock_tC_ha': data.soc_stock, 'soc_stock_sd': data.soc_stock_sd, 'n_replicates': data.n_replicates,
        'esm': data.soc_stock_calculation.eq(ESM),
        'stock_method': [f'{calc}{f" ({esm})" if calc == ESM else ""}; bulk density: {bd}'
                         for calc, esm, bd in zip(data.soc_stock_calculation, data.esm_method, data.bd_status)],
    })
    table = correct_years(table, corrections)
    table['t_years'] = table.sampling_year - table.start_year
    check_series(table)
    initial = table[table.t_years == 0].set_index('treatment').soc_stock_tC_ha
    table['frac_remaining'] = table.soc_stock_tC_ha/table.treatment.map(initial)
    table['frac_remaining_sd'] = table.soc_stock_sd/table.treatment.map(initial)
    order = {treatment: i for i, treatment in enumerate(expected)}
    table = table.sort_values(['treatment', 'sampling_year'], key=lambda c: c.map(order) if c.name == 'treatment' else c)
    return table[COLUMNS].reset_index(drop=True)


def add_barre2010(table, barre, names=BARRE2010_SITES):
    """Add the columns of Barré et al. (2010) Table 1, prefixed barre2010_, to the treatments in `names`.

    Raises if a site is missing from Table 1, or if its experiment start year or land
    use before the fallow differs from the dataset's. Returns the table and messages
    (logged as warnings) on first sampling years that differ and on stocks that differ
    by more than BARRE2010_STOCK_TOLERANCE.
    """
    barre = barre.set_index('site', verify_integrity=True)
    if missing := set(names.values()) - set(barre.index):
        raise ValueError(f'not in Table 1 of Barré et al. (2010): {sorted(missing)}')
    messages = []
    for treatment, series in table[table.treatment.isin(names)].groupby('treatment', sort=False):
        theirs, ours = barre.loc[names[treatment]], series.iloc[0]
        if (theirs.experiment_start_year, theirs.history.lower()) != (ours.dataset_start_year, ours.previous_lu):
            raise ValueError(f'{treatment}: Barré et al. (2010) give start {theirs.experiment_start_year}, '
                             f'history {theirs.history}; the dataset gives {ours.dataset_start_year}, {ours.previous_lu}')
        if pd.notna(theirs.first_sample_year) and theirs.first_sample_year != ours.sampling_year:
            messages.append(f'{treatment}: first sampled in {theirs.first_sample_year:.0f} according to Barré et al. '
                            f'(2010), but the first stock is dated {ours.sampling_year} here')
        stocks = series.set_index('sampling_year').soc_stock_tC_ha
        for when, year in [('initial', ours.sampling_year), ('final', theirs.last_sampling_year)]:
            stock = theirs[f'{when}_soc_stock_tC_ha']
            if year in stocks and abs(stocks[year]/stock - 1) > BARRE2010_STOCK_TOLERANCE:
                messages.append(f'{treatment}: the {year} stock is {stocks[year]} t C/ha in the dataset and '
                                f'{stock} in Barré et al. (2010); the dataset value is used')
    for message in messages:
        log.warning(message)
    sites = table.treatment.map(names).rename('barre2010_site')
    return table.join(sites).join(barre.add_prefix('barre2010_'), on='barre2010_site'), messages


def main(argv=None):
    """Write the bare-fallow table and its JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--soc', default=DATA_DIR/'soc.csv', help='SOC stocks (soc.csv)')
    parser.add_argument('--sites', default=DATA_DIR/'site_metadata.csv', help='site metadata (site_metadata.csv)')
    parser.add_argument('--treatments', default=DATA_DIR/'treatments_info.csv',
                        help='treatment flags (treatments_info.csv)')
    parser.add_argument('--barre2010', default=BARRE2010_PATH, help='Table 1 of Barré et al. (2010)')
    parser.add_argument('-o', '--output', default=OUTPUT_PATH, help='output table')
    parser.add_argument('--doi', default='10.57745/WKQHW2', help='dataset DOI, recorded in the JSON')
    parser.add_argument('--version', default='1.0', help='dataset version, recorded in the JSON')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    table = bare_fallow_table(pd.read_csv(args.soc), pd.read_csv(args.sites), pd.read_csv(args.treatments))
    assert (table.frac_remaining[table.t_years == 0] == 1).all()
    warnings = known_oddities(table)
    table, differences = add_barre2010(table, pd.read_csv(args.barre2010))
    warnings += differences
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    metadata = {'dataset': {'citation': 'Fujisaki et al. (2026), Recherche Data Gouv', 'doi': args.doi,
                            'version': args.version},
                'sources': {name: source_entry(path) for name, path in
                            [('soc', args.soc), ('site_metadata', args.sites), ('treatments_info', args.treatments),
                             ('barre2010_table1', args.barre2010)]},
                'excluded_treatments': EXCLUDED, 'year_corrections': YEAR_CORRECTIONS, 'warnings': warnings,
                'samples_per_treatment': table.groupby('treatment', sort=False).size().to_dict(),
                'preparation_source_sha256': file_digest(__file__), 'table_sha256': file_digest(output)}
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2, default=str)+'\n')
    log.info(f'Saved {len(table)} samples of {table.treatment.nunique()} bare-fallow treatments to {output}')


if __name__ == '__main__':
    main()
