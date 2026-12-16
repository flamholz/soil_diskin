"""Calibrate the lognormal model to pseudo-bulk 0-100 cm ISRaD profiles.

Steps:
  1. Read ISRaD layers (soil_diskin.israd, as 01_preprocess_israd.py does) with
     measured radiocarbon and a carbon stock, either the
     reported lyr_soc (g C/cm²) or C % x bulk density x thickness, which is how
     lyr_soc is computed in ISRaD (no coarse-fragment correction). C % is
     lyr_c_org, else lyr_c_tot; bulk density is lyr_bd_samp, else lyr_bd_tot.
     Layers using either fallback are counted per profile (n_fallback_layers).
  2. Pseudo-bulk each profile and sampling year over 0-100 cm of mineral soil:
     total stock, and stock-weighted radiocarbon. Profiles must be covered
     completely by such layers, without overlaps; organic horizons (negative
     depths) are excluded and layers crossing 100 cm are prorated. Profiles
     with stocks above --max-stock are dropped with a warning; e.g. Finstad_2020
     reports lyr_soc ~100x what its C % implies, likely Mg C/ha.
  3. Warn about profiles within --overlap-km of a Balesdent et al. 2018 site.
  4. Read NPP (MODIS MOD17A3HGF, soil_diskin.npp's query, as script 02a does, plus the
     SD across annual images, used as its uncertainty) from the cache israd_npp.csv.
     The run never queries Earth Engine: it refuses a missing cache, one whose table
     does not match its recorded checksum, and one that lacks any location of the
     cohort, naming the command that makes it. `--fetch-npp` makes the cache: it
     builds the same cohort, queries Earth Engine with the saved login, and writes
     the table and israd_npp.json (its checksum and the query's settings). Run it
     where the login is (Yinon's Mac), then copy both files with the table.
  5. Turnover = stock / NPP; turnover_q05/q95 use NPP +/- 1.645 SD.
  6. Fit mu, sigma with soil_diskin.calibration.fit_observation and
     lognormal_spec(), as script 03b does, with the atmosphere referenced to
     each profile's sampling year.
  7. Plot calibrated sigma vs. mu with the 03b Balesdent sites for reference.

Radiocarbon is expressed as R = delta14C/1000 + 1, the convention of
data/14C_atm_annot.csv and script 02. ISRaD fraction modern is decay corrected,
Fm = R exp(lambda (year - 1950)), so R = Fm exp(-lambda (year - 1950)) when only Fm
is reported. The atmospheric record ends in 2013, so later profiles are dropped.
As elsewhere in the pipeline, one atmospheric curve is used for both hemispheres.

Outputs (tables in results/experimental/, the figure in figures/experimental/):
    israd_npp.csv, israd_npp.json: cached NPP mean and SD per location (g C/m²/yr), and its
        checksum and query settings (made by --fetch-npp).
    israd_lognormal_calibration.csv: pseudo-bulk profiles with NPP, turnover and fits.
    israd_lognormal_calibration.png: calibrated sigma vs. mu.

Usage:
    python notebooks/experimental/calibrate_lognormal_israd.py --fetch-npp   # where the login is
    python notebooks/experimental/calibrate_lognormal_israd.py --check-npp   # the cache, after a copy
    python notebooks/experimental/calibrate_lognormal_israd.py \
        [--overlap-km 5] [--max-stock 150] [--n-jobs -1]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from joblib import Parallel, delayed
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # Support direct execution.

from soil_diskin.calibration import fit_observation, lognormal_spec
from soil_diskin.israd import DEPTH, load_layers, pseudo_bulk
from soil_diskin.radiocarbon_utils import load_atm14c
from soil_diskin.utils import file_digest
from notebooks.experimental.figure_paths import add_figure_arguments, claim_figure_files, figure_dir_for

ISRAD = ROOT/'data/ISRaD/ISRaD_data_flat_layer_v 2.9.9.2025-08-14.csv'
BALESDENT = ROOT/'results/processed_balesdent_2018.csv'
CALIBRATION = ROOT/'results/03_calibrate_models/lognormal_model_optimization_results.csv'
ATM = ROOT/'data/14C_atm_annot.csv'
OUT_DIR = ROOT/'results/experimental'
Z_90 = 1.645  # standard normal 95th percentile


def warn_balesdent_overlap(profiles, max_km, path=BALESDENT):
    """Print a warning for each profile location within max_km of a Balesdent site."""
    sites = read_output(path)[['Latitude', 'Longitude']].drop_duplicates()
    lat1, lon1 = np.radians(profiles[['latitude', 'longitude']].to_numpy()).T
    lat2, lon2 = np.radians(sites.to_numpy()).T
    # Haversine distance in km between every profile and every Balesdent site.
    a = (np.sin((lat2 - lat1[:, None])/2)**2
         + np.cos(lat1[:, None])*np.cos(lat2)*np.sin((lon2 - lon1[:, None])/2)**2)
    km = 2*6371*np.arcsin(np.sqrt(a))
    near = km.min(axis=1) <= max_km
    for i in np.flatnonzero(near):
        j = km[i].argmin()
        p = profiles.iloc[i]
        print(f'WARNING: {p.entry_name} / {p.site_name} / {p.pro_name} ({p.latitude:.3f}, '
              f'{p.longitude:.3f}) is {km[i, j]:.1f} km from Balesdent site '
              f'({sites.Latitude.iloc[j]:.3f}, {sites.Longitude.iloc[j]:.3f})')
    if not near.any():
        print(f'No ISRaD profile within {max_km} km of a Balesdent site.')
    return near


FETCH = 'uv run --no-sync python -m notebooks.experimental.calibrate_lognormal_israd --fetch-npp'
COORDINATES = ['latitude', 'longitude']


def cohort_locations(profiles):
    return profiles[COORDINATES].drop_duplicates().reset_index(drop=True)


def npp_problems(profiles, npp):
    """The cohort's locations without a usable measurement: [] when every one has a finite, positive NPP
    and a finite, nonnegative SD (zero is a real SD: the same NPP every year).

    The query returns a row with NaN for a disk without valid pixels (soil_diskin.npp), so a
    location can be present and still unmeasured. Repeated profile-years at a location count once.
    """
    locations = cohort_locations(profiles)
    if 'NPP_sd' not in npp:
        return [f'the table has no NPP_sd column (the experiment uses the SD for turnover_q05 and _q95)']
    table = locations.merge(npp[COORDINATES + ['NPP', 'NPP_sd']], on=COORDINATES, how='left')
    unusable = ~(np.isfinite(table.NPP) & table.NPP.gt(0)) | ~(np.isfinite(table.NPP_sd) & table.NPP_sd.ge(0))
    return [f'({row.latitude}, {row.longitude}): NPP {row.NPP}, NPP_sd {row.NPP_sd}'
            for row in table[unusable].itertuples()]


def fetch_npp_cache(profiles, cache):
    """Query Earth Engine for the cohort's NPP and write the cache and its record (needs the login).

    The login is checked quietly: no sign-in starts and no browser opens. A location the query
    leaves without a usable NPP or SD stops the stage after the cache is written, for inspection.
    """
    from soil_diskin import npp as modis
    modis.initialize(interactive=False)
    locations = cohort_locations(profiles)
    table = modis.fetch_modis_npp(locations, sd=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False)
    problems = npp_problems(profiles, table)
    record = {'product': modis.PRODUCT, 'band': modis.BAND, 'years': list(modis.YEARS) if modis.YEARS else 'all',
              'radius_m': modis.RADIUS_M, 'sd': True, 'retrieved_utc': datetime.now(timezone.utc).isoformat(),
              'israd_layers': {'path': ISRAD.name, 'sha256': file_digest(ISRAD)},
              'n_locations': len(table), 'n_missing_npp': int(table.NPP.isna().sum()),
              'n_unusable': len(problems), 'table_sha256': file_digest(cache)}
    cache.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'Saved NPP for {len(table)} locations ({record["n_missing_npp"]} without NPP) to {cache}')
    if problems:
        raise SystemExit(f'STOP: {len(problems)} of the cohort\'s {len(locations)} locations have no usable '
                         'NPP measurement; report this before any fit:\n    ' + '\n    '.join(problems))


def site_npp(profiles, cache):
    """NPP for each profile location, read from the cache only; never queries Earth Engine.

    Refuses a missing cache, a table that is not the one its record describes, a cache
    without every location of the cohort, and one with a location lacking a usable NPP or
    SD (npp_problems), naming the command that makes it.
    """
    record = cache.with_suffix('.json')
    if not cache.exists() or not record.exists():
        raise FileNotFoundError(f'{cache} or its record {record.name} is missing; make both where the '
                                f'Earth Engine login is, with\n    {FETCH}\nand copy them here.')
    expected = json.loads(record.read_text()).get('table_sha256')
    if file_digest(cache) != expected:
        raise ValueError(f'{cache} is not the table {record.name} records (sha256 {expected}); copy both again')
    npp = read_output(cache, float_precision='round_trip')
    locations = cohort_locations(profiles)
    missing = locations.merge(npp[COORDINATES], how='left', indicator=True).query("_merge == 'left_only'")
    if len(missing):
        raise ValueError(f'{cache} lacks {len(missing)} of the cohort\'s {len(locations)} locations; '
                         f'remake it with\n    {FETCH}')
    problems = npp_problems(profiles, npp)
    if problems:
        raise ValueError(f'{cache}: {len(problems)} of the cohort\'s {len(locations)} locations have no usable '
                         'NPP measurement:\n    ' + '\n    '.join(problems))
    print(f'Using cached NPP from {cache} ({len(locations)} locations, each with NPP and SD)')
    return profiles.merge(npp, on=COORDINATES, how='left', validate='many_to_one')


def atmosphere_for_year(year, path=ATM):
    """Atmospheric R with ages counted back from `year`."""
    return load_atm14c(path, reference_year=year)


def calibrate(profiles, n_jobs=-1):
    """Fit mu, sigma to turnover and R, plus the NPP-uncertainty scenarios _05 and _95."""
    atmospheres = {}
    for year in sorted(profiles.lyr_obs_date_y.unique()):
        atmospheres[year] = atmosphere_for_year(year)
        atmospheres[year].log_rate_response()  # Tabulate once here rather than in every worker.
    spec = lognormal_spec()
    out = profiles.copy()
    for column, suffix in [('turnover', ''), ('turnover_q05', '_05'), ('turnover_q95', '_95')]:
        valid = out[column].gt(0) & np.isfinite(out[column])
        fits = Parallel(n_jobs=n_jobs)(
            delayed(fit_observation)(spec, tau, R, atmospheres[year])
            for year, tau, R in out.loc[valid, ['lyr_obs_date_y', column, 'R']].itertuples(index=False))
        out = out.join(pd.DataFrame(fits, index=out.index[valid]).add_suffix(suffix))
    return out


def plot_iso_turnover(ax, norm, cmap='viridis'):
    """Dashed curves of constant T = exp(sigma^2/2 - mu), i.e. mu = sigma^2/2 - ln T.

    Levels are decades, or 1-3-10 steps when norm spans at most two decades; each
    curve takes the color of its T under norm and is labeled with T (yr) where it leaves the axes.
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    lo, hi = np.log10(norm.vmin), np.log10(norm.vmax)
    multiples = [1, 3] if hi - lo <= 2 else [1]
    levels = [m*10.**e for e in range(int(np.floor(lo)), int(np.ceil(hi)) + 1) for m in multiples]
    sigma = np.linspace(*ylim, 200)
    for T in levels:
        if not norm.vmin <= T <= norm.vmax:
            continue
        color = plt.get_cmap(cmap)(norm(T))
        mu = sigma**2/2 - np.log(T)
        ax.plot(mu, sigma, color=color, linestyle='--', linewidth=.6, zorder=0)
        if xlim[0] <= mu[-1] <= xlim[1]:  # Leaves through the top edge.
            ax.text(mu[-1], ylim[1], f'{T:g} ', color=color, fontsize=5, ha='right', va='top')
        elif mu[-1] > xlim[1]:  # Leaves through the right edge, at sigma^2/2 = mu_max + ln T.
            ax.text(xlim[1], np.sqrt(2*(xlim[1] + np.log(T))), f'{T:g} ', color=color,
                    fontsize=5, ha='right', va='bottom')
    ax.set(xlim=xlim, ylim=ylim)


def plot_observations(ax, groups, colorbar_label=None):
    """Scatter T vs. 14C/12C with marginal histograms on top and right, as in sns.jointplot.

    Args:
        groups: (T, R, scatter_kwargs, marginal_color) per group of points.
        colorbar_label: if given, add a colorbar for the last group's colors, right of the margin.
    """
    divider = make_axes_locatable(ax)
    top = divider.append_axes('top', size='22%', pad=.05, sharex=ax)
    right = divider.append_axes('right', size='22%', pad=.05, sharey=ax)
    ax.set_xscale('log')
    for T, R, kwargs, color in groups:
        points = ax.scatter(T, R, **kwargs)
        sns.histplot(x=T, ax=top, color=color, stat='density', log_scale=True, alpha=.5, linewidth=.3)
        sns.histplot(y=R, ax=right, color=color, stat='density', alpha=.5, linewidth=.3)
    for margin, keep in [(top, 'bottom'), (right, 'left')]:
        margin.tick_params(labelbottom=False, labelleft=False, bottom=False, left=False)
        margin.set(xlabel='', ylabel='')
        for side, spine in margin.spines.items():
            spine.set_visible(side == keep)
    ax.set(xlabel='turnover T (yr)', ylabel=r'$^{14}$C/$^{12}$C')
    if colorbar_label:
        ax.figure.colorbar(points, cax=divider.append_axes('right', size='5%', pad=.3),
                           label=colorbar_label)


def plot(result, reference):
    """Left: calibrated sigma vs. mu colored by turnover; segments span the NPP-uncertainty fits.
    Right: the observed T and 14C/12C that were fitted, colored by calibrated sigma, with the
    Balesdent sites in grey.
    Only exact fits are shown; approximate or failed fits are left out."""
    plt.style.use(ROOT/'notebooks/style.mpl')
    fig, (ax, ax_obs) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    result = result[result.calibration_status.eq('calibrated')]
    norm = LogNorm(result.turnover.min(), result.turnover.max())
    ax.scatter(reference.mu, reference.sigma, s=8, color='lightgrey', label='Balesdent sites (03b)')
    ax.plot(np.vstack([result.mu_05, result.mu_95]), np.vstack([result.sigma_05, result.sigma_95]),
            color='C0', alpha=.3, linewidth=.5, zorder=1)
    points = ax.scatter(result.mu, result.sigma, s=10, c=result.turnover, cmap='viridis',
                        norm=norm, edgecolor='black', linewidth=.3, zorder=2,
                        label='ISRaD pseudo-bulk 0-100 cm')
    fig.colorbar(points, ax=ax, label='turnover T (yr)')
    plot_observations(ax_obs, [
        (reference.turnover, reference.fm, dict(s=8, color='lightgrey'), 'grey'),
        (result.turnover, result.R, dict(c=result.sigma, cmap='plasma', s=10,
                                         edgecolor='black', linewidth=.3), 'C0')],
        colorbar_label=r'calibrated $\sigma$')
    plot_iso_turnover(ax, norm)
    ax.set(xlabel=r'$\mu$', ylabel=r'$\sigma$', title=f'N = {len(result)} calibrated profiles')
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def cohort(max_stock=150.):
    """Pseudo-bulk profile-years of the experiment: stocks up to max_stock, within the atmospheric record."""
    profiles = pseudo_bulk(load_layers(ISRAD)).rename(columns={'stock_kg_m2': 'stock'})
    implausible = profiles.stock > max_stock
    for entry, n in profiles[implausible].entry_name.value_counts().items():
        print(f'WARNING: dropping {n} {entry} profile-years with stock > {max_stock:g} kg C/m² '
              f'(median {profiles.stock[implausible & profiles.entry_name.eq(entry)].median():.0f}); '
              'check lyr_soc units')
    profiles = profiles[~implausible]
    print(f'{len(profiles)} profile-years completely covered over 0-{DEPTH:g} cm, '
          f'{len(cohort_locations(profiles))} locations')
    last_year = read_output(ATM).year.max()
    late = profiles.lyr_obs_date_y > last_year
    print(f'Dropping {late.sum()} profile-years sampled after {last_year}, the end of the atmospheric record')
    return profiles[~late].reset_index(drop=True)


def main(overlap_km=5., max_stock=150., n_jobs=-1, output_dir=OUT_DIR, overwrite_figures=False, fetch_npp=False,
         check_npp=False):
    output_dir = Path(output_dir)
    if fetch_npp:
        fetch_npp_cache(cohort(max_stock), output_dir/'israd_npp.csv')
        return
    if check_npp:  # the cache after its transfer: the same checks as before a fit, and nothing else
        site_npp(cohort(max_stock), output_dir/'israd_npp.csv')
        return
    figures = figure_dir_for(output_dir)  # figures/experimental/ itself for the default output_dir
    png, = claim_figure_files([figures/'israd_lognormal_calibration.png'], overwrite_figures)
    profiles = cohort(max_stock)
    warn_balesdent_overlap(profiles, overlap_km)
    profiles = site_npp(profiles, output_dir/'israd_npp.csv')

    npp = profiles.NPP/1000  # g C/m²/yr -> kg C/m²/yr
    profiles['turnover'] = profiles.stock/npp
    profiles['turnover_q05'] = profiles.stock/(npp + Z_90*profiles.NPP_sd/1000)
    profiles['turnover_q95'] = profiles.stock/(npp - Z_90*profiles.NPP_sd/1000).where(lambda x: x > 0)
    profiles = profiles[profiles.turnover.gt(0) & np.isfinite(profiles.turnover)]
    result = calibrate(profiles.reset_index(drop=True), n_jobs)

    csv = output_dir/'israd_lognormal_calibration.csv'
    figures.mkdir(parents=True, exist_ok=True)
    result.to_csv(csv, index=False)
    reference = read_output(CALIBRATION)
    fig = plot(result, reference)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print(f'Saved {csv} and {png}')
    print(result.calibration_status.value_counts().to_dict())
    print(result[['stock', 'NPP', 'turnover', 'R', 'mu', 'sigma']].describe().loc[['min', '50%', 'max']].round(3).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--overlap-km', type=float, default=5.,
                        help='warn about profiles within this distance of a Balesdent site')
    parser.add_argument('--max-stock', type=float, default=150.,
                        help='drop profiles whose 0-100 cm stock exceeds this (kg C/m²)')
    parser.add_argument('--n-jobs', type=int, default=-1, help='parallel jobs for joblib (-1 uses all cores)')
    parser.add_argument('--output-dir', type=Path, default=OUT_DIR)
    parser.add_argument('--fetch-npp', action='store_true',
                        help='only query Earth Engine for the cohort\'s NPP and write the cache (needs the login)')
    parser.add_argument('--check-npp', action='store_true',
                        help='only check the cache: every cohort location present, with a usable NPP and SD')
    add_figure_arguments(parser, figure_dir=False)
    main(**vars(parser.parse_args()))
