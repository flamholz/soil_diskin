"""Bare-fallow SOC stocks decline linearly in log time.

Run: python notebooks/experimental/bare_fallow_log_time.py
Writes figures/experimental/bare_fallow_log_time.{png,svg}.

Data: Fujisaki et al. (2026), Sci. Data 13,
https://doi.org/10.1038/s41597-026-06863-7. The tables in
data/fujisaki2026/ come unchanged from the archive
LTE_soil_c_models_dataset_20260126.zip at https://doi.org/10.57745/WKQHW2.

Each series is one bare-fallow treatment. Time is years since the site's
start_date, which is also the year of the first stock measurement; stocks
are divided by that first measurement. The line is an ordinary least-squares
fit of the stock ratio against log10(years), over the measurements after
year zero, drawn from year one to the last measurement.
"""

from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress
from soil_diskin.experimental.pipeline_tables import read_output

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/fujisaki2026'

# (site_name, treatment, label), in legend order. Grignon also has a
# straw-amended fallow and Bad Lauchstädt a chemical (untilled) fallow;
# only the unamended, mechanically tilled fallows are shown.
PANELS = {
    'Grassland-prior bare fallows': [
        ('rothamsted_ltbf', 'S5_Rothamsted', 'Rothamsted'),
        ('versailles_ltbf', 'S7_Versailles', 'Versailles'),
        ('grignon_ltbf', 'S3_Grignon', 'Grignon'),
        ('fagnieres_ltbf', 'FAG_L06', 'Fagnières'),
    ],
    'Arable-prior bare fallows': [
        ('ultuna', 'ULT_A', 'Ultuna'),
        ('askov_ltbf', 'S1_Askov_B3', 'Askov B3'),
        ('askov_ltbf', 'S2_Askov_B4', 'Askov B4'),
        ('bad_lauchstadt_ltbf', 'BL_MBF', 'Bad Lauchstädt'),
        ('colmar_prospective', 'COL_SN_TEM', 'Colmar'),
    ],
}
PRIOR_LABEL = {'grassland': 'grass', 'arable': 'arable'}


@cache
def _read_fujisaki_table(name):
    return read_output(DATA / name)


def fujisaki_table(name):
    """A table of data/fujisaki2026 by file name, read from disk once per process.

    Every caller gets its own copy, so changing it cannot reach other callers.
    """
    return _read_fujisaki_table(name).copy()


def load_series():
    """Return the plotted treatments in legend order, one dict each.

    years counts from the fallow start and begins at zero; stocks are in
    t C/ha, and stock_errors are their standard errors, SD / sqrt(n_replicates),
    NaN where a date reports no spread. description is e.g. 'grass, 0–23 cm, ESM'.
    """
    soc = fujisaki_table('soc.csv').set_index(['site_name', 'treatment']).sort_index()
    sites = fujisaki_table('site_metadata.csv').set_index('site_name')
    series = []
    for panel, members in PANELS.items():
        for site, treatment, name in members:
            rows = soc.loc[(site, treatment)].sort_values('sampling_date')
            years = (rows['sampling_date'] - sites.loc[site, 'start_date']).to_numpy(dtype=float)
            prior = sites.loc[site, 'previous_lu']
            assert years[0] == 0, f'{site}: first stock is not from the start year.'
            assert panel.startswith(prior.capitalize())
            depth = f"{rows['upper_sampling_depth'].iloc[0]}–{rows['lower_sampling_depth'].iloc[0]} cm"
            esm = ', ESM' if rows['soc_stock_calculation'].iloc[0] == 'equivalent soil mass' else ''
            series.append(dict(
                panel=panel, site_name=site, treatment=treatment, name=name, previous_lu=prior,
                description=f'{PRIOR_LABEL[prior]}, {depth}{esm}',
                years=years, stocks=rows['soc_stock'].to_numpy(dtype=float),
                stock_errors=(rows['soc_stock_sd'] / np.sqrt(rows['n_replicates'])).to_numpy(dtype=float)))
    return series


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, layout='constrained')
    axes = dict(zip(PANELS, axes))
    for series in load_series():
        ax = axes[series['panel']]
        years = series['years'][1:]
        ratio = series['stocks'][1:] / series['stocks'][0]
        fit = linregress(np.log10(years), ratio)
        label = (f"{series['name']} ({series['description']}): "
                 f'slope {fit.slope:.2f}/dec, r={fit.rvalue:.2f}')
        points, = ax.plot(years, ratio, 'o', label=label)
        span = np.array([1, years[-1]])
        ax.plot(span, fit.intercept + fit.slope * np.log10(span),
                color=points.get_color(), linewidth=1)
        print(f'{label}; n={len(years)}')
    for title, ax in axes.items():
        ax.set(title=title, xlabel='years since fallow start', xscale='log')
        ax.grid(alpha=.3)
        ax.legend(loc='upper right', fontsize=7.5)
    axes['Grassland-prior bare fallows'].set_ylabel('SOC stock / initial stock')

    destination = ROOT / 'figures/experimental/bare_fallow_log_time'
    for extension in ['png', 'svg']:
        fig.savefig(destination.with_suffix('.' + extension), dpi=150)
    print(f'Saved {destination}.{{png,svg}}')


if __name__ == '__main__':
    main()
