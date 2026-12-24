"""Every figure that draws a record's stock scenarios as an error bar draws it between predictions a fit gave.

A record backfilled from SoilGrids has a central prediction and one for each of its low (q05) and high (q95)
stocks. The two need not lie on either side of the center, nor in the order of the stocks (more stock often
means less new carbon). The bar spans the lowest to the highest of the three (decision note 0009), so the
marker sits on it. Each script runs whole, on small tables written here, and the tests read the ends of the
segments it drew, not the numbers it passed to matplotlib.
"""
import json
import os
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
NAN = np.nan
RATIOS = ['0.5', '0.6666666666666666', '1.0', '1.5', '2.0']

# (case, observed, central, q05, q95, lowest drawn, highest drawn), the last two written by hand.
CASES = [
    ('both above', .10, .50, .55, .70, .50, .70),
    ('both above, q05 the higher', .15, .50, .70, .55, .50, .70),
    ('both below', .20, .60, .40, .55, .40, .60),
    ('both below, q05 the higher', .25, .60, .55, .40, .40, .60),
    ('one each side', .30, .50, .45, .62, .45, .62),
    ('one each side, q05 the higher', .35, .50, .62, .45, .45, .62),
    ('q05 only, above', .40, .50, .70, NAN, .50, .70),
    ('q95 only, below', .45, .50, NAN, .30, .30, .50),
]
MEASURED = [('measured stock', .55, .52, NAN, NAN, .52, .52), ('measured stock', .65, .72, NAN, NAN, .72, .72)]
PREDICTIONS = ['power_law', 'lognormal', 'gamma', 'weibull', 'loguniform', 'general_power_law', 'gaussian_rate',
               'loguniform_rate']


def sites_table():
    rows = CASES + MEASURED
    return pd.DataFrame({
        'site_id': [f'T{i:02d}' for i in range(len(rows))], 'Latitude': np.arange(len(rows), dtype=float),
        'Longitude': 10. + np.arange(len(rows)), 'Duration_labeling': 5. + np.arange(len(rows)), 'Land_Use': 'crop',
        'C_data_source': ['SoilGrids backfill']*len(CASES) + ['Balesdent et al. 2018']*len(MEASURED),
        'total_fnew': [row[1] for row in rows]})


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project folder with this checkout's code and small tables; the scripts run from it."""
    for name in ['notebooks', 'soil_diskin']:
        (tmp_path/name).symlink_to(ROOT/name)
    for folder in ['results/04_model_predictions', 'results/03_calibrate_models', 'results/06_sensitivity_analysis',
                   'results/experimental', 'figures/experimental', 'data/balesdent_2018']:
        (tmp_path/folder).mkdir(parents=True)
    (tmp_path/'data/balesdent_2018/balesdent_2018_raw.xlsx').touch()
    results, rows, sites = tmp_path/'results', CASES + MEASURED, sites_table()
    sites.to_csv(results/'processed_balesdent_2018.csv', index=False)
    table = sites.assign(predicted_fnew=[r[2] for r in rows], predicted_fnew_05=[r[3] for r in rows],
                         predicted_fnew_95=[r[4] for r in rows])
    names = [f'{name}_model_predictions.csv' for name in PREDICTIONS]
    names += ['general_power_law_model_predictions_alpha_half.csv', 'lognormal_model_predictions_julia.csv']
    for name in names:
        table.to_csv(results/'04_model_predictions'/name, index=False)
    other = pd.Series(np.linspace(.2, .8, len(rows)))
    for name in ['CLM45_fnew', 'JSBACH_fnew', 'CASACNP', 'MIMICS', 'CORPSE']:
        other.to_csv(results/'04_model_predictions'/f'{name}.csv', index=False, header=False)
    other.to_csv(results/'experimental'/'CLM45_sasu_fnew.csv', index=False, header=False)
    pd.DataFrame({name: other for name in ['CESM1', 'IPSL-CM5A-LR', 'MRI-ESM1']}).to_csv(
        results/'04_model_predictions'/'RCM.csv', index=False)
    pd.DataFrame({'calibration_status': 'calibrated', 'k_min': .01, 'log_k_max': 5.}, index=range(3)).to_csv(
        results/'03_calibrate_models'/'loguniform_model_optimization_results.csv', index=False)
    kge = [dict(metric='KGE', model=model, value=value) for value in (.1, .2, .3) for model in [
        'Lognormal', 'Gamma', 'Power-law', 'Gen. Power-law (b=exp(-gamma))', 'Gen. Power-law (b=exp(-gamma)/2)',
        'CLM4.5', 'JSBACH', 'CESM1', 'IPSL-CM5A-LR', 'MRI-ESM1', 'Gaussian rate', 'Log-uniform rate']]
    for name in ['fig3_calcs.csv', 'fig3_rate_models_calcs.csv']:
        pd.DataFrame(kge).to_csv(results/name, index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT/'notebooks'))  # `import viz`, as Snakemake runs a figure script
    with plt.rc_context():
        yield tmp_path
    plt.close('all')


def bars_of(ax):
    """One list per error-bar set on the axes: (x, y of the marker or NaN, lowest, highest) of each bar drawn."""
    sets = []
    for container in ax.containers:
        if isinstance(container, ErrorbarContainer):
            marks = {} if container.lines[0] is None else dict(zip(*map(np.ma.getdata, container.lines[0].get_data())))
            sets.append([(seg[0, 0], marks.get(seg[0, 0], NAN), *sorted(seg[:, 1]))
                         for seg in container.lines[2][0].get_segments()])
    return sets


@pytest.fixture
def saved(monkeypatch):
    """{file name: its axes' error bars} for each figure a script saves; nothing is rendered."""
    figures = {}
    monkeypatch.setattr(Figure, 'savefig', lambda self, name, **kwargs: figures.setdefault(
        Path(name).name, [bars for ax in self.axes for bars in bars_of(ax)]))
    return figures


def check_bars(bars, rows, shift=0.):
    """The bars are the cases', each from its lowest to its highest prediction, the marker on it."""
    np.testing.assert_allclose([b[0] for b in bars], [r[1] for r in rows])
    for (_, marker, low, high), (case, _, center, _, _, lowest, highest) in zip(bars, rows):
        np.testing.assert_allclose([low, high], [lowest+shift, highest+shift], rtol=0, atol=1e-12, err_msg=case)
        if np.isfinite(marker):
            assert marker == pytest.approx(center+shift, rel=0, abs=1e-12)


def test_figS8(project, saved):
    runpy.run_path('notebooks/figS8.py')
    [bars] = saved['figS8.png']
    check_bars(bars, CASES + MEASURED)


@pytest.mark.parametrize('script, figure, panels', [
    ('fig3_weibull', 'fig3_weibull.png', 4), ('fig3_sasu', 'fig3_sasu.png', 3),
    ('fig3_rate_models', 'fig3_rate_models.png', 5), ('fig3_julia', 'gen_powerlaw.png', 3),
    ('fig3_julia', 'fig3_julia.png', 3), ('fig3_julia', 'fig3_presentation_julia.png', 3)])
def test_experimental_figures(project, saved, script, figure, panels):
    # By its path in the project folder: fig3_sasu changes to the folder its own path is in.
    runpy.run_path(str(project/'notebooks/experimental'/f'{script}.py'))
    assert len(saved[figure]) == panels
    for bars in saved[figure]:
        check_bars(bars, CASES + MEASURED)


def test_experimental_stock_ratio_figure(project, saved, monkeypatch):
    from notebooks.experimental import fig4_stock_ratio as script
    observations = pd.DataFrame({name: sites_table().total_fnew for name in [
        'original', 'direct', 'estimated', 'direct_same_profiles', 'estimated_same_profiles']})
    monkeypatch.setattr(script, 'stock_ratio_observations', lambda sites, raw: (observations, {}))
    monkeypatch.setattr(pd, 'read_excel', lambda *args, **kwargs: None)
    script.main()
    assert json.loads(Path('results/fig4_stock_ratio/summary.json').read_text())['original_records'] == len(observations)
    for bars in saved['fig4_all_original.png']:
        check_bars(bars, CASES + MEASURED)
    assert len(saved['fig4_all_original.png']) == 3


def test_fig3_panel():
    """The control: Figure 3 drew its bars this way before."""
    from notebooks.fig3 import plot_panel
    data = sites_table().assign(**{f'predicted_fnew{s}': [r[i] for r in CASES + MEASURED]
                                   for i, s in [(2, ''), (3, '_05'), (4, '_95')]})
    fig, ax = plt.subplots()
    plot_panel(ax, data, 'total_fnew', 'C_data_source', 'bulk', 'blue')
    [bars] = bars_of(ax)
    check_bars(bars, CASES)
    plt.close(fig)


def write_figS4_tables(change=lambda name, table: table):
    """Figure S4's six tables: the cases, raised by .01 a ratio (and .05 for the lognormal), so that a column read
    under another ratio's name shows."""
    folder = Path('results/06_sensitivity_analysis')
    for model, stem in [(0, 'powerlaw_turnover_sensitivity_results{}.csv'), (1, '06a_lognormal_fnew{}.csv')]:
        for column, suffix in [(2, ''), (3, '_q05'), (4, '_q95')]:
            name = stem.format(suffix)
            table = pd.DataFrame({ratio: [row[column] + .01*i + .05*model for row in CASES + MEASURED]
                                  for i, ratio in enumerate(RATIOS)})
            change(name, table).to_csv(folder/name, index=False)


def test_figS4(project, saved):
    write_figS4_tables()
    runpy.run_path('notebooks/figS4.py')
    assert len(saved['figS4.png']) == 10
    for i, bars in enumerate(saved['figS4.png']):  # panels run along the power-law row, then the lognormal
        check_bars(bars, CASES, shift=.01*(i % 5) + .05*(i // 5))


@pytest.mark.parametrize('name', ['powerlaw_turnover_sensitivity_results.csv',
                                  'powerlaw_turnover_sensitivity_results_q05.csv', '06a_lognormal_fnew_q95.csv'])
@pytest.mark.parametrize('change, message', [
    (lambda table: table.iloc[:, ::-1], 'ratios'), (lambda table: table.iloc[:, :-1], 'ratios'),
    (lambda table: table.rename(columns={'2.0': '3.0'}), 'ratios'), (lambda table: table.iloc[:-1], 'rows')],
    ids=['reversed', 'ratio dropped', 'another ratio', 'record dropped'])
def test_figS4_refuses_a_table_that_is_not_the_five_ratios_of_every_record(project, saved, name, change, message):
    write_figS4_tables(lambda each, table: change(table) if each == name else table)
    with pytest.raises(ValueError, match=f'{name}.*{message}'):
        runpy.run_path('notebooks/figS4.py')
    assert not saved
