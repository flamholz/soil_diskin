"""Re-score Figure 4 with 1 m Cnew/Ctotal observations; keep predictions fixed.

Run from the repository root: python -m notebooks.experimental.fig4_stock_ratio
Tables go to results/fig4_stock_ratio and figures to figures/experimental/fig4_stock_ratio;
the normal Figure 4 is not overwritten.
"""
from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from permetrics.regression import RegressionMetric

from notebooks.experimental.figure_paths import figure_dir_for
from notebooks.viz import color_palette
from soil_diskin.data_wrangling import BULK_RECORD_KEYS, process_balesdent_data

OUT = Path('results/fig4_stock_ratio')
PRED = Path('results/04_model_predictions')
RAW = Path('data/balesdent_2018/balesdent_2018_raw.xlsx')
SITES = Path('results/processed_balesdent_2018.csv')
# A bulk record is the pipeline's (location, labeling duration and land use); profiles are
# matched to it by all four, the coordinates and duration rounded alike in both tables.
KEYS = BULK_RECORD_KEYS
NUMERIC_KEYS = [key for key in KEYS if key != 'Land_Use']


def stock_ratio_observations(sites, raw):
    """One row per bulk record of `sites`: its original F_new and the Cnew/Ctotal ratios.

    Returns the table and the coverage of each ratio (profiles used, records with a value).
    """
    observations = sites[KEYS + ['total_fnew']].rename(columns={'total_fnew': 'original'})
    raw = raw.copy()
    # Match Excel/CSV coordinates despite floating-point serialization differences.
    observations[NUMERIC_KEYS] = observations[NUMERIC_KEYS].round(10)
    raw[NUMERIC_KEYS] = raw[NUMERIC_KEYS].round(10)
    assert not observations.duplicated(KEYS).any()
    coverage = {}
    for name, suffix in [('direct', ''), ('estimated', 'estim')]:
        total = raw[f'Ctotal_0-100{suffix}']
        ratio = raw[f'Cnew_0-100{suffix}'] / total
        valid = np.isfinite(total) & total.gt(0) & np.isfinite(ratio) & ratio.between(0, 1)
        # Preserve the original arithmetic mean across replicate profiles of a record.
        grouped = raw.loc[valid, KEYS].assign(**{name: ratio[valid]}).groupby(KEYS, dropna=False).mean()
        observations = observations.merge(grouped, on=KEYS, how='left', validate='one_to_one')
        assert observations[name].notna().sum() == len(grouped)
        endpoints = process_balesdent_data(raw.loc[valid].reset_index(drop=True))
        endpoints = endpoints[KEYS + ['total_fnew']].rename(
            columns={'total_fnew': f'{name}_same_profiles'})
        observations = observations.merge(endpoints, on=KEYS, how='left', validate='one_to_one')
        coverage[name] = {'raw_profiles': int(valid.sum()), 'bulk_records': len(grouped)}
    np.testing.assert_allclose(observations[NUMERIC_KEYS], sites[NUMERIC_KEYS], atol=1e-10, rtol=0)
    assert observations.Land_Use.tolist() == sites.Land_Use.tolist()
    mask = observations.estimated.notna()
    np.testing.assert_allclose(observations.loc[mask, 'original'],
                               observations.loc[mask, 'estimated_same_profiles'])
    return observations, coverage


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES = figure_dir_for(OUT)
    FIGURES.mkdir(parents=True, exist_ok=True)
    sources = [RAW, SITES, Path(__file__), Path('notebooks/fig3.py'),
               Path('notebooks/viz.py'), Path('notebooks/style.mpl'),
               Path('soil_diskin/data_wrangling.py')]
    sites = read_output(SITES)
    raw = pd.read_excel(RAW, sheet_name='Profiles', skiprows=7)
    observations, coverage = stock_ratio_observations(sites, raw)
    observations.to_csv(OUT / 'observations.csv', index=False)

    pal = color_palette()
    models = []
    for filename, title, color in [
        ('lognormal_model_predictions.csv', 'lognormal model', 'dark_blue'),
        ('power_law_model_predictions.csv', r'power law model ($\alpha = 1$)', 'blue'),
        ('general_power_law_model_predictions.csv', r'power law model ($\alpha = e^{-\gamma}$)', 'light_blue'),
    ]:
        sources.append(PRED / filename)
        frame = read_output(PRED / filename)
        pd.testing.assert_frame_equal(frame[sites.columns], sites)
        prediction = frame.predicted_fnew.to_numpy()
        error = frame[['predicted_fnew_05', 'predicted_fnew_95']].sub(
            frame.predicted_fnew, axis=0).abs().fillna(0).to_numpy().T
        models.append((title, prediction, error, pal[color]))
    for filename, title, color in [('CLM45_fnew.csv', 'CLM4.5', 'dark_purple'),
                                   ('JSBACH_fnew.csv', 'JSBACH', 'purple')]:
        sources.append(PRED / filename)
        models.append((title, read_output(PRED / filename, header=None)[0].to_numpy(), None, pal[color]))
    sources.append(PRED / 'RCM.csv')
    rcm = read_output(PRED / 'RCM.csv')
    assert list(rcm.columns) == ['CESM1', 'IPSL-CM5A-LR', 'MRI-ESM1']
    for title, color in zip(rcm, ['dark_green', 'green', 'light_green']):
        models.append((title + r' ($^{14} C$ corrected)', rcm[title].to_numpy(), None, pal[color]))
    # ESM/RCM files have no site keys: retain the row alignment used by Figure 4.
    assert all(len(prediction) == len(sites) and np.isfinite(prediction).all()
               for _, prediction, _, _ in models)
    plt.style.use('notebooks/style.mpl')


    metrics = []
    for cohort, selector in [('all', pd.Series(True, index=observations.index)),
                             ('direct', observations.direct.notna()),
                             ('estimated', observations.estimated.notna())]:
        columns = ['original'] if cohort == 'all' else ['original', cohort, f'{cohort}_same_profiles']
        for column in columns:
            x = observations.loc[selector, column].to_numpy()
            assert np.isfinite(x).all()
            # The extra same-profile baseline checks the two mixed-coverage direct groups.
            plot = not column.endswith('_same_profiles')
            if plot:
                fig, axes = plt.subplots(2, 4, figsize=(7.24, 3.5), dpi=300,
                                         constrained_layout=True, sharex=True, sharey=True)
                axes = axes.flatten()
            for i, (title, prediction, error, color) in enumerate(models):
                y = prediction[selector]
                result = scores(x, y)
                metrics.append({'cohort': cohort, 'observation': column, 'model': title, **result})
                if not plot:
                    continue
                ax = axes[i]
                ax.plot([0, 1], [0, 1], color='grey', linestyle='--', zorder=-10, lw=1)
                if error is None:
                    ax.scatter(x, y, color=color, edgecolor='k', lw=0.5, s=20, alpha=0.9)
                else:
                    ax.errorbar(x, y, yerr=error[:, selector], fmt='o', color=color,
                                ecolor='k', elinewidth=0.5, capsize=2, mec='k', mew=0.5,
                                markersize=5, alpha=0.9)
                ax.text(0.05, 0.95, f'KGE = {result["kge"]:.2f}\nRMSE = {result["rmse"]:.2f}',
                        transform=ax.transAxes, fontsize=6, va='top',
                        bbox=dict(boxstyle='round', facecolor=pal['light_yellow'],
                                  edgecolor=pal['dark_grey'], alpha=0.8))
                ax.set(title=title, xticks=[0, .5, 1], yticks=[0, .5, 1])
                ax.text(-0.25 if i in (0, 4) else -0.15, 1.1, 'ABCDEFGH'[i],
                        transform=ax.transAxes, fontsize=7, va='top', ha='left')
            if plot:
                for ax in axes[4:]:
                    ax.set_xlabel(r'observed F$_{new}$ ($\delta^{13}C$ based)')
                for ax in axes[[0, 4]]:
                    ax.set_ylabel('predicted F$_{new}$')
                label = {'original': 'Original observations', 'direct': 'Cnew / Ctotal, direct 0–100 cm',
                         'estimated': 'Cnew / Ctotal, estimated 0–100 cm'}[column]
                fig.suptitle(f'{label} · {len(x)} records', fontsize=9)
                for ext in ['png', 'pdf']:
                    fig.savefig(FIGURES / f'fig4_{cohort}_{column}.{ext}', dpi=300, bbox_inches='tight')
                plt.close(fig)

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    changes = metrics[metrics.observation.isin(['direct', 'estimated'])].merge(
        metrics[metrics.observation == 'original'], on=['cohort', 'model', 'n'],
        suffixes=('_ratio', '_original'), validate='one_to_one')
    for metric in ['rmse', 'kge']:
        changes[f'delta_{metric}'] = changes[f'{metric}_ratio'] - changes[f'{metric}_original']
    changes.to_csv(OUT / 'metric_changes.csv', index=False)
    (OUT / 'summary.json').write_text(json.dumps({
        'coverage': coverage, 'original_records': len(sites), 'refitted': False,
        'grouping': 'Per-profile ratios averaged by rounded coordinates, labeling duration and land use',
        'prediction_alignment': 'Verified continuum keys; ESM/RCM retain original Figure 4 row order',
        'sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }, indent=2) + '\n')
    print(changes.to_string(index=False))


def scores(observed, predicted):
    """Use the same KGE (2012 default) and RMSE as notebooks/fig3.py."""
    return {'n': len(observed), 'rmse': float(np.sqrt(np.mean((observed - predicted) ** 2))),
            'kge': float(RegressionMetric(y_true=observed, y_pred=predicted)
                         .kling_gupta_efficiency(force_finite=False))}


if __name__ == '__main__':
    main()
