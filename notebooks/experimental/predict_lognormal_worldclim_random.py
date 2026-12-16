"""Compare random nested CV and in-sample fit with saved grouped-CV results.

Same location summaries, predictors, model grids, repeat count, and seeds as
predict_lognormal_worldclim.py. Random folds ignore climate and spatial groups.
In-sample R² fits and scores all locations; its tuning uses random 3-fold CV.
"""

import json
from time import monotonic

import matplotlib.pyplot as plt
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import GridSearchCV, KFold


from soil_diskin.experimental.pipeline_tables import read_output
from notebooks.experimental.predict_lognormal_worldclim import (  # noqa: E402
    COORDS, METHODS, OUTPUT as PREVIOUS, REPEATS, ROOT, SEED, TARGETS,
    VARIABLES, evaluate_fold, model_specs,
)

OUTPUT = ROOT / 'results/worldclim_prediction_random'


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = read_output(PREVIOUS / 'site_data.csv').set_index('site_id')
    assert np.array_equal(data.index, np.arange(len(data)))
    columns = [column for column, _, _ in VARIABLES]
    X = data[columns].to_numpy()
    assert np.isfinite(data[columns + TARGETS]).all().all()
    distance = haversine_distances(np.radians(data[COORDS])) * 6371.0088
    tasks, splits = [], []
    for repeat in range(REPEATS):
        coverage = np.zeros(len(data), dtype=int)
        for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=SEED + repeat).split(X)):
            assert not set(train) & set(test)
            coverage[test] += 1
            for i in test:
                splits.append(dict(repeat=repeat, fold=fold, site_id=int(i),
                                   nearest_train_km=float(distance[i, train].min()),
                                   matching_climate_in_train=bool((X[train] == X[i]).all(axis=1).any())))
            for target in TARGETS:
                tasks.append(delayed(evaluate_fold)(X, data[target].to_numpy(), None,
                                                    train, test, 'Random CV', repeat, fold, target))
        assert (coverage == 1).all()
    split_table = pd.DataFrame(splits)
    split_table.to_csv(OUTPUT / 'outer_splits.csv', index=False)
    assert split_table.matching_climate_in_train.any()
    assert split_table.nearest_train_km.lt(100).any()
    data.to_csv(OUTPUT / 'site_data.csv')
    metadata = json.loads((PREVIOUS / 'method.json').read_text())
    metadata.update(groups=None, protocol='Shuffled KFold for both outer and inner splits.',
                    training_scores=f'All {len(data)} locations used for fitting and scoring; 3-fold random CV for tuning.',
                    source_data=str(PREVIOUS / 'site_data.csv'))
    (OUTPUT / 'method.json').write_text(json.dumps(metadata, indent=2) + '\n')
    estimates, diagnostics = [], []
    started = monotonic()
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for i, (predictions, fit_info) in enumerate(
                Parallel(n_jobs=4, return_as='generator_unordered')(tasks), 1):
            estimates.extend(predictions)
            diagnostics.extend(fit_info)
            if i % 20 == 0:
                print(f'{i}/{len(tasks)} random-CV jobs completed; {monotonic()-started:.0f} s', flush=True)
    predictions = pd.DataFrame(estimates).sort_values(['repeat', 'target', 'method', 'site_id'])
    predictions.to_csv(OUTPUT / 'heldout_predictions.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(OUTPUT / 'fit_diagnostics.csv', index=False)
    metrics = []
    for (repeat, target, method), group in predictions.groupby(['repeat', 'target', 'method']):
        assert len(group) == len(data) and group.site_id.nunique() == len(data)
        assert np.allclose(group.observed, data.loc[group.site_id, target])
        metrics.append(dict(repeat=repeat, target=target, method=method,
                            r2=r2_score(group.observed, group.predicted),
                            rmse=np.sqrt(mean_squared_error(group.observed, group.predicted)),
                            mae=mean_absolute_error(group.observed, group.predicted)))
    metrics = pd.DataFrame(metrics)
    assert len(metrics) == REPEATS * len(TARGETS) * len(METHODS)
    metrics.to_csv(OUTPUT / 'repeat_metrics.csv', index=False)
    summary = metrics.groupby(['target', 'method'], as_index=False).agg(
        r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'), r2_min=('r2', 'min'), r2_max=('r2', 'max'),
        rmse_mean=('rmse', 'mean'), mae_mean=('mae', 'mean')).assign(protocol='Random CV')
    summary.to_csv(OUTPUT / 'summary.csv', index=False)

    training, fitted_predictions = [], []
    inner = list(KFold(3, shuffle=True, random_state=SEED).split(X))
    for target in TARGETS:
        y = data[target].to_numpy()
        candidates = []
        for method, (estimator, grid) in model_specs(SEED).items():
            search = GridSearchCV(estimator, grid, scoring='neg_mean_squared_error',
                                  cv=inner, n_jobs=1, error_score='raise').fit(X, y)
            assert np.isfinite(search.cv_results_['mean_test_score']).all()
            pred = search.predict(X)
            assert np.isfinite(pred).all()
            result = dict(target=target, method=method, train_r2=r2_score(y, pred),
                          train_rmse=np.sqrt(mean_squared_error(y, pred)),
                          cv_mse=-search.best_score_, parameters=json.dumps(search.best_params_))
            training.append(result)
            candidates.append(result)
            fitted_predictions.extend(dict(target=target, method=method, site_id=int(i),
                                           observed=float(obs), predicted=float(fit))
                                      for i, obs, fit in zip(data.index, y, pred))
        winner = min(candidates, key=lambda row: row['cv_mse'])
        training.append({**winner, 'method': 'Inner-CV selection', 'selected_model': winner['method']})
    training = pd.DataFrame(training)
    training.to_csv(OUTPUT / 'training_scores.csv', index=False)
    pd.DataFrame(fitted_predictions).to_csv(OUTPUT / 'training_predictions.csv', index=False)
    combined = pd.concat([read_output(PREVIOUS / 'summary.csv'), summary], ignore_index=True)
    combined.to_csv(OUTPUT / 'comparison.csv', index=False)
    print('RANDOM CV\n' + summary.to_string(index=False), flush=True)
    print('TRAINING FIT\n' + training.to_string(index=False), flush=True)
    print('Random-fold test observations with matching climate in training: '
          f'{split_table.matching_climate_in_train.mean():.1%}; '
          f'with training neighbor <100 km: {split_table.nearest_train_km.lt(100).mean():.1%}.', flush=True)
    plot_comparison(combined, training, len(data))


def plot_comparison(summary, training, n_locations):
    plt.style.use(ROOT / 'notebooks/style.mpl')
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
                         'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), sharex=True, sharey=True)
    labels = [r'Bulk $\mu$', r'Bulk $\sigma$', r'Layered site-median $\mu$', r'Layered site-median $\sigma$']
    settings = [('100-km spatial holdout', '#c26c35'), ('Climate-group holdout', '#267b9b'),
                ('Random CV', '#25816a')]
    for ax, target, label in zip(axes.flat, TARGETS, labels):
        for j, (protocol, color) in enumerate(settings):
            values = summary.loc[(summary.target == target) & (summary.protocol == protocol)].set_index('method').loc[METHODS]
            ax.scatter(values.r2_mean, np.arange(len(METHODS)) + (j-1)*.16,
                       color=color, s=30, label=protocol)
        values = training.loc[training.target.eq(target)].set_index('method').loc[METHODS]
        ax.scatter(values.train_r2, np.arange(len(METHODS)), marker='x', s=32,
                   color='#777777', label='Training fit (no evaluation holdout)')
        ax.axvline(0, color='#555555', linewidth=.8, linestyle='--')
        ax.set_yticks(np.arange(len(METHODS)), METHODS)
        ax.set(title=label, xlabel=r'$R^2$')
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].invert_yaxis()
    fig.suptitle('WorldClim prediction: effect of the validation method', fontsize=18, y=.985)
    fig.text(.5, .94, f'Same {n_locations} locations, 19 predictors, targets, and model grids', ha='center', fontsize=11)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.55, .055), ncol=2, frameon=False)
    fig.text(.5, .025, 'CV: five repeats of nested five-fold validation. Training fit scores the same data used to fit the model.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(left=.18, right=.98, top=.87, bottom=.22, wspace=.20, hspace=.32)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(ROOT / f'figures/experimental/worldclim_prediction_random_comparison.{extension}',
                    dpi=220, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
