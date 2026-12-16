"""Benchmark climate-only prediction of bulk and layered site-median mu/sigma.

Five repeats of nested, grouped 5-fold CV; hyperparameters and optional model
selection use 3-fold inner CV. Each repeat's R² pools held-out predictions for
all locations. The second protocol enforces >=100 km train/test separation.
Uses the validated plotting CSVs from plot_lognormal_parameters_climate.py.
"""

import json
from pathlib import Path
from time import monotonic

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.sparse.csgraph import connected_components
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


from notebooks.experimental.plot_mu_worldclim_correlations import VARIABLES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'results/worldclim_prediction'
COORDS = ['latitude', 'longitude']
TARGETS = ['bulk_mu', 'bulk_sigma', 'layered_mu', 'layered_sigma']
METHODS = ['Mean baseline', 'Ridge', 'Random forest', 'Gradient boosting',
           'RBF kernel ridge', 'Inner-CV selection']
REPEATS = 5
SEED = 20261019


def model_specs(seed):
    return {
        'Mean baseline': (DummyRegressor(), {}),
        'Ridge': (make_pipeline(StandardScaler(), Ridge()),
                  {'ridge__alpha': [.1, 1, 10, 100, 1000]}),
        'Random forest': (RandomForestRegressor(n_estimators=150, random_state=seed, n_jobs=1),
                          {'min_samples_leaf': [2, 6], 'max_features': [.5, 1.]}),
        'Gradient boosting': (GradientBoostingRegressor(n_estimators=150,
                                                        min_samples_leaf=5, random_state=seed),
                              {'learning_rate': [.03, .1], 'max_depth': [1, 2]}),
        'RBF kernel ridge': (
            TransformedTargetRegressor(
                regressor=make_pipeline(StandardScaler(), KernelRidge(kernel='rbf')),
                transformer=StandardScaler()),
            {'regressor__kernelridge__alpha': [.1, 1, 10],
             'regressor__kernelridge__gamma': [.01, .1]}),
    }


def evaluate_fold(X, y, groups, train, test, protocol, repeat, fold, target):
    seed = SEED + repeat * 100 + fold
    assert not set(train) & set(test)
    if groups is None:
        inner = list(KFold(3, shuffle=True, random_state=seed).split(X[train]))
    else:
        assert not set(groups[train]) & set(groups[test])
        inner = list(GroupKFold(3, shuffle=True, random_state=seed).split(
            X[train], y[train], groups[train]))
        for inner_train, inner_test in inner:
            assert not set(groups[train][inner_train]) & set(groups[train][inner_test])
    estimates, diagnostics, candidates = [], [], []
    for method, (estimator, grid) in model_specs(seed).items():
        search = GridSearchCV(estimator, grid, scoring='neg_mean_squared_error',
                              cv=inner, n_jobs=1, error_score='raise')
        search.fit(X[train], y[train])
        assert np.isfinite(search.cv_results_['mean_test_score']).all()
        prediction = search.predict(X[test])
        assert np.isfinite(prediction).all()
        candidates.append((search.best_score_, method, prediction))
        common = dict(protocol=protocol, repeat=repeat, fold=fold, target=target, method=method)
        estimates.extend({**common, 'site_id': int(i), 'observed': float(y[i]),
                          'predicted': float(p)} for i, p in zip(test, prediction))
        diagnostics.append({**common, 'n_train': len(train), 'n_test': len(test),
                            'inner_mse': -search.best_score_,
                            'train_r2': r2_score(y[train], search.predict(X[train])),
                            'parameters': json.dumps(search.best_params_, sort_keys=True)})
    # Choose the entire model family using training folds only.
    _, selected, prediction = max(candidates, key=lambda item: item[0])
    estimates.extend(dict(protocol=protocol, repeat=repeat, fold=fold, target=target,
                          method='Inner-CV selection', selected_model=selected,
                          site_id=int(i), observed=float(y[i]), predicted=float(p))
                     for i, p in zip(test, prediction))
    return estimates, diagnostics


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = [column for column, _, _ in VARIABLES]
    data = read_output(ROOT / 'results/figS2_calcs.csv').rename(columns={
        'Latitude': 'latitude', 'Longitude': 'longitude',
    })[COORDS + columns].drop_duplicates()
    assert not data.duplicated(COORDS).any()
    fit_counts = {}
    for kind in ['bulk', 'layered']:
        fits = read_output(ROOT / f'figures/experimental/{kind}_lognormal_parameters_climate.csv')
        fit_counts[kind] = int(fits.n_fits.sum()) if kind == 'bulk' else len(fits)
        sites = fits.groupby(COORDS, as_index=False)[['mu', 'sigma']].median()
        sites = sites.rename(columns={target: f'{kind}_{target}' for target in ['mu', 'sigma']})
        data = data.merge(sites, on=COORDS, how='left', validate='one_to_one')
    data = data.sort_values(COORDS).reset_index(drop=True)
    assert np.isfinite(data[columns + TARGETS]).all().all()
    X = data[columns].to_numpy()
    _, climate_groups = np.unique(X, axis=0, return_inverse=True)
    distance = haversine_distances(np.radians(data[COORDS])) * 6371.0088
    same_climate = climate_groups[:, None] == climate_groups[None, :]
    _, spatial_groups = connected_components((distance < 100) | same_climate, directed=False)
    protocols = {'Climate-group holdout': climate_groups, '100-km spatial holdout': spatial_groups}
    data['climate_group'] = climate_groups
    data['spatial_group'] = spatial_groups
    data.index.name = 'site_id'
    data.to_csv(OUTPUT / 'site_data.csv')
    print(f'{len(data)} sites; {len(columns)} climate predictors; {fit_counts} original fits.', flush=True)
    print({name: len(np.unique(groups)) for name, groups in protocols.items()}, flush=True)

    tasks, splits = [], []
    for protocol, groups in protocols.items():
        for repeat in range(REPEATS):
            cv = GroupKFold(5, shuffle=True, random_state=SEED + repeat)
            coverage = np.zeros(len(data), dtype=int)
            for fold, (train, test) in enumerate(cv.split(X, groups=groups)):
                assert not set(groups[train]) & set(groups[test])
                assert not same_climate[np.ix_(train, test)].any()
                minimum_km = float(distance[np.ix_(train, test)].min())
                if protocol == '100-km spatial holdout':
                    assert minimum_km >= 100
                coverage[test] += 1
                splits.extend(dict(protocol=protocol, repeat=repeat, fold=fold,
                                   site_id=int(i), minimum_train_test_km=minimum_km) for i in test)
                for target in TARGETS:
                    tasks.append(delayed(evaluate_fold)(X, data[target].to_numpy(), groups,
                                                        train, test, protocol, repeat, fold, target))
            assert (coverage == 1).all()
    pd.DataFrame(splits).to_csv(OUTPUT / 'outer_splits.csv', index=False)
    metadata = dict(sklearn_version=sklearn.__version__, seed=SEED, repeats=REPEATS,
                    outer_folds=5, inner_folds=3, n_sites=len(data), features=columns,
                    targets=TARGETS, fit_counts=fit_counts,
                    groups={name: len(np.unique(g)) for name, g in protocols.items()},
                    models={name: {'estimator': repr(estimator), 'grid': grid}
                            for name, (estimator, grid) in model_specs(SEED).items()},
                    target_definition='Median central fitted parameter at each unique latitude/longitude.',
                    primary_metric='Mean over repeats of pooled out-of-fold R2 across all locations.',
                    repeat_range='Sensitivity to data splits; not a confidence interval.',
                    selection='Inner-CV selection includes the mean baseline and all four model families.',
                    limitations=[f'Only {len(data)} locations; exploratory estimates without a separate external test set.',
                                 'Layer targets are site medians over available depths, without depth adjustment.',
                                 'Targets are calibrated parameters, not direct observations.',
                                 'No fit-parameter uncertainty propagated into the benchmark.'])
    (OUTPUT / 'method.json').write_text(json.dumps(metadata, indent=2) + '\n')
    estimates, diagnostics = [], []
    start = monotonic()
    with parallel_config(backend='loky', inner_max_num_threads=1):
        completed = Parallel(n_jobs=4, return_as='generator_unordered')(tasks)
        for i, (predictions, fit_info) in enumerate(completed, 1):
            estimates.extend(predictions)
            diagnostics.extend(fit_info)
            if i % 10 == 0 or i == len(tasks):
                print(f'{i}/{len(tasks)} target/fold jobs completed; {monotonic()-start:.0f} s', flush=True)
    predictions = pd.DataFrame(estimates).sort_values(['protocol', 'repeat', 'target', 'method', 'site_id'])
    predictions.to_csv(OUTPUT / 'heldout_predictions.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(OUTPUT / 'fit_diagnostics.csv', index=False)
    metrics = []
    for (protocol, repeat, target, method), group in predictions.groupby(
            ['protocol', 'repeat', 'target', 'method']):
        assert len(group) == len(data) and group.site_id.nunique() == len(data)
        assert np.allclose(group.observed, data.loc[group.site_id, target])
        metrics.append(dict(protocol=protocol, repeat=repeat, target=target, method=method,
                            r2=r2_score(group.observed, group.predicted),
                            rmse=np.sqrt(mean_squared_error(group.observed, group.predicted)),
                            mae=mean_absolute_error(group.observed, group.predicted)))
    metrics = pd.DataFrame(metrics)
    assert len(metrics) == len(protocols) * REPEATS * len(TARGETS) * len(METHODS)
    metrics.to_csv(OUTPUT / 'repeat_metrics.csv', index=False)
    summary = metrics.groupby(['protocol', 'target', 'method'], as_index=False).agg(
        r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'), r2_min=('r2', 'min'), r2_max=('r2', 'max'),
        rmse_mean=('rmse', 'mean'), mae_mean=('mae', 'mean'))
    summary.to_csv(OUTPUT / 'summary.csv', index=False)
    print(summary.to_string(index=False, float_format=lambda value: f'{value:.3f}'), flush=True)
    plot_results(summary, len(data))


def plot_results(summary, n_locations):
    plt.style.use(ROOT / 'notebooks/style.mpl')
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13, 'axes.titlepad': 10,
                         'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
                         'legend.fontsize': 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.3), sharex=True, sharey=True)
    labels = [r'Bulk $\mu$', r'Bulk $\sigma$', r'Layered site-median $\mu$', r'Layered site-median $\sigma$']
    colors = ['#267b9b', '#c26c35']
    for ax, target, label in zip(axes.flat, TARGETS, labels):
        for offset, (protocol, color) in enumerate(zip(
                ['Climate-group holdout', '100-km spatial holdout'], colors)):
            subset = summary.loc[(summary.target == target) & (summary.protocol == protocol)].set_index('method').loc[METHODS]
            ax.errorbar(subset.r2_mean, np.arange(len(METHODS)) + (offset-.5)*.24,
                        xerr=np.vstack([subset.r2_mean-subset.r2_min, subset.r2_max-subset.r2_mean]),
                        fmt='o', markersize=5, color=color, linewidth=1.5, capsize=3, label=protocol)
        ax.axvline(0, color='#555555', linewidth=1, linestyle='--')
        ax.set_yticks(np.arange(len(METHODS)), METHODS)
        ax.set_title(label)
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlabel(r'Held-out $R^2$')
    axes[0, 0].invert_yaxis()
    fig.suptitle('How much can WorldClim predict?', fontsize=19, y=.985)
    fig.text(.5, .94, f'{n_locations} locations · All 19 climate variables · Nested five-fold CV, repeated five times',
             ha='center', fontsize=11)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='lower center', bbox_to_anchor=(.5, .08), ncol=2, frameon=False)
    fig.text(.5, .055, 'Dots: mean R². Bars: minimum–maximum across repeats, not confidence intervals.',
             ha='center', fontsize=10, color='#555555')
    fig.text(.5, .025, 'Identical climate vectors stay together. Spatial holdout additionally separates train/test sites by ≥100 km.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(left=.18, right=.98, top=.865, bottom=.20, wspace=.20, hspace=.35)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(ROOT / f'figures/experimental/worldclim_prediction.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
