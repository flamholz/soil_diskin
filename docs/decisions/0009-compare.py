"""Compare Figure S4's refitted tables with item 27's (decision note 0009).

    python docs/decisions/0009-compare.py OLD_RESULTS NEW_RESULTS SENSITIVITY_0008 [--json OUT]

OLD_RESULTS and NEW_RESULTS are results folders (item 27's, and the refit's). SENSITIVITY_0008 is note 0008's
sensitivity table, whose exact_fnew is the pipeline's fit at every input as note 0008's counter computed it.
Prints, as Markdown:

  - whether each table holds the predictions its inputs ask for (the exit check's step 0: every record,
    scenario and ratio, the ratios in order, a value missing exactly where its input is invalid), before
    anything is reduced to the finite predictions;
  - every power-law prediction that moved and by how much, each move over 0.01 by name. A prediction is a
    record's at one turnover scenario and one ratio; Figure S4 draws the central turnover's as a marker;
  - the caps of Figure S4's error bars that moved, counted apart: a bar spans the lowest to the highest of a
    SoilGrids-backfilled record's central, q05 and q95 predictions (`viz.scenario_yerr`), so a cap can be any
    of the three, and one prediction can move no cap;
  - each power-law panel's KGE and RMSE before and after, as figS4.py computes them;
  - the lognormal tables against item 27's;
  - the refit's ratio-1 predictions against cdfA of item 27's 03a fits;
  - the fits' labels.

Exits 1 when one of its checks fails: a table without exactly the predictions its inputs ask for, a refitted prediction more than 1e-9 from note 0008's exact_fnew, the
moves over 0.01 not the ones note 0008 named, or a lognormal table that differs from item 27's.
"""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from permetrics.regression import RegressionMetric
from sklearn.metrics import root_mean_squared_error

from soil_diskin.continuum_models import PowerLawDisKin

# The key set, and the test of a table against it, are the exit check's (this script's folder is on the path).
exit_check = import_module('0009-exit-check')

SENS = '06_sensitivity_analysis'
POWER_LAW = exit_check.TABLES
LOGNORMAL = {'central': '06a_lognormal_fnew.csv', 'q05': '06a_lognormal_fnew_q05.csv',
             'q95': '06a_lognormal_fnew_q95.csv'}
RATIO_NAMES = {0.5: '× 0.5', 1/1.5: '× 0.67', 1.0: '× 1', 1.5: '× 1.5', 2.0: '× 2'}
MOVE = 0.01
TOL = 1e-9


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def cap_moves(predictions):
    """Old and new caps of each error bar: the lowest and highest of a backfilled record's three predictions."""
    bars = predictions[predictions.soilgrids]
    ends = bars.groupby(['row', 'site_id', 'ratio'])[['fnew_old', 'fnew_new']].agg(['min', 'max'])
    caps = pd.concat([pd.DataFrame({'old': ends['fnew_old', side], 'new': ends['fnew_new', side]}).assign(cap=cap)
                      for cap, side in [('lower', 'min'), ('upper', 'max')]]).reset_index()
    return caps.assign(move=caps.new - caps.old)


def scores(results, sites):
    """KGE and RMSE of each central panel, as figS4.py computes them."""
    table = read(Path(results)/SENS/POWER_LAW['central'])
    table.columns = table.columns.astype(float)
    out = {}
    for ratio in RATIO_NAMES:
        jdf = pd.concat([table[ratio], sites.total_fnew], axis=1, keys=['pred', 'obs']).dropna()
        out[ratio] = (RegressionMetric(y_true=jdf.obs.values, y_pred=jdf.pred.values).kling_gupta_efficiency(),
                      root_mean_squared_error(jdf.obs, jdf.pred))
    return out


def main(old, new, sensitivity, json_path=None):
    failures = []
    sites = read(Path(new)/'processed_balesdent_2018.csv')
    for name in ['processed_balesdent_2018.csv', 'all_sites_14C_turnover.csv']:
        same = read(Path(old)/name).equals(read(Path(new)/name))
        print(f'- input `{name}` the same as item 27\'s: {same}')
        if not same:
            failures.append(f'{name} differs from item 27\'s')

    print('\n## Tables against their inputs\n')
    tables = {}
    for which, results in [('item 27', old), ('refit', new)]:
        for model, names in [('power law', POWER_LAW), ('lognormal', LOGNORMAL)]:
            predictions, problems = exit_check.table_predictions(Path(results), names)
            tables[which, model] = predictions
            if predictions is not None:
                print(f'- {which}, {model}: {len(predictions)} predictions expected, '
                      f'{int(predictions.valid.sum())} with a valid input, {int(np.isfinite(predictions.fnew).sum())} finite')
            for problem in problems:
                print(f'- {which}, {model}: {problem}')
                failures.append(f'{which}, {problem}')
    if any(predictions is None for predictions in tables.values()):
        print('\nFAIL: ' + '; '.join(failures))
        return 1

    joined = tables['item 27', 'power law'].drop(columns='valid').merge(
        tables['refit', 'power law'].drop(columns='valid'), on=exit_check.KEYS, suffixes=('_old', '_new'))
    joined = joined[joined.fnew_old.notna() | joined.fnew_new.notna()].copy()
    joined['site_id'] = sites.site_id.to_numpy()[joined.row]
    joined['soilgrids'] = (sites.C_data_source == 'SoilGrids backfill').to_numpy()[joined.row]
    joined['move'] = joined.fnew_new - joined.fnew_old
    nan_change = joined.fnew_old.isna() != joined.fnew_new.isna()
    print(f'\n## Power-law predictions\n\n{len(joined)} scenario predictions '
          f'({joined.scenario.value_counts().reindex(list(POWER_LAW)).to_dict()}); '
          f'NaN in one table only: {int(nan_change.sum())}')
    if nan_change.any():
        failures.append('a prediction is NaN in one table only')
    moved = joined[joined.move != 0]
    print(f'moved at all: {len(moved)}; by more than 1e-4: {int((moved.move.abs() > 1e-4).sum())}; '
          f'by more than {MOVE}: {int((moved.move.abs() > MOVE).sum())}; largest {moved.move.abs().max():.4f}')
    big = joined[joined.move.abs() > MOVE].sort_values('move', key=abs, ascending=False)
    big_by_scenario = {s: int((big.scenario == s).sum()) for s in POWER_LAW}
    print(f'moves over {MOVE} by scenario: {big_by_scenario}')
    print(f'\n| Record | Scenario | Turnover | Old | New | Move |\n|---|---|---|---|---|---|')
    for _, r in big.iterrows():
        print(f'| {r.site_id} | {r.scenario} | {RATIO_NAMES[r.ratio]} | {r.fnew_old:.4f} | '
              f'{r.fnew_new:.4f} | {r.move:+.4f} |')

    caps = cap_moves(joined)
    big_caps = caps[caps.move.abs() > MOVE].sort_values('move', key=abs, ascending=False)
    print(f'\n## Error-bar caps\n\n{len(caps)} caps on {len(caps)//2} bars; moved by more than {MOVE}: {len(big_caps)} '
          f'({big_caps.cap.value_counts().to_dict()}); largest {caps.move.abs().max():.4f}')
    print('\n| Record | Turnover | Cap | Old | New | Move |\n|---|---|---|---|---|---|')
    for _, r in big_caps.iterrows():
        print(f'| {r.site_id} | {RATIO_NAMES[r.ratio]} | {r.cap} | {r.old:.4f} | {r.new:.4f} | {r.move:+.4f} |')

    counter = read(sensitivity)
    check = joined.merge(counter[['row', 'scenario', 'ratio', 'exact_fnew', 'saved_fnew', 'exact_status']],
                         on=['row', 'scenario', 'ratio'], how='left')
    off_saved = (check.fnew_old - check.saved_fnew).abs().max()
    off_exact = (check.fnew_new - check.exact_fnew).abs()
    print(f'\nAgainst note 0008: item 27\'s tables are its saved_fnew to {off_saved:.2g}; the refit is its '
          f'exact_fnew (the pipeline\'s fit) to {off_exact.max():.2g} over {len(check)} predictions')
    if check.exact_fnew.isna().any() or not off_exact.max() <= TOL:
        failures.append(f'refit more than {TOL} from note 0008\'s exact_fnew ({off_exact.max():.3g})')
    predicted = counter[(counter.exact_fnew - counter.saved_fnew).abs() > MOVE]
    predicted_set = set(zip(predicted.site_id, predicted.scenario, predicted.ratio))
    found_set = set(zip(big.site_id, big.scenario, big.ratio))
    print(f'moves over {MOVE} that note 0008 predicted: {len(predicted_set)}; found: {len(found_set)}; '
          f'the same predictions: {predicted_set == found_set}')
    if predicted_set != found_set:
        failures.append('the moves over 0.01 are not the ones note 0008 predicted')

    before, after = scores(old, sites), scores(new, sites)
    largest_marker = {ratio: joined[(joined.scenario == 'central') & (joined.ratio == ratio)].move.abs().max()
                      for ratio in RATIO_NAMES}
    print('\n## Central panels\n\n| Turnover | KGE before | KGE after | RMSE before | RMSE after | Largest marker move |'
          '\n|---|---|---|---|---|---|')
    for ratio, name in RATIO_NAMES.items():
        print(f'| {name} | {before[ratio][0]:.4f} | {after[ratio][0]:.4f} | {before[ratio][1]:.4f} | '
              f'{after[ratio][1]:.4f} | {largest_marker[ratio]:.2g} |')
    print(f'\nKGE at × 1 after: {after[1.0][0]!r}')

    print('\n## Lognormal tables\n')
    lognormal = {}
    for name in LOGNORMAL.values():
        a, b = read(Path(old)/SENS/name), read(Path(new)/SENS/name)
        same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
        diff = float(np.nanmax(np.abs(a.to_numpy() - b.to_numpy()))) if same_shape else float('nan')
        same_nan = same_shape and bool((a.isna().to_numpy() == b.isna().to_numpy()).all())
        identical = same_shape and a.equals(b)
        lognormal[name] = {'identical': identical, 'largest_difference': diff, 'same_nan': same_nan}
        print(f'- `{name}`: identical {identical}, largest difference {diff:.3g}, same NaN cells {same_nan}')
        if not (same_nan and diff <= 1e-12):
            failures.append(f'{name} differs from item 27\'s')

    pipeline = read(Path(old)/'03_calibrate_models'/'powerlaw_model_optimization_results.csv')
    ratio_one = {}
    for scenario, suffix in [('central', ''), ('q05', '_05'), ('q95', '_95')]:
        expected = np.array([PowerLawDisKin(a, b).cdfA(d) if np.isfinite([a, b]).all() else np.nan
                             for a, b, d in zip(pipeline['t_min'+suffix], pipeline['t_max'+suffix],
                                                sites.Duration_labeling)])
        got = joined[(joined.scenario == scenario) & (joined.ratio == 1.0)].set_index('row').fnew_new
        got = got.reindex(range(len(sites))).to_numpy()
        ratio_one[scenario] = float(np.nanmax(np.abs(got - expected)))
        print(f'- ratio 1, {scenario}: largest difference from cdfA of item 27\'s 03a fits {ratio_one[scenario]:.3g}'
              f' (finite: {int(np.isfinite(got).sum())} refit, {int(np.isfinite(expected).sum())} in 03a)')

    record = read(Path(new)/SENS/'powerlaw_turnover_sensitivity_fits.csv')
    labels = record.calibration_status.value_counts().to_dict()
    approximate = record[record.calibration_status == 'approximate_fit']
    print(f'\n## Labels\n\n{labels}\n')
    print(approximate[['site_id', 'scenario', 'ratio', 'relative_turnover_error', 'relative_fm_error', 'fnew']]
          .to_markdown(index=False))

    if json_path:
        Path(json_path).write_text(json.dumps({
            'moved': {'any': len(moved), 'over_1e-4': int((moved.move.abs() > 1e-4).sum()),
                      'over_0.01': len(big), 'largest': float(moved.move.abs().max())},
            'big_by_scenario': big_by_scenario,
            'big_moves': big[['site_id', 'scenario', 'ratio', 'fnew_old', 'fnew_new', 'move']]
                .to_dict(orient='records'),
            'caps': {'drawn': len(caps), 'over_0.01': len(big_caps), 'largest': float(caps.move.abs().max())},
            'big_caps': big_caps[['site_id', 'ratio', 'cap', 'old', 'new', 'move']].to_dict(orient='records'),
            'scores': {RATIO_NAMES[r]: {'kge_before': before[r][0], 'kge_after': after[r][0],
                                        'rmse_before': before[r][1], 'rmse_after': after[r][1],
                                        'largest_marker_move': float(largest_marker[r])} for r in RATIO_NAMES},
            'against_0008': {'old_vs_saved': float(off_saved), 'new_vs_exact': float(off_exact.max()),
                             'predicted_equals_found': predicted_set == found_set},
            'lognormal': lognormal, 'ratio_one_vs_03a': ratio_one, 'labels': labels,
            'approximate': approximate[['site_id', 'scenario', 'ratio']].to_dict(orient='records'),
            'failures': failures}, indent=1, default=float))
    print('\n' + ('PASS' if not failures else 'FAIL: ' + '; '.join(failures)))
    return 1 if failures else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('old')
    parser.add_argument('new')
    parser.add_argument('sensitivity')
    parser.add_argument('--json')
    args = parser.parse_args()
    sys.exit(main(args.old, args.new, args.sensitivity, args.json))
