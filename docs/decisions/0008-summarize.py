"""Note 0008 (item 83): the counts and moves from the counter's row tables, for the note and the page.

Run from the repository root on the tables oort wrote (copied with `on oort get`):

    python docs/decisions/0008-summarize.py TABLES SITES

SITES is the run's results/processed_balesdent_2018.csv (each record's labelling duration and observed new carbon).

Reads TABLES/<row>.csv and .json (notebooks/experimental/left_alone_count.py) and writes TABLES/summary.json: per row
the inputs, those with two or more exact widths, the saved fits that took a narrower width, and what fixing would move;
for the turnover sensitivity the move of every plotted new-carbon fraction and of each Figure S4 panel's KGE and RMSE
if the run's exact power-law fit replaced the simplex fit; for the jump, the approximate fits beside an exact width and
the label flips, and how far each fit's plotted new-carbon fraction moves from its saved width to its nearest exact
width under the model's exact Fm (and each model's central KGE and RMSE with it). Light: it runs on the Mac.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from permetrics.regression import RegressionMetric
from sklearn.metrics import root_mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notebooks.experimental.left_alone_count import (loguniform_k_min, powerlaw_at,  # noqa: E402
                                                      weibull_at)
from soil_diskin.continuum_models import LogUniformDisKin, PowerLawDisKin, WeibullDisKin  # noqa: E402

ROWS = ['loguniform', 'sensitivity', 'jump', 'genlognormal', 'gig', 'fixed_tmin', 'exp_loguniform', 'hockey',
        'shared_alpha']


def scores(frame, column):
    """figS4.py's panel scores: KGE and RMSE over the records with a prediction and an observation."""
    pair = frame[[column, 'total_fnew']].dropna()
    if len(pair) < 2:  # a smoke run's few records
        return dict(n=len(pair), KGE=float('nan'), RMSE=float('nan'))
    kge = RegressionMetric(y_true=pair.total_fnew.to_numpy(), y_pred=pair[column].to_numpy()).kling_gupta_efficiency()
    return dict(n=len(pair), KGE=float(kge), RMSE=float(root_mean_squared_error(pair.total_fnew, pair[column])))


def sensitivity(frame):
    out = dict(inputs=len(frame), reproduced=int(frame.reproduced.sum()),
               max_abs_reproduced_difference=float(frame.reproduced_difference.abs().max()))
    frame = frame.assign(move=frame.exact_fnew - frame.saved_fnew, abs_fm=frame.simplex_fm_error.abs())
    out['simplex_fm_error'] = dict(median=float(frame.abs_fm.median()), max=float(frame.abs_fm.max()),
                                   above_1e_3=int((frame.abs_fm > 1e-3).sum()),
                                   above_1e_4=int((frame.abs_fm > 1e-4).sum()))
    out['exact_status'] = frame.exact_status.value_counts().to_dict()
    out['fnew_move'] = dict(median=float(frame.move.abs().median()), max=float(frame.move.abs().max()),
                            above_0_01=int((frame.move.abs() > .01).sum()),
                            above_0_001=int((frame.move.abs() > .001).sum()))
    largest = frame.loc[frame.move.abs().idxmax()]
    out['largest_move'] = {k: (v.item() if hasattr(v, 'item') else v) for k, v in largest[
        ['site_id', 'scenario', 'ratio', 'turnover', 'fm', 'saved_fnew', 'exact_fnew', 'move', 'simplex_fm_error',
         'exact_status']].items()}
    panels = []
    central = frame[frame.scenario.eq('central')]
    for ratio, panel in central.groupby('ratio'):
        before, after = scores(panel, 'saved_fnew'), scores(panel, 'exact_fnew')
        panels.append(dict(ratio=round(ratio, 2), n=before['n'], KGE_saved=before['KGE'], KGE_exact=after['KGE'],
                           RMSE_saved=before['RMSE'], RMSE_exact=after['RMSE'],
                           max_abs_fnew_move=float(panel.move.abs().max())))
    out['figure_s4_panels'] = panels
    # What each loose fit is in Figure S4: a central scenario is a plotted marker, a q05 or q95 one an error-bar end
    # (figS4.py draws the q05 and q95 predictions as the error bars of the SoilGrids-backfilled records).
    kind = frame.scenario.map({'central': 'central marker', 'q05': 'error-bar end', 'q95': 'error-bar end'})
    loose = frame.abs_fm > 1e-3
    moved = frame.move.abs() > .01
    out['loose_by_kind'] = kind[loose].value_counts().to_dict()
    out['moved_0_01_by_kind'] = kind[moved].value_counts().to_dict()
    out['largest_move']['kind'] = kind[frame.move.abs().idxmax()]
    if 'simplex_success' in frame:
        def status(part):
            return dict(fits=len(part), converged=int(part.simplex_success.astype(bool).sum()),
                        nfev=part.simplex_nfev.value_counts().sort_index().to_dict(),
                        messages=part.simplex_message.value_counts().to_dict(), refit=int(part.simplex_refit.sum()))
        out['simplex_status'] = dict(loose=status(frame[loose]), rest=status(frame[~loose]))
        out['loose_fits'] = [{k: (v.item() if hasattr(v, 'item') else v) for k, v in row.items()} for _, row in frame[
            loose].assign(kind=kind[loose])[['site_id', 'scenario', 'kind', 'ratio', 'turnover', 'simplex_fm_error',
                                             'saved_fnew', 'exact_fnew', 'move', 'exact_status', 'simplex_success',
                                             'simplex_nfev', 'simplex_objective']].iterrows()]
    return out


def to_root(frame, sites):
    """Each power-law, Weibull and log-uniform fit's new-carbon fraction at its saved parameters and at its nearest
    exact width under the model's exact Fm (the same turnover)."""
    rows = []
    for _, fit in frame[frame.model.isin(['powerlaw', 'weibull', 'loguniform']) & frame.nearest.notna()].iterrows():
        duration = float(sites.Duration_labeling[int(fit.row)])
        if fit.model == 'powerlaw':
            saved, root = PowerLawDisKin(fit.saved_t_min, fit.saved_t_max), powerlaw_at(fit.turnover, fit.nearest)
        elif fit.model == 'weibull':
            saved, root = WeibullDisKin(fit.saved_k, fit.saved_alpha), weibull_at(fit.turnover, fit.nearest)
        else:
            saved = LogUniformDisKin(fit.saved_k_min, fit.saved_log_width)
            root = LogUniformDisKin(loguniform_k_min(fit.turnover, fit.nearest), fit.nearest)
        rows.append(dict(model=fit.model, row=int(fit.row), site_id=fit.site_id, scenario=fit.scenario,
                         total_fnew=sites.total_fnew[int(fit.row)], saved_fnew=float(saved.cdfA(duration)),
                         root_fnew=float(root.cdfA(duration)), width_move=fit.nearest - fit.width))
    moved = pd.DataFrame(rows)
    moved['move'] = moved.root_fnew - moved.saved_fnew
    return moved


def residuals(scanned):
    """Every crossing's residual: |the pipeline's Fm - target| at the nearer of its two bisected widths."""
    return [float(x) for text in scanned.scan_crossing_residuals.fillna('') for x in str(text).split()]


def jump(frame, sites):
    out = {}
    moved = to_root(frame, sites)
    for model in ['powerlaw', 'weibull', 'loguniform']:
        part = frame[frame.model.eq(model)]
        approximate = part[part.saved_status.eq('approximate_fit')]
        calibrated = part[part.saved_status.eq('calibrated')]
        stalled = approximate[approximate.n_roots.gt(0)]
        out[model] = dict(
            fits=len(part), approximate=len(approximate), approximate_with_exact_width=len(stalled),
            two_or_more=int(part.n_roots.gt(1).sum()), took_narrower=int(part.took_narrower.eq(True).sum()),
            calibrated_but_smooth_error_above_1e_6=int(calibrated.smooth_fm_error.abs().gt(1e-6).sum()),
            max_abs_saved_minus_smooth=float((part.saved_fm_error - part.smooth_fm_error).abs().max()),
            max_abs_smooth_error_of_calibrated=float(calibrated.smooth_fm_error.abs().max()),
            median_abs_smooth_error_of_calibrated=float(calibrated.smooth_fm_error.abs().median()),
            fnew_move_to_exact_width=dict(
                fits=int(moved.model.eq(model).sum()),
                median=float(moved[moved.model.eq(model)].move.abs().median()),
                max=float(moved[moved.model.eq(model)].move.abs().max()),
                above_0_001=int(moved[moved.model.eq(model)].move.abs().gt(1e-3).sum()),
                central_scores=central_scores(moved[moved.model.eq(model) & moved.scenario.eq('central')])),
            stalled=[{k: (v.item() if hasattr(v, 'item') else v) for k, v in row.items() if pd.notna(v)}
                     for _, row in stalled[[c for c in ['site_id', 'row', 'scenario', 'turnover', 'fm', 'width',
                                                        'nearest_root', 'saved_fm_error', 'smooth_fm_error',
                                                        'scan_min_abs_error', 'scan_meets_tol', 'scan_crossings',
                                                        'scan_crossing_step', 'scan_largest_step', 'scan_step']
                                           if c in stalled]].iterrows()])
        if 'scan_exact_crossings' in part:
            scanned = part[part.scan_crossings.notna()]
            out[model]['scan'] = dict(
                fits=len(scanned), smooth_roots_in_window=int(scanned.scan_smooth_roots.sum()),
                crossings=int(scanned.scan_crossings.sum()),
                exact_crossings=int(scanned.scan_exact_crossings.sum()),
                jump_crossings=int(scanned.scan_jump_crossings.sum()),
                fits_with_crossings=scanned.scan_crossings.value_counts().sort_index().to_dict(),
                fits_with_more_crossings_than_smooth_roots=int(
                    (scanned.scan_crossings > scanned.scan_smooth_roots).sum()),
                fits_with_no_exact_crossing=int(scanned.scan_exact_crossings.eq(0).sum()),
                calibrated_with_no_exact_crossing=[{k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()}
                                                   for _, r in scanned[scanned.scan_exact_crossings.eq(0)
                                                                       & scanned.saved_status.eq('calibrated')][
                                                       ['site_id', 'scenario', 'scan_crossings',
                                                        'scan_crossing_residuals', 'saved_fm_error']].iterrows()],
                largest_residual_of_an_exact_crossing=max(
                    (x for x in residuals(scanned) if x <= 1e-6), default=float('nan')),
                smallest_residual_of_a_jump_crossing=min(
                    (x for x in residuals(scanned) if x > 1e-6), default=float('nan')),
                largest_jump_at_a_crossing=float(scanned.scan_crossing_step.max()),
                largest_step_in_a_window=float(scanned.scan_largest_step.max()))
    labelled = frame[frame.model.isin(['general', 'soft'])]
    flips = labelled[labelled.label_flips.eq(True)]
    out['labels'] = dict(fits=len(labelled), flips=len(flips),
                         max_abs_saved_minus_smooth=float((labelled.saved_fm_error
                                                           - labelled.smooth_fm_error).abs().max()),
                         flipped=[{k: (v.item() if hasattr(v, 'item') else v) for k, v in row.items()}
                                  for _, row in flips[['model', 'table', 'row', 'scenario', 'alpha', 'saved_status',
                                                       'smooth_status', 'saved_fm_error',
                                                       'smooth_fm_error']].iterrows()])
    return out


def central_scores(moved):
    before, after = scores(moved, 'saved_fnew'), scores(moved, 'root_fnew')
    return dict(n=before['n'], KGE_saved=before['KGE'], KGE_exact_width=after['KGE'], RMSE_saved=before['RMSE'],
                RMSE_exact_width=after['RMSE'])


def narrower(name, frame):
    """The saved fits that took a narrower width, with the broadest root."""
    if 'took_narrower' not in frame:
        return []
    rows = frame[frame.took_narrower.eq(True)]
    keep = [c for c in rows.columns if c in ('site_id', 'row', 'site_row', 'saved_row', 'scenario', 'beta', 'alpha',
                                             'ratio', 't_min', 'turnover', 'fm', 'roots', 'nearest', 'broadest')]
    return [{k: (v.item() if hasattr(v, 'item') else v) for k, v in row.items()} for _, row in rows[keep].iterrows()]


def main(folder, sites):
    folder = Path(folder)
    sites = pd.read_csv(sites)
    summary = {}
    for name in ROWS:
        counts = json.loads((folder / f'{name}.json').read_text())
        frame = pd.read_csv(folder / f'{name}.csv', low_memory=False)
        entry = dict(counts=counts, narrower=narrower(name, frame))
        if name == 'sensitivity':
            entry |= sensitivity(frame)
        if name == 'jump':
            entry |= jump(frame, sites)
        if name in ('loguniform', 'exp_loguniform', 'gig', 'genlognormal', 'fixed_tmin'):
            entry['saved_without_root'] = int(frame.n_roots.eq(0).sum())
        summary[name] = entry
    (folder / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    for name, entry in summary.items():
        print(name, json.dumps(entry['counts'], default=str)[:300])


if __name__ == '__main__':
    main(*sys.argv[1:3])
