"""Figure X: soft- vs. hard-cutoff power-law models across fixed alpha values.

Panel A: KGE of f_new predictions against alpha.

The shaded bands are the 95% interval of KGE over bootstrap subsamples of 90%
of sites (as in 05_evaluate_model_predictions.py), using the same subsamples for every model and
alpha. The hard-cutoff model at alpha = 1 is PowerLawDisKin, so that point comes
from the 03a calibration. Open markers flag alpha values where some sites could
not be fit to turnover and radiocarbon (calibration_status not 'calibrated').

Panels B and C: decay-rate distributions p(k), whose Laplace transforms are the
survival functions s(t), at one site (PDF_SITE_ID) for both cutoffs at alpha = 0.4
and 0.8, with the lognormal model calibrated at that site. With k_min = 1/t_max
and k_max = 1/t_min:
  * soft cutoff: generalized inverse Gaussian, p(k) ~ k^(alpha-1) exp(-k/k_max - k_min/k)
  * hard cutoff: s(t) = exp(-k_min t) (1 + k_max t)^(-alpha) is the transform of a
    Gamma(alpha, scale = k_max) distribution shifted to start at k_min; it has a
    sharp edge at k_min (diverging there for alpha < 1)
  * lognormal: ln k ~ N(mu, sigma)
Rates are on a log axis, so the density per unit log rate, k * p(k), is plotted;
equal areas under the curves then hold equal probability.

Two more figures have the same panels, with panel A showing the mean squared
relative error, MSRE = mean(((f_new,pred - f_new,obs) / f_new,obs)^2)
(figX_msre.png), or the root mean squared error,
RMSE = sqrt(mean((f_new,pred - f_new,obs)^2)) (figX_rmse.png). The script also
prints the bootstrap mean of each metric for each model family and alpha. In all
figures, the dashed line is the calibrated lognormal model,
which has no alpha, and diamonds mark the separately calibrated hard-cutoff
fits at alpha = e^-gamma and e^-gamma/2 (03c's two named runs).

A fourth figure (figX_fnew.png) plots observed vs. predicted F_new, as in
Fig. 3, for the lognormal, the power law with alpha = 1, and the hard- and
soft-cutoff power laws at the alphas with the lowest bootstrap-mean RMSE.

A fifth figure (figX_fnew_permuted.png) plots observed vs. predicted F_new for
the Balesdent layers (lognormal, as in Fig. 3B): A, the real fits; B-D, fits to
the profile-swap nulls of 02d_permute_layer_profiles.py, with whole profiles of
turnover (B), radiocarbon (C) or both, with independent donors (D), swapped
between profiles. Each null panel shows one replicate (NULL_REPLICATE) and notes
the range of RMSE and KGE over all replicates. Error bars (SoilGrids-backfilled
stocks) appear in A only, since the nulls fit central turnover only.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from permetrics.regression import RegressionMetric
from scipy.stats import gamma, geninvgauss, lognorm

import viz
from soil_diskin.constants import GAMMA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # For notebooks.fig3.
from notebooks.fig3 import plot_panel

N_ITERATIONS = 1000
SEED = 42
PDF_SITE_ID = 'N100'  # by site_id (step 01's stable record id), not by row
PDF_ALPHAS = (0.4, 0.8)
PDF_RATES = np.geomspace(1e-5, 1e4, 2000)


def kge(observed, predicted):
    valid = np.isfinite(observed) & np.isfinite(predicted)
    return RegressionMetric(y_true=observed[valid], y_pred=predicted[valid]).kling_gupta_efficiency()


def msre(observed, predicted):
    """Mean squared relative error; observed f_new is strictly positive."""
    valid = np.isfinite(observed) & np.isfinite(predicted)
    return np.mean(((predicted[valid] - observed[valid]) / observed[valid]) ** 2)


def rmse(observed, predicted):
    valid = np.isfinite(observed) & np.isfinite(predicted)
    return np.sqrt(np.mean((predicted[valid] - observed[valid]) ** 2))


def load_sweep(predictions_path, calibration_path):
    """Return {alpha: (predicted f_new in site order, all sites fit)} for a long-format sweep."""
    predictions = pd.read_csv(predictions_path)
    calibration = pd.read_csv(calibration_path)
    all_fit = (calibration['calibration_status'] == 'calibrated').groupby(calibration['alpha']).all()
    return {alpha: (preds.sort_values('site_index')['predicted_fnew'].to_numpy(), all_fit[alpha])
            for alpha, preds in predictions.groupby('alpha')}


sites = pd.read_csv('results/processed_balesdent_2018.csv')
PDF_SITE = int(np.flatnonzero(sites['site_id'].eq(PDF_SITE_ID))[0])  # its row in every bulk table
observed = sites['total_fnew'].to_numpy()

soft = load_sweep('results/04_model_predictions/soft_cutoff_power_law_model_predictions_alpha_sweep.csv',
                  'results/03_calibrate_models/soft_cutoff_powerlaw_model_alpha_sweep.csv')
hard = load_sweep('results/04_model_predictions/general_power_law_model_predictions_alpha_sweep.csv',
                  'results/03_calibrate_models/general_powerlaw_model_alpha_sweep.csv')
alpha_one = pd.read_csv('results/03_calibrate_models/powerlaw_model_optimization_results.csv')
hard[1.0] = (pd.read_csv('results/04_model_predictions/power_law_model_predictions.csv')['predicted_fnew'].to_numpy(),
             (alpha_one['calibration_status'] == 'calibrated').all())

# 03c's two named hard-cutoff fits, calibrated separately from the sweep.
NAMED_HARD = [(np.exp(-GAMMA), 'general_power_law_model_predictions.csv'),
              (np.exp(-GAMMA) / 2, 'general_power_law_model_predictions_alpha_half.csv')]
named_hard_predicted = [pd.read_csv(f'results/04_model_predictions/{fname}')['predicted_fnew'].to_numpy()
                        for _, fname in NAMED_HARD]

lognormal_predicted = pd.read_csv('results/04_model_predictions/lognormal_model_predictions.csv')['predicted_fnew'].to_numpy()

rng = np.random.default_rng(SEED)
samples = rng.choice(len(sites), size=(N_ITERATIONS, int(0.9 * len(sites))), replace=True)


def metric_curve(sweep, metric):
    """Full-sample metric, bootstrap mean and 95% interval for each alpha in a sweep."""
    rows = []
    for alpha in sorted(sweep):
        predicted, all_fit = sweep[alpha]
        boot = [metric(observed[s], predicted[s]) for s in samples]
        rows.append({'alpha': alpha, 'value': metric(observed, predicted), 'mean': np.mean(boot),
                     'lo': np.percentile(boot, 2.5), 'hi': np.percentile(boot, 97.5), 'all_fit': all_fit})
    return pd.DataFrame(rows)


FAMILIES = [('soft cutoff', soft, 'dark_blue', 'light_blue'),
            ('hard cutoff', hard, 'red', 'light_red')]
METRICS = {'KGE': kge, 'MSRE': msre, 'RMSE': rmse}
curves = {(metric_name, label): metric_curve(sweep, metric)
          for metric_name, metric in METRICS.items() for label, sweep, _, _ in FAMILIES}

summary = pd.concat({key: curve.set_index('alpha')['mean'] for key, curve in curves.items()}, axis=1)
summary.columns.names = ['metric', 'model']
print(f'Bootstrap mean over {N_ITERATIONS} subsamples of 90% of sites '
      '(alpha = 0.2: not all sites fit for either model):')
print(summary.to_string(float_format='{:.3f}'.format))
lognormal_metrics = {name: metric(observed, lognormal_predicted) for name, metric in METRICS.items()}
lognormal_means = {name: np.mean([metric(observed[s], lognormal_predicted[s]) for s in samples])
                   for name, metric in METRICS.items()}
print('lognormal: ' + ', '.join(f'{name} = {value:.3f}' for name, value in lognormal_means.items()))
# The F_new panels use the alphas with the lowest bootstrap-mean RMSE. RMSE is used
# rather than KGE because it directly measures the error of the predicted F_new.
BEST_HARD_ALPHA = summary[('RMSE', 'hard cutoff')].idxmin()
BEST_SOFT_ALPHA = summary[('RMSE', 'soft cutoff')].idxmin()
print(f'lowest bootstrap-mean RMSE: hard cutoff alpha = {BEST_HARD_ALPHA}, soft cutoff alpha = {BEST_SOFT_ALPHA}')
named_hard_metrics = [{name: metric(observed, predicted) for name, metric in METRICS.items()}
                      for predicted in named_hard_predicted]
for (alpha, _), predicted in zip(NAMED_HARD, named_hard_predicted):
    means = {name: np.mean([metric(observed[s], predicted[s]) for s in samples]) for name, metric in METRICS.items()}
    print(f'hard cutoff, alpha = {alpha:.3f}: ' + ', '.join(f'{name} = {value:.3f}' for name, value in means.items()))


def plot_metric_curves(ax, metric_name):
    """Metric vs. alpha for both families: full-sample points, bootstrap 95% bands."""
    for label, _, color, band in FAMILIES:
        curve = curves[(metric_name, label)]
        ax.fill_between(curve['alpha'], curve['lo'], curve['hi'], color=pal[band], alpha=0.4, lw=0)
        ax.plot(curve['alpha'], curve['value'], '-', color=pal[color], lw=1, label=label)
        for all_fit, face in [(True, pal[color]), (False, 'white')]:
            points = curve[curve['all_fit'] == all_fit]
            ax.plot(points['alpha'], points['value'], 'o', color=face, mec=pal[color], mew=0.8, markersize=4)
    ax.axhline(lognormal_metrics[metric_name], color=pal['dark_grey'], ls='--', lw=1, label='lognormal')
    ax.plot([alpha for alpha, _ in NAMED_HARD], [metrics[metric_name] for metrics in named_hard_metrics],
            'D', color='white', mec=pal['red'], mew=0.8, markersize=5, ls='none',
            label='hard cutoff, $\\alpha = e^{-\\gamma}, e^{-\\gamma}/2$')
    ax.set_xlabel('power-law exponent $\\alpha$')
    ax.set_xlim(0.15, 1.05)

def fitted_params(calibration_path, alpha):
    """Fitted (t_min, t_max) for PDF_SITE at one alpha of a long-format sweep."""
    sweep = pd.read_csv(calibration_path)
    row = sweep[np.isclose(sweep['alpha'], alpha) & (sweep['site_index'] == PDF_SITE)].iloc[0]
    return row['t_min'], row['t_max']


def soft_cutoff_rates(t_min, t_max, alpha):
    return geninvgauss(alpha, 2 * np.sqrt(t_min / t_max), scale=1 / np.sqrt(t_min * t_max))


def hard_cutoff_rates(t_min, t_max, alpha):
    return gamma(alpha, loc=1 / t_max, scale=1 / t_min)


lognormal_fit = pd.read_csv('results/03_calibrate_models/lognormal_model_optimization_results.csv').iloc[PDF_SITE]
lognormal = lognorm(s=lognormal_fit['sigma'], scale=np.exp(lognormal_fit['mu']))

plt.style.use('notebooks/style.mpl')
pal = viz.color_palette()


def plot_rate_panels(axs):
    """Panels B and C: k * p(k) at PDF_SITE for both cutoffs and the lognormal."""
    for key, alpha in zip('BC', PDF_ALPHAS):
        ax = axs[key]
        hard_params = fitted_params('results/03_calibrate_models/general_powerlaw_model_alpha_sweep.csv', alpha)
        hard_k_min = 1 / hard_params[1]
        rate_models = [
            ('soft cutoff', soft_cutoff_rates(*fitted_params(
                'results/03_calibrate_models/soft_cutoff_powerlaw_model_alpha_sweep.csv', alpha), alpha),
             PDF_RATES, 'dark_blue', '-'),
            # Resolve the edge at k_min, where the density diverges for alpha < 1.
            ('hard cutoff', hard_cutoff_rates(*hard_params, alpha),
             np.union1d(PDF_RATES, hard_k_min * (1 + np.geomspace(1e-6, 1, 200))), 'red', '-'),
            ('lognormal', lognormal, PDF_RATES, 'dark_grey', '--'),
        ]
        for label, dist, k, color, ls in rate_models:
            ax.plot(k, np.exp(np.log(k) + dist.logpdf(k)), ls, color=pal[color], lw=1, label=label)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(1e-4, 3)
        ax.set_xlabel('decay rate $k$ (yr$^{-1}$)')
        ax.set_ylabel('$k \\cdot p(k)$')
        ax.set_title(f'$\\alpha = {alpha}$, site {PDF_SITE_ID}')
    axs['C'].legend(loc='upper right', frameon=False, fontsize=6)


# One figure per metric: (metric, panel A y-label, legend location, output path).
FIGURES = [
    ('KGE', 'KGE (predicted vs. observed F$_{new}$)', 'lower right', 'figures/figX.png'),
    ('MSRE', r'$\langle ((F_{\mathrm{new}}^{\mathrm{pred}} - F_{\mathrm{new}}^{\mathrm{obs}}) \, / \, F_{\mathrm{new}}^{\mathrm{obs}})^2 \rangle$',
     'upper center', 'figures/figX_msre.png'),
    ('RMSE', r'$\sqrt{\langle (F_{\mathrm{new}}^{\mathrm{pred}} - F_{\mathrm{new}}^{\mathrm{obs}})^2 \rangle}$',
     'lower left', 'figures/figX_rmse.png'),
]
for metric_name, ylabel, legend_loc, output in FIGURES:
    fig, axs = plt.subplot_mosaic([['A', 'B', 'C']], figsize=(7.24, 2.2), dpi=300, constrained_layout=True)
    ax = axs['A']
    plot_metric_curves(ax, metric_name)
    if metric_name != 'KGE':
        ax.set_ylim(bottom=0)
    ax.legend(loc=legend_loc, frameon=False, fontsize=6)
    ax.set_ylabel(ylabel)
    plot_rate_panels(axs)
    for key in 'ABC':
        axs[key].text(-0.25, 1.08, key, transform=axs[key].transAxes, fontsize=7, va='top', ha='left')
    fig.savefig(output, dpi=300, bbox_inches='tight')


#%% Fourth figure: observed vs. predicted F_new for the lognormal and power laws
def sweep_predictions(path, alpha):
    """One alpha of a long-format prediction sweep, in site order."""
    sweep = pd.read_csv(path)
    return sweep[np.isclose(sweep.alpha, alpha)].sort_values('site_index').reset_index(drop=True)


PREDICTION_DIR = 'results/04_model_predictions'
FNEW_PANELS = [
    ('lognormal', pd.read_csv(f'{PREDICTION_DIR}/lognormal_model_predictions.csv'), 'dark_grey'),
    ('power law ($\\alpha = 1$)', pd.read_csv(f'{PREDICTION_DIR}/power_law_model_predictions.csv'), 'light_red'),
    (f'hard cutoff ($\\alpha = {BEST_HARD_ALPHA}$)',
     sweep_predictions(f'{PREDICTION_DIR}/general_power_law_model_predictions_alpha_sweep.csv', BEST_HARD_ALPHA), 'red'),
    (f'soft cutoff ($\\alpha = {BEST_SOFT_ALPHA}$)',
     sweep_predictions(f'{PREDICTION_DIR}/soft_cutoff_power_law_model_predictions_alpha_sweep.csv', BEST_SOFT_ALPHA),
     'dark_blue'),
]
fig, axs = plt.subplots(1, 4, figsize=(7.24, 2.2), dpi=300, sharex=True, sharey=True, constrained_layout=True)
for ax, key, (title, predictions, color) in zip(axs, 'ABCD', FNEW_PANELS):
    metrics = plot_panel(ax, predictions, 'total_fnew', 'C_data_source', title, pal[color], fontsize=5)
    ax.text(-0.15, 1.08, key, transform=ax.transAxes, fontsize=7, va='top', ha='left')
    print(f'{title}: N = {metrics["N"]}, RMSE = {metrics["RMSE"]:.3f}, KGE = {metrics["KGE"]:.3f}')
axs[0].set_ylabel(r'predicted F$_{new}$')
fig.savefig('figures/figX_fnew.png', dpi=300, bbox_inches='tight')


#%% Fifth figure: observed vs. predicted layer F_new for the real data and the profile-swap nulls
LAYER_DIR = f'{PREDICTION_DIR}/depth_resolved'
NULL_REPLICATE = 0
LAYER_PANELS = [
    ('observed turnover and fm', '', 'dark_grey'),
    ('shuffled turnover', '_permuted_turnover', 'light_blue'),
    ('shuffled fm', '_permuted_fm', 'light_red'),
    ('shuffled turnover and fm', '_permuted_turnover_fm', 'blue'),
]
fig, axs = plt.subplots(1, 4, figsize=(7.24, 2.2), dpi=300, sharex=True, sharey=True, constrained_layout=True)
for ax, key, (title, suffix, color) in zip(axs, 'ABCD', LAYER_PANELS):
    predictions = pd.read_csv(f'{LAYER_DIR}/lognormal_model_predictions{suffix}.csv', low_memory=False)
    if suffix:
        # The nulls fit central turnover only, so there are no stock scenarios to draw error bars from.
        predictions = predictions.reindex(columns=[*predictions.columns, 'predicted_fnew_05', 'predicted_fnew_95'])
        replicates = {replicate: (rmse(group.fnew_obs.to_numpy(), group.predicted_fnew.to_numpy()),
                                  kge(group.fnew_obs.to_numpy(), group.predicted_fnew.to_numpy()))
                      for replicate, group in predictions.groupby('replicate')}
        predictions = predictions[predictions.replicate == NULL_REPLICATE]
        (rmse_lo, kge_lo), (rmse_hi, kge_hi) = np.min(list(replicates.values()), axis=0), np.max(list(replicates.values()), axis=0)
        ax.text(.97, .03, f'{len(replicates)} replicates:\nRMSE {rmse_lo:.3f}–{rmse_hi:.3f}\nKGE {kge_lo:.3f}–{kge_hi:.3f}',
                transform=ax.transAxes, fontsize=5, va='bottom', ha='right', zorder=5,
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='none', alpha=.85))
        title = f'{title}\n(replicate {NULL_REPLICATE})'
    metrics = plot_panel(ax, predictions, 'fnew_obs', 'stock_source', title, pal[color], fontsize=5)
    ax.text(-0.15, 1.08, key, transform=ax.transAxes, fontsize=7, va='top', ha='left')
    print(f'layers, {title.splitlines()[0]}: N = {metrics["N"]}, RMSE = {metrics["RMSE"]:.3f}, KGE = {metrics["KGE"]:.3f}')
axs[0].set_ylabel(r'predicted layer F$_{new}$')
fig.savefig('figures/figX_fnew_permuted.png', dpi=300, bbox_inches='tight')
