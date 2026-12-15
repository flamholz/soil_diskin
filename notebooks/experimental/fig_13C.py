#check if you are in src directory, if so go up one level
import os
if os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')
# %%
import numpy as np
import matplotlib.pyplot as plt

from soil_diskin.continuum_models import PowerLawDisKin
from scipy.interpolate import interp1d
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from notebooks import viz  # noqa: E402
colors = viz.color_palette()

# use the style file
plt.style.use('notebooks/style.mpl')

# %% Load the results of the t_min, t_max scan
data = np.load('results/fig2_calcs.npz')
t_min_values = data['t_min_values']
t_max_values = data['t_max_values']
T_matrix = data['T_matrix']
R_14C_matrix = data['R_14C_matrix']

t_max_grid, t_min_grid = np.meshgrid(
    t_max_values, t_min_values, indexing='ij')

# %% For a few target T and R_14C values, find the model
# parameters that best reproduce those values.

target_Ts = [3, 500, 50]
target_R_14Cs = [1., 0.58, 1.78]
calibrated_Ts = []
calibrated_R_14Cs = []
calibrated_models = []

for target_T, target_R_14C in zip(target_Ts, target_R_14Cs):
    # find positions where T = target_T and R_14C = target_R_14C
    T_positions = np.argwhere(np.isclose(T_matrix, target_T, rtol=0.1))
    R_14C_positions = np.argwhere(np.isclose(R_14C_matrix, target_R_14C, rtol=0.1))

    pct_diffs_T = 100 * (T_matrix - target_T) / target_T
    pct_diffs_R_14C = 100 * (R_14C_matrix - target_R_14C) / target_R_14C
    loss_mat = (pct_diffs_T**2 + pct_diffs_R_14C**2)
    min_idx = np.unravel_index(np.argmin(loss_mat), loss_mat.shape)

    print(f'For target T={target_T}, R_14C={target_R_14C}:')
    print(f'Calibrated parameters: t_min = {t_min_values[min_idx[0]]}, t_max = {t_max_values[min_idx[1]]}')
    print(f'With Turnover Time = {T_matrix[min_idx]}, R_14C = {R_14C_matrix[min_idx]}')
    print(f'Percent differences: dT/T = {pct_diffs_T[min_idx]}, dR_14C/R_14C = {pct_diffs_R_14C[min_idx]}')
    print('')

    calibrated_Ts.append(T_matrix[min_idx])
    calibrated_R_14Cs.append(R_14C_matrix[min_idx])
    calibrated_model = PowerLawDisKin(
        t_min=t_min_values[min_idx[0]],
        t_max=t_max_values[min_idx[1]])
    calibrated_models.append(calibrated_model)


calibrated_colors = ['#951b52ff', '#016f15ff', '#f07828ff']
sampling_times = [1000, 100, 10]
# %% Plot figure 2, which diagrams the calibration procedure
fig, ax = plt.subplots(figsize=(3, 2), dpi=300)

plt.xscale('log')
plt.xlim(1e-1, 100000)
# plot the CDF of the age distributions for the calibrated points
for idx, (my_model, color) in enumerate(zip(calibrated_models, calibrated_colors)):
    # ages = np.arange(2000)
    ages = np.logspace(-3, np.log10(100000), 200)
    age_dist_cdf = my_model.cdfA(ages)
    plt.plot(ages, age_dist_cdf, color=color, lw=2)

    interp_line = interp1d(ages, age_dist_cdf, bounds_error=False, fill_value=(0, 1))
    fnew_at_sampling_time = float(interp_line(sampling_times[idx]))
    plt.axvline(x=sampling_times[idx], ymin=0, ymax=fnew_at_sampling_time,
                color='grey', linestyle='--', lw=1, zorder=-1)
    xlims = plt.gca().get_xlim()
    xmax = (np.log10(sampling_times[idx]) - np.log10(xlims[0]))/np.log10(xlims[1]/xlims[0])
    
    plt.axhline(y=fnew_at_sampling_time, xmin=0, xmax=xmax,
              color='grey', linestyle='--', lw=1, zorder=-1)
    
    plt.scatter([1e-1], [fnew_at_sampling_time], color=calibrated_colors[idx], 
            edgecolor='k', marker='o', s=15, lw=1,
            zorder=10, clip_on=False)

ax.set(ylim=(0, 1.01))
# remove top and right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.xlabel('age $\\tau$ (years)\ni.e., time since transition')
plt.ylabel('cummulative fraction\nof new SOC ($F_{new}$)')

plt.savefig('figures/experimental/fig_13C.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/experimental/fig_13C.svg', dpi=300, bbox_inches='tight')

# %%
