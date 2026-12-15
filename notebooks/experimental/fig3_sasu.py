#%%
"""
fig3_sasu.py

Experimental re-make of fig3 (predicted vs observed F_new over the 99 Balesdent
sites) in which the CLM4.5 panel uses the SASU-normalized predictions from
notebooks/experimental/04_CLM45_model_predictions_sasu.py instead of the
tracer-end normalization used in results/04_model_predictions/CLM45_fnew.csv.

Panel layout follows notebooks/fig3_with_src_models.py:
    A-C  continuum models (power law, lognormal, gamma)
    D-E  ESMs (CLM4.5 -- now SASU-normalized -- and JSBACH)
    F-H  reduced-complexity models (14C corrected)
    I-K  process models (CASA-CNP, MIMICS, CORPSE)
    L    NEW: CLM4.5 original vs SASU normalization, to show the shift directly

Also writes a standalone two-panel figure isolating the CLM4.5 change.

Run from the repo root:
    python notebooks/experimental/fig3_sasu.py
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from permetrics.regression import RegressionMetric
from sklearn.metrics import root_mean_squared_error

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "notebooks"))  # for the local `viz` module
import viz  # noqa: E402

all_sites = pd.read_csv("results/processed_balesdent_2018.csv")
plt.style.use("notebooks/style.mpl")
pal = viz.color_palette()

P = "results/04_model_predictions"
E = "results/experimental"

powerlaw = pd.read_csv(f"{P}/power_law_model_predictions.csv")
lognormal = pd.read_csv(f"{P}/lognormal_model_predictions.csv")
gamma = pd.read_csv(f"{P}/gamma_model_predictions.csv")
JSBACH = pd.read_csv(f"{P}/JSBACH_fnew.csv", header=None, names=["prediction"])
RCM = pd.read_csv(f"{P}/RCM.csv")
CASACNP = pd.read_csv(f"{P}/CASACNP.csv", header=None, names=["prediction"])
MIMICS = pd.read_csv(f"{P}/MIMICS.csv", header=None, names=["prediction"])
CORPSE = pd.read_csv(f"{P}/CORPSE.csv", header=None, names=["prediction"])

# CLM4.5: original (tracer-end normalization) and new (SASU steady state)
CLM45_orig = pd.read_csv(f"{P}/CLM45_fnew.csv", header=None, names=["prediction"])
CLM45_sasu = pd.read_csv(f"{E}/CLM45_sasu_fnew.csv", header=None, names=["prediction"])

SRC_COLORS = ["#C44E52", "#DD8452", "#8C6BB1"]


def skill(observed, predicted):
    """KGE and RMSE over the sites where both values are present."""
    m = ~pd.isna(observed) & ~pd.isna(predicted)
    kge = RegressionMetric(y_true=observed[m], y_pred=predicted[m]).kling_gupta_efficiency()
    rmse = root_mean_squared_error(observed[m], predicted[m])
    return kge, rmse


def plot_model_predictions(ax, predictions, model_name, color, pred_err=None):
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="y=x", zorder=-10, lw=1)
    if pred_err is not None:
        ax.errorbar(all_sites["total_fnew"], predictions, yerr=pred_err, fmt="o",
                    color=color, ecolor="k", elinewidth=0.5, capsize=2, mec="k",
                    mew=0.5, markersize=5, alpha=0.9)
    else:
        ax.scatter(all_sites["total_fnew"], predictions, color=color,
                   edgecolor="k", lw=0.5, s=20, alpha=0.9)
    kge, rmse = skill(all_sites["total_fnew"].values, predictions.values)
    props = dict(boxstyle="round", facecolor=pal["light_yellow"],
                 edgecolor=pal["dark_grey"], alpha=0.8)
    ax.text(0.05, 0.95, f"KGE = {kge:.2f}\nRMSE = {rmse:.2f}", transform=ax.transAxes,
            fontsize=6, verticalalignment="top", bbox=props)
    ax.set_title(model_name)
    ax.set_xticks(np.arange(0, 1.1, 0.5))
    ax.set_yticks(np.arange(0, 1.1, 0.5))


def err_of(df):
    return (df[["predicted_fnew_05", "predicted_fnew_95"]]
            .sub(df["predicted_fnew"], axis=0).abs().fillna(0).values.T)


#%% 3x4 grid, CLM4.5 panel now SASU-normalized, panel L = normalization effect
fig, axs = plt.subplots(3, 4, figsize=(7.24, 5.2), dpi=300,
                        constrained_layout=True, sharex=True, sharey=True)
axs = axs.flatten()

for ax, df, title, c in zip(axs[:3], [powerlaw, lognormal, gamma],
                            ["power law model", "lognormal model", "gamma model"],
                            [pal["dark_blue"], pal["blue"], pal["light_blue"]]):
    plot_model_predictions(ax, df["predicted_fnew"], title, c, err_of(df))

for ax, df, title, c in zip(axs[3:5], [CLM45_sasu, JSBACH],
                            ["CLM4.5 (SASU steady state)", "JSBACH"],
                            [pal["dark_purple"], pal["purple"]]):
    plot_model_predictions(ax, df["prediction"], title, c)

for i, col in enumerate(RCM.columns):
    plot_model_predictions(axs[5 + i], RCM[col], col + r" ($^{14}C$ corrected)",
                           [pal["dark_green"], pal["green"], pal["light_green"]][i])

for ax, df, title, c in zip(axs[8:11], [CASACNP, MIMICS, CORPSE],
                            ["CASA-CNP", "MIMICS", "CORPSE"], SRC_COLORS):
    plot_model_predictions(ax, df["prediction"], title, c)

# Panel L: the normalization change itself, original vs SASU per site.
ax = axs[11]
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1, zorder=-10)
ax.scatter(CLM45_orig["prediction"], CLM45_sasu["prediction"],
           color=pal["dark_purple"], edgecolor="k", lw=0.5, s=20, alpha=0.9)
ax.set_title("CLM4.5 normalization")
ax.set_xlabel(r"original F$_{new}$")
ax.set_ylabel(r"SASU F$_{new}$")
d = (CLM45_sasu["prediction"] - CLM45_orig["prediction"])
props = dict(boxstyle="round", facecolor=pal["light_yellow"],
             edgecolor=pal["dark_grey"], alpha=0.8)
ax.text(0.05, 0.95, f"mean $\\Delta$ = {d.mean():+.3f}\nmax $|\\Delta|$ = {d.abs().max():.3f}",
        transform=ax.transAxes, fontsize=6, verticalalignment="top", bbox=props)

for j in (8, 9, 10, 11):
    axs[j].set_xlabel(r"observed F$_{new}$ ($\delta^{13}C$ based)")
axs[11].set_xlabel(r"original F$_{new}$")  # panel L has its own x meaning
for j in (0, 4, 8):
    axs[j].set_ylabel(r"predicted F$_{new}$")
for j, label in zip(range(12), "ABCDEFGHIJKL"):
    axs[j].text(-0.2, 1.12, label, transform=axs[j].transAxes,
                fontsize=7, va="top", ha="left")

os.makedirs("figures/experimental", exist_ok=True)
fig.savefig("figures/experimental/fig3_sasu.png", dpi=300, bbox_inches="tight")
fig.savefig("figures/experimental/fig3_sasu.svg", bbox_inches="tight")
print("wrote figures/experimental/fig3_sasu.png")

#%% standalone before/after for CLM4.5 only
fig, axs = plt.subplots(1, 2, figsize=(4.8, 2.6), dpi=300,
                        constrained_layout=True, sharex=True, sharey=True)
for ax, df, title in zip(axs, [CLM45_orig, CLM45_sasu],
                         ["CLM4.5 original\n(normalized to tracer end)",
                          "CLM4.5 SASU\n(normalized to steady state)"]):
    plot_model_predictions(ax, df["prediction"], title, pal["dark_purple"])
    ax.set_xlabel(r"observed F$_{new}$ ($\delta^{13}C$ based)")
axs[0].set_ylabel(r"predicted F$_{new}$")
for ax, label in zip(axs, "AB"):
    ax.text(-0.18, 1.1, label, transform=ax.transAxes, fontsize=8, va="top", ha="left")
fig.savefig("figures/experimental/fig3_clm45_normalization.png", dpi=300, bbox_inches="tight")
print("wrote figures/experimental/fig3_clm45_normalization.png")

#%% metrics table
obs = all_sites["total_fnew"].values
print("\nmodel                       KGE     RMSE")
for name, series in [("CLM4.5 (original)", CLM45_orig["prediction"]),
                     ("CLM4.5 (SASU)", CLM45_sasu["prediction"]),
                     ("JSBACH", JSBACH["prediction"]),
                     ("CASA-CNP", CASACNP["prediction"]),
                     ("MIMICS", MIMICS["prediction"]),
                     ("CORPSE", CORPSE["prediction"])]:
    kge, rmse = skill(obs, series.values)
    print(f"{name:26s} {kge:6.2f}  {rmse:6.3f}")
