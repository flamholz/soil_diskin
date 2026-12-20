"""Overlay the 19 saved soft-cutoff alpha fits and two reference models at one site (N100, October's row 0).

Run: .venv/bin/python notebooks/experimental/plot_soft_cutoff_scan_rates.py
Outputs k*p(k) (density per natural log rate) and p(k), both on log-log axes.
Power-law colors encode each alpha's KGE across all Balesdent records.
Uses central-stock input-rate distributions; no refitting or window normalization.
"""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import EXAMPLE_SITES, site_rows, check_fit_turnover, describe_approximate, fit_statuses, read_output
from scipy.integrate import quad
from scipy.stats import lognorm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.soft_cutoff_powerlaw import save_figure  # noqa: E402
from soil_diskin.experimental.soft_cutoff import GIGPowerLawDisKin  # noqa: E402
from soil_diskin.utils import file_digest  # noqa: E402


def main():
    site_id = EXAMPLE_SITES["single_site"][0]
    sources = [ROOT / "results/all_sites_14C_turnover.csv",
               ROOT / "results/experimental/soft_cutoff_alpha_sweep_interior/fits_and_predictions.csv",
               ROOT / "results/03_calibrate_models/03b_lognormal_predictions_calcurve_python.csv",
               ROOT / "results/03_calibrate_models/loguniform_model_optimization_results.csv",
               ROOT / "results/experimental/soft_cutoff_alpha_sweep_interior/metrics.csv"]
    sites, sweep, ln_table, lu_table, metrics = (read_output(p) for p in sources)
    site_row, = site_rows([site_id], sites)
    site, ln, lu = (table.iloc[site_row] for table in (sites, ln_table, lu_table))
    fits = sweep[sweep.site_row.eq(site_row)].sort_values("alpha")
    fits = fits.merge(metrics[["alpha", "KGE"]], on="alpha", validate="one_to_one")
    np.testing.assert_allclose(fits.alpha, np.arange(1, 20) / 20)
    recomputed = []
    for _, group in sweep.groupby("alpha", sort=True):
        observed, predicted = group[["total_fnew", "predicted_fnew"]].to_numpy().T
        correlation = np.corrcoef(observed, predicted)[0, 1]
        bias_ratio = predicted.mean() / observed.mean()
        cv_ratio = predicted.std() / observed.std() / bias_ratio
        recomputed.append(1 - np.sqrt((correlation - 1)**2 + (bias_ratio - 1)**2 + (cv_ratio - 1)**2))
    np.testing.assert_allclose(metrics.sort_values("alpha").KGE, recomputed, atol=1e-12)
    assert metrics.N.eq(len(sites)).all()
    assert fits.calibrated.all() and not fits.at_bound.any()
    assert ln.calibration_status == "calibrated" and lu.params_valid
    for table in (ln_table, lu_table):
        assert len(table) == len(sites)
        np.testing.assert_allclose(table[["fm", "turnover"]], sites[["fm", "turnover"]])
    for column in ("Latitude", "Longitude", "turnover", "fm"):
        np.testing.assert_allclose(fits[column], site[column])

    k_lo, k_hi = 1e-7, 1e15
    grid = np.unique(np.r_[np.geomspace(k_lo, k_hi, 5000),
                           np.nextafter(lu.k_min, 0), lu.k_min])
    logk = np.log(grid)
    lognormal = lognorm(s=ln.sigma, scale=np.exp(ln.mu))
    density = {"lognormal": grid * lognormal.pdf(grid),
               "loguniform": np.where((grid >= lu.k_min) & (logk <= lu.log_k_max),
                                      1 / lu.log_width, 0.)}
    masses = {"lognormal": float(lognormal.cdf(k_hi) - lognormal.cdf(k_lo)),
              "loguniform": float(np.clip((np.log(k_hi) - np.log(lu.k_min)) / lu.log_width, 0, 1)
                                  - np.clip((np.log(k_lo) - np.log(lu.k_min)) / lu.log_width, 0, 1))}
    checks = []
    for row in fits.itertuples():
        model = GIGPowerLawDisKin(row.beta, row.epsilon, alpha=row.alpha)
        name = f"soft_alpha_{row.alpha:.2f}"
        density[name] = np.exp(logk + model.log_rate_pdf(grid))
        lo, hi = np.log(row.epsilon / 200), np.log(200 / row.beta)
        mass = quad(lambda x: np.exp(x + model.log_rate_pdf(np.exp(x))), lo, hi, epsabs=1e-11)[0]
        turnover = quad(lambda x: model.rate_pdf(np.exp(x)), lo, hi, epsabs=1e-10)[0]
        np.testing.assert_allclose(mass, 1., atol=1e-9)
        np.testing.assert_allclose(turnover, site.turnover, rtol=1e-8)
        masses[name] = quad(lambda x: np.exp(x + model.log_rate_pdf(np.exp(x))),
                            np.log(k_lo), np.log(k_hi), epsabs=1e-11)[0]
        checks.append(dict(alpha=row.alpha, integrated_mass=mass, integrated_turnover=turnover))
    np.testing.assert_allclose(np.exp(-ln.mu + ln.sigma**2 / 2), site.turnover, rtol=1e-8)
    # The pipeline keeps an approximate loguniform fit; it is checked against its own reached T.
    lu_turnover = (1 / lu.k_min - np.exp(-lu.log_k_max)) / lu.log_width
    if check_fit_turnover(lu_turnover, site.turnover, fit_statuses(lu_table).iloc[site_row],
                          lu.get("modeled_tau"), rtol=1e-8, name="loguniform fit")[0]:
        print(describe_approximate("loguniform", [True], lu_turnover, site.turnover, [site_row]))
    for name, values in density.items():
        assert np.isfinite(values).all() and (values >= 0).all()
        np.testing.assert_allclose(np.trapezoid(values, logk), masses[name], atol=1e-8, rtol=1e-6)

    output = ROOT / "figures/experimental"
    stem = f"site_soft_cutoff_alpha_scan_rates_{site_id}_kge"
    cmap = ListedColormap(plt.colormaps["viridis"](np.linspace(.05, .90, 256)))
    norm = Normalize(fits.KGE.min(), fits.KGE.max())
    best = fits.loc[fits.KGE.idxmax()]
    exponent = int(np.floor(lu.log_k_max / np.log(10)))
    mantissa = np.exp(lu.log_k_max - exponent * np.log(10))
    for quantity in ("kpk", "pdf"):
        fig, ax = plt.subplots(figsize=(12.5, 7.3))
        factor = 1 if quantity == "kpk" else 1 / grid
        for row in fits.itertuples():
            values = density[f"soft_alpha_{row.alpha:.2f}"] * factor
            is_best = row.alpha == best.alpha
            ax.plot(grid, np.where(values > 0, values, np.nan), color=cmap(norm(row.KGE)),
                    lw=2.6 if is_best else 1.7,
                    label=rf"Best KGE: $\alpha={row.alpha:.2f}$ ({row.KGE:.4f})" if is_best else None)
        for name, label, style, color in (("lognormal", "Lognormal", "--", "#171717"),
                                          ("loguniform", "Log-uniform", "-.", "#d12c6b")):
            values = density[name] * factor
            ax.plot(grid, np.where(values > 0, values, np.nan), color=color,
                    ls=style, lw=2.7, label=label, zorder=4)
        ax.set(xscale="log", yscale="log", xlim=(k_lo, k_hi),
               ylim=(1e-10, 1) if quantity == "kpk" else (1e-20, 1e4),
               xlabel=r"Decomposition rate, $k$ (yr$^{-1}$)",
               ylabel=r"Density per natural log rate, $k\,p(k)$" if quantity == "kpk"
               else r"Input-rate density, $p(k)$ (yr)")
        ax.set_xticks(10.**np.arange(-7, 16, 2))
        ax.grid(alpha=.16, lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", frameon=False, fontsize=10.5, labelspacing=.3)
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=.025, fraction=.045)
        bar.set_label(f"Balesdent KGE · {len(sites)} records · Higher is better", fontsize=12)
        bar.set_ticks(np.linspace(norm.vmin, norm.vmax, 6))
        bar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        fig.suptitle("Input-rate distributions: all 19 soft-cutoff power laws", fontsize=19, y=.97)
        ax.set_title(f"Site {site_id} · {site.Latitude:.4f}°, {site.Longitude:.4f}° · "
                     f"Turnover = {site.turnover:.2f} yr · Fm = {site.fm:.4f}", fontsize=11, pad=15)
        fig.text(.5, .088, r"$\alpha=0.05,\ 0.10,\ \ldots,\ 0.95$ · Central-stock fits · "
                 f"Colors show KGE across all {len(sites)} Balesdent records", ha="center", fontsize=10)
        fig.text(.5, .049, rf"Log-uniform $k_{{\max}}={mantissa:.2f}\times10^{{{exponent}}}$ yr$^{{-1}}$ "
                 rf"(off scale); {100 * masses['loguniform']:.1f}% of its probability is in view.",
                 ha="center", fontsize=10)
        fig.subplots_adjust(left=.10, right=.90, bottom=.20, top=.84)
        save_figure(fig, output, f"{stem}_{quantity}_loglog")

    table = pd.DataFrame({"k_per_year": grid})
    for name, values in density.items():
        table[f"{name}_kpk"] = values
        table[f"{name}_pdf"] = values / grid
    table.to_csv(output / f"{stem}.csv", index=False)
    metadata = dict(site_id=site_id, site_row=site_row, site=site.to_dict(),
                    soft_cutoff_parameters=fits[["alpha", "beta", "epsilon", "KGE"]].to_dict("records"),
                    lognormal_parameters=dict(mu=ln.mu, sigma=ln.sigma),
                    loguniform_parameters=dict(k_min=lu.k_min, log_width=lu.log_width, log_k_max=lu.log_k_max),
                    x_limits=[k_lo, k_hi], primary_y_quantity="k*p(k)", density_measure="d(ln(k))",
                    color_quantity=f"Balesdent KGE across all {len(sites)} records (correlation, mean ratio, CV ratio)",
                    color_limits=[norm.vmin, norm.vmax],
                    probability_in_view=masses, normalization_checks=checks,
                    source_sha256={str(p.relative_to(ROOT)): file_digest(p) for p in sources + [Path(__file__)]})
    (output / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {stem}: k*p(k) and p(k) PNG/PDF/SVG, sampled densities CSV, parameters/checks JSON.")
    print(f"All 19 normalization and turnover checks passed. Log-uniform mass in view: {masses['loguniform']:.6f}.")


if __name__ == "__main__":
    main()
