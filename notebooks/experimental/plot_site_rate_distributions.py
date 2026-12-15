"""Plot p(k) = inverse Laplace[S(t)] for one saved bulk-site calibration.

Run: .venv/bin/python notebooks/experimental/plot_site_rate_distributions.py --site-row 0
Add --log-density to plot density per decade, ln(10)*k*p(k), instead.
Add --log-y for logarithmic scaling on both axes.
Rows are zero-based in results/all_sites_14C_turnover.csv. No refitting.

The alpha=1 power-law density is a shifted exponential:
    p(k) = t_min exp[-t_min (k - 1/t_max)], k >= 1/t_max.
For the other two power laws (CSV parameter beta, labeled alpha in the plot),
    K = 1/t_max + Gamma(shape=beta, scale=1/t_min).
Their densities have integrable singularities at 1/t_max because beta < 1.
The hockey-stick survival exp[-(k0*t)^alpha] has a positive stable density.
In SciPy's S1 convention its scale is k0*cos(pi*alpha/2)**(1/alpha):
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.levy_stable.html
The log-uniform density is 1/(k*log_width) on its fitted interval.
The default input-rate densities are normalized with respect to dk.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from soil_diskin.experimental.pipeline_tables import read_output
from scipy.integrate import quad
from scipy.special import exp1, gamma as gamma_function
from scipy.stats import expon, gamma, levy_stable, lognorm, norm

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "lognormal": "03b_lognormal_predictions_calcurve_python.csv",
    "powerlaw_alpha1": "powerlaw_model_optimization_results.csv",
    "hockey_stick": "weibull_model_optimization_results.csv",
    "loguniform": "loguniform_model_optimization_results.csv",
}
BASIC_MODELS = tuple(FILES)
GENERAL_POWERLAWS = {
    "powerlaw_alpha_exp_minus_gamma": "general_powerlaw_model_optimization_results.csv",
    "powerlaw_alpha_half_exp_minus_gamma": "general_powerlaw_model_optimization_results_alpha_half.csv",
}
FILES.update(GENERAL_POWERLAWS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-row", type=int, default=0)
    parser.add_argument("--log-density", action="store_true",
                        help="Plot density per log10(k), including the ln(10)*k Jacobian")
    parser.add_argument("--log-y", action="store_true", help="Use a logarithmic y-axis")
    args = parser.parse_args()
    sites = read_output(ROOT / "results/all_sites_14C_turnover.csv")
    if not 0 <= args.site_row < len(sites):
        parser.error(f"site-row must be between 0 and {len(sites) - 1}")
    site = sites.iloc[args.site_row]
    fits = {}
    for model, filename in FILES.items():
        table = read_output(ROOT / "results/03_calibrate_models" / filename)
        assert len(table) == len(sites), f"Unmatched rows for {model}"
        for column in ("fm", "turnover", "Latitude", "Longitude"):
            if column in table:
                np.testing.assert_allclose(table[column], sites[column], rtol=1e-12)
        fits[model] = table.iloc[args.site_row]

    ln, pw, hs, lu = (fits[name] for name in BASIC_MODELS)
    assert ln.calibration_status == "calibrated"
    assert all(row.params_valid for name, row in fits.items() if name != "lognormal")
    assert 0 < hs.alpha < 1, "A continuous nonnegative hockey-stick density requires 0 < alpha < 1"
    scale = hs.k * np.cos(np.pi * hs.alpha / 2) ** (1 / hs.alpha)
    hockey = levy_stable(hs.alpha, 1, loc=0, scale=scale)
    hockey.dist.parameterization = "S1"
    # The default near-boundary rounding loses small positive rates at low alpha.
    hockey.dist.piecewise_x_tol_near_zeta = 1e-12
    lognormal = lognorm(s=ln.sigma, scale=np.exp(ln.mu))
    powerlaw = expon(loc=1 / pw.t_max, scale=1 / pw.t_min)
    log_min = np.log(lu.k_min)
    log_max = log_min + lu.log_width
    np.testing.assert_allclose(log_max, lu.log_k_max)

    def loguniform_pdf(k):
        inside = (k >= lu.k_min) & (np.log(k) <= log_max)
        return np.where(inside, 1 / (k * lu.log_width), 0.0)

    densities = [lognormal.pdf, powerlaw.pdf, hockey.pdf, loguniform_pdf]
    cdfs = [lognormal.cdf, powerlaw.cdf, hockey.cdf,
            lambda k: np.clip((np.log(k) - log_min) / lu.log_width, 0, 1)]

    # Forward-transform checks use the defining survival functions independently.
    # Integrate in natural log rate with the Jacobian k.
    bounds = [(ln.mu - 12 * ln.sigma, ln.mu + 12 * ln.sigma),
              (np.log(1 / pw.t_max), np.log(1 / pw.t_max + 50 / pw.t_min)),
              (np.log(hs.k) - 35, np.log(hs.k) + 45), (log_min, log_max)]
    checks = []
    for model, pdf, cdf, (lo, hi) in zip(BASIC_MODELS, densities, cdfs, bounds):
        mass = quad(lambda x: np.exp(x) * pdf(np.exp(x)), lo, hi, epsabs=1e-10)[0]
        np.testing.assert_allclose(mass, cdf(np.exp(hi)) - cdf(np.exp(lo)), atol=1e-8)
        for t in (0.01, 1.0, 100.0, 10000.0):
            actual = quad(lambda x: np.exp(x - t * np.exp(x)) * pdf(np.exp(x)),
                          lo, hi, epsabs=1e-12, limit=200)[0]
            if model == "lognormal":
                expected = quad(lambda z: norm.pdf(z) * np.exp(-t * np.exp(ln.mu + ln.sigma * z)),
                                -12, 12, epsabs=1e-12)[0]
            elif model == "powerlaw_alpha1":
                expected = np.exp(-t / pw.t_max) * pw.t_min / (pw.t_min + t)
            elif model == "hockey_stick":
                expected = np.exp(-(hs.k * t) ** hs.alpha)
            else:
                expected = (exp1(lu.k_min * t) - exp1(np.exp(min(log_max + np.log(t), 700)))) / lu.log_width
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-11)
            checks.append({"model": model, "time_years": t,
                           "integrated_survival": actual, "expected_survival": expected})

    for name in GENERAL_POWERLAWS:
        row = fits[name]
        assert row.fit_success and 0 < row.beta < 1 and 0 < row.t_min < row.t_max
        distribution = gamma(a=row.beta, loc=1 / row.t_max, scale=1 / row.t_min)
        densities.append(distribution.pdf)
        cdfs.append(distribution.cdf)
        # u=t_min*(k-1/t_max); weighted quadrature handles the u**(beta-1)
        # endpoint singularity. The upper bound leaves an exp(-50) tail.
        for t in (0.0, 0.01, 1.0, 100.0, 10000.0):
            actual = quad(
                lambda u: np.exp(-u - t * (1 / row.t_max + u / row.t_min)) / gamma_function(row.beta),
                0, 50 / (1 + t / row.t_min), weight="alg", wvar=(row.beta - 1, 0),
                epsabs=1e-12, epsrel=1e-10,
            )[0]
            expected = np.exp(-t / row.t_max) * (row.t_min / (row.t_min + t)) ** row.beta
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)
            checks.append({"model": name, "time_years": t,
                           "integrated_survival": actual, "expected_survival": expected})

    k_lo, k_hi = 1e-7, 1e6
    edges = [1 / pw.t_max, lu.k_min]
    if log_max < np.log(k_hi):
        edges.append(np.exp(log_max))
    # Include support edges and their left/right neighbors to show actual jumps.
    grid = np.unique(np.r_[np.geomspace(k_lo, k_hi, 2400),
                           [v for edge in edges for v in (np.nextafter(edge, 0), edge,
                                                         np.nextafter(edge, np.inf))
                            if k_lo <= v <= k_hi]])
    for name in GENERAL_POWERLAWS:
        cutoff = 1 / fits[name].t_max
        # Approach the divergent endpoint from above without sampling infinity.
        grid = np.r_[grid, np.nextafter(cutoff, 0),
                     cutoff + np.geomspace(cutoff * 1e-10, cutoff, 600)]
        grid = grid[grid != cutoff]
    grid = np.unique(grid[(grid >= k_lo) & (grid <= k_hi)])
    colors = ["#4775AD", "#6F5297", "#C75645", "#43866A", "#C28C20", "#238FAD"]
    labels = ["Lognormal", r"Power law ($\alpha=1$)", "Hockey stick", "Log-uniform",
              r"Power law ($\alpha=e^{-\gamma}\approx0.561$)",
              r"Power law ($\alpha=e^{-\gamma}/2\approx0.281$)"]
    styles = ["-", "-", "-", "-", "--", "-."]
    parameters = [rf"$\mu={ln.mu:.3f},\ \sigma={ln.sigma:.3f}$",
                  rf"$t_{{\min}}={pw.t_min:.3f},\ t_{{\max}}={pw.t_max:,.0f}$ yr",
                  rf"$k_0={hs.k:.3f}$ yr$^{{-1}},\ \alpha={hs.alpha:.3f}$",
                  rf"$k_{{\min}}={lu.k_min:.2e}$ yr$^{{-1}},\ \ln(k_{{\max}}/k_{{\min}})={lu.log_width:.2f}$"]
    for name in GENERAL_POWERLAWS:
        row = fits[name]
        parameters.append(rf"$t_{{\min}}={row.t_min:.3g},\ t_{{\max}}={row.t_max:,.0f}$ yr")
    fig, ax = plt.subplots(figsize=(13.2 if args.log_y else 10.8, 6.7))
    table = pd.DataFrame({"k_per_year": grid})
    fractions = {}
    for model, pdf, cdf, color, label, param, style in zip(FILES, densities, cdfs, colors, labels, parameters, styles):
        values = pdf(grid)
        assert np.isfinite(values).all() and (values >= -1e-12).all()
        table[model] = np.maximum(values, 0) * (np.log(10) * grid if args.log_density else 1)
        fractions[model] = float(cdf(k_hi) - cdf(k_lo))
        plotted = table[model].where(table[model] > 0) if args.log_y else table[model]
        ax.plot(grid, plotted, color=color, lw=2.4, ls=style, label=label + "\n" + param)
    # Singular endpoint heights depend on grid resolution; use the original
    # four densities to set a consistent view and explicitly label clipping.
    y_max = table[list(BASIC_MODELS)].max().max() * 1.1
    if args.log_y:
        y_max = 10 ** np.ceil(np.log10(y_max))
    ax.set(xscale="log", yscale="log" if args.log_y else "linear", xlim=(k_lo, k_hi),
           ylim=(y_max * 1e-8 if args.log_y else 0, y_max),
           xlabel=r"Decomposition rate, $k$ (yr$^{-1}$) — logarithmic axis",
           ylabel=(r"Density per decade, $\ln(10)\,k\,p(k)$" if args.log_density
                   else r"Rate density, $p(k)$ (yr)"))
    if args.log_density:
        for model in FILES:
            np.testing.assert_allclose(np.trapezoid(table[model], np.log10(grid)),
                                       fractions[model], rtol=1e-4, atol=1e-8)
        inside = (grid >= lu.k_min) & (np.log(grid) <= log_max)
        np.testing.assert_allclose(table.loc[inside, "loguniform"], np.log(10) / lu.log_width)
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.grid(alpha=0.16, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    legend_position = {"loc": "upper left", "bbox_to_anchor": (1.02, 1)} if args.log_y else {"loc": "upper right"}
    ax.legend(**legend_position, fontsize=10, frameon=False, labelspacing=1.1)
    fig.suptitle("Log-rate distributions for one bulk-soil site" if args.log_density
                 else "Rate distributions for one bulk-soil site", fontsize=19, y=0.97)
    ax.set_title(f"Site row {args.site_row} · {site.Latitude:.4f}°, {site.Longitude:.4f}° · "
                 f"Turnover = {site.turnover:.2f} yr · Fm = {site.fm:.4f}", fontsize=11, pad=17)
    exponent = int(np.floor(log_max / np.log(10)))
    mantissa = np.exp(log_max - exponent * np.log(10))
    density_note = (r"$q(\log_{10}k)=\ln(10)\,k\,p(k)$"
                    "     Density per decade; curves retain their full-distribution normalization."
                    if args.log_density else r"$S(t)=\int_0^\infty e^{-kt}p(k)\,dk$"
                    "     Input-rate density per unit k; curves retain their full-distribution normalization.")
    fig.text(0.10, 0.105, density_note, fontsize=10)
    fig.text(0.10, 0.071,
             rf"Log-uniform upper cutoff: $k_{{\max}}={mantissa:.2f}\times10^{{{exponent}}}$ yr$^{{-1}}$ (outside view). "
             r"Power laws with $\alpha<1$ diverge at $k=1/t_{\max}$ (clipped above axis).", fontsize=9)
    fig.text(0.10, 0.040, "Probability in x-range: " + " · ".join(
        f"{label} {100 * fractions[model]:.1f}%"
        for model, label in zip(BASIC_MODELS, ["lognormal", "power law α=1", "hockey stick", "log-uniform"])), fontsize=9)
    fig.text(0.10, 0.012, "Added power laws: " + " · ".join(
        f"α={fits[model].beta:.3f}: {100 * fractions[model]:.1f}% in x-range"
        for model in GENERAL_POWERLAWS), fontsize=9)
    fig.subplots_adjust(left=0.10, right=0.66 if args.log_y else 0.97, bottom=0.22, top=0.85)
    prefix = "site_log_rate_distributions" if args.log_density else "site_rate_distributions"
    stem = ROOT / f"figures/experimental/{prefix}_{args.site_row}{'_loglog' if args.log_y else ''}"
    stem.parent.mkdir(exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=220, facecolor="white")
    plt.close(fig)
    table.to_csv(stem.with_suffix(".csv"), index=False)
    metadata = {"site_row": args.site_row, "site": site.to_dict(),
                "density_measure": "d(log10(k))" if args.log_density else "dk",
                "y_scale": "log" if args.log_y else "linear",
                "source_files": FILES, "parameters": {
                    "lognormal": {"mu": ln.mu, "sigma": ln.sigma},
                    "powerlaw_alpha1": {"t_min": pw.t_min, "t_max": pw.t_max},
                    "hockey_stick": {"k0": hs.k, "alpha": hs.alpha, "scipy_S1_scale": scale},
                    "loguniform": {"k_min": lu.k_min, "log_width": lu.log_width, "log_k_max": log_max}},
                "probability_in_view": fractions, "laplace_checks": checks}
    for name in GENERAL_POWERLAWS:
        metadata["parameters"][name] = {key: fits[name][key] for key in ("t_min", "t_max", "beta")}
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {stem}.png (also PDF, SVG, CSV, JSON); all forward Laplace checks passed.")


if __name__ == "__main__":
    main()
