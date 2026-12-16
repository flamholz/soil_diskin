"""Illustrate local lognormal approximations and cumulative observations.

Run from the repository root:
    .venv/bin/python notebooks/experimental/plot_median_mode_illustration.py
    .venv/bin/python notebooks/experimental/plot_median_mode_illustration.py --site-rows 0 25 54

Rows are ZERO-BASED records, as in plot_site_rate_distributions.py. Defaults
are nearest the 10th, 50th, and 90th percentiles of
z = (ln(Duration_labeling) - ln(t_half_approx))/sigma, without selecting on
model agreement or observed F_new. Repeated coordinates remain separate records.

The rate axis decreases left to right so k and t=1/k align across panels.
The top panel plots density per dk, NOT density per log k. Its two dashed
curves are local tangents, not normalized fitted distributions. The middle
panel is t*s(t)/T = dF_new/dln(t); area on its natural-log time axis is F_new.
The bottom panel evaluates the complete independently fitted models.

t0 = exp(-mu + sigma**2 - EulerGamma - sigma) is an illustrative lower
one-sigma boundary, NOT an optimized onset of a proven power-law regime.
No curves are shifted to force agreement. The dashed middle reference is
p(k_mode)/T = 1/(sigma*sqrt(2*pi)). Saved fits are reused without refitting.
Outputs: comparison + individual PNG/SVG figures, and a diagnostic CSV of every record.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator
import numpy as np
from soil_diskin.experimental.pipeline_tables import check_fit_turnover, describe_approximate, fit_statuses, read_output
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq
from scipy.stats import lognorm, norm

from soil_diskin.continuum_models import LogUniformDisKin, PowerLawDisKin
from soil_diskin.experimental.lognormal import diskin_C_of_t
from soil_diskin.radiocarbon_utils import AtmC14

ROOT = Path(__file__).resolve().parents[2]
# A constant atmosphere of Fm 1: these models' radiocarbon is not used here.
UNIT_ATMOSPHERE = AtmC14(np.array([0.]), np.array([1.]))
FITS = ROOT / "results/03_calibrate_models"
LN, MODE, MEDIAN, EARLY = "#243746", "#B96515", "#7761A7", "#BBC4CD"
COLORS = {"lognormal": LN, "FL": MODE, "loguniform": MEDIAN}


def load_data():
    sites = read_output(ROOT / "results/all_sites_14C_turnover.csv")
    obs = read_output(ROOT / "results/04_model_predictions/lognormal_model_predictions.csv")
    ln = read_output(FITS / "03b_lognormal_predictions_calcurve_python.csv")
    fl = read_output(FITS / "powerlaw_model_optimization_results.csv")
    lu = read_output(FITS / "loguniform_model_optimization_results.csv")
    assert len(obs) == len(ln) == len(fl) == len(lu) == len(sites), "tables differ in records"
    for table in (obs, ln, fl, lu):
        for key in ("Latitude", "Longitude", "fm", "turnover"):
            if key in table:
                np.testing.assert_allclose(table[key], sites[key], rtol=1e-12)
    assert ln.calibration_status.eq("calibrated").all()
    assert fl.params_valid.eq(True).all() and lu.params_valid.eq(True).all()
    data = sites[["Latitude", "Longitude", "turnover", "fm"]].copy()
    data.insert(0, "site_row", data.index)
    data[["mu", "sigma"]] = ln[["mu", "sigma"]]
    data["duration_years"] = obs.Duration_labeling
    data["observed_fnew"] = obs.total_fnew
    data["saved_lognormal_fnew"] = obs.predicted_fnew
    data[["t_min", "t_max"]] = fl[["t_min", "t_max"]]
    data[["k_min", "log_width"]] = lu[["k_min", "log_width"]]
    # The pipeline keeps approximate FL and loguniform fits; each is checked against its own reached T.
    for name, table, model_class, keys in (("FL", fl, PowerLawDisKin, ["t_min", "t_max"]),
                                           ("loguniform", lu, LogUniformDisKin, ["k_min", "log_width"])):
        turnovers = [model_class(*params, atm=UNIT_ATMOSPHERE).T for params in table[keys].to_numpy()]
        approximate = check_fit_turnover(turnovers, data.turnover, fit_statuses(table), table.get("modeled_tau"),
                                         name=f"{name} fits")
        if approximate.any():
            print(describe_approximate(name, approximate, turnovers, data.turnover))
    data["t_median_rate_years"] = np.exp(-data.mu)
    data["t_mode_rate_years"] = np.exp(-data.mu + data.sigma**2)
    data["t_half_approx_years"] = data.t_mode_rate_years * np.exp(-np.euler_gamma)
    data["t0_years"] = data.t_half_approx_years * np.exp(-data.sigma)
    data["z_from_median_time"] = np.log(data.duration_years / data.t_median_rate_years) / data.sigma
    data["z_from_half_time"] = np.log(data.duration_years / data.t_half_approx_years) / data.sigma
    assert np.isfinite(data.to_numpy()).all()
    assert (data.duration_years > 0).all() and (data.sigma > 0).all()
    assert data.observed_fnew.between(0, 1).all()
    return data


def models(row):
    # Atmospheric history is irrelevant to these age-distribution evaluations.
    fl = PowerLawDisKin(row.t_min, row.t_max, atm=UNIT_ATMOSPHERE)
    lu = LogUniformDisKin(row.k_min, row.log_width, atm=UNIT_ATMOSPHERE)
    turnover = np.exp(-row.mu + row.sigma**2 / 2)
    # load_data checked the FL and loguniform T; its lognormal fits are all calibrated.
    np.testing.assert_allclose(turnover, row.turnover, rtol=3e-8)
    return fl, lu, turnover


def ln_survival(times, mu, sigma):
    """Laplace transform in standard-normal coordinates; avoids k-grid loss."""
    return quad_vec(lambda z: norm.pdf(z) * np.exp(-times * np.exp(mu + sigma*z)),
                    -12, 12, epsabs=1e-12, epsrel=1e-9)[0]


def evaluate(row, times):
    fl, lu, turnover = models(row)
    fnew = {
        "lognormal": diskin_C_of_t(times, row.mu, row.sigma) / turnover,
        "FL": fl.cdfA(times),
        "loguniform": lu.cdfA(times),
    }
    survival = ln_survival(times, row.mu, row.sigma)
    for values in fnew.values():
        assert np.isfinite(values).all() and np.all((values >= -1e-10) & (values <= 1+1e-10))
        assert np.all(np.diff(values) >= -1e-10)
    assert np.all((survival >= 0) & (survival <= 1+1e-10))
    return fnew, times * survival / turnover


def verify(row):
    """Check the CDF using independent stock-weighted integration and its slope."""
    _, _, turnover = models(row)
    times = np.array([row.t_median_rate_years, row.t0_years,
                      row.duration_years, row.t_mode_rate_years])
    direct = diskin_C_of_t(times, row.mu, row.sigma) / turnover
    stock_integral = np.array([
        quad(lambda z: norm.pdf(z) * -np.expm1(-t*np.exp(row.mu-row.sigma**2+row.sigma*z)),
             -12, 12, epsabs=1e-12)[0] for t in times
    ])
    np.testing.assert_allclose(direct, stock_integral, rtol=1e-8, atol=1e-11)
    h = 1e-4
    derivative = (diskin_C_of_t(times*np.exp(h), row.mu, row.sigma)
                  - diskin_C_of_t(times*np.exp(-h), row.mu, row.sigma)) / (2*h*turnover)
    np.testing.assert_allclose(derivative, times*ln_survival(times, row.mu, row.sigma)/turnover,
                               rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(direct[2], row.saved_lognormal_fnew, atol=2e-7)


def number(value):
    return f"{value:,.0f}" if value >= 100 else f"{value:.2g}"


def setup_axis(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", alpha=.18, lw=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)


def draw_column(axes, row, times, fnew, age_log_density, panel_labels):
    mu, sigma, dt = row.mu, row.sigma, row.duration_years
    k_mode, k_med = np.exp(mu-sigma*sigma), np.exp(mu)
    distribution = lognorm(s=sigma, scale=np.exp(mu))
    peak = distribution.pdf(k_mode)
    t_med, t_mode, t0 = row.t_median_rate_years, row.t_mode_rate_years, row.t0_years
    t_half = row.t_half_approx_years
    ax = axes[0]
    rates = 1/times
    ax.plot(rates, distribution.pdf(rates)/peak, color=LN, lw=2.3)
    for center, color, flat in ((k_med, MEDIAN, False), (k_mode, MODE, True)):
        local = center*np.exp(np.linspace(-sigma, sigma, 150))
        tangent = np.ones_like(local) if flat else distribution.pdf(center)/peak*center/local
        ax.plot(local, tangent, color=color, ls="--", lw=2)
        ax.scatter([center], [distribution.pdf(center)/peak], color=color, s=28, zorder=5)
        ax.axvline(center, color=color, lw=1, alpha=.45)
    ax.axvline(1/dt, color=LN, ls=":", lw=1.6)
    ax.scatter([1/dt], [distribution.pdf(1/dt)/peak], color=LN, marker="D", s=25, zorder=6)
    ax.set(yscale="log", ylim=(1e-5, 2.3), xlim=(1/times[0], 1/times[-1]),
           xlabel=r"Rate $k$ (yr$^{-1}$), decreasing $\longrightarrow$")
    ax.text(k_med, 1.35, "median", color=MEDIAN, ha="center", fontsize=9)
    ax.text(k_mode, 1.35, "mode", color=MODE, ha="center", fontsize=9)
    ax.text(.03, .06, r"Local: median $\to p(k)\propto1/k$"+"\n"+
            r"mode $\to p(k)\approx$ constant", transform=ax.transAxes, fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
    ax.set_title(f"Record {int(row.site_row)}  |  {row.Latitude:.2f}°, {row.Longitude:.2f}°\n"
                 rf"$\mu={mu:.2f}$, $\sigma={sigma:.2f}$; observation at {number(dt)} yr",
                 loc="left", fontsize=11, pad=22)

    ax = axes[1]
    ax.plot(times, age_log_density, color=LN, lw=2.3)
    early = times <= t0
    ax.fill_between(times, 0, age_log_density, where=early, color=EARLY, alpha=.65)
    local = (times >= t0) & (times <= t_half*np.exp(sigma))
    ax.plot(times[local], np.full(local.sum(), 1/(sigma*np.sqrt(2*np.pi))),
            color=MODE, ls="--", lw=2)
    ax.axvline(t0, color="#7D8791", ls="--", lw=1)
    ax.scatter([dt], [np.interp(np.log(dt), np.log(times), age_log_density)],
               marker="D", color=LN, s=25, zorder=5)
    ax.text(.03, .94, rf"Early ages $<t_0={number(t0)}$ yr"+"\n"
            +r"$F_{new}(t_0)=$"+f" {row.fnew_t0_lognormal:.1%}", transform=ax.transAxes,
            va="top", fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88})
    ax.text(.97, .94, r"Dashed: $s(t)\propto1/t$"+"\n"+r"gives a flat $t\,s(t)/T$",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=MODE)
    ax.set(ylim=(0, max(.24, 1.55/(sigma*np.sqrt(2*np.pi)))),
           xlim=(times[0], times[-1]), xlabel="Age t (years; logarithmic axis)")

    ax = axes[2]
    for name, values in fnew.items():
        ax.plot(times, values, color=COLORS[name], lw=2.2,
                ls={"lognormal": "-", "FL": "--", "loguniform": "-."}[name])
        ax.scatter([dt], [row[f"fnew_at_observation_{name}"]],
                   color=COLORS[name], s=27, zorder=5)
        ax.scatter([t0], [row[f"fnew_t0_{name}"]], facecolors="white",
                   edgecolors=COLORS[name], s=23, zorder=5)
    ax.axvline(t0, color="#7D8791", ls="--", lw=1)
    ax.scatter([dt], [row.observed_fnew], color="black", marker="*", s=90,
               edgecolors="white", linewidth=.5, zorder=8)
    values = (f"At {number(dt)} yr: observed {row.observed_fnew:.1%}\n"
              f"LN {row.fnew_at_observation_lognormal:.1%}   "
              f"FL {row.fnew_at_observation_FL:.1%}   "
              f"LU {row.fnew_at_observation_loguniform:.1%}")
    ax.text(.97, .06, values, transform=ax.transAxes, ha="right", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .92})
    ax.set(ylim=(0, 1.02), xlim=(times[0], times[-1]), xlabel="Elapsed time t (years; logarithmic axis)")
    for ax in axes[1:]:
        ax.axvline(t_med, color=MEDIAN, lw=1, alpha=.45)
        ax.axvline(t_mode, color=MODE, lw=1, alpha=.45)
        ax.axvline(dt, color=LN, ls=":", lw=1.6)
    for ax, label in zip(axes, panel_labels):
        setup_axis(ax)
        ax.text(-.02, 1.03, label, transform=ax.transAxes, weight="bold", fontsize=12)


def save_figure(rows, curves, output, stem):
    count = len(rows)
    single = count == 1
    fig, axes = plt.subplots(3, count, figsize=(7 if single else 5.0*count+1, 12.5 if single else 11.6), squeeze=False)
    for col, (_, row) in enumerate(rows.iterrows()):
        times, fnew, density = curves[int(row.site_row)]
        draw_column(axes[:, col], row, times, fnew, density,
                    [chr(65+level*count+col) for level in range(3)])
    axes[0, 0].set_ylabel(r"Input rate density $p(k)/p(k_{mode})$"+"\n(density per unit k)")
    axes[1, 0].set_ylabel(r"Stock fraction per unit $\ln(t)$"+"\n"+r"$t\,s(t)/T = dF_{new}/d\ln(t)$")
    axes[2, 0].set_ylabel(r"Cumulative new-carbon fraction $F_{new}(t)$")
    fig.suptitle("Median and mode:\nfrom rates to cumulative observations" if single else
                 "From the median and mode of rates to cumulative observations", fontsize=17, y=.985)
    legend = [Line2D([], [], color=LN, lw=2, label="Lognormal"),
              Line2D([], [], color=MODE, lw=2, ls="--", label=r"Mode / $1/t$ reference"),
              Line2D([], [], color=MEDIAN, lw=2, ls="--", label="Median reference"),
              Line2D([], [], color=LN, lw=1.5, ls=":", label=r"Observation time $\Delta t$")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.54, .93 if single else .954),
               ncol=2 if single else 4, frameon=False, fontsize=9)
    axes[2, 0].legend(handles=[
        Line2D([], [], color=LN, lw=2, label="Lognormal"),
        Line2D([], [], color=MODE, lw=2, ls="--", label=r"FL ($\alpha=1$)"),
        Line2D([], [], color=MEDIAN, lw=2, ls="-.", label="Log-uniform rates"),
        Line2D([], [], color="black", marker="*", ls="", ms=9, label=r"Measured $F_{new}$")],
        title="Complete fitted models", loc="upper left", frameon=False, fontsize=8.5,
        title_fontsize=9)
    guide_text = (r"Vertical guides: $k_{med}=e^{\mu}$ with $t_{med}=e^{-\mu}$; "
                  + ("\n" if single else "")
                  + r"$k_{mode}=e^{\mu-\sigma^2}$ with $t_{mode}=e^{-\mu+\sigma^2}$."+"\n"
                  + r"$t_0=t_{1/2}^{approx}e^{-\sigma}$ is a chosen one-sigma boundary,"
                  + ("\n" if single else " ")+"not a measured regime onset.")
    fig.text(.10 if single else .09, .065 if single else .052, guide_text, fontsize=9)
    fig.text(.10 if single else .09, .014 if single else .012,
             "Top: local tangents only. Bottom: complete saved fits, with no vertical shifts."
             + ("\nRecord numbers are zero-based." if single else
                " Rows are zero-based; examples selected by observation timing, not fit quality."), fontsize=8.5)
    fig.subplots_adjust(left=.16 if single else .09, right=.98, top=.815 if single else .855,
                        bottom=.19 if single else .13, hspace=.48, wspace=.22)
    for extension in ("png", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site-rows", nargs="+", type=int,
                        help="One to four zero-based site records; defaults to timing quantiles 10/50/90")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/experimental/median_mode")
    args = parser.parse_args()
    data = load_data()
    if args.site_rows is None:
        selected = [(data.z_from_half_time-data.z_from_half_time.quantile(q)).abs().idxmin()
                    for q in (.1, .5, .9)]
    else:
        selected = args.site_rows
    if not 1 <= len(selected) <= 4 or len(set(selected)) != len(selected) or any(i not in data.index for i in selected):
        parser.error(f"Choose one to four distinct zero-based records between 0 and {len(data) - 1}")
    for i, row in data.iterrows():
        fl, lu, turnover = models(row)
        checkpoints = np.array([row.t0_years, row.duration_years])
        values = {"lognormal": diskin_C_of_t(checkpoints, row.mu, row.sigma)/turnover,
                  "FL": fl.cdfA(checkpoints), "loguniform": lu.cdfA(checkpoints)}
        for name, value in values.items():
            data.loc[i, f"fnew_t0_{name}"] = value[0]
            data.loc[i, f"fnew_at_observation_{name}"] = value[1]
    np.testing.assert_allclose(data.fnew_at_observation_lognormal, data.saved_lognormal_fnew, atol=2e-7)
    # Validate the two full-model CDFs against their independently saved predictions.
    for name, filename in (("FL", "power_law_model_predictions.csv"),
                           ("loguniform", "loguniform_model_predictions.csv")):
        saved = read_output(ROOT / "results/04_model_predictions" / filename)
        for key in ("Latitude", "Longitude"):
            np.testing.assert_allclose(saved[key], data[key], rtol=1e-12)
        np.testing.assert_allclose(saved.Duration_labeling, data.duration_years)
        np.testing.assert_allclose(data[f"fnew_at_observation_{name}"], saved.predicted_fnew, atol=2e-7)
    data["selected"] = data.index.isin(selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir / "site_diagnostics.csv", index=False)
    rows = data.loc[selected]
    lo = np.min(rows.t_median_rate_years*np.exp(-1.2*rows.sigma))
    hi = np.max(rows.t_mode_rate_years*np.exp(3*rows.sigma))
    lo = min(lo, rows.duration_years.min()/10)
    hi = max(hi, rows.duration_years.max()*10)
    base_times = np.geomspace(lo, hi, 350)
    curves = {}
    for i, row in rows.iterrows():
        verify(row)
        times = np.unique(np.r_[base_times, row.t0_years, row.duration_years,
                                row.t_median_rate_years, row.t_mode_rate_years])
        fnew, density = evaluate(row, times)
        curves[i] = times, fnew, density
        half = np.exp(brentq(lambda x: diskin_C_of_t([np.exp(x)], row.mu, row.sigma)[0]/row.turnover-.5,
                            -row.mu+row.sigma**2-8*row.sigma, -row.mu+row.sigma**2+8*row.sigma))
        print(f"record {i}: dt={row.duration_years:g}, t_med={row.t_median_rate_years:.4g}, "
              f"t_mode={row.t_mode_rate_years:.4g}, half_exact={half:.4g}, t0={row.t0_years:.4g}, "
              f"F(t0)={row.fnew_t0_lognormal:.3f}")
    save_figure(rows, curves, args.output_dir, "median_mode_comparison")
    for i in selected:
        save_figure(data.loc[[i]], curves, args.output_dir, f"median_mode_record_{i}")
    print(f"Saved {len(selected)} examples and diagnostics for all {len(data)} records to {args.output_dir}")


if __name__ == "__main__":
    main()
