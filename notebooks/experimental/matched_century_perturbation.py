"""Compare carbon and radiocarbon after a permanent change in litter input.

Run from the repository root with
    .venv/bin/python -m notebooks.experimental.matched_century_perturbation --input-factor 1.5

The modeled stock includes litter and soil organic matter. Before year zero the
input is one carbon unit per year, with constant fraction modern F_in = 1.
Both models start at equilibrium. CENTURY's equilibrium stock/input and bulk
fraction modern set the two targets for the incoming lognormal rate distribution.
Radiocarbon inventory Q is measured in modern-equivalent carbon units, Q = C × F.

For a linear model let G(t) be the inventory accumulated from an empty system
under the original input. A step in input by a factor g gives the total inventory
X(t) = X_ss + (g - 1) G(t). Apply this separately to C and Q, with radioactive
decay acting in every compartment or rate class. Stock adjustment times solve
G_C(t) / C_ss = p against the analytical equilibrium.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from soil_diskin.age_dist_utils import calc_age_dist_cdf
from soil_diskin.exact_width import SIGMA_GRID, exact_roots, pick
from soil_diskin.experimental.lognormal import C14_MEAN_LIFE, diskin_C_of_t


DECAY = 1.0 / C14_MEAN_LIFE
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "figures/experimental" / "matched_century_perturbation"


def century_system():
    """Five-pool temperate grassland example of Sierra et al. (2018), yr⁻¹.

    Port of data/he_2016/Persistence-master/CodeData/Persistence.R, lines 87–113
    (https://doi.org/10.1029/2018GB005950). Preserve the source's input split
    and pool order: structural litter, metabolic litter, active, slow, passive.
    Columns are donors. Carbon missing from each column leaves as respiration.
    """
    fine_texture = 0.20 + 0.45  # clay + silt
    active_respired = 0.85 - 0.68 * fine_texture
    rates = [0.094 * np.exp(-3 * 0.1), 0.35, 0.14 * (1 - 0.75 * fine_texture),
             0.0038, 0.00013]
    transfers = np.array([
        [-1,    0,    0,                            0,    0],
        [0,    -1,    0,                            0,    0],
        [0.45,  0.55, -1,                           0.42, 0.45],
        [0.30,  0,    1 - active_respired - 0.004, -1,    0],
        [0,     0,    0.004,                        0.03, -1],
    ])
    return transfers * rates, np.array([0.76, 0.24, 0., 0., 0.])


def matched_lognormal(turnover, fraction_modern):
    """Fix mu from turnover, then solve for sigma using the equilibrium ¹⁴C stock."""
    def fm_residual(sigma):
        mu = sigma**2 / 2 - np.log(turnover)
        q_eq = diskin_C_of_t([np.inf], mu, sigma, decay_rate=DECAY)[0]
        return q_eq / turnover - fraction_modern

    # The full precision CENTURY target is bracketed inside this range; a target met at two sigmas inside it
    # takes the broadest (soil_diskin.exact_width), and brentq's root is kept when it is that one.
    roots = exact_roots(fm_residual, SIGMA_GRID[SIGMA_GRID <= 5.], tol=1e-10)
    if not roots:
        raise ValueError(f'no lognormal sigma in [0.01, 5] matches Fm {fraction_modern} at turnover {turnover}')
    sigma = brentq(fm_residual, 0.01, 5.)
    if pick(roots, [(sigma, True, 0.)]) is None:
        sigma = roots[-1].x
    return sigma**2 / 2 - np.log(turnover), sigma


def adjustment_time(fraction_adjusted, target, turnover):
    """Bracket a stock threshold independently of the plotted time window."""
    upper = turnover
    while fraction_adjusted([upper])[0] < target:
        upper *= 2
    return brentq(lambda t: fraction_adjusted([t])[0] - target, 0., upper)


def simulate(times, input_factor=1.5):
    """Return trajectories and equilibrium/adjustment diagnostics for both models.

    Times are years since the step. A positive factor below one reduces input,
    a factor above one increases it, and one gives an unperturbed control.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("times must be a nonempty vector of finite nonnegative years")
    if not np.isfinite(input_factor) or input_factor <= 0:
        raise ValueError("input_factor must be positive and finite")

    operator, inputs = century_system()
    isotope_operator = operator - DECAY * np.eye(len(inputs))
    century_stock = np.linalg.solve(-operator, inputs).sum()
    century_q = np.linalg.solve(-isotope_operator, inputs).sum()
    turnover = century_stock / inputs.sum()
    mu, sigma = matched_lognormal(turnover, century_q / century_stock)
    ln_stock = np.exp(-mu + sigma**2 / 2)  # T × one carbon unit per year
    ln_q = diskin_C_of_t([np.inf], mu, sigma, decay_rate=DECAY)[0]

    def century_adjusted(t):
        return calc_age_dist_cdf(operator, inputs, t).ravel()

    def lognormal_adjusted(t):
        return diskin_C_of_t(t, mu, sigma) / ln_stock

    century_q_adjusted = calc_age_dist_cdf(isotope_operator, inputs, times).ravel()
    ln_q_adjusted = diskin_C_of_t(times, mu, sigma, decay_rate=DECAY) / ln_q
    trajectories, diagnostics = [], []
    for name, c0, q0, stock_progress, tracer_progress in [
        ("CENTURY", century_stock, century_q, century_adjusted, century_q_adjusted),
        ("Lognormal", ln_stock, ln_q, lognormal_adjusted, ln_q_adjusted),
    ]:
        # The two fractions lie in [0, 1] analytically. Remove roundoff at the
        # endpoints and retain the new-input contribution for small input factors.
        progress = np.where(times == 0, 0., np.clip(stock_progress(times), 0., 1.))
        tracer_progress = np.where(times == 0, 0., np.clip(tracer_progress, 0., 1.))
        stock = c0 * ((1 - progress) + input_factor * progress)
        inventory = q0 * ((1 - tracer_progress) + input_factor * tracer_progress)
        trajectories.append(pd.DataFrame({
            "model": name, "years": times, "carbon_stock": stock,
            "radiocarbon_inventory": inventory, "fraction_modern": inventory / stock,
            "fraction_of_stock_adjustment": progress if input_factor != 1 else np.nan,
        }))
        row = {
            "model": name, "input_factor": input_factor, "turnover_years": c0 / inputs.sum(),
            "baseline_carbon_stock": c0, "final_equilibrium_carbon_stock": c0 * input_factor,
            "baseline_fraction_modern": q0 / c0, "final_equilibrium_fraction_modern": q0 / c0,
            "input_log_rate_mu": mu if name == "Lognormal" else np.nan,
            "input_log_rate_sigma": sigma if name == "Lognormal" else np.nan,
        }
        for percent in (50, 90, 95, 99):
            row[f"t{percent}_years"] = (
                adjustment_time(stock_progress, percent / 100, turnover)
                if input_factor != 1 else np.nan
            )
        diagnostics.append(row)
    return pd.concat(trajectories, ignore_index=True), pd.DataFrame(diagnostics)


def draw_figure(trajectory, diagnostics, input_factor):
    """Plot total stock and the bulk fraction-modern anomaly after the input step."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    fig = Figure(figsize=(10.9, 7.1))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], left=0.095, right=0.97,
                            top=0.76, bottom=0.15, hspace=0.57, wspace=0.29)
    stock = fig.add_subplot(grid[0, 0])
    isotope = fig.add_subplot(grid[0, 1], sharex=stock)
    difference = fig.add_subplot(grid[1, :], sharex=stock)
    baseline = diagnostics.set_index("model")
    horizon = trajectory["years"].max()
    colors = {"CENTURY": "#19668A", "Lognormal": "#AB511D"}
    styles = {"CENTURY": "-", "Lognormal": (0, (4, 2))}
    stocks = {}
    for model in colors:
        curve = trajectory.loc[trajectory["model"] == model].sort_values("years")
        initial = baseline.loc[model, "baseline_carbon_stock"]
        fm0 = baseline.loc[model, "baseline_fraction_modern"]
        stocks[model] = curve.set_index("years")["carbon_stock"] / initial
        stock.plot(stocks[model].index, 100 * stocks[model], label=model,
                   color=colors[model], ls=styles[model], lw=2.5)
        isotope.plot(curve["years"], 1000 * (curve["fraction_modern"] - fm0),
                     color=colors[model], ls=styles[model], lw=2.5)
        t95 = baseline.loc[model, "t95_years"]
        if input_factor != 1 and 0 < t95 <= horizon:
            stock.plot(t95, 100 * (1 + 0.95 * (input_factor - 1)),
                       "o", color=colors[model], mec="white", mew=0.8, ms=6.5)

    gap = 100 * (stocks["Lognormal"] - stocks["CENTURY"])
    if input_factor != 1:
        gap = gap / (input_factor - 1)
    difference.axhline(0, color="#89969B", lw=0.8, zorder=1)
    difference.fill_between(gap.index, 0, gap, where=gap > 0, interpolate=True,
                            color=colors["Lognormal"], alpha=0.22)
    difference.fill_between(gap.index, 0, gap, where=gap < 0, interpolate=True,
                            color=colors["CENTURY"], alpha=0.22)
    difference.plot(gap.index, gap, color="#3F4F59", lw=1.7)

    percent = 100 * abs(input_factor - 1)
    direction = "increase" if input_factor > 1 else "decrease"
    title = (f"Response to a sustained {percent:.5g}% {direction} in litter input"
             if input_factor != 1 else "Carbon dynamics under constant litter input")
    fig.suptitle(title, x=0.095, y=0.968, ha="left", fontsize=18, fontweight="semibold")
    ref = baseline.loc["CENTURY"]
    fig.text(0.095, 0.894, "Matched steady state at year zero   ·   "
             f"Turnover {ref['turnover_years']:,.2f} yr   ·   "
             f"Bulk fraction modern {ref['baseline_fraction_modern']:.5f}",
             fontsize=11, color="#42505A")
    stock.set_title("Carbon stock", loc="left", fontweight="semibold")
    isotope.set_title("Bulk radiocarbon", loc="left", fontweight="semibold")
    difference.set_title("Difference in stock adjustment   ·   Lognormal − CENTURY",
                         loc="left", fontweight="semibold")
    difference.set_ylabel("Share completed\n(percentage points)")
    stock.set_ylabel("Stock (% of initial stock)")
    isotope.set_ylabel("Change in fraction modern (× 1,000)")
    isotope.axhline(0, color="#89969B", lw=0.8, zorder=0)
    fig.legend(*stock.get_legend_handles_labels(), loc="center right",
               bbox_to_anchor=(0.972, 0.832), frameon=False, ncol=2, handlelength=2.7)

    difference.set_xlabel("Years after input change" if input_factor != 1 else "Years")
    for axis in (stock, isotope, difference):
        axis.grid(axis="y", color="#DADEE0", lw=0.65)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#8C959B")
        axis.tick_params(axis="both", color="#8C959B")
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    stock.set_xlim(0, horizon)
    if horizon >= 100:
        stock.set_xscale("symlog", linthresh=1, linscale=0.65)
        decades = np.arange(0, int(np.floor(np.log10(horizon))) + 1)
        tick_stride = max(1, int(np.ceil(len(decades) / 7)))
        stock.set_xticks(np.r_[0, 10.0 ** decades[::tick_stride]])

        def format_year(year, _):
            if year >= 1e6:
                return f"{year / 1e6:g}M"
            if year >= 1e3:
                return f"{year / 1e3:g}k"
            return f"{year:g}"

        stock.xaxis.set_major_formatter(FuncFormatter(format_year))
    if input_factor == 1:
        stock.set_ylim(98, 102)
        isotope.set_ylim(-1, 1)
        difference.set_title("Difference in carbon stock   ·   Lognormal − CENTURY",
                             loc="left", fontweight="semibold")
        difference.set_ylabel("Initial stock (%)")
        difference.set_ylim(-1, 1)
    elif np.isfinite(baseline["t95_years"]).all():
        fig.text(0.095, 0.037, "95% of the stock adjustment   ·   " + "   ·   ".join(
            f"{name} {baseline.loc[name, 't95_years']:,.0f} yr" for name in colors),
            fontsize=10, color="#42505A")
    return fig


def main():
    parser = argparse.ArgumentParser(description="Compare matched lognormal and CENTURY input-step responses.")
    parser.add_argument("--input-factor", type=float, default=1.5,
                        help="Positive post-step input relative to baseline (default 1.5).")
    parser.add_argument("--years", type=float, default=1e6,
                        help="Last year to plot (default 1,000,000).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory for the comparison plot, trajectories and summary.")
    args = parser.parse_args()
    if not np.isfinite(args.years) or args.years <= 0:
        parser.error("--years must be positive and finite")
    if not np.isfinite(args.input_factor) or args.input_factor <= 0:
        parser.error("--input-factor must be positive and finite")

    landmarks = np.array([1., 10., 100., 1_000., 4_000., 10_000., 20_000., 100_000.])
    grid = np.geomspace(min(0.1, args.years / 100), args.years, 421)
    times = np.unique(np.r_[0., grid, landmarks[landmarks <= args.years]])
    trajectory, diagnostics = simulate(times, args.input_factor)
    fig = draw_figure(trajectory, diagnostics, args.input_factor)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trajectory.to_csv(args.output_dir / "trajectory.csv", index=False)
    diagnostics.to_csv(args.output_dir / "summary.csv", index=False)
    fig.savefig(args.output_dir / "response.png", dpi=180)
    print(diagnostics.to_string(index=False))
    print(f"Saved trajectories, summary and plot in {args.output_dir}")


if __name__ == "__main__":
    main()
