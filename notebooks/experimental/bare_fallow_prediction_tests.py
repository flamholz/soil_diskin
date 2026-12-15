"""Which bare-fallow predictions differ significantly from the independent estimates?

Run: python notebooks/experimental/bare_fallow_prediction_tests.py
Writes results/experimental/bare_fallow_prediction_tests.csv.

Predictions: turnover time and fraction modern in 2000 from the lognormal fit
(bare_fallow_rate_fits.csv) and the lognormal-plus-inert fit
(bare_fallow_lognormal_inert_fits.csv), each with its 95% interval.
Estimates: the same ones as in bare_fallow_prediction_scatter.py.

Test: z = (prediction - estimate) / sqrt(se_prediction^2 + se_estimate^2), on
log scale for turnover. Each standard error is the half-width of a 95%
interval on the side facing the other value, divided by 1.96, so asymmetric
intervals count correctly. Significant at 95% when |z| > 1.96. An interval
end that is only a search bound leaves that side unbounded (not significant).
Estimate uncertainties:
  MODIS- and Shi-based values have no stated uncertainty and are taken as exact,
  which makes a difference easier to call significant;
  site turnover: the range of the site estimates taken as a 95% interval;
  Park Grass 1999: the published SE (21 permil); Askov 2000: the range of the
  three cropped plots taken as a 95% interval; Bad Lauchstadt 2005: the AMS
  precision of 0.3 pMC (Ludwig et al. 2007), which leaves out field variability.
The inert model gives radiocarbon only as a range (inert part with no
radiocarbon to one with a 1,000-year turnover), so there the test is whether
the estimate's 95% interval lies outside that range.
Predictions are for 2000; the site radiocarbon is from 1999, 2000 and 2005.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from notebooks.experimental.bare_fallow_prediction_scatter import LITERATURE, RESULTS, site_estimates  # noqa: E402
from soil_diskin.experimental.pipeline_tables import read_output

Z = 1.96
AMS_PRECISION = .003  # fraction modern, Ludwig et al. 2007
PARK_GRASS_SE = .021


def estimates():
    """Rows of (name, quantity, kind, value, low, high), low/high a 95% interval or the value itself."""
    products = read_output(RESULTS / 'bare_fallow_site_products.csv').set_index('name')
    inputs = read_output(RESULTS / 'bare_fallow_site_inputs.csv')
    grassland = read_output(RESULTS / 'bare_fallow_grassland_inputs.csv')
    literature = read_output(LITERATURE)
    used = literature[literature.use_in_scatter]
    rows = []
    for name, row in products.iterrows():
        rows.append(dict(name=name, quantity='turnover_years', estimate='MODIS NPP x layer share',
                         value=row.layer_turnover_years, low=row.layer_turnover_years, high=row.layer_turnover_years))
        rows.append(dict(name=name, quantity='fm', estimate='Shi et al. 2020 over the layer',
                         value=row.layer_fm, low=row.layer_fm, high=row.layer_fm))
    turnover = site_estimates(products, pd.concat([
        inputs.assign(value=inputs.turnover_years, figure_note='cropped plots'),
        grassland.assign(value=grassland.turnover_prefallow_years, figure_note='grassland inputs'),
        used[used.quantity == 'turnover_years']]))
    for name, row in turnover.iterrows():
        rows.append(dict(name=name, quantity='turnover_years', estimate=f"site: {row.note}",
                         value=row['median'], low=row['min'], high=row['max']))
    radiocarbon = site_estimates(products, used[used.quantity == 'fraction_modern'])
    for name, row in radiocarbon.iterrows():
        site = products.loc[name, 'site_name']
        if site == 'rothamsted_ltbf':
            low, high = row['median'] - Z * PARK_GRASS_SE, row['median'] + Z * PARK_GRASS_SE
        elif site == 'bad_lauchstadt_ltbf':
            low, high = row['median'] - Z * AMS_PRECISION, row['median'] + Z * AMS_PRECISION
        else:
            low, high = row['min'], row['max']
        rows.append(dict(name=name, quantity='fm', estimate=f"site: {row.note}", value=row['median'], low=low, high=high))
    return pd.DataFrame(rows)


def z_score(prediction, low, high, open_low, open_high, value, value_low, value_high, log):
    f = np.log if log else (lambda x: x)
    difference = f(prediction) - f(value)
    if difference > 0:  # prediction above: its lower side against the estimate's upper side
        if open_low:
            return 0.
        se = np.hypot((f(prediction) - f(low)) / Z, (f(value_high) - f(value)) / Z)
    else:
        if open_high:
            return 0.
        se = np.hypot((f(high) - f(prediction)) / Z, (f(value) - f(value_low)) / Z)
    return difference / se if se > 0 else np.sign(difference) * np.inf


def main():
    fits = pd.concat([read_output(RESULTS / 'bare_fallow_rate_fits.csv').query("model == 'lognormal'"),
                      read_output(RESULTS / 'bare_fallow_lognormal_inert_fits.csv')], ignore_index=True)
    fits['open_ends'] = fits.open_ends.fillna('')
    rows = []
    for estimate in estimates().itertuples():
        for fit in fits[fits.name == estimate.name].itertuples():
            key = estimate.quantity
            prediction, low, high = getattr(fit, key), getattr(fit, key + '_lo'), getattr(fit, key + '_hi')
            ends = fit.open_ends.split('; ')
            row = dict(name=estimate.name, quantity=key, estimate=estimate.estimate, value=estimate.value,
                       value_low=estimate.low, value_high=estimate.high, model=fit.model,
                       prediction=prediction, prediction_low=low, prediction_high=high)
            if np.isnan(prediction):  # a range only
                row['z'] = np.nan
                row['significant'] = estimate.low > high or estimate.high < low
            else:
                row['z'] = z_score(prediction, low, high, f'{key}_lo' in ends, f'{key}_hi' in ends,
                                   estimate.value, estimate.low, estimate.high, log=key == 'turnover_years')
                row['significant'] = abs(row['z']) > Z
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'bare_fallow_prediction_tests.csv', index=False)
    shown = table.assign(
        estimate_shown=[f'{v:.3g} [{lo:.3g}, {hi:.3g}]' if lo != hi else f'{v:.3g}'
                        for v, lo, hi in zip(table.value, table.value_low, table.value_high)],
        prediction_shown=[(f'{p:.3g} ' if np.isfinite(p) else '') + f'[{lo:.3g}, {hi:.3g}]'
                          for p, lo, hi in zip(table.prediction, table.prediction_low, table.prediction_high)])
    for quantity in ['turnover_years', 'fm']:
        part = shown[shown.quantity == quantity]
        print(part.pivot_table(index=['name', 'estimate', 'estimate_shown'], columns='model',
                               values=['prediction_shown', 'z', 'significant'], aggfunc='first')
              .to_string(float_format=lambda v: f'{v:.1f}'))


if __name__ == '__main__':
    main()
