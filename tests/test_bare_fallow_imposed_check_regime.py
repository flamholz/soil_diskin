"""The imposed check's uniform-slope regime finder and its side-check slopes.

notebooks/experimental/bare_fallow_imposed_check.py takes the imposed curve's local slope d(C/C0)/d log10(t),
finds the run around its steepest value where it stays within 10% of it, and recomputes both slopes over the
dates inside that run when there are at least three. It also takes the slopes near C(t)/C(0) = 1/2: the dates
where a smooth curve through the data lies in 0.35-0.65 (half_window), and the predicted curve's slope over the
same band of C(t)/C(0) (curve_slope_between), which a joint scaling of T and A leaves as it was.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import notebooks.experimental.bare_fallow_imposed_check as check
from soil_diskin.continuum_models import PowerLawDisKin

CENTRE, WIDTH = 1., .5  # C/C0 = 1 - Phi((log10 t - 1) / 0.5): the inflection, the steepest slope, at t = 10


def curve(years):
    return 1 - norm.cdf((np.log10(years) - CENTRE) / WIDTH)


def local(years):
    return -norm.pdf((np.log10(years) - CENTRE) / WIDTH) / WIDTH


@pytest.mark.parametrize('fraction', [.1, .2])
def test_span_around_a_known_inflection(fraction):
    """The run within `fraction` of the steepest slope is log10 t = 1 +/- 0.5 sqrt(-2 ln(1 - fraction))."""
    first, last = check.uniform_regime(check.REGIME_GRID, local(check.REGIME_GRID), fraction)
    half = WIDTH * np.sqrt(-2 * np.log(1 - fraction))
    step = np.diff(np.log10(check.REGIME_GRID))[0]
    assert np.log10(first) == pytest.approx(CENTRE - half, abs=step)
    assert np.log10(last) == pytest.approx(CENTRE + half, abs=step)


def test_the_run_stops_at_the_first_dip():
    """A second steep stretch, separated from the steepest one by a flatter gap, is not joined to it."""
    years = check.REGIME_GRID
    slopes = local(years) - .9 * norm.pdf((np.log10(years) - 4) / .2) / WIDTH
    first, last = check.uniform_regime(years, slopes, .1)
    assert last < 1e3


def test_fewer_than_three_dates_inside_give_no_slope():
    t = np.array([1., 2., 9.5, 10.5, 80., 200.])
    keep, observed, observed_se, imposed = check.regime_slopes(t, curve(t), curve(t), (9., 11.))
    assert keep.sum() == 2
    assert np.isnan(observed) and np.isnan(observed_se) and np.isnan(imposed)


def test_slopes_over_the_dates_inside_only():
    """With three or more dates inside, the slopes are the OLS slopes over those dates; outside dates are ignored."""
    t = np.array([1., 7., 9., 10., 12., 14., 300.])
    observed = .5 - .3 * np.log10(t)
    observed[[0, -1]] = [5., -5.]  # far off the line: they would change any slope that used them
    keep, slope_obs, _, slope_imposed = check.regime_slopes(t, observed, curve(t), (7., 14.))
    assert keep.tolist() == [False, True, True, True, True, True, False]
    assert slope_obs == pytest.approx(-.3)
    assert slope_imposed == pytest.approx(check.slope(t[keep], curve(t[keep]))[0])


@pytest.mark.parametrize('window, position', [((1, 5), 'before'), ((20, 80), 'inside'), ((1, 80), 'across the early bend'),
                                              ((50, 500), 'across the late bend'), ((1, 500), 'across both bends'),
                                              ((200, 300), 'after')])
def test_window_position(window, position):
    assert check.window_position(window, (10., 100.)) == position


def test_local_slope_is_the_derivative_of_the_imposed_curve():
    """-ln(10) t pA(t) matches the numerical derivative of 1 - cdfA against log10(t) (power law, closed form)."""
    model = PowerLawDisKin(2., 3000.)
    years = np.geomspace(.1, 1e4, 4001)
    numerical = np.gradient(check.survival(model, years), np.log10(years))
    assert check.local_slope(model, years)[1:-1] == pytest.approx(numerical[1:-1], rel=1e-3, abs=1e-6)


def test_slope_fan_pivots_on_the_data_centre():
    """The fan's edges are the lines through (mean log10 t, mean C/C0) with the OLS slope ± 2 SE; a predicted slope
    drawn through that centre keeps its slope; the OLS line itself is the centre line of the fan."""
    t = np.array([2., 5., 9., 20., 33., 70.])
    ratio = np.array([.97, .80, .78, .55, .60, .41])  # scattered, so the SE is not zero
    years = np.geomspace(1., 100., 7)  # wider than the dates, so the fan opens on both sides of the centre
    observed, se = check.slope(t, ratio)
    x = np.log10(years) - np.log10(t).mean()
    low, high = check.slope_fan(t, ratio, years)
    edges = ratio.mean() + np.outer([observed - 2 * se, observed + 2 * se], x)
    assert low == pytest.approx(edges.min(axis=0), abs=1e-12)
    assert high == pytest.approx(edges.max(axis=0), abs=1e-12)
    assert np.polyfit(np.log10(years), edges[1], 1)[0] == pytest.approx(observed + 2 * se, abs=1e-12)
    centre = 10**np.log10(t).mean()
    for value in (observed - 2 * se, observed + 2 * se, -.27, .1):
        line = check.through_centre(t, ratio, value, years)
        assert np.polyfit(np.log10(years), line, 1)[0] == pytest.approx(value, abs=1e-12)
        assert check.through_centre(t, ratio, value, np.array([centre]))[0] == pytest.approx(ratio.mean(), abs=1e-12)
    fit = np.polyfit(np.log10(t), ratio, 1)
    assert check.through_centre(t, ratio, observed, years) == pytest.approx(np.polyval(fit, np.log10(years)), abs=1e-12)


def test_slope_scatter_draws_the_headline_rows_by_group(monkeypatch):
    """Each panel holds one prior use (grassland above, arable below) and one model (a column each); its points are
    series.csv's slopes near 1/2 (imposed_slope_half, obs_slope_half) for that group's indirect estimates, and for
    site data only where it differs from them; the pre-bomb and rainfall side rows are never drawn; the whole-span
    slopes are not drawn. The corner counts the predictions too shallow (observed slope more negative: below the
    1:1 line) and those too shallow by more than 2 SE of the observed slope. Every series is named with the band it
    is measured over; in italic when it never reaches 1/2, and grey when the band slid far above 1/2."""
    names = list(check.SCATTER_LABELS)
    rows = []
    for i, name in enumerate(names):
        for model_name in check.MODELS:
            base = dict(name=name, group='grassland' if i < 4 else 'arable', model=model_name,
                        obs_slope_half=-.105 - .04 * i, obs_slope_half_se=.02 + .01 * i, half_flag=i % 3 > 0,
                        half_slid=i % 3 == 2, half_band_low=.35 + .03 * i, half_band_high=.65 + .02 * i,
                        obs_slope=9., obs_slope_se=.01)
            for k, (source, used) in enumerate([('products', 'products'),
                                                ('site data', 'site T' if i % 2 else 'products'),
                                                ('pre-bomb, products T', 'products'), (check.RAINFALL, 'products')]):
                predicted = -.2 + .01 * i - .1 * k - (.05 if model_name == 'powerlaw' else 0) - (.12 if i == 2 else 0)
                rows.append(base | dict(source=source, used=used, imposed_slope_half=predicted,
                                        imposed_slope_half_lo=predicted - .03, imposed_slope_half_hi=predicted + .02,
                                        imposed_slope=-9.))
    table = pd.DataFrame(rows)
    figures = {}
    monkeypatch.setattr(check, 'save', lambda fig, stem: figures.__setitem__(stem.name, fig))
    monkeypatch.setattr(check.plt, 'close', lambda fig: None)
    check.summary_slope_scatter(table)
    fig = figures['bare_fallow_imposed_check_summary_slope_scatter']
    panels = [(group, model_name) for group in ('grassland', 'arable') for model_name in check.MODELS]
    assert len(fig.axes) == len(panels)
    for ax, (group, model_name) in zip(fig.axes, panels):
        assert ax.get_title() == f'{check.GROUPS[group]}, {check.MODEL_LABELS[model_name]}'
        assert ax.get_xlim() == fig.axes[0].get_xlim() and ax.get_ylim() == fig.axes[0].get_ylim()
        drawn = sorted(tuple(np.round(xy, 12)) for c in ax.collections if hasattr(c, 'get_offsets')
                       and type(c).__name__ == 'PathCollection' for xy in c.get_offsets())
        part = table[(table.model == model_name) & (table.group == group)
                     & ((table.source == 'products') | ((table.source == 'site data') & (table.used != 'products')))]
        assert drawn == sorted(tuple(np.round(xy, 12)) for xy in part[['imposed_slope_half', 'obs_slope_half']].to_numpy())
        products = part[part.source == 'products']
        assert len(products) == (4 if group == 'grassland' else 5)
        labels = sorted((t.get_text().replace('\n', ' '), t.get_style(), t.get_color()) for t in ax.texts
                        if any(t.get_text().replace('\n', ' ').startswith(n) for n in products.name))
        assert labels == sorted(
            (f'{n} ({low:.2f}–{high:.2f})', 'italic' if flag else 'normal',
             check.MUTED if slid else check.INK)
            for n, flag, slid, low, high in zip(products.name, products.half_flag, products.half_slid,
                                                products.half_band_low, products.half_band_high))
        gap = products.obs_slope_half - products.imposed_slope_half
        shallower, beyond = int((gap < 0).sum()), int((gap < -2 * products.obs_slope_half_se).sum())
        assert beyond < shallower  # the made-up slopes tell the two counts apart
        corner = [t.get_text() for t in ax.texts if t.get_text().startswith('indirect estimates')]
        assert corner == [f'indirect estimates:\n{shallower} of {len(products)} below the 1:1 line;\n'
                          f'{beyond} beyond 2 SE']


# ---------------------------------------------------------------- slopes near C(t)/C(0) = 1/2

PROBIT = SimpleNamespace(cdfA=lambda t: norm.cdf((np.log10(t) - CENTRE) / WIDTH),
                         pA=lambda t: norm.pdf((np.log10(t) - CENTRE) / WIDTH) / (WIDTH * t * np.log(10)))


@pytest.mark.parametrize('model_name, turnover, age', [('lognormal', 10., 1500.), ('powerlaw', 10., 1000.)])
def test_slope_near_half_depends_on_a_over_t_only(model_name, turnover, age):
    """C(t)/C(0) = F(t/T; A/T): multiplying T and A by one factor moves the curve in log time and leaves its slope at
    a fixed level as it was, window fit and local slope alike; a different A/T changes it."""
    levels = np.array([.62, .55, .5, .41, .37])  # the levels of some dates used
    base = check.with_t_and_a(model_name, turnover, age)
    slopes = [check.curve_slope_between(base, check.HALF_WINDOW), check.local_slope_at(base, .5)[0],
              check.level_sampled_slope(base, levels)]
    for factor in (.01, 100.):
        moved = check.with_t_and_a(model_name, factor * turnover, factor * age)
        assert check.local_slope_at(moved, .5)[1] == pytest.approx(factor * check.local_slope_at(base, .5)[1],
                                                                    rel=1e-8)
        assert np.abs(np.subtract([check.curve_slope_between(moved, check.HALF_WINDOW),
                                   check.local_slope_at(moved, .5)[0], check.level_sampled_slope(moved, levels)],
                                  slopes)).max() < 1e-8
    other = check.with_t_and_a(model_name, turnover, 2 * age)
    assert abs(check.local_slope_at(other, .5)[0] - slopes[1]) > 1e-3


def test_window_slope_of_a_known_curve():
    """On C/C0 = 1 - Phi(z), z = (log10 t - 1) / 0.5, the OLS slope over z in [-a, a] (Phi(a) = 0.65) is
    3 I / (2 a^3) / 0.5 per decade, with I = -integral of z Phi(z) dz in closed form; the local slope at 1/2 is
    -phi(0) / 0.5."""
    a = norm.ppf(.65)
    inside = 2 * norm.cdf(a) - 1
    integral = -(a**2 / 2 * inside - (inside - 2 * a * norm.pdf(a)) / 2)
    expected = 3 * integral / (2 * a**3) / WIDTH
    # 201 points against the continuum: within 1.5e-4 relative (1.4e-3 with 21 points: the gap falls as 1/points)
    assert check.curve_slope_between(PROBIT, check.HALF_WINDOW) == pytest.approx(expected, rel=3e-4)
    assert check.curve_slope_between(PROBIT, check.HALF_WINDOW, points=21) != pytest.approx(expected, rel=3e-4)
    assert check.local_slope_at(PROBIT, .5) == pytest.approx((-norm.pdf(0) / WIDTH, 10.))
    # Sampled at two levels, the slope is the secant between the years the curve reaches them
    years = band_years(np.array([.65, .35]))
    assert check.level_sampled_slope(PROBIT, np.array([.65, .35])) == pytest.approx(
        (.35 - .65) / (np.log10(years[1]) - np.log10(years[0])))


def band_years(level):
    """The year at which the probit curve falls to `level`."""
    return 10**(CENTRE + WIDTH * norm.ppf(1 - level))


def test_half_window_takes_the_dates_where_the_curve_is_in_the_band():
    t = np.array([2., 3., 7., 8., 10., 12., 14., 30., 100.])
    keep, flagged, window, levels = check.half_window(t, PROBIT)
    assert keep.tolist() == [False, False, True, True, True, True, True, False, False]
    assert not flagged
    assert window == pytest.approx((band_years(.65), band_years(.35)))
    assert levels == pytest.approx(check.HALF_WINDOW)


def test_half_window_scales_the_curve():
    """The smooth curve is scale x (1 - cdfA): the band is found on the scaled curve."""
    t = np.geomspace(1, 300, 40)
    keep, _, window, levels = check.half_window(t, PROBIT, scale=.9)
    assert levels == pytest.approx(check.HALF_WINDOW)
    assert window == pytest.approx((band_years(.65 / .9), band_years(.35 / .9)))
    assert keep.tolist() == ((t >= window[0]) & (t <= window[1])).tolist()


def test_too_few_dates_widen_the_window_evenly_in_log_time():
    """One date in the band: the window widens by the same factor on both sides until it holds four; the band is
    then what the curve covers over the widened window, cut to the data's span."""
    t = np.array([2., 3., 9., 30., 100., 300.])
    keep, flagged, window, levels = check.half_window(t, PROBIT)
    assert keep.tolist() == [True, True, True, True, False, False]
    widen = np.log10(band_years(.65) / 2)  # the fourth date, 2 years, is the farthest of the four
    assert window == pytest.approx((2., band_years(.35) * 10**widen))
    assert levels == pytest.approx((1 - norm.cdf((np.log10(window[1]) - CENTRE) / WIDTH), 1 - norm.cdf(
        (np.log10(2.) - CENTRE) / WIDTH)))
    assert not flagged


def test_short_series_slides_the_band_and_is_flagged():
    """A curve still above 0.65 at the last date: the band slides to [its lowest level, + 0.30], here the whole
    span; the series is flagged as never reaching 1/2."""
    t = np.array([.5, 1., 2., 3., 4., 5.])
    keep, flagged, window, levels = check.half_window(t, PROBIT)
    lowest = 1 - norm.cdf((np.log10(5.) - CENTRE) / WIDTH)
    assert lowest > .65
    assert keep.all() and flagged
    assert window == (.5, 5.)
    assert levels == pytest.approx((lowest, 1 - norm.cdf((np.log10(.5) - CENTRE) / WIDTH)))


@pytest.mark.parametrize('last, flagged', [(band_years(.55), True), (band_years(.45), False)])
def test_the_flag_is_whether_the_curve_reaches_half(last, flagged):
    """Inside the band but above 1/2 at the last date: flagged; below 1/2: not. The band does not slide in either."""
    t = np.geomspace(2., last, 40)
    _, flag, _, levels = check.half_window(t, PROBIT)
    assert flag == flagged
    assert levels[1] == pytest.approx(.65)


@pytest.mark.parametrize('flag, slid, kind', [(False, False, 'half'), (True, False, 'band'), (True, True, 'slid')])
def test_each_series_is_marked_by_how_near_half_it_gets(flag, slid, kind):
    """Reaches 1/2: filled; reaches the band only: half-filled; the band slid far above 1/2: open. Every name gives
    its band."""
    row = pd.Series(dict(half_flag=flag, half_slid=slid, half_band_low=.677, half_band_high=.9774))
    assert check.half_class(row) == kind
    assert check.HALF_CLASSES[kind][0] == {'half': 'full', 'band': 'left', 'slid': 'none'}[kind]
    assert check.half_name('Colmar', row) == 'Colmar (0.68–0.98)'


def test_caption_names_the_slid_bands_and_the_widened_windows():
    """The caption counts the slid series and names the series whose window widened to hold 4 dates: a band past
    0.65 without sliding (Grignon's 0.606-0.754), or past a slid band's lowest level + 0.30; not a slid band that
    stops short of it (the curve's level at the first date)."""
    table = pd.DataFrame([
        dict(name='Rothamsted', half_flag=False, half_slid=False, half_band_low=.398, half_band_high=.65),
        dict(name='Versailles', half_flag=False, half_slid=False, half_band_low=.353, half_band_high=.65),
        dict(name='Grignon', half_flag=True, half_slid=False, half_band_low=.606, half_band_high=.754),
        dict(name='Colmar', half_flag=True, half_slid=True, half_band_low=.677, half_band_high=.897),
        dict(name='Slid and widened', half_flag=True, half_slid=True, half_band_low=.7, half_band_high=1.05)])
    caption = check.half_caption(table).replace('\n', ' ')
    assert '(2 series)' in caption
    assert 'widened to 4 dates: Grignon, Slid and widened.' in caption
    assert 'Only Rothamsted and Versailles reach 1/2' in caption
