import numpy as np
import pandas as pd

from notebooks.experimental.scaled_fl_radiocarbon import fl_predictions
from notebooks.experimental.scaled_lognormal_radiocarbon import ln_predictions
from notebooks.experimental.kinetics_plot import ROOT
from soil_diskin.experimental.lognormal import inner_integral, single_pool_radiocarbon_peak
from soil_diskin.constants import LAMBDA_14C
from soil_diskin.experimental.radiocarbon import decayed_atmospheric_peak, scaled_fraction_modern
from soil_diskin.radiocarbon_utils import load_atm14c


def test_scaled_radiocarbon_targets_and_bomb_enrichment():
    # Bulk row 1 and depth row 333 from the 5 km cohort. Scalar historical
    # refits give the two reference values at c_T=1.65, c_Ar=2.1.
    data = pd.DataFrame({
        "turnover_years": [10.81692818657814, 2.7814056590709213],
        "fm": [0.9132275730928526, 1.1213296768188477],
        "Duration_labeling": [35., 4.],
    })
    atmosphere = load_atm14c(ROOT / "data/14C_atm_annot.csv")
    # Before the merge with main the references were .29582751279901254 and
    # .2018475578701661, with the atmosphere held at mean_R (the mean of the last
    # 50k rows, 1.359) beyond the record. Main holds it at the last value,
    # tail_fm = 1.5285, which moves both by about -5e-7; with the old tail the
    # old references are reproduced to 3e-10.
    for predict, reference in [(fl_predictions, .2958270544674845),
                               (ln_predictions, .20184706865805657)]:
        output = predict(data, 1.65, [.42, 2.1], atmosphere)
        assert np.isfinite(output[0]).all()  # negative apparent age can be fitted
        np.testing.assert_allclose(output[1, 0], reference, atol=2e-8, rtol=0)
        assert np.isnan(output[1, 1])  # enriched target above the attainable maximum


def test_lognormal_bomb_peak_is_independent_of_record_order():
    # Schwartz rows 1528 and 1558 share a turnover and radiocarbon target.
    # Both fit on the falling limb of the bomb peak, at different labeling times.
    data = pd.DataFrame({
        "turnover_years": [6.4470529804895325] * 2,
        "fm": [1.0591516033172608] * 2,
        "Duration_labeling": [40., 1000.],
    })
    atmosphere = load_atm14c(ROOT / "data/14C_atm_annot.csv")
    scale = [1.4962356560944337]
    output = ln_predictions(data, .1, scale, atmosphere)
    assert np.isfinite(output).all()
    reversed_output = ln_predictions(data.iloc[::-1], .1, scale, atmosphere)
    np.testing.assert_allclose(output, reversed_output[:, ::-1], atol=1e-12)


def test_scale_distance_from_decayed_bomb_peak():
    data = pd.DataFrame({"fm": [.525887, 1.12133], "turnover_years": [33.16, 2.78],
                         "Duration_labeling": [35., 4.]})
    atm = load_atm14c(ROOT / "data/14C_atm_annot.csv")
    peak = decayed_atmospheric_peak(atm)
    np.testing.assert_allclose(peak, 1.9433 * np.exp(-36 * LAMBDA_14C), rtol=1e-14)
    targets = scaled_fraction_modern(data.fm, [.5, 1., 2.], peak)
    np.testing.assert_array_equal(targets[1], data.fm)
    np.testing.assert_allclose(targets[[0, 2]], [np.sqrt(peak * data.fm), data.fm**2 / peak])
    for predict in (fl_predictions, ln_predictions):
        scaled = predict(data, 1., [1., 2., 10.], atm, reference_fm=peak)
        np.testing.assert_allclose(scaled[0], predict(data, 1., [1.], atm)[0], atol=2e-9)
        direct = predict(data.assign(fm=data.fm**2 / peak), 1., [1.], atm)[0]
        np.testing.assert_allclose(scaled[1], direct, atol=2e-9)
        assert np.isfinite(scaled).all()


def test_soil_bomb_peak_uses_a_mixed_age_distribution():
    atm = load_atm14c(ROOT / "data/14C_atm_annot.csv")
    peak, turnover = single_pool_radiocarbon_peak(atm)
    np.testing.assert_allclose([peak, turnover], [1.21234124, 22.24261], rtol=2e-6)
    rate = 1 / turnover
    np.testing.assert_allclose(peak, rate * inner_integral(atm, rate + LAMBDA_14C))
    fm = np.array([.525887, 1., 1.12133])
    half, identity, twice = scaled_fraction_modern(fm, [.5, 1., 2.], peak)
    assert np.all((twice < fm) & (fm < half) & (half < peak))
    np.testing.assert_array_equal(identity, fm)


def test_the_fl_search_takes_the_broadest_width_at_the_four_twin_cells():
    # The four cells of the bare-fallow error maps whose fit took the narrower of two exact widths before item 67.
    # The Balesdent scan keeps its own search (note 0006): a complete search on a fine mesh, keeping the broadest.
    from notebooks.experimental.bare_fallow_imposed_check import ATMOSPHERE_CSV
    from notebooks.experimental.scaled_fl_radiocarbon import _atmosphere, _broad_roots
    from tests.test_bare_fallow_ar_turnover_scan import NARROWER_TWINS
    quadrature = _atmosphere(load_atm14c(ATMOSPHERE_CSV, reference_year=2000.))
    for turnover, fm, narrower, broadest in NARROWER_TWINS:
        log_t = np.log(turnover)
        width = np.expm1(_broad_roots(np.array([log_t]), np.array([[fm]]), quadrature, int(np.floor(log_t)), 7))
        np.testing.assert_allclose(width[0, 0], broadest, rtol=1e-8)  # its Fm tolerance, 2e-10
        assert width[0, 0] - narrower > .05
