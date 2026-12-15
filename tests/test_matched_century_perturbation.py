import numpy as np

from notebooks.experimental.matched_century_perturbation import simulate


def test_input_step_from_matched_equilibria():
    paths, diagnostics = simulate(np.array([0., 100., 1e8]), input_factor=1.5)
    summary = diagnostics.set_index("model")
    assert set(summary.index) == {"CENTURY", "Lognormal"}

    # Turnover and stock age quantiles from Sierra et al.'s tabQ95.tex (one decimal).
    np.testing.assert_allclose(
        summary.loc["CENTURY", ["turnover_years", "t50_years", "t95_years"]].astype(float),
        [382.5, 814.5, 17981.4], atol=0.05, rtol=0,
    )
    np.testing.assert_allclose(
        summary.loc["Lognormal", ["t50_years", "t95_years"]].astype(float),
        [1059.4584, 30288.3103], rtol=1e-5,
    )
    np.testing.assert_allclose(summary.turnover_years, 382.49270143, rtol=1e-8)
    np.testing.assert_allclose(summary.baseline_fraction_modern, 0.73673563725, atol=1e-8, rtol=0)
    assert (summary.t50_years < summary.t95_years).all()
    assert (summary.t95_years < summary.t99_years).all()

    # At 100 yr, independent Radau integration (CENTURY) and adaptive Gaussian
    # integration over resident log rates (lognormal) check both transients.
    checks = {
        "CENTURY": (409.87171571, 0.7539694733),
        "Lognormal": (409.68456318, 0.7538683338),
    }
    for model, (stock_100, fm_100) in checks.items():
        path = paths[paths.model == model].set_index("years")
        baseline = summary.loc[model]
        np.testing.assert_allclose(
            path.loc[[0., 100., 1e8], "carbon_stock"],
            [baseline.turnover_years, stock_100, 1.5 * baseline.turnover_years], rtol=1e-7,
        )
        np.testing.assert_allclose(
            path.loc[[0., 100., 1e8], "fraction_modern"],
            [baseline.baseline_fraction_modern, fm_100, baseline.baseline_fraction_modern],
            atol=1e-7, rtol=0,
        )
        np.testing.assert_allclose(path.radiocarbon_inventory, path.carbon_stock * path.fraction_modern)


def test_constant_input_control():
    paths, diagnostics = simulate(np.array([0., 100., 1000.]), input_factor=1.)
    for _, path in paths.groupby("model"):
        np.testing.assert_allclose(path.carbon_stock, path.carbon_stock.iloc[0])
        np.testing.assert_allclose(path.fraction_modern, path.fraction_modern.iloc[0])
    assert diagnostics[["t50_years", "t95_years", "t99_years"]].isna().all().all()
