import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebooks.fig4 import plot_panel


def test_counts_pairs_and_draws_only_soilgrids_scenarios_in_the_correct_direction():
    data = pd.DataFrame({'fnew_obs': [.1, .3, .5, np.nan], 'predicted_fnew': [.2, .4, .8, .6],
        'stock_source': ['Balesdent Layers', 'SoilGrids backfill', 'SoilGrids backfill', 'SoilGrids backfill'],
        'predicted_fnew_05': [.1, .7, .6, .3], 'predicted_fnew_95': [.3, .2, np.nan, .9]})
    fig, ax = plt.subplots()
    metrics = plot_panel(ax, data, 'fnew_obs', 'stock_source', 'Layers', 'blue')
    assert metrics['N'] == 3 and metrics['soilgrids_N'] == 2
    assert metrics['soilgrids_errorbars_N'] == 2 and metrics['soilgrids_both_scenarios_N'] == 1
    np.testing.assert_allclose(metrics['RMSE'], np.sqrt((.1**2+.1**2+.3**2)/3))
    segments = ax.containers[0].lines[2][0].get_segments()
    np.testing.assert_allclose(segments, [[[.3, .2], [.3, .7]], [[.5, .6], [.5, .8]]])
    plt.close(fig)
