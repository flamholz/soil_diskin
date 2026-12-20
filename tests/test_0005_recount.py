"""Decision note 0005's recount labels a table by one tolerance per cell, not by a relative size alone."""
import importlib.util

import pandas as pd
import pytest

from soil_diskin.experimental.experiment_run import ROOT

spec = importlib.util.spec_from_file_location('recount', ROOT / 'docs/decisions/0005-recount.py')
recount = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recount)


def csv(**columns):
    return pd.DataFrame(columns).to_csv(index=False).encode()


@pytest.mark.parametrize('committed, item27, label', [
    # fig4b_powerlaw_alpha1_vegetation_age_by_depth.csv's first row: 14 relative, a real move of 0.0024.
    ({'error': [0.002531, 0.5]}, {'error': [0.000164, 0.5]}, 'differ'),
    ({'error': [1e-17, 0.5]}, {'error': [0.0, 0.5]}, 'within tolerance'),  # noise at zero, infinite relative
    ({'mu': [1.0 + 1e-14, 2.0]}, {'mu': [1.0, 2.0]}, 'within tolerance'),
    ({'mu': [1.0, float('nan')]}, {'mu': [1.0, float('nan')]}, 'same values'),
    ({'mu': [1.0, float('nan')]}, {'mu': [1.0, 2.0]}, 'differ'),
    ({'name': ['a']}, {'name': ['b']}, 'differ'),
])
def test_a_table_is_labelled_by_each_cell_s_absolute_and_relative_tolerance(committed, item27, label):
    status, detail = recount.values(csv(**committed), csv(**item27), '.csv')
    assert status == label, detail


def test_a_difference_names_its_absolute_and_relative_size():
    status, detail = recount.values(csv(error=[0.002531]), csv(error=[0.000164]), '.csv')
    assert (status, detail) == ('differ', 'error: 1 cells, max abs 0.00237, max rel 14.4')
