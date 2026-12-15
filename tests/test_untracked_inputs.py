"""require_inputs() in tests/conftest.py: skips only for declared untracked inputs, naming how to make them."""
import re

import pytest

import tests.conftest as conftest


def test_every_declared_input_names_a_rule_in_the_snakefile():
    rules = set(re.findall(r'^rule (\w+):', (conftest.ROOT / 'Snakefile').read_text(), flags=re.M))
    assert set(conftest.UNTRACKED_INPUTS.values()) <= rules


def test_missing_input_skips_with_its_path_and_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(conftest, 'ROOT', tmp_path)
    monkeypatch.setattr(conftest, 'UNTRACKED_INPUTS', {'data/present.csv': 'make_present', 'data/absent.csv': 'make_absent'})
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/present.csv').write_text('x\n')
    conftest.require_inputs('data/present.csv')  # does not skip
    with pytest.raises(pytest.skip.Exception, match=r'data/absent\.csv .*snakemake --cores 1 make_absent'):
        conftest.require_inputs('data/present.csv', 'data/absent.csv')


def test_undeclared_input_is_an_error_not_a_skip():
    with pytest.raises(KeyError, match='UNTRACKED_INPUTS'):
        conftest.require_inputs('data/14C_atm_annot.csv')
