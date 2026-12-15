"""Shared test helpers for inputs that are not in git.

A fresh clone has no downloaded data and no pipeline results. A test that needs
one of them calls require_inputs() with the repository-relative paths it reads,
and is skipped, with the Snakemake rule that makes each missing file, when any
is absent. Only the paths listed in UNTRACKED_INPUTS may be required this way,
so a file that should be in the clone still fails loudly when it is missing.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Repository-relative path -> the Snakemake rule (in ROOT/Snakefile) that downloads or makes it.
UNTRACKED_INPUTS = {
    'data/CLM5_global_simulation/soildepth.mat': 'download_CLM45_conf',
    'data/CLM5_global_simulation/global_demo_in.nc': 'download_CLM45_conf',
    'data/atmospheric_radiocarbon/hua_2022_monthly.xls': 'download_hua_2022_monthly',
    'data/atmospheric_radiocarbon/graven_2017_supplement.zip': 'download_graven_2017',
    'data/balesdent_2018/balesdent_2018_raw.xlsx': 'download_balesdent_data',
    'data/fujisaki2026/soc.csv': 'download_fujisaki2026',
    'data/fujisaki2026/site_metadata.csv': 'download_fujisaki2026',
    'data/model_params/JSBACH/JSBACH_S3_tas.nc': 'download_jsbach_data',
    'data/model_params/JSBACH/JSBACH_S3_pr.nc': 'download_jsbach_data',
    'data/model_params/JSBACH/JSBACH_S3_npp.nc': 'download_jsbach_data',
    'results/processed_balesdent_2018.csv': 'preprocess_balesdent',
    'results/all_sites_14C_turnover.csv': 'turnover_14C',
    'results/israd/israd_profiles.csv': 'preprocess_israd',
    'results/fujisaki2026/bare_fallow_soc.csv': 'preprocess_fujisaki2026',
}


def missing_inputs(*paths):
    """The listed untracked inputs that are absent, as 'path (`snakemake ... rule`)' strings."""
    __tracebackhide__ = True  # report skips at the calling test
    undeclared = [path for path in paths if path not in UNTRACKED_INPUTS]
    if undeclared:
        raise KeyError(f'{undeclared} not in UNTRACKED_INPUTS (tests/conftest.py); '
                       'add each with the Snakemake rule that makes it')
    return [f'{path} (make it with `snakemake --cores 1 {UNTRACKED_INPUTS[path]}`)'
            for path in paths if not (ROOT / path).exists()]


def require_inputs(*paths):
    """Skip the calling test unless every one of these untracked inputs exists."""
    __tracebackhide__ = True
    missing = missing_inputs(*paths)
    if missing:
        pytest.skip('needs ' + '; '.join(missing) + ', which is not in git')


def require_wolframscript():
    """Skip the calling test unless wolframscript is on PATH."""
    __tracebackhide__ = True
    if shutil.which('wolframscript') is None:
        pytest.skip('needs wolframscript on PATH (Wolfram Engine or Mathematica)')
    # On PATH is not enough: an unactivated install exits non-zero on any code.
    check = subprocess.run(['wolframscript', '-code', '1+1'], capture_output=True, text=True, timeout=60)
    if check.returncode != 0 or check.stdout.strip() != '2':
        pytest.skip(f'wolframscript does not run here (exit {check.returncode}): '
                    f'{(check.stdout + check.stderr).strip()[:120]}')
