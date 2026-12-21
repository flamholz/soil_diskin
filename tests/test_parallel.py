"""run_parallel sends a function of the program Python runs as __main__ to joblib's workers by module and name."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# A program whose own function calls a functools.cache function of its own, as the twin-width census did on
# 2026-12-19. Sent to joblib directly (CALL_DIRECT), the cached function goes by reference to __main__, which in a
# worker is joblib's launcher: "Can't get attribute 'factor' on <module '...popen_loky_posix'>".
PROGRAM = '''
from functools import cache

from scipy.special import exp1

from joblib import Parallel, delayed
from soil_diskin.parallel import run_parallel


@cache
def factor(scale):
    return scale


def term(x, scale):
    return float(exp1(x)) * factor(scale)


if __name__ == '__main__':
    print(sum({call}))
'''
CALL_HELPER = 'run_parallel(term, [(x, 2.) for x in (1., 2., 3.)], n_jobs=2)'
CALL_DIRECT = 'Parallel(n_jobs=2)(delayed(term)(x, 2.) for x in (1., 2., 3.))'
EXPECTED = 2 * (0.21938393439552029 + 0.04890051070806112 + 0.013048381094197039)  # 2 (E1(1) + E1(2) + E1(3))


def run_program(folder, call, as_module):
    package = folder / 'jobs'
    package.mkdir(exist_ok=True)
    (package / '__init__.py').write_text('')
    (package / 'program.py').write_text(PROGRAM.format(call=call))
    command = ['-m', 'jobs.program'] if as_module else [str(package / 'program.py')]
    return subprocess.run([sys.executable, *command], cwd=folder, capture_output=True, text=True, timeout=300,
                          env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin'})


@pytest.mark.parametrize('as_module', [True, False], ids=['python -m', 'script'])
def test_a_function_of_the_main_program_runs_in_workers(tmp_path, as_module):
    done = run_program(tmp_path, CALL_HELPER, as_module)
    assert done.returncode == 0, done.stderr
    assert float(done.stdout) == pytest.approx(EXPECTED, rel=1e-12)


def test_a_program_read_from_stdin_is_refused_with_its_reason():
    program = PROGRAM.replace("if __name__ == '__main__':", 'if True:').format(call=CALL_HELPER)
    done = subprocess.run([sys.executable, '-'], input=program, capture_output=True, text=True, timeout=300,
                          env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin'})
    assert done.returncode == 1
    assert 'read from stdin or -c' in done.stderr
