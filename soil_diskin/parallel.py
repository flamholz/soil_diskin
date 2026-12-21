"""Run a function over many calls in joblib's worker processes, sending the function by module and name.

A function defined in the module Python runs as its main program (`python -m`, a script) is `__main__.f` to
pickle: joblib sends it by value, and what it uses that cannot go by value (a function of the program wrapped
by functools.cache, say) goes by reference to `__main__`, which in a worker is joblib's own launcher. The worker
then fails with "Can't get attribute ... on <module 'joblib.externals.loky.backend.popen_loky_posix'>" (items 62
and 67, 2026-12-19). run_parallel sends only the function's module and qualified name; each worker imports the
module, so its `if __name__ == '__main__'` block does not run, and looks the function up there.
"""
from __future__ import annotations

import sys
from functools import reduce
from importlib import import_module
from pathlib import Path

from joblib import Parallel, delayed

__all__ = ['run_parallel']


def run_parallel(function, calls, n_jobs=1, **options):
    """[function(*args) for args in calls], run by joblib.Parallel(n_jobs, **options).

    `function` is a function defined at the top level of a module, or of the program Python runs (by `python -m`
    or as a script, whose module the workers import by its name or its file's name). Each item of `calls` is the
    tuple of positional arguments of one call. Results come back in the order of `calls`.
    """
    module, name = _address(function)
    return Parallel(n_jobs=n_jobs, **options)(delayed(_call)(module, name, *args) for args in calls)


def _address(function):
    """The importable module and qualified name of `function`."""
    module, name = function.__module__, function.__qualname__
    if '<locals>' in name or '<lambda>' in name:
        raise ValueError(f'{name} is not defined at the top level of a module: workers cannot look it up')
    if module == '__main__':
        main = sys.modules['__main__']
        spec = getattr(main, '__spec__', None)
        if spec is not None and spec.name != '__main__':
            module = spec.name  # python -m package.module
        elif Path(getattr(main, '__file__', None) or '-').is_file():  # stdin's __file__ is '<stdin>'
            module = Path(main.__file__).stem  # python path/to/module.py: its folder is sys.path[0], also in workers
        else:
            raise ValueError(f'{name} is defined in a program read from stdin or -c, which workers cannot import: '
                             'define it in a module')
    return module, name


def _call(module, name, *args):
    return reduce(getattr, name.split('.'), import_module(module))(*args)
