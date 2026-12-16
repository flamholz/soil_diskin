"""Record the files a run's Python processes open under results/ and figures/.

soil_diskin.experimental.experiment_run puts this folder first on PYTHONPATH and names a
trace folder in EXPERIMENT_TRACE_DIR; every Python process of the step (the script, its
joblib workers, a Snakemake run and its scripts) then appends one line per open, rename
or replace under the repository's results/ and figures/ to <trace folder>/<pid>.tsv:
"r<TAB>path<TAB>time" for a read, "w<TAB>path<TAB>time" for a write, the time in nanoseconds
(time.time_ns, one clock for every process on the machine, so a step's processes can be put
in one order). Without that variable it does nothing.
Files opened by C libraries (netCDF, HDF5) are not seen.
"""
import os
import sys
import time

_folder = os.environ.get('EXPERIMENT_TRACE_DIR')
if _folder:
    _root = os.environ['EXPERIMENT_TRACE_ROOT']
    _watched = tuple(os.path.join(_root, name) + os.sep for name in ('results', 'figures'))
    _log = open(os.path.join(_folder, f'{os.getpid()}.tsv'), 'a', buffering=1)
    _WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def _path(value):
        if isinstance(value, int):
            return None
        try:
            path = os.path.abspath(os.fsdecode(os.fspath(value)))
        except TypeError:
            return None
        return path if path.startswith(_watched) else None

    def _record(kind, value):
        path = _path(value)
        if path and not os.path.isdir(path):  # a folder opened (shutil.rmtree, a dir fd) is no file read or written
            _log.write(f'{kind}\t{path}\t{time.time_ns()}\n')

    def _hook(event, args):
        if event == 'open':
            path, mode, flags = args
            writes = any(c in mode for c in 'wax+') if isinstance(mode, str) else bool((flags or 0) & _WRITE_FLAGS)
            _record('w' if writes else 'r', path)
        elif event == 'os.rename':  # os.rename and os.replace
            _record('w', args[1])

    sys.addaudithook(_hook)
