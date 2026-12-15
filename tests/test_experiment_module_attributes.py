"""Every attribute an experiment reads from another project module must exist there.

The merge with main removed names from modules that sibling experiments still read
(`bulk_powerlaw_alpha_rmse.calibration`, a module alias main's shared calibration
replaced). Such a read fails only when the script reaches that line, so this test
reads every `alias.attr` statically and checks it against what the module's source
defines. No module is imported: some read pipeline data at their top level, which
a fresh clone does not have.
"""
import ast
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ('notebooks', 'soil_diskin')


def module_path(dotted):
    """The file (module) or folder (package) of a project module, or None; found without importing."""
    base = ROOT.joinpath(*dotted.split('.'))
    if base.with_suffix('.py').is_file():
        return base.with_suffix('.py')
    return base if base.is_dir() else None


@cache
def defined_names(dotted):
    """Names a project module binds at its top level, read from its source; a package's submodules too."""
    path = module_path(dotted)
    names = {'__file__', '__name__', '__doc__', '__spec__', '__loader__', '__package__', '__dict__', '__path__'}
    if path.is_dir():
        names |= {child.stem for child in path.glob('*.py')} | {child.name for child in path.iterdir() if child.is_dir()}
        path = path / '__init__.py'
        if not path.is_file():
            return names
    tree = ast.parse(path.read_text())

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            for child in ast.walk(node):  # `global x` in a function binds a module name
                if isinstance(child, ast.Global):
                    names.update(child.names)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.Import):
            names.update(alias.asname or alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == '*' and node.level == 0 and module_path(node.module or ''):
                    names.update(defined_names(node.module))
                else:
                    names.add(alias.asname or alias.name)
        if not isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for child in ast.iter_child_nodes(node):
                visit(child)
    visit(tree)
    return names


def module_aliases(tree):
    """Map each local name bound to a project module to that module's dotted name."""
    aliases = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
                and node.module.split('.')[0] in PROJECT):
            for name in node.names:
                full = f'{node.module}.{name.name}'
                if module_path(full):
                    aliases[name.asname or name.name] = full
        elif isinstance(node, ast.Import):
            for name in node.names:
                if name.name.split('.')[0] in PROJECT and name.asname:
                    aliases[name.asname] = name.name
        elif (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
              and getattr(node.value.func, 'id', '') == 'import_module' and node.value.args
              and isinstance(node.value.args[0], ast.Constant) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)):
            aliases[node.targets[0].id] = node.value.args[0].value
    return aliases


def missing_attributes(source):
    """Return 'alias.attr' strings in source whose module lacks attr."""
    tree = ast.parse(source)
    aliases = module_aliases(tree)
    missing = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            names = defined_names(aliases[node.value.id])
            if node.attr not in names and '__getattr__' not in names:
                missing.append(f'{node.value.id}.{node.attr} (line {node.lineno})')
    return missing


def test_the_check_finds_a_removed_attribute():
    source = ('from notebooks.experimental import bulk_powerlaw_alpha_rmse as bulk\n'
              'path = bulk.calibration.DATA_PATH\n')
    assert missing_attributes(source) == ['bulk.calibration (line 2)']


def test_the_check_accepts_a_present_attribute():
    source = ('from notebooks.experimental import bulk_powerlaw_alpha_rmse as bulk\n'
              'path = bulk.DATA_PATH\n')
    assert missing_attributes(source) == []


def test_the_check_runs_no_module_body():
    """A fresh clone has no pipeline data, and some modules read it when imported: rothamsted_model_selection
    (seen fail) and fig3_julia (its sibling) read tables at their top level. The check must read their
    source, not run it, and still see what they define."""
    import sys
    names = ['notebooks.experimental.rothamsted_model_selection', 'notebooks.experimental.fig3_julia']
    for name in names:
        sys.modules.pop(name, None)
    source = ('from notebooks.experimental.rothamsted_model_selection import fallow\n'
              'from notebooks.experimental import rothamsted_model_selection as selection, fig3_julia\n'
              'x = selection.lognormal, fig3_julia.all_sites, fig3_julia.not_defined_there\n')
    assert missing_attributes(source) == ['fig3_julia.not_defined_there (line 3)']
    assert [name for name in names if name in sys.modules] == []


def test_every_cross_module_attribute_exists():
    found = {}
    for path in sorted((ROOT / 'notebooks').rglob('*.py')) + sorted((ROOT / 'soil_diskin').rglob('*.py')):
        try:
            source = path.read_text()
            ast.parse(source)
        except SyntaxError:  # notebook exports with IPython magics are not modules
            continue
        missing = missing_attributes(source)
        if missing:
            found[str(path.relative_to(ROOT))] = missing
    assert found == {}
