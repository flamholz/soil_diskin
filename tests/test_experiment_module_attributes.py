"""Every attribute an experiment reads from another project module must exist there.

The merge with main removed names from modules that sibling experiments still read
(`bulk_powerlaw_alpha_rmse.calibration`, a module alias main's shared calibration
replaced). Such a read fails only when the script reaches that line, so this test
reads every `alias.attr` statically and checks it on the imported module.
"""
import ast
import importlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ('notebooks', 'soil_diskin')


def module_aliases(tree):
    """Map each local name bound to a project module to that module's dotted name."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split('.')[0] in PROJECT:
            for name in node.names:
                full = f'{node.module}.{name.name}'
                try:
                    if importlib.util.find_spec(full):
                        aliases[name.asname or name.name] = full
                except ModuleNotFoundError:
                    pass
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
            module = importlib.import_module(aliases[node.value.id])
            if not hasattr(module, node.attr):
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
