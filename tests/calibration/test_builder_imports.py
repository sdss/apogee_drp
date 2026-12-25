"""Every builder module that apogee_drp.apred.makecal loads on demand imports.

makecal imports each build_* function only when that product is built, so
an import error in a builder module would otherwise show up only then.
"""

import ast
import importlib
from pathlib import Path

import pytest

import apogee_drp.apred.makecal as makecal

SOURCE = Path(makecal.__file__).read_text()


def _builder_imports():
    """(module, name) of every ``from .cal.<module> import <name>`` in makecal."""
    found = set()
    for node in ast.walk(ast.parse(SOURCE)):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and (node.module or "").startswith("cal."):
            for alias in node.names:
                found.add((node.module, alias.name))
    return sorted(found)


def test_builder_imports_found():
    assert len(_builder_imports()) >= 18


@pytest.mark.parametrize("module,name", _builder_imports())
def test_builder_module_imports(module, name):
    mod = importlib.import_module("apogee_drp.apred." + module)
    assert hasattr(mod, name)


def test_every_registered_type_has_a_builder():
    for caltype, spec in makecal.BUILDERS.items():
        assert callable(spec.function), caltype
