"""The leakage lock: the modules that build an arm see neither the measurement nor the hidden truth.

The arm modules (`constants.ARM_MODULES`):

- import nothing from `perakende_veri`, `warehouse_picking` or `warehouse_slotting`; from this package only one another and, from `engine`, only its free names
  (`engine.FREE`: constants and the slot lookup). An allowed module can import only allowed ones, so the rule carries over by itself;
- do not reach another module through a chain of attributes on a package name (`returns_consolidation.measure.x`);
- use no dynamic import;
- do not name the hidden truth, the record of what happened or the returns measurement, as a name, an attribute, an argument or a word of a string.

The lock is static: `engine` loads the generator, so at run time the engine is in `sys.modules` for every module.
"""

import ast
import re
from pathlib import Path

import pytest

import returns_consolidation
from returns_consolidation import constants as s
from returns_consolidation import engine

PACKAGE = Path(returns_consolidation.__file__).resolve().parent
NAME = "returns_consolidation"
ALLOWED = {"perakende_veri": (), "warehouse_picking": (), "warehouse_slotting": (),
           NAME: (*(f"{NAME}.{m}" for m in s.ARM_MODULES), *(f"{NAME}.engine.{x}" for x in engine.FREE))}
DYNAMIC = {"importlib", "import_module", "__import__"}
FORBIDDEN = re.compile(r"hidden_truth|HiddenTruth|gizli_gercek|returns_processing_actual|measure_returns")
ON_DISK = {p.stem for p in PACKAGE.glob("*.py")} - {"__init__"}


def _base(d: ast.ImportFrom) -> str:
    return ".." if d.level > 1 else ".".join([NAME] * d.level + ([d.module] if d.module else []))


def _imported(tree: ast.Module) -> tuple[set[str], dict[str, str]]:
    """The full names imported (`a.b` for `from a import b`) and the names they bind."""
    names, bound = set(), {}
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            for a in d.names:
                names.add(a.name)
                bound[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(d, ast.ImportFrom):
            for a in d.names:
                full = _base(d) if a.name == "*" else f"{_base(d)}.{a.name}"
                names.add(full)
                bound[a.asname or a.name] = full
    return names, bound


def _chains(tree: ast.Module, bound: dict[str, str]) -> set[str]:
    """The full name of every outermost `name.attr.attr…` whose root is bound by an import."""
    inner, out = {id(d.value) for d in ast.walk(tree) if isinstance(d, ast.Attribute)}, set()
    for d in ast.walk(tree):
        if id(d) in inner or not isinstance(d, (ast.Attribute, ast.Name)):
            continue
        parts = []
        while isinstance(d, ast.Attribute):
            parts.append(d.attr)
            d = d.value
        if isinstance(d, ast.Name) and d.id in bound:
            out.add(".".join([bound[d.id], *reversed(parts)]))
    return out


def _words(tree: ast.Module) -> set[str]:
    out = set()
    for d in ast.walk(tree):
        for field in ("id", "attr", "arg", "name", "asname", "module"):
            if isinstance(x := getattr(d, field, None), str):
                out |= set(re.findall(r"\w+", x))
        if isinstance(d, ast.Constant) and isinstance(d.value, str):
            out |= set(re.findall(r"\w+", d.value))
    return out


def _not_allowed(name: str) -> bool:
    allowed = ALLOWED.get(name.split(".")[0])
    return name.startswith("..") or (allowed is not None and not any(name == i or name.startswith(i + ".") for i in allowed))


def violations(code: str) -> set[str]:
    tree = ast.parse(code)
    (names, bound), words = _imported(tree), _words(tree)
    return ({f"import {a}" for a in names if _not_allowed(a)} | {f"chain {z}" for z in _chains(tree, bound) if _not_allowed(z)}
            | {f"name {a}" for a in words if a in DYNAMIC or FORBIDDEN.fullmatch(a)})


@pytest.mark.parametrize("module", ("__init__", *s.ARM_MODULES))
def test_arm_modules_do_not_reach_the_measurement(module):
    assert violations((PACKAGE / f"{module}.py").read_text(encoding="utf-8")) == set()


def test_every_module_is_on_one_side():
    both = (*s.ARM_MODULES, *s.MEASURE_MODULES)
    assert len(set(both)) == len(both) and ON_DISK == set(both)


def test_the_measurement_is_not_free():
    assert not {"measure_returns", "read_layer", "published_hours", "engine_table", "engine_plan"} & set(engine.FREE)
    assert set(engine.FREE) <= set(engine.__all__)


@pytest.mark.parametrize("code, expected", [
    ("from perakende_veri.lojistik import sabitler\n", "import perakende_veri.lojistik.sabitler"),
    ("from warehouse_picking.inputs import workday\n", "import warehouse_picking.inputs.workday"),
    ("from warehouse_slotting import arms\n", "import warehouse_slotting.arms"),
    ("import returns_consolidation.inputs\nx = returns_consolidation.measure.f\n", "chain returns_consolidation.measure.f"),
    ("from . import measure\n", "import returns_consolidation.measure"),
    ("from .engine import measure_returns\n", "import returns_consolidation.engine.measure_returns"),
    ("from . import engine\n", "import returns_consolidation.engine"),
    ("from .. import x\n", "import ...x"),
    ("from importlib import import_module as im\n", "name importlib"),
    ("def f(d):\n    '''reads hidden_truth.'''\n", "name hidden_truth"),
    ("x = f'{p}/returns_processing_actual.parquet'\n", "name returns_processing_actual"),
])
def test_the_lock_catches_what_it_forbids(code, expected):
    assert expected in violations(code)


def test_the_lock_lets_the_allowed_through():
    code = ("import numpy as np\nfrom retail_analytics import order\nfrom . import zoning\nfrom .engine import CART_VOLUME_DM3, slot_on\n"
            "from .constants import CAL\nx = (np.ndarray, zoning.by_aisle, 'return_arrival')\n")
    assert violations(code) == set()
