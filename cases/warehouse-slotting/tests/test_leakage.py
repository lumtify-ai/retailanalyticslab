"""The leakage lock: the modules that build a slotting see neither the measurement nor the hidden truth.

The slotting modules (`constants.SLOTTING_MODULES`):

- import nothing from `perakende_veri`; from `warehouse_picking` only the side that builds plans (scanned by that case's own lock); from this package only one
  another and, from `engine`, only its constants (`FREE`). An allowed module can import only allowed ones, so the rule carries over by itself;
- do not reach another module through a chain of attributes on a package name (`warehouse_picking.measure.x`);
- use no dynamic import;
- do not name the hidden truth or the return tables, as a name, an attribute, an argument or a word of a string; `picking_actual` is in `search` only (`engine`
  holds its path).

The lock is static: `engine` loads the generator, so at run time the engine is in `sys.modules` for every module.
"""

import ast
import re
from pathlib import Path

import pytest

import warehouse_slotting
from warehouse_picking import constants as pconstants
from warehouse_slotting import constants as s
from warehouse_slotting import engine

PACKAGE = Path(warehouse_slotting.__file__).resolve().parent
NAME = "warehouse_slotting"
# `priority` and `arrival` are not in the lists of the picking case, but its test scans them as arm modules
PLAN_SIDE = pconstants.ARM_MODULES + ("priority", "arrival")
FREE = tuple(x for x in engine.__all__ if x != "EN_LAYER")
ALLOWED = {"perakende_veri": (), "warehouse_picking": tuple(f"warehouse_picking.{m}" for m in PLAN_SIDE),
           NAME: (*(f"{NAME}.{m}" for m in s.SLOTTING_MODULES), *(f"{NAME}.engine.{x}" for x in FREE))}
DYNAMIC = {"importlib", "import_module", "__import__"}
FORBIDDEN = re.compile(r"hidden_truth|HiddenTruth|gizli_gercek|return_arrival|returns_processing_actual")
ACTUAL, ACTUAL_READER = {"picking_actual", "PICKING_ACTUAL_FILE"}, "search"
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


def violations(code: str, module: str) -> set[str]:
    tree = ast.parse(code)
    (names, bound), words = _imported(tree), _words(tree)
    return ({f"import {a}" for a in names if _not_allowed(a)} | {f"chain {z}" for z in _chains(tree, bound) if _not_allowed(z)}
            | {f"name {a}" for a in words if a in DYNAMIC or FORBIDDEN.fullmatch(a) or (a in ACTUAL and module != ACTUAL_READER)})


@pytest.mark.parametrize("module", ("__init__", *s.SLOTTING_MODULES))
def test_slotting_modules_do_not_reach_the_measurement(module):
    assert violations((PACKAGE / f"{module}.py").read_text(encoding="utf-8"), module) == set()


def test_every_module_is_on_one_side():
    both = (*s.SLOTTING_MODULES, *s.MEASURE_MODULES, "engine")
    assert len(set(both)) == len(both) and ON_DISK == set(both)


@pytest.mark.parametrize("code, expected", [
    ("from perakende_veri.lojistik import sabitler\n", "import perakende_veri.lojistik.sabitler"),
    ("from warehouse_picking.combination import FULL_PLAIN\n", "import warehouse_picking.combination.FULL_PLAIN"),
    ("from warehouse_picking.engine import SEARCH_SEC\n", "import warehouse_picking.engine.SEARCH_SEC"),
    ("import warehouse_picking.inputs\nx = warehouse_picking.measure.f\n", "chain warehouse_picking.measure.f"),
    ("from . import chunk\n", "import warehouse_slotting.chunk"),
    ("from .engine import EN_LAYER\n", "import warehouse_slotting.engine.EN_LAYER"),
    ("from . import engine\n", "import warehouse_slotting.engine"),
    ("from .. import x\n", "import ...x"),
    ("from importlib import import_module as im\n", "name importlib"),
    ("def f(d):\n    '''reads hidden_truth.'''\n", "name hidden_truth"),
    ("x = f'{p}/picking_actual.parquet'\n", "name picking_actual"),
])
def test_the_lock_catches_what_it_forbids(code, expected):
    assert expected in violations(code, "arms")


def test_the_lock_lets_the_allowed_through():
    code = ("import numpy as np\nfrom warehouse_picking import inputs, priority\nfrom warehouse_picking.arms import ARMS\nfrom . import slotting\n"
            "from .engine import WALK_SPEED\nfrom .constants import CAL\nx = (np.ndarray, inputs.workday, slotting.digest, ARMS['K0'].plan)\n")
    assert violations(code, "arms") == set()
    assert violations("x = 'picking_actual'\n", "search") == set()
