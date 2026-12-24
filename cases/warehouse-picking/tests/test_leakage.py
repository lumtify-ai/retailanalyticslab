"""The leakage lock: arm modules see only their input, never the measurement or the hidden truth.

`constants.ARM_MODULES` (and the arm modules added later) import from the case only other arm modules and, from `engine`, only its
constants (`FREE`); they do not import `perakende_veri` at all, use no dynamic import, and no name in `constants.FORBIDDEN_NAMES`
appears in them as a name, an attribute, an argument or a word of a string (docstrings included).
"""

import ast
import re
from pathlib import Path

import pytest

import warehouse_picking
from warehouse_picking import constants, engine

PACKAGE = Path(warehouse_picking.__file__).parent
# written after the long run: in the lists of `constants` they would change the arm key
ARM = constants.ARM_MODULES + ("priority", "arrival")
MEASURING = constants.MEASURE_MODULES + ("added_later", "decomposition", "combination", "engine")
FREE = {name for name in vars(engine) if name.isupper() and not name.startswith("_") and name not in ("SEARCH_SEC", "LAYER_SEED", "TR_LAYER", "EN_LAYER")}
DYNAMIC = {"importlib", "import_module", "__import__"}


def words(tree: ast.Module, module: str) -> set[str]:
    out, queue = set(), [tree]
    while queue:
        d = queue.pop()
        if module == "constants" and isinstance(d, ast.AnnAssign) and getattr(d.target, "id", "") == "FORBIDDEN_NAMES":
            continue  # the list itself
        for a in ("id", "attr", "arg", "name", "asname"):
            if isinstance(x := getattr(d, a, None), str):
                out.add(x)
        if isinstance(d, ast.Constant) and isinstance(d.value, str):
            out |= set(re.findall(r"\w+", d.value))
        queue.extend(ast.iter_child_nodes(d))
    return out


def violations(source: str, module: str = "") -> list[str]:
    tree, out = ast.parse(source), []
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            out += [f"import {a.name}" for a in d.names if a.name.split(".")[0] in ("perakende_veri", "warehouse_picking")]
        elif isinstance(d, ast.ImportFrom):
            top = (d.module or "").split(".")[0]
            if d.level == 0:
                out += [f"import {d.module}"] if top in ("perakende_veri", "warehouse_picking") else []
            elif d.level > 1 or top == "":
                out += [f"import {a.name}" for a in d.names if d.level > 1 or a.name not in ARM]
            elif top == "engine":
                out += [f"engine.{a.name}" for a in d.names if a.name not in FREE]
            elif top not in ARM:
                out.append(f"import {top}")
    return sorted(out) + sorted(f"name {x}" for x in words(tree, module) & (constants.FORBIDDEN_NAMES | DYNAMIC))


@pytest.mark.parametrize("module", ("__init__", *ARM))
def test_arm_modules_do_not_reach_the_measurement(module):
    assert violations((PACKAGE / f"{module}.py").read_text(encoding="utf-8"), module) == []


def test_every_module_is_on_one_side():
    assert not set(ARM) & set(MEASURING)
    assert {p.stem for p in PACKAGE.glob("*.py")} - {"__init__"} == set(ARM) | set(MEASURING)


@pytest.mark.parametrize("source, expected", [
    ("from perakende_veri.lojistik import gizli\n", "import perakende_veri.lojistik"),
    ("import perakende_veri.lojistik.olc\n", "import perakende_veri.lojistik.olc"),
    ("from . import measure\n", "import measure"),
    ("from .engine import hidden_truth\n", "engine.hidden_truth"),
    ("from .engine import SEARCH_SEC\n", "engine.SEARCH_SEC"),
    ("from .chunk import Chunk\n", "import chunk"),
    ("import importlib\n", "name importlib"),
    ("def f(d):\n    return d['walk_m']\n", "name walk_m"),
    ("def f(missed_cutoff=0):\n    pass\n", "name missed_cutoff"),
])
def test_the_lock_catches_what_it_forbids(source, expected):
    assert expected in violations(source)
