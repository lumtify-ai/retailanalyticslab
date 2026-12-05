"""The leak lock (spec §5, Ruling B6): the decision modules cannot see more than the published data.

Two separate locks, both needed:

1. **The import graph** (a fresh subprocess): after a decision module is loaded, `sys.modules` holds **no**
   engine (the generator `perakende_veri`, the English world `initial_allocation.engine`) and no
   `markdown_calendar.game`, which opens the path's world. Stronger than the AST, because it also sees a
   detour through `importlib`/`getattr`. But it means something only with a **negative control**:
   when `life_cycle_curve.records` (plumbing, imports the engine on purpose) is loaded the same filter must
   really see the engine — if it does not, the module names have drifted and a clean result would pass
   for nothing (a finding carried over from Task 2).
2. **The AST**: the decision modules do not import the forbidden modules and do not read the hidden
   truth's names (`lam`, `gercek`, `gizli_*`, and on the English side the world's door to the generator
   `native`, `hidden_*`, `truth`, `rpt_deviation`). The import graph sees run time, the AST what is
   written: one catches an import in an `if False:` branch, the other an indirect load.

`test_decision_module_list_is_complete` requires every module of the package to be in the decision,
plumbing or measurement list: when a module is added the lock must not silently stay out of scope (adding
it to a list is a decision, not a detail to forget).

Ported from the Turkish `tests/test_sizinti.py`. The English additions: `ordering` (the canonical label
order the curve side sorts by) is a decision module and gets both locks; the English world's door
(`initial_allocation.engine`, `native`) and the English names of the hidden truth (`hidden_*`, `truth`,
`rpt_deviation`) are forbidden beside the generator's own Turkish names.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import life_cycle_curve

PACKAGE = Path(life_cycle_curve.__file__).resolve().parent

# The modules that make the curve and the exposure: published data only (`datatypes` the value types they
# carry, `ordering` the canonical label order).
DECISION_MODULES = ("constants", "datatypes", "ordering", "exposure", "curve")
# Plumbing: may reach the engine (opens the path's published connection), but makes no decision.
PLUMBING_MODULES = ("__init__", "records", "environment")
# Measurement: reads the hidden truth on purpose (referee, metrics, game, story); the decision modules
# cannot import them. `story` reads the hidden truth's trend (`referee.trend`) when it picks the scene: it
# is on the answer side, not the decision side (Task 9).
MEASURE_MODULES = ("referee", "story", "metrics", "game")

# The modules the decision modules do not import (the measurement side and the engine)
FORBIDDEN_MODULES = ("perakende_veri", "initial_allocation.engine", "markdown_calendar.game",
                     "life_cycle_curve.referee", "life_cycle_curve.story", "life_cycle_curve.metrics",
                     "life_cycle_curve.game")
# The hidden truth's names: the engine's cell intensity and hidden tables (the generator's Turkish names),
# the English world's door to the generator and the English names of the hidden truth
FORBIDDEN_NAMES = ("lam", "gercek", "native", "truth", "rpt_deviation")
FORBIDDEN_PREFIXES = ("gizli_", "hidden_")

# Loads the module in a fresh interpreter and prints the names of the modules that pull in the engine
_CODE = """
import importlib
import sys
importlib.import_module({module!r})
print(','.join(sorted(m for m in sys.modules
                      if m in ('markdown_calendar.game', 'initial_allocation.engine')
                      or m.split('.')[0] == 'perakende_veri')))
"""


def _engine_modules(module: str) -> list[str]:
    r = subprocess.run([sys.executable, "-c", _CODE.format(module=module)],
                       capture_output=True, text=True, check=True)
    return [m for m in r.stdout.strip().split(",") if m]


@pytest.mark.parametrize("module", DECISION_MODULES)
def test_decision_module_does_not_pull_the_engine(module):
    assert _engine_modules(f"life_cycle_curve.{module}") == []


def test_negative_control_plumbing_pulls_the_engine():
    """The proof that the filter really matches: `records` pulls the engine and the lock sees it."""
    m = _engine_modules("life_cycle_curve.records")
    assert "markdown_calendar.game" in m and "initial_allocation.engine" in m
    assert any(name.split(".")[0] == "perakende_veri" for name in m)


def _imports(tree: ast.Module) -> list[str]:
    """Every import name the module writes (dotted; `from x import y` → `x.y` too)."""
    names = []
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names += [a.name for a in d.names]
        elif isinstance(d, ast.ImportFrom):
            root = d.module or ""
            names.append(root)
            names += [f"{root}.{a.name}" for a in d.names]
    return names


def _read_names(tree: ast.Module) -> set[str]:
    names = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Name):
            names.add(d.id)
        elif isinstance(d, ast.Attribute):
            names.add(d.attr)
        elif isinstance(d, ast.arg):
            names.add(d.arg)
        elif isinstance(d, ast.keyword) and d.arg:
            names.add(d.arg)
    return names


@pytest.mark.parametrize("module", DECISION_MODULES)
def test_decision_module_has_no_forbidden_import(module):
    tree = ast.parse((PACKAGE / f"{module}.py").read_text(encoding="utf-8"))
    for name in _imports(tree):
        for forbidden in FORBIDDEN_MODULES:
            assert not (name == forbidden or name.startswith(forbidden + ".")), f"{module}: {name}"


@pytest.mark.parametrize("module", DECISION_MODULES)
def test_decision_module_does_not_read_hidden_names(module):
    names = _read_names(ast.parse((PACKAGE / f"{module}.py").read_text(encoding="utf-8")))
    assert not (names & set(FORBIDDEN_NAMES)), f"{module}: {names & set(FORBIDDEN_NAMES)}"
    assert not [a for a in names if a.startswith(FORBIDDEN_PREFIXES)], module


def test_ast_lock_really_catches_the_forbidden(tmp_path):
    """The lock's own negative control: in a module with a forbidden import and name both are seen."""
    bad = ast.parse("from perakende_veri.v4 import talep\nimport markdown_calendar.game\n"
                    "from initial_allocation import engine\n"
                    "def f(d, w):\n    return talep.lam(d) + d.gizli_talep + d.gercek + w.native.lam"
                    " + w.hidden_truth\n")
    names = _imports(bad)
    assert any(a == "perakende_veri.v4" or a.startswith("perakende_veri") for a in names)
    assert "markdown_calendar.game" in names and "initial_allocation.engine" in names
    read = _read_names(bad)
    assert {"lam", "gercek", "native"} <= read and "gizli_talep" in read and "hidden_truth" in read


def test_decision_module_list_is_complete():
    """When a module is added to the package the lock's scope does not widen by itself: the list must
    hold."""
    on_disk = {y.stem for y in PACKAGE.glob("*.py")}
    listed = set(DECISION_MODULES) | set(PLUMBING_MODULES) | set(MEASURE_MODULES)
    assert on_disk == listed, (f"the lock list is short or long: only on disk {on_disk - listed}, "
                               f"only in the list {listed - on_disk}")


def test_measure_module_is_forbidden():
    """Writing a module into `MEASURE_MODULES` silences the completeness alarm but defends nothing: a
    measurement module must also be in `FORBIDDEN_MODULES` so the decision modules cannot import it
    (writing it into the list does not forbid the import)."""
    forbidden = set(FORBIDDEN_MODULES)
    missing = {f"life_cycle_curve.{m}" for m in MEASURE_MODULES} - forbidden
    assert not missing, f"a measurement module is not forbidden to the decision modules: {sorted(missing)}"
