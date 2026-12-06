"""Leak lock (spec §1, plan Global Constraints): the decision modules cannot see more than the published data.

The decision modules (`DECISION_MODULES`: those that build the cut decision and its inputs) do not:

- import the engine (`perakende_veri`), the other cases' modules that open the world
  (`initial_allocation.engine`, `initial_allocation.game`, `markdown_calendar.game`) or this package's
  measurement side (`MEASUREMENT_MODULES`: `referee`, `metrics`, `game`, `simulation`, `wrapper`, `story`,
  `report`);
- read the hidden truth's names: the generator's own `lam`, `gercek`, `IKAME_PAYI`, `gizli_*` and their English
  faces `truth`, `SUBSTITUTION_SHARE`, `hidden_*` (as a name, attribute, argument, keyword or exactly that
  string, for example `getattr(w, "IKAME_PAYI")`).

Three locks, all three needed:

1. **AST import scan** (relative imports and `importlib.import_module` / `__import__` with a constant string
   included); an import inside the package is **transitive**: if a decision module imports another module of
   the package, that module's imports are scanned too.
2. **AST name scan**: the forbidden names.
3. **Import graph** (a fresh subprocess): once a decision module is loaded, the engine is not in
   `sys.modules`. It catches the indirect load the AST cannot see (through a shared package); it means
   something only with the **negative control**: once `simulation` is loaded, the same filter must see the
   engine.

`__init__` is the package itself and loads with every decision module: it is scanned under the decision rules
and kept out of both lists. Every other module of the package is in exactly one of the two lists
(`test_decision_module_list_complete`); a module listed but not written yet is not an error (Ruling R-PF1:
`rule` and `model` came in Task 5), every decision module that exists is scanned.

What the scanner does NOT catch (the static scan's limit; left to code review): `vars(x)` / `x.__dict__[...]`,
`getattr` with a non-constant string, `exec` / `eval`, handing an object that carries a hidden value as an
argument under a public name (the oracle arms take the hidden input from the referee as an argument anyway; the
source of that input is Task 7's job).

Ported from the Turkish `tests/test_sizinti.py`. English differences: the decision list also holds `ordering`
(the English edition's canonical order; in the run key, so not in `simulation.RUN_EXCLUDED`); the forbidden
names hold the English faces of the hidden names besides the generator's own.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import sku_rationalisation

PACKAGE = Path(sku_rationalisation.__file__).resolve().parent
PACKAGE_NAME = "sku_rationalisation"

DECISION_MODULES = ("constants", "ordering", "source", "demand_transfer", "rule", "model")
# The measurement and simulation side: imports the engine or reads the hidden truth on purpose
MEASUREMENT_MODULES = ("simulation", "wrapper", "referee", "metrics", "game", "story", "report")

FORBIDDEN_MODULES = ("perakende_veri", "initial_allocation.engine", "initial_allocation.game",
                     "markdown_calendar.game") + tuple(f"{PACKAGE_NAME}.{m}" for m in MEASUREMENT_MODULES)
FORBIDDEN_NAMES = ("lam", "gercek", "IKAME_PAYI", "truth", "SUBSTITUTION_SHARE")
FORBIDDEN_PREFIXES = ("gizli_", "hidden_")


def _exists(m: str) -> bool:
    return (PACKAGE / f"{m}.py").is_file()


SCANNED = ("__init__",) + tuple(m for m in DECISION_MODULES if _exists(m))


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def _imports(tree: ast.Module) -> set[str]:
    """Every import name written: `from m import a` gives both `m` and `m.a`; relative names are resolved under
    the package; `import_module("x")` / `__import__("x")` with a constant string count too."""
    names: set[str] = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names |= {a.name for a in d.names}
        elif isinstance(d, ast.ImportFrom):
            base = (".".join([PACKAGE_NAME] + ([d.module] if d.module else [])) if d.level
                    else d.module or "")
            names.add(base)
            names |= {f"{base}.{a.name}" for a in d.names}
        elif isinstance(d, ast.Call):
            f = d.func
            dynamic = (isinstance(f, ast.Attribute) and f.attr == "import_module") or (
                isinstance(f, ast.Name) and f.id in ("__import__", "import_module"))
            if dynamic and d.args and isinstance(d.args[0], ast.Constant) and isinstance(d.args[0].value, str):
                names.add(d.args[0].value)
    return names


def _names_read(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Name):
            names.add(d.id)
        elif isinstance(d, ast.Attribute):
            names.add(d.attr)
        elif isinstance(d, ast.arg):
            names.add(d.arg)
        elif isinstance(d, ast.keyword) and d.arg:
            names.add(d.arg)
        elif isinstance(d, ast.alias):
            names.add(d.asname or d.name.split(".")[-1])
        elif isinstance(d, ast.Constant) and isinstance(d.value, str) and d.value.isidentifier():
            names.add(d.value)                    # getattr(x, "IKAME_PAYI"), df["truth"]
    return names


def _tree(m: str) -> ast.Module:
    return ast.parse((PACKAGE / f"{m}.py").read_text(encoding="utf-8"), filename=f"{m}.py")


def _closure(m: str) -> set[str]:
    """The transitive closure of `m` and the package modules it imports (only those on disk)."""
    seen, queue = set(), [m]
    while queue:
        x = queue.pop()
        if x in seen or not _exists(x):
            continue
        seen.add(x)
        for name in _imports(_tree(x)):
            p = name.split(".")
            if p[0] == PACKAGE_NAME and len(p) > 1:
                queue.append(p[1])
    return seen


def _forbidden(name: str) -> str | None:
    return next((y for y in FORBIDDEN_MODULES if name == y or name.startswith(y + ".")), None)


def _violations(tree: ast.Module) -> list[str]:
    imports = sorted(f"import {a}" for a in _imports(tree) if _forbidden(a))
    read = _names_read(tree)
    names = sorted(f"name {a}" for a in read if a in FORBIDDEN_NAMES or a.startswith(FORBIDDEN_PREFIXES))
    return imports + names


# ---------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", SCANNED)
def test_decision_module_has_no_forbidden_import_or_name(module):
    """A decision module and every module it imports from the package (transitively) hold no forbidden import
    or name."""
    for m in sorted(_closure(module)):
        assert m not in MEASUREMENT_MODULES, f"{module} → {m} (a measurement module)"
        assert _violations(_tree(m)) == [], f"{module} → {m}"


def test_ast_lock_really_catches_the_forbidden():
    """The lock's own negative control: every forbidden form shows."""
    bad = ast.parse(
        "from perakende_veri.v4 import talep\n"
        "from . import referee\n"
        "from .metrics import contribution\n"
        "import importlib\n"
        "o = importlib.import_module('sku_rationalisation.game')\n"
        "from initial_allocation import engine\n"
        "def f(d, lam=1):\n"
        "    x = getattr(d, 'IKAME_PAYI') + getattr(d, 'SUBSTITUTION_SHARE')\n"
        "    return d.gizli_talep + d.hidden_demand + d['gercek'] + d['truth'] + x\n")
    found = _violations(bad)
    for expected in ("import perakende_veri.v4", "import sku_rationalisation.referee",
                     "import sku_rationalisation.metrics", "import sku_rationalisation.game",
                     "import initial_allocation.engine", "name lam", "name IKAME_PAYI", "name gizli_talep",
                     "name gercek", "name SUBSTITUTION_SHARE", "name hidden_demand", "name truth"):
        assert expected in found, (expected, found)
    clean = ast.parse("from sku_rationalisation import source, constants\nimport pandas as pd\n"
                      "def f(lamba, gercekci, truthful):\n    return lamba + gercekci + truthful\n")
    assert _violations(clean) == []


def test_closure_is_transitive(tmp_path, monkeypatch):
    """A forbidden import through an intermediate module of the package shows too (decision → middle →
    referee)."""
    for name, code in {"__init__": "", "decision": "from sku_rationalisation import middle\n",
                       "middle": "from sku_rationalisation import referee\n", "referee": "IKAME_PAYI = 1\n"}.items():
        (tmp_path / f"{name}.py").write_text(code, encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "PACKAGE", tmp_path)
    assert _closure("decision") == {"decision", "middle", "referee"}
    assert _violations(_tree("middle")) == ["import sku_rationalisation.referee"]


def test_decision_module_list_complete():
    """Every module of the package (but `__init__`) is in `DECISION_MODULES` or `MEASUREMENT_MODULES` exactly
    once; a module listed but not yet on disk is not an error (R-PF1), every decision module that exists is
    scanned."""
    assert len(set(DECISION_MODULES)) == len(DECISION_MODULES)
    assert len(set(MEASUREMENT_MODULES)) == len(MEASUREMENT_MODULES)
    assert not set(DECISION_MODULES) & set(MEASUREMENT_MODULES)
    on_disk = {y.stem for y in PACKAGE.glob("*.py")} - {"__init__"}
    listed = set(DECISION_MODULES) | set(MEASUREMENT_MODULES)
    assert on_disk <= listed, f"module not in the lock's lists: {sorted(on_disk - listed)}"
    assert set(SCANNED) == {"__init__"} | (set(DECISION_MODULES) & on_disk)
    assert {"constants", "source", "demand_transfer"} <= set(SCANNED)


def test_measurement_module_in_forbidden_list():
    """Writing a module into `MEASUREMENT_MODULES` silences the completeness alarm; the module must also be
    forbidden to the decision modules."""
    missing = {f"{PACKAGE_NAME}.{m}" for m in MEASUREMENT_MODULES} - set(FORBIDDEN_MODULES)
    assert not missing


def test_consistent_with_simulation_run_excluded_list():
    """The decision modules do not enter the simulation key (`RUN_EXCLUDED`; Ruling R6): the arm's decision
    enters the key through the multiplier identity. (`constants` and the English `ordering` are in the key.)"""
    from sku_rationalisation import simulation
    assert set(DECISION_MODULES) - {"constants", "ordering"} <= set(simulation.RUN_EXCLUDED)


# ---------------------------------------------------------------------------
# Import graph (a fresh subprocess)
# ---------------------------------------------------------------------------

_CODE = """
import importlib
import sys
importlib.import_module({module!r})
print(','.join(sorted(m for m in sys.modules
                      if m.split('.')[0] == 'perakende_veri' or m in {forbidden!r})))
"""


def _engine_modules(module: str) -> list[str]:
    forbidden = sorted(FORBIDDEN_MODULES)
    r = subprocess.run([sys.executable, "-c", _CODE.format(module=module, forbidden=forbidden)],
                       capture_output=True, text=True, check=True, cwd=PACKAGE.parent)
    return [m for m in r.stdout.strip().split(",") if m]


@pytest.mark.parametrize("module", [m for m in SCANNED if m != "__init__"])
def test_decision_module_does_not_pull_the_engine(module):
    assert _engine_modules(f"{PACKAGE_NAME}.{module}") == []


def test_negative_control_simulation_pulls_the_engine():
    """Proof that the filter really matches: `simulation` pulls the engine and the lock sees it."""
    m = _engine_modules(f"{PACKAGE_NAME}.simulation")
    assert any(name.split(".")[0] == "perakende_veri" for name in m)
    assert f"{PACKAGE_NAME}.simulation" in m and "initial_allocation.engine" in m
