"""Leak lock (spec Global Constraints): the decision modules import neither the hidden truth nor the measurement
side, and do not read hidden fields.

**Classification.** Every `.py` of the package is in exactly one set:

    DECISION      constants, ordering, source, measures, eligibility,     (the arms' decision code)
                  forecast, rule, model, plan
    SIMULATION    __init__, policy, simulation                            (case code in the run key)
    MEASUREMENT   referee, metrics, game, story                           (may touch the hidden truth)

A new module goes into a list first (`test_every_module_classified`).

**DECISION lock** (AST). Forbidden imports: `perakende_veri`, `initial_allocation.engine`,
`initial_allocation.policy`, every broken_sizes module outside DECISION (`referee`, `simulation`, `policy`,
`metrics`, `game`, `story` and unknown ones), dynamic import (`import_module`, `__import__`). Forbidden names
(name, attribute, argument, keyword or constant string): the generator's hidden fields in its own names, `lam`,
`esneklik*`, `gercek*`, `gizli_*`, and their English faces `truth*`, `elasticity*`, `cell_elasticity`,
`hidden_*`; and the door to the generator's own objects, `native`.

**Closure lock** (`sys.modules` in a fresh process). The AST sees only this package's files; the decision modules
lean on other packages (`markdown_calendar.learning`, the shared package, `initial_allocation.ordering`). With
every decision module imported, `perakende_veri`, Initial allocation's modules other than its canonical order
(`initial_allocation.ordering`), and the measurement and simulation modules must not be loaded.

**`policy` lock.** It takes the hook's type (`Transfers`) from Initial allocation's English engine
(`initial_allocation.engine`, the English face of the generator's `Transferler`) and nothing else; it touches
neither the generator, nor the measurement modules, nor any decision code.

**Hidden fields.** Of the whole case (the package and the case root's scripts) only the `referee` reads the
world's hidden fields (spec §0, R22); the `native` door to the generator's objects is opened only by the referee
and by the simulation, which hands it to the engine's run.

What the static scan does not catch (left to code review): `vars(...)`, `__dict__`, `getattr` with a non-constant
string, `exec` / `eval`, splitting and joining a string.

Ported from the Turkish `tests/test_sizinti.py`. English differences: the decision set also holds `ordering` (the
English edition's canonical order; it imports `initial_allocation.ordering`, which the closure lock allows); the
Turkish `politika` took its type from `perakende_veri.v4.politika`, the English `policy` from
`initial_allocation.engine`; the hidden-field test is added for the referee rule the English modules state.
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

import broken_sizes
from broken_sizes import simulation

PACKAGE = Path(broken_sizes.__file__).resolve().parent
PACKAGE_NAME = "broken_sizes"
CASE_ROOT = PACKAGE.parent
ROOT_SCRIPTS = ("analysis.py", "report.py", "scenarios.py")

DECISION = frozenset({"constants", "ordering", "source", "measures", "eligibility", "forecast", "rule", "model",
                      "plan"})
SIMULATION = frozenset({"__init__", "policy", "simulation"})
MEASUREMENT = frozenset({"referee", "metrics", "game", "story"})

FORBIDDEN_IMPORTS = ("perakende_veri", "initial_allocation.engine", "initial_allocation.policy")
FORBIDDEN_FULL_NAMES = frozenset({"lam", "cell_elasticity", "native"})
FORBIDDEN_PREFIXES = ("esneklik", "gercek", "gizli_", "elasticity", "truth", "hidden_")
HIDDEN_STRING = re.compile(r"(?:gizli|hidden)_[a-z]")
DYNAMIC_IMPORTS = frozenset({"import_module", "__import__"})
# Initial allocation's modules a decision module may load: the package itself and its canonical order
IA_ALLOWED = frozenset({"initial_allocation", "initial_allocation.ordering"})
# The world's hidden fields as the referee reads them (behind `World.native`), and the door itself
WORLD_HIDDEN = re.compile(r"^(?:lam|esneklik.*|kampanya_takvimi|cell_elasticity|elasticity.*|gizli_.*|hidden_.*)$")
DOORS = frozenset({"native"})


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _under(name: str, root: str) -> bool:
    return name == root or name.startswith(root + ".")


def imports(path: Path) -> set[str]:
    """The full module names the file imports (relative names resolve under `broken_sizes`; `from m import a`
    gives both `m` and `m.a`)."""
    names: set[str] = set()
    for d in ast.walk(_tree(path)):
        if isinstance(d, ast.Import):
            names |= {a.name for a in d.names}
        elif isinstance(d, ast.ImportFrom):
            base = ".".join([PACKAGE_NAME] + ([d.module] if d.module else [])) if d.level else (d.module or "")
            names.add(base)
            names |= {f"{base}.{a.name}" for a in d.names}
    return names


def dynamic_imports(path: Path) -> list[str]:
    found = []
    for d in ast.walk(_tree(path)):
        if isinstance(d, ast.Call):
            f = d.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if name in DYNAMIC_IMPORTS:
                found.append(name)
    return found


def _forbidden_name(name: str) -> bool:
    return name in FORBIDDEN_FULL_NAMES or name.startswith(FORBIDDEN_PREFIXES)


def names_read(path: Path) -> list[str]:
    """Name, attribute, argument, keyword and (non-docstring) constant string values."""
    tree = _tree(path)
    for d in ast.walk(tree):
        if isinstance(d, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(d):
            d.body = d.body[1:]
    names = []
    for d in ast.walk(tree):
        if isinstance(d, ast.Name):
            names.append(d.id)
        elif isinstance(d, ast.Attribute):
            names.append(d.attr)
        elif isinstance(d, ast.arg):
            names.append(d.arg)
        elif isinstance(d, ast.keyword) and d.arg:
            names.append(d.arg)
        elif isinstance(d, ast.Constant) and isinstance(d.value, str):
            names += [d.value] if _forbidden_name(d.value) else re.findall(HIDDEN_STRING, d.value)
    return names


def attributes(path: Path) -> list[str]:
    """The attribute names the file reads (`x.name`)."""
    return [d.attr for d in ast.walk(_tree(path)) if isinstance(d, ast.Attribute)]


def present() -> set[str]:
    return {p.stem for p in PACKAGE.glob("*.py")}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def test_every_module_classified():
    """Every present module is in exactly one set; the sets are disjoint; every name of the lists exists as a
    file."""
    assert not (DECISION & SIMULATION or DECISION & MEASUREMENT or SIMULATION & MEASUREMENT)
    classified = DECISION | SIMULATION | MEASUREMENT
    assert present() <= classified, f"unclassified module: {sorted(present() - classified)}"
    for name in present():
        assert sum(name in k for k in (DECISION, SIMULATION, MEASUREMENT)) == 1, name
    assert classified - {"__init__"} <= present() and "__init__" in present()


def test_simulation_lists_same_as_classification():
    """`simulation.SIMULATION_MODULES` = SIMULATION; `RUN_EXCLUDED` = DECISION + MEASUREMENT (only simulation code
    enters the key, the decision code through the plan's identity)."""
    assert set(simulation.SIMULATION_MODULES) == SIMULATION
    assert set(simulation.RUN_EXCLUDED) == DECISION | MEASUREMENT


# ---------------------------------------------------------------------------
# DECISION lock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(DECISION))
def test_decision_module_import_lock(name):
    path = PACKAGE / f"{name}.py"
    taken = imports(path)
    forbidden = [a for a in taken if any(_under(a, y) for y in FORBIDDEN_IMPORTS)]
    assert not forbidden, f"{name}.py forbidden import: {forbidden}"
    inside = {a.split(".")[1] for a in taken if a.startswith(PACKAGE_NAME + ".")}
    assert inside <= DECISION, f"{name}.py imports a non-decision module: {sorted(inside - DECISION)}"
    assert not dynamic_imports(path), f"{name}.py dynamic import"


@pytest.mark.parametrize("name", sorted(DECISION))
def test_decision_module_hidden_name_lock(name):
    path = PACKAGE / f"{name}.py"
    assert not [a for a in names_read(path) if _forbidden_name(a) or HIDDEN_STRING.match(a)], name


def test_decision_closure_in_a_fresh_process():
    """The whole import closure of the decision modules (other packages included), in a fresh process: no module
    leading to the hidden truth or the measurement side is loaded. The closure itself is tested too:
    `markdown_calendar.learning` must be loaded."""
    code = (f"import importlib, sys; [importlib.import_module('{PACKAGE_NAME}.' + m) for m in {sorted(DECISION)!r}]; "
            "print(' '.join(sorted(sys.modules)))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", cwd=PACKAGE.parent,
                       check=True)
    loaded = set(r.stdout.split())
    assert "markdown_calendar.learning" in loaded and f"{PACKAGE_NAME}.model" in loaded
    roots = ("perakende_veri",
             *(f"markdown_calendar.{m}"
               for m in ("referee", "story", "metrics", "game", "policy", "policy_ablation", "simulation")),
             *(f"{PACKAGE_NAME}.{m}" for m in (SIMULATION | MEASUREMENT) - {"__init__"}))
    forbidden = sorted(a for a in loaded
                       if any(_under(a, k) for k in roots)
                       or (_under(a, "initial_allocation") and a not in IA_ALLOWED))
    assert not forbidden, f"forbidden module in the decision closure: {forbidden}"


def test_lock_catches_a_violation(tmp_path):
    """The scanner itself: a forbidden import, a forbidden name and a dynamic import are caught, a docstring is
    free."""
    path = tmp_path / "bad.py"
    path.write_text('"""lam elasticity hidden_x"""\nimport perakende_veri.v4.politika\n'
                    'from initial_allocation import engine\nfrom broken_sizes import referee\nimport importlib\n'
                    'x = w.lam\nf(truth_table=1)\ny = "hidden_demand"\nv = "gizli_kayip"\n'
                    'z = importlib.import_module("a")\n', encoding="utf-8")
    taken = imports(path)
    assert {"perakende_veri.v4.politika", "initial_allocation.engine", "broken_sizes.referee"} <= taken
    assert [a for a in taken if any(_under(a, y) for y in FORBIDDEN_IMPORTS)]
    names = names_read(path)
    assert "lam" in names and "truth_table" in names and "hidden_demand" in names and "gizli_kayip" in names
    assert "elasticity" not in names                       # in the docstring
    assert dynamic_imports(path) == ["import_module"]
    path.write_text('"""lam"""\nimport numpy as np\nfrom broken_sizes import plan\nlamb = 1\n', encoding="utf-8")
    assert not [a for a in names_read(path) if _forbidden_name(a)] and not dynamic_imports(path)


# ---------------------------------------------------------------------------
# policy lock
# ---------------------------------------------------------------------------


def test_policy_takes_only_the_engine_transfers():
    """`policy` takes from `initial_allocation` only `initial_allocation.engine.Transfers`; it takes neither the
    generator, nor the measurement modules, nor the decision modules."""
    path = PACKAGE / "policy.py"
    taken = imports(path)
    ia = {a for a in taken if _under(a, "initial_allocation")}
    assert ia == {"initial_allocation.engine", "initial_allocation.engine.Transfers"}, sorted(ia)
    assert not [a for a in taken if _under(a, "perakende_veri") or _under(a, "markdown_calendar")], sorted(taken)
    assert not [a for a in taken if a.startswith(PACKAGE_NAME + ".")], sorted(taken)
    assert not dynamic_imports(path)


# ---------------------------------------------------------------------------
# hidden fields: only the referee (English edition)
# ---------------------------------------------------------------------------


def test_hidden_fields_only_in_the_referee():
    """The world's hidden fields (`lam`, `esneklik_hucre`, the promotion calendar behind `World.native`) are read
    only by `referee.py`; the `native` door is opened only by the referee and the simulation (the engine's run).
    The other measurement modules may read the run's `truth` table (measurement data), not the world."""
    files = {p.name: p for p in PACKAGE.glob("*.py")} | {n: CASE_ROOT / n for n in ROOT_SCRIPTS}
    assert all(p.is_file() for p in files.values())
    readers = {name for name, p in files.items() if any(WORLD_HIDDEN.match(a) for a in attributes(p))}
    assert readers == {"referee.py"}
    openers = {name for name, p in files.items() if DOORS & set(attributes(p))}
    assert openers == {"referee.py", "simulation.py"}
