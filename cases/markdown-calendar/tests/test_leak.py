"""Leak lock (spec §0/11-12, §9; Global Constraints): the decision modules import neither the hidden truth
nor the measurement side, and do not read hidden fields.

Decision modules (`DECISION_MODULES`): `constants`, `source`, `learning`, `forecast`, `model`, `policy`,
`ordering`. One not written yet is skipped; the file is locked the moment it is added to the package (a
module added to the list later is scanned too).

**Forbidden imports** (`FORBIDDEN_IMPORTS`): `perakende_veri` (the v4 generator and engine: the hidden truth),
`retail_lab_data` (the glossary that relabels the generator's output: only the engine and measurement code
use it), every module of the measurement side (`MEASURE_MODULES`: simulation, referee, metrics, game, story;
also the names of the case root's scripts, `analysis`, `report`, `scenarios`, `site_demo`, and the planned
`runner`), `initial_allocation.engine` (Initial allocation's English engine: the generator's door, the
`truth` table) and every module of `initial_allocation` that reaches it through its own imports
(`initial_allocation.game`, …; computed from that package's AST), and `retail_analytics.referee`. Every
module of the package must be classified in the decision, ablation or measurement list
(`test_every_module_is_classified`). The scan is transitive: `policy` -> `runner` -> `perakende_veri` is a
violation; the package's `__init__.py` runs on every import, so it is in every decision module's reach. Of the
measurement modules only `referee` reaches the world's hidden fields (`HIDDEN_TOUCHERS`; spec §4.1): it opens
the engine's `World.native` door to the generator's `lam` and `esneklik_hucre`; the simulation goes through
the engine's `run` and opens no door; the other measurement modules may read the run's `truth` table.

**Forbidden attribute names** (`x.name`, `getattr/hasattr/setattr(x, "name")` with a constant string): the
generator's hidden fields in its own (Turkish) names, `lam`, `esneklik`, `esneklik_hucre`, `gercek`,
`ilk_siparisler`, the prefixes `gizli_`, `sapma_`; their English faces `truth` (the run's hidden truth),
`initial_orders`, `rpt_deviation` (the only hidden field the English World exposes), `elasticity`,
`cell_elasticity`, `elasticity_cell`, the prefix `hidden_`; and the two doors to the raw generator objects,
`native` and `raw`. `promotion_elasticity` / `markdown_elasticity` are not forbidden: they are the shared
estimator's public outputs (spec §0/10). A string constant naming a hidden table (`gizli_…`, `hidden_…`) is
forbidden too (docstrings excepted).

What the scanner does NOT catch (the limit of a static scan; left to code review): `vars(...)`,
`__dict__`, `getattr` with a non-constant string, `exec` / `eval`, splitting and joining a string, walking a
table dict key by key.

Ported from the Turkish `tests/test_sizinti.py` (the same rules; the English doors from
`cases/initial-allocation/tests/test_leak.py`).
"""

import ast
import re
from pathlib import Path

import initial_allocation
import pytest

import markdown_calendar
from markdown_calendar import simulation

PACKAGE = Path(markdown_calendar.__file__).resolve().parent
PACKAGE_NAME = "markdown_calendar"
CASE_ROOT = PACKAGE.parent
IA_PACKAGE = Path(initial_allocation.__file__).resolve().parent

DECISION_MODULES = ("constants", "source", "learning", "forecast", "model", "policy", "ordering")
# Ruling R24: the decision side's decomposition arms; the same lock as the decision modules (forbidden imports
# and hidden fields), but not in `simulation.SIMULATION_MODULES` (its code digest is in the arm's `parameters()`).
ABLATION_MODULES = ("policy_ablation",)
LOCKED = DECISION_MODULES + ABLATION_MODULES
# The measurement side. Every `.py` of the package must be in DECISION_MODULES, ABLATION_MODULES or
# MEASURE_MODULES (`__init__` counts as the decision side and is locked); a new module goes into a list first.
MEASURE_MODULES = ("simulation", "referee", "metrics", "game", "story")
# Other measurement names: the case root's scripts and a planned runner; if one appears as a file inside the
# package the classification test forces it into MEASURE_MODULES. The names are forbidden already.
MEASURE_EXTRA_NAMES = ("runner", "report", "scenarios", "analysis", "site_demo")
ROOT_SCRIPTS = ("analysis.py", "report.py", "scenarios.py", "site_demo.py")


def _under(name: str, root: str) -> bool:
    return name == root or name.startswith(root + ".")


def imports(path: Path, package_name: str) -> set[str]:
    """The full module names the file imports (relative names resolve under `package_name`;
    `from m import a` gives both `m` and `m.a`; `import_module` / `__import__` with a constant string)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ".".join([package_name] + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            names.add(base)
            names |= {f"{base}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Call):
            f = node.func
            dynamic = (isinstance(f, ast.Attribute) and f.attr == "import_module") or (
                isinstance(f, ast.Name) and f.id in ("__import__", "import_module"))
            if dynamic and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                names.add(node.args[0].value)
    return names


def _engine_reachers() -> tuple[str, ...]:
    """The modules of `initial_allocation` whose in-package import closure reaches `engine` (the engine
    itself included)."""
    modules = {p.stem: p for p in IA_PACKAGE.glob("*.py")}
    imported = {name: imports(p, "initial_allocation") for name, p in modules.items()}

    def reaches(root: str) -> bool:
        seen, queue = {root}, [root]
        while queue:
            name = queue.pop()
            if name == "engine":
                return True
            for t in imported[name]:
                if _under(t, "initial_allocation") and t != "initial_allocation":
                    sub = t.split(".")[1]
                    if sub in modules and sub not in seen:
                        seen.add(sub)
                        queue.append(sub)
        return False

    return tuple(f"initial_allocation.{m}" for m in sorted(modules) if reaches(m))


ENGINE_REACHERS = _engine_reachers()
FORBIDDEN_IMPORTS = (("perakende_veri", "retail_lab_data", "retail_analytics.referee") + ENGINE_REACHERS
                     + tuple(f"{PACKAGE_NAME}.{m}" for m in MEASURE_MODULES + MEASURE_EXTRA_NAMES))
FORBIDDEN_NAMES = frozenset({"lam", "esneklik", "esneklik_hucre", "gercek", "ilk_siparisler",
                             "truth", "initial_orders", "rpt_deviation", "elasticity", "cell_elasticity",
                             "elasticity_cell", "native", "raw"})
FORBIDDEN_PREFIXES = ("gizli_", "sapma_", "hidden_")
HIDDEN_STRING = re.compile(r"(?:gizli|hidden)_[a-z]")
DOORS = frozenset({"native", "raw"})


def reach(package: Path, root: str, package_name: str = PACKAGE_NAME):
    """The modules reached from `root` through in-package imports: {module: chain}. `__init__` runs on every
    import, so it is always in the reach."""
    modules = {y.stem: y for y in package.glob("*.py")}
    imported = {name: imports(y, package_name) for name, y in modules.items()}
    seen = {root: root}
    queue = [root]
    if "__init__" in modules and root != "__init__":
        seen["__init__"] = f"{root} > __init__"
        queue.append("__init__")
    while queue:
        name = queue.pop(0)
        for target in sorted(imported[name]):
            if _under(target, package_name) and target != package_name:
                sub = target.split(".")[1]
                if sub in modules and sub not in seen:
                    seen[sub] = f"{seen[name]} > {sub}"
                    queue.append(sub)
    return seen, imported


def violations(package: Path, package_name: str = PACKAGE_NAME, decision: tuple[str, ...] = DECISION_MODULES,
               forbidden: tuple[str, ...] = FORBIDDEN_IMPORTS) -> dict[str, list[tuple[str, str]]]:
    """Decision module -> [(chain, forbidden name)]; a chain such as `policy > runner` shows the in-package
    path that imports the forbidden name. A decision module that does not exist yet is skipped."""
    modules = {y.stem for y in package.glob("*.py")}
    result: dict[str, list[tuple[str, str]]] = {}
    for root in decision:
        if root not in modules:
            continue
        seen, imported = reach(package, root, package_name)
        found = []
        for name, chain in seen.items():
            for target in sorted(imported[name]):
                found += [(chain, target) for f in forbidden if _under(target, f)]
        if found:
            result[root] = sorted(set(found))
    return result


def _forbidden_name(name: str) -> bool:
    return name in FORBIDDEN_NAMES or name.startswith(FORBIDDEN_PREFIXES)


def docstring_nodes(tree: ast.AST) -> set[int]:
    """The ids of the Constant nodes of module, class and function docstrings."""
    docs = set()
    for d in ast.walk(tree):
        if isinstance(d, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) \
                and d.body and isinstance(d.body[0], ast.Expr) \
                and isinstance(d.body[0].value, ast.Constant) and isinstance(d.body[0].value.value, str):
            docs.add(id(d.body[0].value))
    return docs


def hidden_accesses(path: Path, hidden=_forbidden_name) -> list[tuple[int, str]]:
    """The forbidden accesses in the file: (line, name). `x.name`, `getattr/hasattr/setattr(x, "name")` and a
    string constant naming a hidden table (docstrings excepted)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    docs = docstring_nodes(tree)
    found = []
    for d in ast.walk(tree):
        if isinstance(d, ast.Attribute) and hidden(d.attr):
            found.append((d.lineno, d.attr))
        elif (isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
              and d.func.id in ("getattr", "hasattr", "setattr") and len(d.args) >= 2
              and isinstance(d.args[1], ast.Constant) and isinstance(d.args[1].value, str)
              and hidden(d.args[1].value)):
            found.append((d.lineno, d.args[1].value))
        elif isinstance(d, ast.Constant) and isinstance(d.value, str) and id(d) not in docs \
                and (m := HIDDEN_STRING.search(d.value)):
            found.append((d.lineno, m.group(0)))
    return sorted(found)


def to_scan(package: Path, decision: tuple[str, ...] = DECISION_MODULES) -> set[str]:
    """The decision modules and every module reached from them (`__init__` included)."""
    modules = {y.stem for y in package.glob("*.py")}
    scope: set[str] = set()
    for root in decision:
        if root in modules:
            scope |= set(reach(package, root)[0])
    return scope


def find_hidden_accesses(package: Path, decision: tuple[str, ...] = DECISION_MODULES) -> dict:
    return {m: b for m in sorted(to_scan(package, decision))
            if (b := hidden_accesses(package / f"{m}.py"))}


# ---------------------------------------------------------------------------
# The real package
# ---------------------------------------------------------------------------


def test_package_decision_modules_do_not_see_the_hidden_truth():
    assert (PACKAGE / "source.py").is_file() and (PACKAGE / "constants.py").is_file()   # the scan is not empty
    assert "initial_allocation.engine" in ENGINE_REACHERS and "initial_allocation.game" in ENGINE_REACHERS
    found = violations(PACKAGE, decision=LOCKED)
    assert not found, f"a decision module imports a forbidden module: {found}"


def test_decision_modules_do_not_read_hidden_fields():
    present = to_scan(PACKAGE)
    assert {"constants", "source", "__init__"} <= present
    found = find_hidden_accesses(PACKAGE, LOCKED)
    assert not found, f"a decision module (or a module it reaches) reads the hidden truth: {found}"


def unclassified(package: Path) -> list[str]:
    return sorted(y.stem for y in package.glob("*.py")
                  if y.stem not in DECISION_MODULES + ABLATION_MODULES + MEASURE_MODULES + ("__init__",))


def test_every_module_is_classified():
    """With no unclassified module in the package the lock is complete; a new file goes into a list first."""
    assert unclassified(PACKAGE) == []
    sets = (set(DECISION_MODULES), set(ABLATION_MODULES), set(MEASURE_MODULES))
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    assert not set(MEASURE_EXTRA_NAMES) & set(DECISION_MODULES + ABLATION_MODULES + MEASURE_MODULES)


def test_every_module_in_exactly_one_run_list():
    """Every module of the package is in exactly one of `simulation.SIMULATION_MODULES` (in the run key),
    `simulation.RUN_EXCLUDED` (measurement) and the ablation set (its own digest in the arm's parameters)."""
    present = {y.stem for y in PACKAGE.glob("*.py")}
    lists = (set(simulation.SIMULATION_MODULES), set(simulation.RUN_EXCLUDED), set(ABLATION_MODULES))
    for m in present:
        assert sum(m in s for s in lists) == 1, m
    assert set().union(*lists) == present
    assert set(simulation.SIMULATION_MODULES) == set(DECISION_MODULES) | {"__init__", "simulation"}
    assert set(simulation.RUN_EXCLUDED) == set(MEASURE_MODULES) - {"simulation"}


def test_measure_modules_forbidden():
    for m in MEASURE_MODULES + MEASURE_EXTRA_NAMES:
        assert f"{PACKAGE_NAME}.{m}" in FORBIDDEN_IMPORTS, m
    assert f"{PACKAGE_NAME}.story" in FORBIDDEN_IMPORTS and f"{PACKAGE_NAME}.game" in FORBIDDEN_IMPORTS


# The measurement modules that may touch the world's hidden fields (`lam`, `esneklik_hucre`, the `native`
# door; spec §4.1). The other measurement modules may read the run's `truth` table (measurement data), not the
# world's hidden fields.
HIDDEN_TOUCHERS = ("referee",)
TRUTH_TABLE = frozenset({"truth", "gercek"})


def test_hidden_fields_only_in_the_referee():
    assert set(HIDDEN_TOUCHERS) <= set(MEASURE_MODULES)
    assert any(name == "lam" for _, name in hidden_accesses(PACKAGE / "referee.py"))     # the scanner sees the referee
    found = {}
    for m in MEASURE_MODULES:
        y = PACKAGE / f"{m}.py"
        if m in HIDDEN_TOUCHERS or not y.is_file():
            continue
        if b := [(line, name) for line, name in hidden_accesses(y) if name not in TRUTH_TABLE]:
            found[m] = b
    assert (PACKAGE / "metrics.py").is_file()
    assert not found, f"a measurement module reads a hidden field of the world: {found}"


def test_only_the_referee_opens_the_doors():
    """`World.native` and `View.raw` (the generator's own objects) are opened, in this case, only by the referee
    (the simulation goes through `engine.run`); no root script opens them."""
    files = {p.name: p for p in PACKAGE.glob("*.py")} | {n: CASE_ROOT / n for n in ROOT_SCRIPTS
                                                          if (CASE_ROOT / n).is_file()}
    openers = {name for name, p in files.items() if hidden_accesses(p, lambda a: a in DOORS)}
    assert openers == {"referee.py"}


def test_only_the_simulation_side_imports_the_engine():
    """No decision module imports the generator or the engine; the generator itself is imported by no file of
    the package (the engine is its only door; the story's largest remainder is a tested copy)."""
    for p in PACKAGE.glob("*.py"):
        assert not any(_under(n, "perakende_veri") for n in imports(p, PACKAGE_NAME)), p.name


def test_root_scripts_touch_no_hidden_field():
    """The case root's measurement scripts (`analysis.py`, `report.py`, `scenarios.py`, `site_demo.py`; outside
    the package) read neither the world's hidden fields nor the run's `truth` table (published data, game.json
    and the runs' measurements)."""
    found = {}
    for name in ROOT_SCRIPTS:
        path = CASE_ROOT / name
        if name != "site_demo.py":
            assert path.is_file(), name
        if path.is_file() and (b := hidden_accesses(path)):
            found[name] = b
    assert not found, f"a case-root script reads a hidden field: {found}"


def test_classification_test_catches_a_new_module(tmp_path):
    package = _write(tmp_path / "markdown_calendar", {"__init__": "", "source": "", "referee": "", "new": "",
                                                      "report": ""})
    assert unclassified(package) == ["new", "report"]


def test_ablation_module_locked(tmp_path):
    """The decomposition arms are under the decision lock: the file is in the package and scanned; the same
    import violation is caught."""
    present = {y.stem for y in PACKAGE.glob("*.py")}
    assert set(ABLATION_MODULES) <= present and set(ABLATION_MODULES) <= to_scan(PACKAGE, LOCKED)
    assert "policy" in to_scan(PACKAGE, ABLATION_MODULES)
    package = _write(tmp_path / "markdown_calendar", {"__init__": "", "policy": "",
                                                      "policy_ablation": "import markdown_calendar.game\n"})
    assert violations(package, decision=LOCKED) and not violations(package)


def test_later_decision_modules_listed():
    """Every name of the list enters the scanner: a file missing today is skipped, locked when it comes."""
    assert set(DECISION_MODULES) == {"constants", "source", "learning", "forecast", "model", "policy", "ordering"}
    present = {y.stem for y in PACKAGE.glob("*.py")}
    assert {"constants", "source"} <= present
    assert to_scan(PACKAGE) >= (set(DECISION_MODULES) & present) | {"__init__"}


# ---------------------------------------------------------------------------
# The scanner itself (in temporary packages)
# ---------------------------------------------------------------------------


def _write(folder: Path, files: dict[str, str]) -> Path:
    folder.mkdir(parents=True)
    for name, text in files.items():
        (folder / f"{name}.py").write_text(text, encoding="utf-8")
    return folder


def test_scanner_catches_a_violation(tmp_path):
    package = _write(tmp_path / "markdown_calendar", {
        "__init__": "",
        "constants": "import numpy as np\nfrom . import source\n",                      # clean
        "source": "from retail_analytics import source as shared\n",                    # allowed
        "learning": "from perakende_veri.v4 import dunya as d\n",
        "forecast": "from . import referee\n",
        "model": "from markdown_calendar.metrics import compute\n",
        "policy": "from .runner import run\n",                    # transitive: runner > initial_allocation.engine
        "runner": "from initial_allocation import engine\nfrom .simulation import run\n",
        "referee": "import perakende_veri\n",
        "simulation": "",
        "metrics": "",
    })
    found = violations(package)
    assert set(found) == {"learning", "forecast", "model", "policy"}
    assert ("policy > runner", "initial_allocation.engine") in found["policy"]
    assert ("policy > runner", "markdown_calendar.simulation") in found["policy"]
    assert ("forecast", "markdown_calendar.referee") in found["forecast"]


@pytest.mark.parametrize("text", [
    "import perakende_veri.v4.motor\n",
    "from perakende_veri.v4.dunya import dunya_kur\n",
    "from markdown_calendar import referee\n",
    "from markdown_calendar import source, simulation\n",
    "from markdown_calendar import metrics as m\n",
    "from markdown_calendar import game\n",
    "from markdown_calendar.story import scene\n",
    "from markdown_calendar import runner\n",
    "import markdown_calendar.report\n",
    "from . import scenarios\n",
    "from .analysis import x\n",
    "from . import referee\n",
    "from .metrics import compute\n",
    "import markdown_calendar.simulation as s\n",
    "from retail_analytics import referee\n",
    "import retail_analytics.referee\n",
    "import retail_lab_data.glossary\n",
    "from initial_allocation import engine\n",
    "from initial_allocation.engine import Schedule\n",
    "from initial_allocation import game\n",
    "def f():\n    from markdown_calendar import referee\n",
    "import importlib\nimportlib.import_module('perakende_veri')\n",
    "__import__('initial_allocation.engine')\n",
])
def test_scanner_single_line_violation(tmp_path, text):
    package = _write(tmp_path / "markdown_calendar", {"__init__": "", "referee": "", "simulation": "",
                                                      "metrics": "", "model": text})
    assert "model" in violations(package)


@pytest.mark.parametrize("text", [
    "from markdown_calendar import source\n",
    "from . import constants\n",
    "import numpy as np\n",
    "from retail_analytics import source, multipliers, stock\n",
    "from retail_analytics import order\n",
    "from initial_allocation import ordering\n",
    "from store_clustering import source\n",
])
def test_scanner_allowed_line(tmp_path, text):
    package = _write(tmp_path / "markdown_calendar", {"__init__": "", "referee": "", "source": "", "constants": "",
                                                      "model": text})
    assert violations(package) == {}


@pytest.mark.parametrize("measure", MEASURE_MODULES + MEASURE_EXTRA_NAMES)
def test_scanner_transitive_reach_of_a_measure_module(tmp_path, measure):
    package = _write(tmp_path / "markdown_calendar", {
        "__init__": "", "model": "from . import mid\n", "mid": f"from .{measure} import x\n",
        **{m: "" for m in MEASURE_MODULES + MEASURE_EXTRA_NAMES}})
    assert ("model > mid", f"markdown_calendar.{measure}") in violations(package)["model"]


def test_scanner_init_in_reach(tmp_path):
    """`__init__` runs on every import: a violation in it is written to every decision module."""
    package = _write(tmp_path / "markdown_calendar", {
        "__init__": "from .referee import x\n", "referee": "", "source": "", "model": ""})
    found = violations(package)
    assert set(found) == {"source", "model"}
    assert ("source > __init__", "markdown_calendar.referee") in found["source"]
    clean = _write(tmp_path / "clean" / "markdown_calendar", {"__init__": '"""docs"""\n', "source": ""})
    assert violations(clean) == {}


def test_scanner_missing_decision_module_skipped_then_scanned(tmp_path):
    package = _write(tmp_path / "markdown_calendar", {"__init__": "", "source": "import numpy\n"})
    assert violations(package) == {} and find_hidden_accesses(package) == {}
    (package / "forecast.py").write_text("import perakende_veri\nx = w.lam\n", encoding="utf-8")
    assert set(violations(package)) == {"forecast"}
    assert find_hidden_accesses(package) == {"forecast": [(2, "lam")]}


def test_hidden_field_scanner(tmp_path):
    path = tmp_path / "x.py"
    path.write_text("\n".join([
        '"""Docs: hidden_store, gizli_magaza and w.lam only in the referee (a docstring is free)."""',
        "def f(w, con, k):",
        '    "docs: hidden_x"',
        "    a = w.lam",
        "    b = w.gizli_magaza['segment'] + w.hidden_store['segment']",
        "    c = getattr(w, 'sapma_rpt') + getattr(w, 'rpt_deviation')",
        "    d = con.execute('select * from gizli_talep').df()",
        "    e = w.esneklik_hucre + w.esneklik + w.cell_elasticity",
        "    g = w.gercek() + w.ilk_siparisler + run.truth + w.initial_orders",
        "    h = w.native.lam + v.raw",
        "    ok = (w.stores, x['lam'], getattr(w, 'dc_stock'), 'segment', HIDDEN_PREFIX, 'hidden_', 'gizli_',",
        "          k.markdown_elasticity, k.promotion_elasticity, w.truthful, w.deviationless)",
        "    return a",
    ]) + "\n", encoding="utf-8")
    assert hidden_accesses(path) == [
        (4, "lam"), (5, "gizli_magaza"), (5, "hidden_store"), (6, "rpt_deviation"), (6, "sapma_rpt"),
        (7, "gizli_t"), (8, "cell_elasticity"), (8, "esneklik"), (8, "esneklik_hucre"),
        (9, "gercek"), (9, "ilk_siparisler"), (9, "initial_orders"), (9, "truth"),
        (10, "lam"), (10, "native"), (10, "raw")]


def test_hidden_scan_covers_reached_modules(tmp_path):
    package = _write(tmp_path / "markdown_calendar", {
        "__init__": "x = con.execute('select * from hidden_store')\n",
        "model": "from . import mid\n", "mid": "y = w.lam\n", "other": "z = w.lam\n"})
    assert find_hidden_accesses(package) == {"__init__": [(1, "hidden_s")], "mid": [(1, "lam")]}
