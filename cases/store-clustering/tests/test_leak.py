"""The leak lock (spec §0/5, Global Constraints): the decision modules do not import or read the hidden truth.

The decision modules (`DECISION_MODULES`) import neither `perakende_veri` (the v4 generator) nor
`retail_lab_data` (the glossary the referee relabels the generator's output with) nor
`retail_analytics.referee`, nor do they reach any measurement module (`ALLOWED_MODULES`: `referee`,
`metrics`, `game`, `scenarios`, `story_run`): neither directly nor through another module of the package (the
scan is transitive: `cluster_share` → `metrics` is a violation). The hidden segment (the generator's hidden
store table) belongs to `referee.py` and the tests alone. The package's `__init__.py` runs on every import;
so it enters the reach of every decision module. The case root's `report.py` and `scenarios.py` are outside
the package.

The scan is AST: module-level and in-function `import` / `from … import` (relative included; a name imported
in the form `from store_clustering import referee` or `from retail_analytics import referee` counts as a
module name too) and `importlib.import_module(...)` / `__import__(...)` with a constant string. Also the
decision modules and every module reachable from them (`__init__` included) have no attribute or constant
`getattr` named after the generator's hidden fields (its Turkish names, below) or the English hidden names,
and no string constant holding the hidden table's name (the published data has no such table; naming it in
SQL is a violation too).

Decision modules not written yet are skipped; every module added later must be in one of the two lists
(`test_every_module_classified`).

What the scanner does NOT catch (the limit of a static scan; left to code review): `vars(...)`, `__dict__`,
`getattr` with a non-constant string, `exec` / `eval`, a string split and joined.
"""

import ast
from pathlib import Path

import pytest

import store_clustering

PACKAGE = Path(store_clustering.__file__).resolve().parent
PACKAGE_NAME = "store_clustering"

# the Global Constraints' list + the neutral constants and the order keys
DECISION_MODULES = (
    "constants", "source", "features", "rules", "learn", "new_store", "cluster_share", "story", "ordering",
)
ALLOWED_MODULES = ("referee", "metrics", "game", "scenarios", "story_run")


def forbidden(package_name: str, allowed: tuple[str, ...] = ALLOWED_MODULES) -> tuple[str, ...]:
    """The names a decision module cannot reach: the hidden truth's doors and every measurement module."""
    return ("perakende_veri", "retail_lab_data", "retail_analytics.referee") + tuple(
        f"{package_name}.{m}" for m in allowed)


def _under(name: str, root: str) -> bool:
    return name == root or name.startswith(root + ".")


def imports(path: Path, package_name: str) -> set[str]:
    """The full module names the file imports (relative names resolved under `package_name`; `from m import a`
    gives both `m` and `m.a`)."""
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


def reach(package: Path, root: str, package_name: str = PACKAGE_NAME):
    """The modules reached from the `root` module by imports within the package: {module: chain}.
    `__init__` is always in the reach, as it runs on every import."""
    modules = {p.stem: p for p in package.glob("*.py")}
    imported = {name: imports(p, package_name) for name, p in modules.items()}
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


def violations(package: Path, package_name: str = PACKAGE_NAME,
               decision: tuple[str, ...] = DECISION_MODULES) -> dict[str, list[tuple[str, str]]]:
    """Decision module → [(chain, forbidden name)]; the chain, like `cluster_share > metrics`, shows the path
    within the package that imports the forbidden name. Forbidden: the hidden truth's doors and every
    measurement module (importing it, or having it in the reach chain). A decision module not written yet is
    skipped."""
    modules = {p.stem for p in package.glob("*.py")}
    banned = forbidden(package_name)
    out: dict[str, list[tuple[str, str]]] = {}
    for root in decision:
        if root not in modules:
            continue
        seen, imported = reach(package, root, package_name)
        found = []
        for name, chain in seen.items():
            for target in sorted(imported[name]):
                found += [(chain, target) for y in banned if _under(target, y)]
        if found:
            out[root] = sorted(set(found))
    return out


def unclassified(package: Path) -> list[str]:
    return sorted(p.stem for p in package.glob("*.py")
                  if p.stem not in DECISION_MODULES + ALLOWED_MODULES + ("__init__",))


# ---------------------------------------------------------------------------


def test_package_decision_modules_do_not_see_the_hidden_truth():
    assert (PACKAGE / "source.py").is_file()                  # the scan is not empty
    found = violations(PACKAGE)
    assert not found, f"a decision module imports a door of the hidden truth: {found}"


def test_every_module_classified():
    assert unclassified(PACKAGE) == []
    assert not set(DECISION_MODULES) & set(ALLOWED_MODULES)


def _write(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(parents=True)
    for name, text in files.items():
        (directory / f"{name}.py").write_text(text, encoding="utf-8")
    return directory


def test_scanner_catches_a_violation(tmp_path):
    package = _write(tmp_path / "store_clustering", {
        "__init__": "",
        "source": "import pandas as pd\nfrom retail_analytics import source as shared\n",
        "constants": "from . import source\nfrom .source import shared\n",
        "features": "from perakende_veri.v4 import dunya as d\n",
        "rules": "from . import referee\n",
        "learn": "from store_clustering.referee import hidden_segment\n",
        "new_store": "from .metrics import ari\n",             # transitive: new_store > metrics > referee
        "cluster_share": "def f():\n    from retail_analytics import referee\n",
        "story": "x = __import__('perakende_veri')\n",
        "ordering": "from retail_lab_data import glossary\n",
        "referee": "import perakende_veri\n",                  # allowed
        "metrics": "from .referee import hidden_segment\nx = 1\n",   # allowed
        "game": "",
        "new": "",
    })
    found = violations(package)
    assert set(found) == {"features", "rules", "learn", "new_store", "cluster_share", "story", "ordering"}
    assert ("new_store", "store_clustering.metrics") in found["new_store"]
    assert ("new_store > metrics", "store_clustering.referee") in found["new_store"]    # transitive
    assert any(h == "retail_analytics.referee" for _, h in found["cluster_share"])
    assert ("rules", "store_clustering.referee") in found["rules"]
    assert unclassified(package) == ["new"]


@pytest.mark.parametrize("text", [
    "import perakende_veri.v4.motor\n",
    "from perakende_veri.v4.dunya import dunya_kur\n",
    "from store_clustering import referee\n",
    "from store_clustering import source, referee\n",
    "from store_clustering import referee as h\n",
    "from . import referee\n",
    "from .referee import hidden_segment\n",
    "import store_clustering.referee as h\n",
    "from retail_analytics import referee\n",
    "from retail_analytics import source, referee\n",
    "import retail_analytics.referee\n",
    "from retail_lab_data import glossary\n",
    "def f():\n    from store_clustering import referee\n",
    "import importlib\nimportlib.import_module('perakende_veri')\n",
])
def test_scanner_single_line(tmp_path, text):
    package = _write(tmp_path / "store_clustering", {"__init__": "", "referee": "", "rules": text})
    assert "rules" in violations(package)


@pytest.mark.parametrize("text", [
    "from store_clustering import source\n",
    "from retail_analytics import source, order\n",
    "from . import constants\n",
    "import numpy as np\n",
])
def test_scanner_allowed_line(tmp_path, text):
    package = _write(tmp_path / "store_clustering", {"__init__": "", "referee": "", "source": "", "constants": "",
                                                     "rules": text})
    assert violations(package) == {}


@pytest.mark.parametrize("allowed", ["metrics", "game", "scenarios", "referee", "story_run"])
def test_scanner_reach_to_a_measurement_module_is_a_violation(tmp_path, allowed):
    """A decision module is caught also by a chain that imports no forbidden name but reaches a measurement
    module."""
    package = _write(tmp_path / "store_clustering", {
        "__init__": "", "rules": "from . import between\n", "between": f"from .{allowed} import x\n",
        "referee": "", "metrics": "", "game": "", "scenarios": "", "story_run": ""})
    found = violations(package)
    assert ("rules > between", f"store_clustering.{allowed}") in found["rules"]


def test_scanner_init_in_the_reach(tmp_path):
    """`__init__` runs on every import: a violation in it is written to every decision module."""
    package = _write(tmp_path / "store_clustering", {
        "__init__": "from .referee import hidden_segment\n", "referee": "", "source": "", "rules": ""})
    found = violations(package)
    assert set(found) == {"source", "rules"}
    assert ("source > __init__", "store_clustering.referee") in found["source"]
    package = _write(tmp_path / "clean" / "store_clustering", {"__init__": '"""docstring"""\n', "source": ""})
    assert violations(package) == {}


# ---------------------------------------------------------------------------
# Hidden fields and the hidden table's name
# ---------------------------------------------------------------------------

# The generator's hidden fields keep its own (Turkish) names: the demand rate, the initial orders, the truth,
# and the hidden / deviation / elasticity prefixes; with them the English hidden names.
HIDDEN_FIELDS = frozenset({"lam", "ilk_siparisler", "gercek", "hidden_truth"})
HIDDEN_PREFIXES = ("gizli_", "sapma_", "esneklik", "hidden_", "deviation", "elasticity")
HIDDEN_TABLES = ("gizli_magaza", "hidden_store")


def _hidden(name: str) -> bool:
    return name in HIDDEN_FIELDS or name.startswith(HIDDEN_PREFIXES)


def hidden_access(path: Path) -> list[tuple[int, str]]:
    """The hidden accesses in the file: (line, name). `x.name`, `getattr/hasattr/setattr(x, "name")` and a string
    constant holding the hidden table's name."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    found = []
    for d in ast.walk(tree):
        if isinstance(d, ast.Attribute) and _hidden(d.attr):
            found.append((d.lineno, d.attr))
        elif (isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
              and d.func.id in ("getattr", "hasattr", "setattr") and len(d.args) >= 2
              and isinstance(d.args[1], ast.Constant) and isinstance(d.args[1].value, str)
              and _hidden(d.args[1].value)):
            found.append((d.lineno, d.args[1].value))
        elif isinstance(d, ast.Constant) and isinstance(d.value, str):
            found += [(d.lineno, t) for t in HIDDEN_TABLES if t in d.value]
    return sorted(found)


def to_scan(package: Path, decision: tuple[str, ...] = DECISION_MODULES) -> set[str]:
    """The decision modules and every module reached from them (`__init__` included)."""
    modules = {p.stem for p in package.glob("*.py")}
    out: set[str] = set()
    for root in decision:
        if root in modules:
            out |= set(reach(package, root)[0])
    return out


def find_hidden_access(package: Path, decision: tuple[str, ...] = DECISION_MODULES) -> dict:
    return {m: b for m in sorted(to_scan(package, decision))
            if (b := hidden_access(package / f"{m}.py"))}


def test_decision_modules_do_not_read_a_hidden_field():
    scanned = to_scan(PACKAGE)
    assert {"source", "__init__"} <= scanned                    # the scan is not empty
    found = find_hidden_access(PACKAGE)
    assert not found, f"a decision module (or a module it reaches) reads the hidden truth: {found}"


def test_hidden_scan_covers_the_reached_modules(tmp_path):
    package = _write(tmp_path / "store_clustering", {
        "__init__": "x = con.execute('select * from hidden_store')\n",
        "rules": "from . import between\n", "between": "y = w.lam\n", "other": "z = w.lam\n"})
    assert find_hidden_access(package) == {"__init__": [(1, "hidden_store")], "between": [(1, "lam")]}


def test_hidden_field_scanner(tmp_path):
    path = tmp_path / "x.py"
    path.write_text("\n".join([
        "def f(w, con):",
        "    a = w.lam",
        "    b = w.gizli_magaza['segment']",
        "    c = getattr(w, 'sapma_rpt')",
        "    d = con.execute('select segment from hidden_store').df()",
        "    e = w.esneklik_hucre",
        "    ok = w.stores, x['lam'], getattr(w, 'dc'), 'segment'",
        "    return a",
    ]) + "\n", encoding="utf-8")
    assert hidden_access(path) == [(2, "lam"), (3, "gizli_magaza"), (4, "sapma_rpt"),
                                   (5, "hidden_store"), (6, "esneklik_hucre")]


def test_source_refuses_the_hidden_prefix():
    """`source.published_tables` refuses a table with the English hidden prefix (the scan's table name)."""
    from store_clustering import source
    assert source.HIDDEN_TABLE_PREFIX == "hidden_" and HIDDEN_TABLES[1].startswith(source.HIDDEN_TABLE_PREFIX)
