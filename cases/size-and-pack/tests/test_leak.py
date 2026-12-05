"""Leak lock (spec §0/5, §0/13, Global Constraints): the decision modules neither import nor read
the hidden truth; `curve` does not ask for the published `shipment` table.

The decision modules (`DECISION_MODULES`) import neither `perakende_veri` (the v4 generator), nor
`retail_lab_data` (the glossary that relabels it), nor `retail_analytics.referee`, nor reach any of
the measurement modules (`ALLOWED_MODULES`): not directly and not through another module of the
package (the scan is transitive: `policy` → `runner` → `perakende_veri` is a violation). The
measurement modules of other cases are closed too (`EXTERNAL_FORBIDDEN`: Store clustering's
`referee`, `metrics`, `game`, `scenarios`, `story_run`; Initial allocation's `engine`, `metrics`,
`game`, `paths`, `scenarios`); the decision modules of Store clustering and Initial allocation, such
as `source`, `constants`, `apportion`, `policy`, `ordering`, are open. The hidden `size_shift` belongs
to `referee.py` and the tests alone. The package's `__init__.py` runs on every import, so it is in
every decision module's reach. The case root's `report.py`, `analysis.py`, `scenarios.py` and
`site_demos.py` are outside the package.

The scan is an AST one: module-level and in-function `import` / `from … import` (relative ones
included; in the forms `from size_and_pack import referee` and `from retail_analytics import referee`
the imported name counts as a module name too) and `importlib.import_module(...)` /
`__import__(...)` with a constant string. Besides, the decision modules and every module reached from
them (`__init__` included) have no attribute, and no `getattr` with a constant string, named like a
hidden field (`HIDDEN_FIELDS`, `HIDDEN_PREFIXES`: the generator's hidden names, the English
`size_shift`, `true_…` / `truth`, `hidden_…`, `elasticit…`, `rpt_deviation`, and the two doors to the
generator's own objects, `native` and `raw`), and no string constant containing a hidden table name
(`hidden_…`) or `size_shift` (docstrings excepted: a document may name the hidden field).

**`curve` and `shipment`.** `curve` (and the modules it reaches) asks for `shipment` neither as a
constant string, nor as an attribute, nor as a name: the size mix of the replenishment shipments
carries the plan of Lumoda (which knows the hidden truth) and cannot be an input to the curve. If
`curve.py` does not exist the check is skipped and switches itself on when the module arrives. The
runtime check (taking `shipment` out of the tables does not change the result) is in
`test_curve.py`.

**The generator's doors.** Only `simulation` (through the Initial allocation case's English engine,
plus the generator's largest remainder) and `referee` (the hidden store table, the demand model's
size table) import `perakende_veri` and open `native` / `raw`; the glossary (`retail_lab_data`) is
imported by measurement files alone.

Decision modules not written yet are skipped; every module added later must be in one of the two
lists (`test_every_module_is_classified`).

What the scanner does NOT catch (the limit of a static scan; left to code review): `vars(...)`,
`__dict__`, `getattr` with a non-constant string, `exec` / `eval`, a string cut up and joined again,
walking the tables dict key by key.

Ported from the Turkish `tests/test_sizinti.py`; the English names of the generator's doors, the
hidden fields and the door checks follow `cases/initial-allocation/tests/test_leak.py`.
"""

import ast
import re
from pathlib import Path

import pytest

import size_and_pack

PACKAGE = Path(size_and_pack.__file__).resolve().parent
PACKAGE_NAME = "size_and_pack"
CASE_ROOT = PACKAGE.parent
ROOT_SCRIPTS = ("analysis.py", "report.py", "scenarios.py", "site_demos.py")

DECISION_MODULES = ("constants", "source", "curve", "pack_design", "policy", "story", "ordering")
# `metrics` and `scenarios` are kept from the Turkish list (`olcutler`, `senaryolar`): no package
# module carries those names, but one that did would be a measurement module
ALLOWED_MODULES = ("referee", "curve_metrics", "metrics", "simulation", "runner", "game", "story_run",
                   "scenarios")
EXTERNAL_FORBIDDEN = (
    "store_clustering.referee", "store_clustering.metrics", "store_clustering.game",
    "store_clustering.scenarios", "store_clustering.story_run",
    "initial_allocation.engine", "initial_allocation.metrics", "initial_allocation.game",
    "initial_allocation.paths", "initial_allocation.scenarios",
)
GENERATOR = ("perakende_veri", "retail_lab_data")
REFEREE = "retail_analytics.referee"
# the case's two doors to the generator (module note)
GENERATOR_DOORS = ("simulation.py", "referee.py")


def forbidden(package_name: str, allowed: tuple[str, ...] = ALLOWED_MODULES,
              external: tuple[str, ...] = EXTERNAL_FORBIDDEN) -> tuple[str, ...]:
    """The names a decision module may not reach: the doors to the hidden truth, this package's
    measurement modules and the other cases' measurement modules."""
    return ((*GENERATOR, REFEREE)
            + tuple(f"{package_name}.{m}" for m in allowed) + tuple(external))


def _under(name: str, root: str) -> bool:
    return name == root or name.startswith(root + ".")


def imports(path: Path, package_name: str) -> set[str]:
    """The full module names the file imports (relative names resolve under `package_name`;
    `from m import a` gives both `m` and `m.a`)."""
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
    """The modules reached from `root` through in-package imports: {module: chain}.

    `__init__` runs on every import, so it is always in the reach."""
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
    """Decision module → [(chain, forbidden name)]; a chain such as `policy > runner` shows the
    in-package path that imports the forbidden name. Forbidden: the doors to the hidden truth, every
    measurement module of this package and the other cases' measurement modules (importing them, or
    having them in the reach chain). A decision module that does not exist yet is skipped."""
    modules = {p.stem for p in package.glob("*.py")}
    banned = forbidden(package_name)
    result: dict[str, list[tuple[str, str]]] = {}
    for root in decision:
        if root not in modules:
            continue
        seen, imported = reach(package, root, package_name)
        found = []
        for name, chain in seen.items():
            for target in sorted(imported[name]):
                found += [(chain, target) for b in banned if _under(target, b)]
        if found:
            result[root] = sorted(set(found))
    return result


def unclassified(package: Path) -> list[str]:
    return sorted(p.stem for p in package.glob("*.py")
                  if p.stem not in DECISION_MODULES + ALLOWED_MODULES + ("__init__",))


def _case_files() -> dict[str, Path]:
    """Every module of the package and the case root's scripts that exist."""
    files = {p.name: p for p in sorted(PACKAGE.glob("*.py"))}
    files |= {name: CASE_ROOT / name for name in ROOT_SCRIPTS if (CASE_ROOT / name).is_file()}
    return files


# ---------------------------------------------------------------------------


def test_package_decision_modules_do_not_see_the_hidden_truth():
    assert (PACKAGE / "source.py").is_file()                  # the scan does not come back empty
    found = violations(PACKAGE)
    assert not found, f"a decision module imports a door to the hidden truth: {found}"


def test_every_module_is_classified():
    assert unclassified(PACKAGE) == []
    assert not set(DECISION_MODULES) & set(ALLOWED_MODULES)


def test_only_the_doors_import_the_generator():
    """The generator reaches the case through two modules at most: `simulation` and `referee` (the
    boundary)."""
    importers = {name for name, p in _case_files().items()
                 if any(_under(i, "perakende_veri") for i in imports(p, PACKAGE_NAME))}
    assert "referee.py" in importers
    assert importers <= set(GENERATOR_DOORS), importers - set(GENERATOR_DOORS)


def test_only_measurement_files_import_the_glossary():
    """The glossary (`retail_lab_data`, which also names the hidden truth) is read by the doors and
    the measurement side alone (e.g. to print or sort a name in the Turkish order); never by a
    decision module (`violations` checks that transitively)."""
    measurement = {f"{m}.py" for m in ALLOWED_MODULES} | set(ROOT_SCRIPTS)
    importers = {name for name, p in _case_files().items()
                 if any(_under(i, "retail_lab_data") for i in imports(p, PACKAGE_NAME))}
    assert importers <= measurement, importers - measurement


def test_no_case_file_imports_the_shared_referee():
    importers = {name for name, p in _case_files().items()
                 if any(_under(i, REFEREE) for i in imports(p, PACKAGE_NAME))}
    assert importers == set()


def _write(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(parents=True)
    for name, text in files.items():
        (directory / f"{name}.py").write_text(text, encoding="utf-8")
    return directory


def test_scanner_catches_a_violation(tmp_path):
    package = _write(tmp_path / "size_and_pack", {
        "__init__": "",
        "source": "import pandas as pd\nfrom retail_analytics import source as shared\n"
                  "from store_clustering import source as k\nfrom initial_allocation import apportion\n",   # allowed
        "constants": "from . import source\nfrom .source import shared\n",
        "curve": "from perakende_veri.v4 import dunya as d\n",
        "pack_design": "from . import referee\n",
        "policy": "from size_and_pack.referee import true_share\n",
        "story": "from .runner import run\n",                        # transitive: runner > perakende_veri
        "runner": "import perakende_veri\nfrom .referee import true_share\n",   # allowed
        "referee": "import perakende_veri\n",                          # allowed
        "game": "",
        "new": "",
    })
    found = violations(package)
    assert set(found) == {"curve", "pack_design", "policy", "story"}
    assert ("story", "size_and_pack.runner") in found["story"]
    assert ("story > runner", "perakende_veri") in found["story"]    # transitive
    assert ("story > runner", "size_and_pack.referee") in found["story"]
    assert ("pack_design", "size_and_pack.referee") in found["pack_design"]
    assert unclassified(package) == ["new"]


@pytest.mark.parametrize("text", [
    "import perakende_veri.v4.motor\n",
    "from perakende_veri.v4.dunya import dunya_kur\n",
    "from retail_lab_data import glossary\n",
    "from size_and_pack import referee\n",
    "from size_and_pack import source, referee\n",
    "from size_and_pack import referee as r\n",
    "from . import referee\n",
    "from .referee import true_share\n",
    "import size_and_pack.referee as r\n",
    "from size_and_pack.curve_metrics import distance\n",
    "from size_and_pack import game\n",
    "from retail_analytics import referee\n",
    "from retail_analytics import source, referee\n",
    "import retail_analytics.referee\n",
    "def f():\n    from size_and_pack import referee\n",
    "import importlib\nimportlib.import_module('perakende_veri')\n",
    "from store_clustering import referee\n",
    "from store_clustering.game import run\n",
    "from store_clustering import metrics\n",
    "from initial_allocation import engine\n",
    "from initial_allocation.game import run_all\n",
    "from initial_allocation.paths import run_paths\n",
])
def test_scanner_single_line(tmp_path, text):
    package = _write(tmp_path / "size_and_pack", {"__init__": "", "referee": "", "curve": text})
    assert "curve" in violations(package)


@pytest.mark.parametrize("text", [
    "from size_and_pack import source\n",
    "from retail_analytics import source, stock\n",
    "from . import constants\n",
    "import numpy as np\n",
    "from store_clustering import source\n",
    "from store_clustering.source import scope\n",
    "from initial_allocation import apportion, policy\n",
    "from initial_allocation.source import build_map\n",
])
def test_scanner_allowed_line(tmp_path, text):
    package = _write(tmp_path / "size_and_pack", {"__init__": "", "referee": "", "source": "",
                                                   "constants": "", "curve": text})
    assert violations(package) == {}


@pytest.mark.parametrize("allowed", ALLOWED_MODULES)
def test_scanner_reaching_a_measurement_module_is_a_violation(tmp_path, allowed):
    """A decision module is caught by a chain that reaches a measurement module too, even if no
    module of the chain imports a forbidden name."""
    package = _write(tmp_path / "size_and_pack", {
        "__init__": "", "curve": "from . import mid\n", "mid": f"from .{allowed} import x\n",
        **{m: "" for m in ALLOWED_MODULES}})
    found = violations(package)
    assert ("curve > mid", f"size_and_pack.{allowed}") in found["curve"]


def test_scanner_init_in_reach(tmp_path):
    """`__init__` runs on every import: a violation in it is written to every decision module."""
    package = _write(tmp_path / "size_and_pack", {
        "__init__": "from .referee import true_share\n", "referee": "", "source": "", "curve": ""})
    found = violations(package)
    assert set(found) == {"source", "curve"}
    assert ("source > __init__", "size_and_pack.referee") in found["source"]
    package = _write(tmp_path / "clean" / "size_and_pack", {"__init__": '"""doc"""\n', "source": ""})
    assert violations(package) == {}


def test_scanner_skips_missing_decision_modules(tmp_path):
    """With only `source` present the other decision modules (curve, pack_design, …) are skipped."""
    package = _write(tmp_path / "size_and_pack", {"__init__": "", "source": "import numpy\n"})
    assert violations(package) == {}
    assert find_hidden_accesses(package) == {}
    assert shipment_requests(package) == {}


# ---------------------------------------------------------------------------
# Hidden fields and the hidden table name
# ---------------------------------------------------------------------------

# The generator's hidden fields and prefixes (Turkish, as it names them; the Turkish edition's
# list) and their English faces: the generator's initial orders, a run's hidden truth (`truth`),
# the realised RPT deviation the English World carries (`rpt_deviation`), the hidden size shift
# (`size_shift`, `glossary/library.tsv` kind `sp_hidden`) and the referee's true share
# (`true_share`; Turkish prefix `gercek_`), the hidden tables (`hidden_…`); and the two doors to the
# raw generator objects (`World.native`, `View.raw`).
GENERATOR_HIDDEN = frozenset({"lam", "ilk_siparisler", "gercek", "beden_kayma"})
GENERATOR_HIDDEN_PREFIXES = ("gizli_", "sapma_", "esneklik", "gercek_", "beden_kayma")
DOORS = frozenset({"native", "raw"})
DEVIATION = "rpt_deviation"
HIDDEN_FIELDS = GENERATOR_HIDDEN | {"initial_orders", "truth", "size_shift", DEVIATION} | DOORS
HIDDEN_PREFIXES = (*GENERATOR_HIDDEN_PREFIXES, "hidden_", "elasticit", "true_", "size_shift")
HIDDEN_STRING = re.compile(r"hidden_[a-z]|size_shift|gizli_[a-z]|beden_kayma")


def _hidden(name: str) -> bool:
    return name in HIDDEN_FIELDS or name.startswith(HIDDEN_PREFIXES)


def docstring_nodes(tree: ast.AST) -> set[int]:
    """The ids of the Constant nodes of module, class and function docstrings."""
    docs = set()
    for d in ast.walk(tree):
        if isinstance(d, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) \
                and d.body and isinstance(d.body[0], ast.Expr) \
                and isinstance(d.body[0].value, ast.Constant) and isinstance(d.body[0].value.value, str):
            docs.add(id(d.body[0].value))
    return docs


def imported_names(tree: ast.AST) -> set[str]:
    """The names an `import` / `from … import` binds in the file (modules, or names taken from a
    module)."""
    names: set[str] = set()
    for d in ast.walk(tree):
        if isinstance(d, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in d.names}
    return names


def hidden_accesses(path: Path, hidden=_hidden, strings: bool = True) -> list[tuple[int, str]]:
    """The hidden accesses in the file: (line, name). `x.name`, `getattr/hasattr/setattr(x, "name")`
    and a string constant containing a hidden table name or `size_shift` (docstrings excepted)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    docs = docstring_nodes(tree)
    modules = imported_names(tree)
    found = []
    for d in ast.walk(tree):
        if isinstance(d, ast.Attribute) and hidden(d.attr):
            # `curve.raw(...)` calls the curve module's function `raw` (the raw size share), not
            # the `View.raw` door: an attribute of an imported name is not a door
            if d.attr in DOORS and isinstance(d.value, ast.Name) and d.value.id in modules:
                continue
            found.append((d.lineno, d.attr))
        elif (isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
              and d.func.id in ("getattr", "hasattr", "setattr") and len(d.args) >= 2
              and isinstance(d.args[1], ast.Constant) and isinstance(d.args[1].value, str)
              and hidden(d.args[1].value)):
            found.append((d.lineno, d.args[1].value))
        elif strings and isinstance(d, ast.Constant) and isinstance(d.value, str) and id(d) not in docs \
                and (m := HIDDEN_STRING.search(d.value)):
            found.append((d.lineno, m.group(0)))
    return sorted(found)


def to_scan(package: Path, decision: tuple[str, ...] = DECISION_MODULES) -> set[str]:
    """The decision modules and every module reached from them (`__init__` included)."""
    modules = {p.stem for p in package.glob("*.py")}
    found: set[str] = set()
    for root in decision:
        if root in modules:
            found |= set(reach(package, root)[0])
    return found


def find_hidden_accesses(package: Path, decision: tuple[str, ...] = DECISION_MODULES) -> dict:
    return {m: f for m in sorted(to_scan(package, decision))
            if (f := hidden_accesses(package / f"{m}.py"))}


def test_decision_modules_do_not_read_hidden_fields():
    present = to_scan(PACKAGE)
    assert {"source", "__init__"} <= present                  # the scan does not come back empty
    found = find_hidden_accesses(PACKAGE)
    assert not found, f"a decision module (or a module it reaches) reads the hidden truth: {found}"


def test_only_the_doors_open_the_doors():
    """`World.native` and `View.raw` (the generator's own objects) are opened only by the case's
    generator doors."""
    openers = {name for name, p in _case_files().items()
               if hidden_accesses(p, lambda a: a in DOORS, strings=False)}
    assert openers <= set(GENERATOR_DOORS), openers - set(GENERATOR_DOORS)


def test_no_module_reads_the_deviation():
    """`rpt_deviation` is the only hidden field the English World exposes (for the RPT case's
    oracle); no module or script of this case reads it."""
    readers = {name for name, p in _case_files().items()
               if hidden_accesses(p, lambda a: a == DEVIATION, strings=False)}
    assert readers == set()


def test_hidden_scan_covers_reached_modules(tmp_path):
    package = _write(tmp_path / "size_and_pack", {
        "__init__": "x = con.execute('select * from hidden_store')\n",
        "curve": "from . import mid\n", "mid": "y = w.size_shift\n", "other": "z = w.size_shift\n"})
    assert find_hidden_accesses(package) == {"__init__": [(1, "hidden_s")], "mid": [(1, "size_shift")]}


def test_hidden_field_scanner(tmp_path):
    path = tmp_path / "x.py"
    path.write_text("\n".join([
        '"""Doc: hidden_store and size_shift only in the referee (the docstring is free)."""',
        "def f(w, con):",
        '    "doc: hidden_x"',
        "    a = w.lam",
        "    b = w.hidden_store['segment']",
        "    c = getattr(w, 'rpt_deviation')",
        "    d = con.execute('select size_shift from hidden_store').df()",
        "    e = w.elasticity_cell",
        "    g = w.size_shift + w.true_share",
        "    h = w.native.gizli_magaza, view.raw",
        "    from size_and_pack import curve as curve_module",
        "    k = curve_module.raw(None, None, None)",
        "    ok = w.stores, x['lam'], getattr(w, 'dc_stock'), 'segment', HIDDEN_TABLE_PREFIX, 'hidden_'",
        "    return a",
    ]) + "\n", encoding="utf-8")
    assert hidden_accesses(path) == [(4, "lam"), (5, "hidden_store"), (6, "rpt_deviation"),
                                     (7, "size_shift"), (8, "elasticity_cell"), (9, "size_shift"),
                                     (9, "true_share"), (10, "gizli_magaza"), (10, "native"), (10, "raw")]


# ---------------------------------------------------------------------------
# `curve` and `shipment` (spec §0/13)
# ---------------------------------------------------------------------------

SHIPMENT = re.compile(r"(?<![A-Za-z0-9_])shipment(?![A-Za-z0-9_])")


def shipment_requests_in_file(path: Path) -> list[tuple[int, str]]:
    """The places in the file that ask for the `shipment` table: (line, kind). A constant string
    (docstrings excepted; `tables["shipment"]`, `published_tables(con, ("shipment",))`, SQL
    `from shipment`), an attribute (`x.shipment`) and a name (`shipment = ...`)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    docs = docstring_nodes(tree)
    found = []
    for d in ast.walk(tree):
        if isinstance(d, ast.Constant) and isinstance(d.value, str) and id(d) not in docs \
                and SHIPMENT.search(d.value):
            found.append((d.lineno, "string"))
        elif isinstance(d, ast.Attribute) and d.attr == "shipment":
            found.append((d.lineno, "attribute"))
        elif isinstance(d, ast.Name) and d.id == "shipment":
            found.append((d.lineno, "name"))
        elif isinstance(d, ast.arg) and d.arg == "shipment":
            found.append((d.lineno, "name"))
        elif isinstance(d, ast.keyword) and d.arg == "shipment":
            found.append((d.value.lineno, "name"))
    return sorted(found)


def shipment_requests(package: Path) -> dict:
    """The `shipment` requests in `curve` and the modules it reaches; empty if `curve.py` does not
    exist (the check switches itself on when the module arrives)."""
    if not (package / "curve.py").is_file():
        return {}
    return {m: f for m in sorted(reach(package, "curve")[0])
            if (f := shipment_requests_in_file(package / f"{m}.py"))}


def test_curve_does_not_ask_for_shipment():
    """In the real package `curve` exists as a file and is really scanned (red if it is missing or
    comes as a package directory: it never passes silently)."""
    assert (PACKAGE / "curve.py").is_file(), "no curve.py: the shipment scan would pass empty"
    assert not (PACKAGE / "curve").exists(), "curve is a package directory: the scanner reads curve.py only"
    assert "curve" in reach(PACKAGE, "curve")[0]
    found = shipment_requests(PACKAGE)
    assert not found, f"curve (or a module it reaches) asks for the shipment table: {found}"


def test_shipment_scanner(tmp_path):
    path = tmp_path / "x.py"
    path.write_text("\n".join([
        '"""Doc: the shipment table is not read (the docstring is free)."""',
        "def f(tables, con, shipment_plan):",
        '    "doc: shipment"',
        "    a = tables['shipment']",
        "    b = con.execute('select * from shipment where units > 0').df()",
        "    c = published_tables(con, ('store', 'shipment'))",
        "    d = tables.shipment",
        "    shipment = 1",
        "    ok = tables['sales'], 'first_shipment', 'shipments', shipment_plan",
        "    return g(shipment=a)",
    ]) + "\n", encoding="utf-8")
    assert shipment_requests_in_file(path) == [(4, "string"), (5, "string"), (6, "string"),
                                               (7, "attribute"), (8, "name"), (10, "name")]


def test_shipment_scan_covers_reached_modules(tmp_path):
    package = _write(tmp_path / "size_and_pack", {
        "__init__": "", "curve": "from . import mid\n", "mid": "x = t['shipment']\n",
        "source": "x = 1\n", "other": "y = t['shipment']\n"})
    assert shipment_requests(package) == {"mid": [(1, "string")]}
    # a module not reached from curve (the measurement side) is free
    package = _write(tmp_path / "clean" / "size_and_pack", {
        "__init__": "", "curve": "x = 1\n", "game": "y = t['shipment']\n"})
    assert shipment_requests(package) == {}
