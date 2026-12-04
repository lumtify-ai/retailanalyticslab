"""Leak lock (spec §3.3): the decision modules do not import the doors to the hidden
truth.

The decision modules (`DECISION_MODULES`) import neither `repeat_order.engine`, nor
`perakende_veri` (the v4 generator), nor `retail_lab_data` (the glossary that
relabels its output), nor `retail_analytics.referee`: not directly and not through
another module of the package (the scan is transitive: `candidate` → `game` →
`engine` is a violation too). The hidden truth goes only to `ALLOWED_MODULES`
(`engine`, `oracle`, `metrics`, `game`, `paths`) and to the case root's `report*.py`;
that is why the oracle arm lives in its own `oracle.py` and not in `policy.py` (the
scan works per file).

The scan is an AST one: `import` / `from … import` at module level and inside
functions (relative ones included), and `importlib.import_module(...)` /
`__import__(...)` with a constant string. Every module added to the package must be
in one of the two lists (`test_every_module_is_classified`).

The oracle is forbidden too (`repeat_order.oracle` takes the true demand as an
argument): a decision module imports it neither directly nor transitively.

THE GENERATOR'S DOOR. Only `engine.py` imports `perakende_veri` and
`retail_lab_data` (`test_only_the_engine_imports_the_generator`), and only the
report imports the referee (`test_only_the_report_imports_the_referee`).

The Turkish edition had a temporary exemption for modules still importing the v3
generator (`GECICI_V3`); it was empty since Task 7 and has no place in the English
port.

HIDDEN FIELDS (deferred from Task 4, Task 7). The import lock does not close the
engine's world: the decision modules see the world's object through `View.world`.
The engine relabels the generator at the boundary: `engine.World` copies the
generator's world under English names and exposes, among the hidden fields, only
`rpt_deviation` (the realised RPT delivery deviation; `WORLD_FIELDS`), which only the
oracle reads. The raw generator objects stay behind two doors, `World.native` and
`View.raw`, which only the engine opens. No decision module reaches a hidden field
(`HIDDEN_FIELDS`, `HIDDEN_PREFIXES`, `_hidden`) or a door through an attribute or a
`getattr` with a constant string (AST; the name is forbidden on every object, not only
on the world).

What the scanner does NOT catch (the limit of a static scan; left to code review):
`vars(w)` / `w.__dict__[...]` / `inspect.getmembers`, `operator.attrgetter("lam")`,
`getattr(w, name)` with a non-constant string (a joined name or a name in a
variable), roaming through an alias (`f = getattr; f(w, "lam")`), `exec` / `eval`,
and passing the object that carries a hidden value as an argument under a public name.
"""

import ast
from pathlib import Path

import pytest
from retail_lab_data import glossary as gl

import repeat_order
from repeat_order import engine

PACKAGE = Path(repeat_order.__file__).resolve().parent
CASE_ROOT = PACKAGE.parent
REPORTS = ("report.py", "report_b.py")

DECISION_MODULES = (
    "source", "curve", "censoring", "candidate", "quantity", "allocation", "policy",
    "story", "story_select", "snapshot", "policy_info", "prepare", "ordering",
)
ALLOWED_MODULES = ("engine", "oracle", "metrics", "game", "paths")

GENERATOR = ("perakende_veri", "retail_lab_data")
REFEREE = "retail_analytics.referee"


def forbidden(package_name: str) -> tuple[str, ...]:
    return (*GENERATOR, REFEREE, f"{package_name}.engine", f"{package_name}.oracle")


def _under(name: str, root: str) -> bool:
    return name == root or name.startswith(root + ".")


def imports(path: Path, package_name: str) -> set[str]:
    """The full module names the file imports (relative names resolve under
    `package_name`; `from m import a` gives both `m` and `m.a`)."""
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


def violations(package: Path, package_name: str = "repeat_order",
               decision: tuple[str, ...] = DECISION_MODULES) -> dict[str, list[tuple[str, str]]]:
    """Decision module → [(chain, forbidden name)]; a chain like `candidate > game`
    shows the in-package path that imports the forbidden name."""
    modules = {p.stem: p for p in package.glob("*.py")}
    imported = {name: imports(p, package_name) for name, p in modules.items()}
    banned = forbidden(package_name)
    result: dict[str, list[tuple[str, str]]] = {}
    for root in decision:
        if root not in modules:
            continue
        found, seen, queue = [], {root}, [(root, root)]
        while queue:
            name, chain = queue.pop(0)
            for target in sorted(imported[name]):
                found += [(chain, target) for b in banned if _under(target, b)]
                if _under(target, package_name) and target != package_name:
                    sub = target.split(".")[1]
                    if sub in modules and sub not in seen:
                        seen.add(sub)
                        queue.append((sub, f"{chain} > {sub}"))
        if found:
            result[root] = sorted(set(found))
    return result


def unclassified(package: Path) -> list[str]:
    return sorted(p.stem for p in package.glob("*.py")
                  if p.stem not in DECISION_MODULES + ALLOWED_MODULES + ("__init__",))


def _case_files() -> dict[str, Path]:
    """Every module of the package and the case root's report scripts."""
    files = {p.name: p for p in sorted(PACKAGE.glob("*.py"))}
    files |= {name: CASE_ROOT / name for name in REPORTS}
    assert all(p.is_file() for p in files.values()), files
    return files


# ---------------------------------------------------------------------------


def test_package_decision_modules_do_not_see_the_engine():
    found = violations(PACKAGE)
    assert not found, f"a decision module imports a door to the hidden truth: {found}"


def test_every_module_is_classified():
    assert unclassified(PACKAGE) == []
    assert not set(DECISION_MODULES) & set(ALLOWED_MODULES)


def test_only_the_engine_imports_the_generator():
    """The generator and the glossary that relabels it reach the case through one
    module: the engine (the boundary)."""
    importers = {name for name, p in _case_files().items()
                 if any(_under(i, g) for i in imports(p, "repeat_order") for g in GENERATOR)}
    assert importers == {"engine.py"}


def test_only_the_report_imports_the_referee():
    importers = {name for name, p in _case_files().items()
                 if any(_under(i, REFEREE) for i in imports(p, "repeat_order"))}
    assert importers == {"report.py"}


def test_policy_does_not_import_the_oracle():
    """The oracle sees the true demand; the arms in `policy.py` must not reach it (the
    oracle imports `policy`, never the other way round)."""
    assert not any(_under(i, "repeat_order.oracle")
                   for i in imports(PACKAGE / "policy.py", "repeat_order"))
    assert "policy" not in violations(PACKAGE)


def _write(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(parents=True)
    for name, text in files.items():
        (directory / f"{name}.py").write_text(text, encoding="utf-8")
    return directory


def test_scanner_catches_a_violation(tmp_path):
    package = _write(tmp_path / "repeat_order", {
        "__init__": "",
        "source": "import pandas as pd\nfrom retail_analytics import source as shared\n",
        "story": "from . import source\nfrom .source import shared\n",
        "curve": "from perakende_veri.v4 import motor as m\n",
        "censoring": "from . import engine\n",
        "policy": "from repeat_order.engine import run\n",
        "candidate": "from .game import x\n",                     # transitive: candidate > game > engine
        "quantity": "def f():\n    from retail_analytics import referee\n",
        "allocation": "import importlib\nm = importlib.import_module('perakende_veri.v4')\n",
        "snapshot": "x = __import__('perakende_veri')\n",
        "prepare": "import retail_lab_data.glossary as g\n",
        "engine": "import perakende_veri\n",                      # allowed
        "game": "from .engine import run\nx = 1\n",               # allowed
        "new": "",
    })
    found = violations(package)
    assert set(found) == {"curve", "censoring", "policy", "candidate", "quantity", "allocation",
                          "snapshot", "prepare"}
    assert ("candidate > game", "repeat_order.engine") in found["candidate"]
    assert any(t == "retail_analytics.referee" for _, t in found["quantity"])
    assert unclassified(package) == ["new"]


@pytest.mark.parametrize("text", [
    "import perakende_veri.v4.motor\n",
    "from perakende_veri.v4.dunya import dunya_kur\n",
    "from retail_lab_data import glossary\n",
    "from repeat_order import engine\n",
    "from repeat_order import source, engine\n",
    "from .engine import Run\n",
    "import repeat_order.engine as m\n",
])
def test_scanner_single_line(tmp_path, text):
    package = _write(tmp_path / "repeat_order", {"__init__": "", "engine": "", "curve": text})
    assert "curve" in violations(package)


# ---------------------------------------------------------------------------
# Hidden fields (View.world)
# ---------------------------------------------------------------------------

G = gl.load()

# The generator's hidden fields (Turkish, as it names them): the "never" list of the
# `Gorunum` contract + the engine's recorded demand (`talep`, `kayit_talep`) +
# `dunya.gercek()`; and its hidden prefixes.
GENERATOR_HIDDEN = frozenset({"lam", "esneklik", "esneklik_hucre", "ilk_siparisler", "gercek",
                              "talep", "kayit_talep"})
GENERATOR_HIDDEN_PREFIXES = ("gizli_", "sapma_")
# Their English faces: the hidden truth's names (glossary/hidden.tsv), the run's
# hidden truth (`Run.truth`), the realised deviation the World carries
# (`WORLD_FIELDS["sapma_rpt"]`); and the two doors to the raw generator objects.
DEVIATION = engine.WORLD_FIELDS["sapma_rpt"]
DOORS = frozenset({"native", "raw"})
HIDDEN_FIELDS = (GENERATOR_HIDDEN | {r["name_en"] for r in G.rows("hidden.tsv")}
                 | {engine.TRUTH, DEVIATION} | DOORS)
HIDDEN_PREFIXES = (*GENERATOR_HIDDEN_PREFIXES, "hidden_")


def _hidden(name: str) -> bool:
    return name in HIDDEN_FIELDS or name.startswith(HIDDEN_PREFIXES)


def _generator_hidden(name: str) -> bool:
    return name in GENERATOR_HIDDEN or name.startswith(GENERATOR_HIDDEN_PREFIXES)


def hidden_accesses(path: Path, hidden=_hidden) -> list[tuple[int, str]]:
    """The hidden field accesses in the file: (line, name). `x.name` and
    `getattr(x, "name"[, …])` / `hasattr` / `setattr` with a constant string."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    found = []
    for d in ast.walk(tree):
        if isinstance(d, ast.Attribute) and hidden(d.attr):
            found.append((d.lineno, d.attr))
        elif (isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
              and d.func.id in ("getattr", "hasattr", "setattr") and len(d.args) >= 2
              and isinstance(d.args[1], ast.Constant) and isinstance(d.args[1].value, str)
              and hidden(d.args[1].value)):
            found.append((d.lineno, d.args[1].value))
    return sorted(found)


def test_decision_modules_do_not_read_hidden_fields():
    missing = [m for m in DECISION_MODULES if not (PACKAGE / f"{m}.py").is_file()]
    assert not missing, missing
    found = {m: hidden_accesses(PACKAGE / f"{m}.py") for m in DECISION_MODULES}
    found = {m: f for m, f in found.items() if f}
    assert not found, f"a decision module reads a hidden field of the world: {found}"


def test_only_the_oracle_reads_the_deviation():
    """`rpt_deviation` is the only hidden field the English World exposes; of every
    module and report only the oracle reads it."""
    readers = {name for name, p in _case_files().items()
               if hidden_accesses(p, lambda a: a == DEVIATION)}
    assert readers == {"oracle.py"}


def test_only_the_engine_opens_the_doors():
    """`World.native` and `View.raw` (the generator's own objects) are opened only by
    the engine."""
    openers = {name for name, p in _case_files().items()
               if hidden_accesses(p, lambda a: a in DOORS)}
    assert openers == {"engine.py"}


def _world_attributes() -> set[str]:
    """The public names of `engine.World` (AST of its `__init__` assignments and
    methods + the generator fields it copies, `WORLD_FIELDS`)."""
    tree = ast.parse((PACKAGE / "engine.py").read_text(encoding="utf-8"))
    cls = next(d for d in tree.body if isinstance(d, ast.ClassDef) and d.name == "World")
    names = set(engine.WORLD_FIELDS.values())
    for f in cls.body:
        if isinstance(f, ast.FunctionDef):
            names.add(f.name)
            for d in ast.walk(f):
                if (isinstance(d, ast.Attribute) and isinstance(d.ctx, ast.Store)
                        and isinstance(d.value, ast.Name) and d.value.id == "self"):
                    names.add(d.attr)
    return {a for a in names if not a.startswith("_")}


def test_world_exposes_only_the_deviation_among_hidden_fields():
    """The English World copies the generator's world field by field: of the
    generator's hidden fields only `sapma_rpt` crosses (as `rpt_deviation`), the
    options, calendar and view fields carry none, and apart from the `native` door no
    public name of the World is a hidden one."""
    assert {tr for tr in engine.WORLD_FIELDS if _generator_hidden(tr)} == {"sapma_rpt"}
    for fields in (engine.OPTION_FIELDS, engine.CALENDAR_FIELDS, engine.VIEW_FIELDS,
                   engine.ORDER_FIELDS):
        assert not [tr for tr in fields if _generator_hidden(tr)]
        assert not [en for en in fields.values() if _hidden(en)]
    attributes = _world_attributes()
    assert {"stores", "options", "suppliers", "calendar", DEVIATION, "native"} <= attributes
    assert {a for a in attributes if _hidden(a)} == {DEVIATION, "native"}


def test_hidden_field_scanner(tmp_path):
    path = tmp_path / "x.py"
    path.write_text("\n".join([
        "def f(g):",
        "    a = g.world.native.lam.day(g.day)",
        "    b = g.world.hidden_supplier['defect_rate']",
        "    c = getattr(g.world, 'rpt_deviation')",
        "    d = g.raw.esneklik_hucre",
        "    e = run.truth",
        "    f = b_.demand",
        "    ok = g.world.options, x['demand'], g.sales_history, getattr(g, 'dc_stock')",
        "    return a",
    ]) + "\n", encoding="utf-8")
    assert hidden_accesses(path) == [(2, "lam"), (2, "native"), (3, "hidden_supplier"),
                                     (4, "rpt_deviation"), (5, "esneklik_hucre"), (5, "raw"),
                                     (6, "truth"), (7, "demand")]


def test_oracle_cannot_be_imported_from_a_decision_module(tmp_path):
    package = _write(tmp_path / "repeat_order", {"__init__": "", "oracle": "", "candidate": "",
                                                 "policy": "from . import candidate\nfrom .oracle import Oracle\n",
                                                 "allocation": "from . import policy\n"})
    found = violations(package)
    assert set(found) == {"policy", "allocation"}
    assert ("allocation > policy", "repeat_order.oracle.Oracle") in found["allocation"]
