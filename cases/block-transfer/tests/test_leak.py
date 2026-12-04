"""The case's leak lock: the `block_transfer` package does not touch the hidden truth.

`referee`, `perakende_veri` (the generator) and `retail_lab_data` (its glossary, which
the shared referee uses to relabel the generator's output) cannot be imported anywhere
in the package (subpackages included): the estimate and the solver work with the
published data, the referee table comes into the measurement from outside as an
argument (`measure.loss_table`). The only place that reads the referee is the case's
`report.py`, outside the package. The other two root scripts (`scenarios.py`,
`profit.py`) build the demo JSONs; they do not see the referee either (the published
numbers use the Simple estimate). The scanner follows the same logic as the lost-sales
case's, with one difference: it walks every subdirectory with `rglob` (`core/`,
`solvers/`)."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "block_transfer"
ROOT_SCRIPTS = ("scenarios.py", "profit.py")
FORBIDDEN = ("referee", "perakende_veri", "retail_lab_data")


def _imports(file: Path, module: str) -> bool:
    """Does `file` import `module` (or a submodule of it, relative imports included)?"""
    for d in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
        names = []
        if isinstance(d, ast.Import):
            names = [a.name for a in d.names]
        elif isinstance(d, ast.ImportFrom):
            base = ("." * d.level) + (d.module or "")
            names = [base] + [f"{base}.{a.name}".replace("..", ".") for a in d.names]
        for name in names:
            tail = name.lstrip(".")
            if tail == module or tail.startswith(module + ".") or tail.split(".")[-1] == module:
                return True
    return False


def _importers(package: Path, module: str) -> set[str]:
    """Which `.py` files under `package` (subdirectories included) import `module`;
    relative paths (posix)."""
    return {d.relative_to(package).as_posix() for d in sorted(package.rglob("*.py"))
            if _imports(d, module)}


def test_package_does_not_import_the_hidden_truth():
    scanned = {d.relative_to(PACKAGE).as_posix() for d in PACKAGE.rglob("*.py")}
    # the subpackages and the measurement layer really are scanned
    assert {"prep.py", "measure.py", "core/data.py", "solvers/mip.py"} <= scanned
    for module in FORBIDDEN:
        assert _importers(PACKAGE, module) == set(), module


def test_root_scripts_do_not_import_the_hidden_truth():
    # report.py reads the referee (on purpose); scenarios.py and profit.py do not.
    for name in ROOT_SCRIPTS:
        assert (ROOT / name).exists(), name
        for module in FORBIDDEN:
            assert not _imports(ROOT / name, module), (name, module)
    assert _imports(ROOT / "report.py", "referee")     # the scanner works at the root too


def test_scanner_catches_a_violation(tmp_path):
    (tmp_path / "prep.py").write_text("from retail_analytics import referee\n", encoding="utf-8")
    sub = tmp_path / "core"
    sub.mkdir()
    (sub / "data.py").write_text("import perakende_veri.v4\n", encoding="utf-8")
    (sub / "clean.py").write_text("import pandas\n", encoding="utf-8")
    assert _importers(tmp_path, "referee") == {"prep.py"}
    assert _importers(tmp_path, "perakende_veri") == {"core/data.py"}
