"""Leak lock: the hidden truth lives in the referee alone, and the referee in the evaluation alone.

`perakende_veri` (the package that produces the hidden truth) and `retail_lab_data`
(the glossary that relabels its output) are imported only in `referee.py`; no module
of the package imports `referee` (`evaluate` takes the referee table as an argument;
the case's report reads it). So the estimators cannot see the truth of demand."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "retail_analytics"


def _importers(module: str) -> set[str]:
    """Names of the files that import `module` (or a submodule of it)."""
    found = set()
    for file in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = ("." * node.level) + (node.module or "")
                names = [base] + [f"{base}.{a.name}".replace("..", ".") for a in node.names]
            for name in names:
                tail = name.lstrip(".")
                if tail == module or tail.startswith(module + ".") or tail.split(".")[-1] == module:
                    found.add(file.name)
    return found


def test_perakende_veri_only_in_referee():
    assert _importers("perakende_veri") <= {"referee.py"}


def test_retail_lab_data_only_in_referee():
    assert _importers("retail_lab_data") <= {"referee.py"}


def test_nobody_in_the_package_imports_referee():
    assert _importers("referee") == set()


def test_the_lock_catches_a_violation(tmp_path, monkeypatch):
    """Does the scanner itself work: a fake violation must be found."""
    fake = tmp_path / "retail_analytics"
    fake.mkdir()
    (fake / "demand.py").write_text("from perakende_veri.v4 import uret\n", encoding="utf-8")
    (fake / "stock.py").write_text("from . import referee\n", encoding="utf-8")
    (fake / "features.py").write_text("from retail_lab_data import glossary\n", encoding="utf-8")
    monkeypatch.setitem(globals(), "PACKAGE", fake)
    assert _importers("perakende_veri") == {"demand.py"}
    assert _importers("referee") == {"stock.py"}
    assert _importers("retail_lab_data") == {"features.py"}
