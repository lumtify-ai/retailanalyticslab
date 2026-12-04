"""The case's leak lock: the `stockout` package (prep, story, ordering) does not touch the
hidden truth.

`referee`, `perakende_veri` (the generator) and `retail_lab_data` (the glossary the
shared referee uses to relabel the generator's output) can be imported only in
`report.py` (the report measures; the estimate and the story choice use the published
data). The scanner follows the same logic as the shared library's."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "stockout"
FORBIDDEN = ("referee", "perakende_veri", "retail_lab_data")


def _importers(package: Path, module: str) -> set[str]:
    found = set()
    for file in sorted(package.glob("*.py")):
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
                    found.add(file.name)
    return found


def test_package_does_not_import_the_hidden_truth():
    assert {"prep.py", "story.py", "ordering.py"} <= {d.name for d in PACKAGE.glob("*.py")}
    for module in FORBIDDEN:
        assert _importers(PACKAGE, module) == set(), module


def test_scanner_catches_a_violation(tmp_path):
    (tmp_path / "prep.py").write_text("from retail_analytics import referee\n", encoding="utf-8")
    (tmp_path / "story.py").write_text("import perakende_veri.v4\n", encoding="utf-8")
    assert _importers(tmp_path, "referee") == {"prep.py"}
    assert _importers(tmp_path, "perakende_veri") == {"story.py"}
