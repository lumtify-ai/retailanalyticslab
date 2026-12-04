"""Shared helpers: the toy v4 world of the shared library's fixture
(`cases/shared/tests/conftest.py`), loaded by path and written to a DuckDB file.

The base scenario is in January 2025; the multipliers and ML learn from 2023–2024, so
(only by adding, R2) three sales are put on in-stock online days at the end of 2024:
ML really trains a model. The store channel has no rows in 2023–2024, so `multipliers`
warns about a mean of an empty slice in the weekday table (only in the toy).
"""

import importlib.util
import warnings
from pathlib import Path

import duckdb

# numpy 2.5 + pandas 2.3: a "generic unit" warning inside Timedelta (not ours)
warnings.filterwarnings("ignore", message=".*generic.*unit.*", category=DeprecationWarning)

SHARED_CONFTEST = Path(__file__).resolve().parents[2] / "shared" / "tests" / "conftest.py"


def shared_fixture():
    """The shared library's test fixture module (toy tables, `empty`, `fill`, `add`,
    `toy_connect`)."""
    spec = importlib.util.spec_from_file_location("shared_conftest", SHARED_CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_toy_db(path: Path) -> Path:
    """The toy v4 tables, with the three online sales at the end of 2024, as real tables
    in a DuckDB file."""
    fixture = shared_fixture()
    tables = fixture.toy_tables()
    # end of 2024: the DC is in stock (dc_stock starts on 2024-12-30), online sales
    fixture.add(tables, "sales", [
        ("2024-12-29", "ONL", "MDL0001-BLK-S", 1, 250.0, 0.0, None),
        ("2024-12-30", "ONL", "MDL0001-BLK-M", 2, 500.0, 0.0, None),
        ("2024-12-31", "ONL", "MDL0001-BLK-L", 1, 250.0, 0.0, None),
    ])
    write_tables(tables, path)
    return path


def write_tables(tables: dict, path: Path) -> None:
    """A table dictionary as real tables in a DuckDB file."""
    con = duckdb.connect(str(path))
    for name, df in tables.items():
        con.register("_temp", df)
        con.execute(f"create table {name} as select * from _temp")
        con.unregister("_temp")
    con.close()
