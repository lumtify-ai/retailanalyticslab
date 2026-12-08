"""Where tables live: a folder of Parquet files (one per table) or a .duckdb file."""

from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb

DATA_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = DATA_DIR / "output"
LAYERS = ("retail", "crm", "logistics")


def is_string(dtype: str) -> bool:
    return dtype == "VARCHAR" or dtype.startswith("ENUM")


def tables_in(src: Path) -> list[str]:
    src = Path(src)
    if src.suffix == ".duckdb":
        with duckdb.connect(str(src), read_only=True) as con:
            rows = con.execute("select table_name from duckdb_tables()").fetchall()
        return sorted(r[0] for r in rows)
    return sorted(p.stem for p in src.glob("*.parquet"))


def relation(con: duckdb.DuckDBPyConnection, src: Path, table: str) -> str:
    """SQL relation for `table` in `src`, attaching a .duckdb read-only if needed."""
    src = Path(src)
    if src.suffix == ".duckdb":
        # From the full path: two files may share a name (Turkish and English lumoda-v4.duckdb).
        alias = "src_" + hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:12]
        attached = {r[0] for r in con.execute("select database_name from duckdb_databases()").fetchall()}
        if alias not in attached:
            con.execute(f"attach '{src.as_posix()}' as {alias} (read_only)")
        return f'{alias}."{table}"'
    return f"read_parquet('{(src / f'{table}.parquet').as_posix()}')"


def schema(con: duckdb.DuckDBPyConnection, rel: str) -> list[tuple[str, str]]:
    return [(r[0], r[1]) for r in con.execute(f"describe select * from {rel}").fetchall()]


def sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
