"""Relabel the Turkish Lumoda tables into English through glossary/.

    python -m retail_lab_data.relabel                      # retail layer
    python -m retail_lab_data.relabel --layer crm
    python -m retail_lab_data.relabel --layer crm --source path/to/lumoda-v4-crm.duckdb
    python -m retail_lab_data.relabel --layer logistics --source <Turkish repo>/veri/cikti/v4_lojistik/parquet

Reads the Turkish tables (default: output/tr/<layer>/, written by build_tr) and
writes output/en/<layer>/<table>.parquet plus one DuckDB file per layer
(output/en/lumoda-v4.duckdb, -crm.duckdb, -logistics.duckdb).

Only names and string values change. Every other column is copied as it is, rows
keep their order, and the tests (tests/test_relabel.py) compare both sides.

How a string column is translated is set in glossary/value_columns.tsv:

- low-cardinality forms (value, list, name, templates): each distinct Turkish value
  is translated in Python by `Glossary.value`, the single source of truth, and the
  result goes into the SQL as a CASE expression;
- ids: SQL built from codes.tsv and the colour_code and size domains, because id
  columns have millions of distinct values (receipt lines: ~32 million). The tests
  check it against `Glossary.id`.

A value with no English raises in Python, or in SQL through error(); nothing Turkish
passes through silently.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import duckdb

from . import glossary as gl
from .sources import OUTPUT_DIR, ident, is_string, relation, schema, sql_str, tables_in

DUCKDB_NAMES = {
    "retail": "lumoda-v4.duckdb",
    "crm": "lumoda-v4-crm.duckdb",
    "logistics": "lumoda-v4-logistics.duckdb",
}
MAPPED_FORMS = {gl.VALUE, gl.LIST, gl.NAME, gl.STORE_NAME, gl.PRODUCT_NAME, gl.ONLINE_LIST}
UNCHANGED_FORMS = {gl.VERBATIM, gl.FREE_TEXT}


def case_sql(x: str, mapping: dict[str, str], what: str) -> str:
    """CASE over a finite mapping; NULL stays NULL, anything else is an error."""
    branches = " ".join(f"WHEN {x} = {sql_str(k)} THEN {sql_str(v)}" for k, v in mapping.items())
    return (
        f"(CASE WHEN {x} IS NULL THEN NULL {branches} "
        f"ELSE error({sql_str(f'no English for {what}: ')} || {x}) END)"
    )


def id_sql(g: gl.Glossary, kind: str, x: str) -> str:
    """SQL translating the id expression `x` of id kind `kind` (see Glossary.id)."""
    fail = f"error({sql_str(f'no English for {kind}: ')} || {x})"
    if kind in (gl.OPTION_ID, gl.PRODUCT_ID):
        parts = [
            id_sql(g, "model_code", f"split_part({x}, '-', 1)"),
            case_sql(f"split_part({x}, '-', 2)", g.domains["colour_code"], "colour_code"),
        ]
        if kind == gl.PRODUCT_ID:
            parts.append(case_sql(f"split_part({x}, '-', 3)", g.domains["size"], "size"))
        joined = " || '-' || ".join(parts)
        pattern = sql_str(g.id_pattern(kind))
        return f"(CASE WHEN {x} IS NULL THEN NULL WHEN regexp_full_match({x}, {pattern}) THEN {joined} ELSE {fail} END)"
    if kind == gl.STORE_RETURN:
        joined = " || '-' || ".join([
            id_sql(g, "store_id", f"split_part({x}, '-', 1)"),
            f"split_part({x}, '-', 2)",
            id_sql(g, gl.PRODUCT_ID, f"regexp_extract({x}, '^[^-]+-[^-]+-(.*)$', 1)"),
        ])
        pattern = sql_str(g.id_pattern(kind))
        return f"(CASE WHEN {x} IS NULL THEN NULL WHEN regexp_full_match({x}, {pattern}) THEN {joined} ELSE {fail} END)"

    def branches(k: str) -> list[str]:
        out = []
        for (part, code_tr), code_en in g.codes[k].items():
            if part == "word":
                out.append(f"WHEN {x} = {sql_str(code_tr)} THEN {sql_str(code_en)}")
            elif part == "join":
                rest = id_sql(g, gl.JOIN_REST[k, code_tr], f"substr({x}, {len(code_tr) + 1})")
                out.append(f"WHEN starts_with({x}, {sql_str(code_tr)}) THEN {sql_str(code_en)} || {rest}")
            else:
                pattern = sql_str(re.escape(code_tr) + gl.PREFIX_DIGITS)
                out.append(
                    f"WHEN regexp_full_match({x}, {pattern}) "
                    f"THEN {sql_str(code_en)} || substr({x}, {len(code_tr) + 1})"
                )
        return out

    if kind not in g.codes:
        raise gl.MissingEnglish(f"id kind {kind!r}")
    body = branches(kind) + (branches("store_id") if kind == "location" else [])
    return f"(CASE WHEN {x} IS NULL THEN NULL {' '.join(body)} ELSE {fail} END)"


def column_sql(
    g: gl.Glossary, con: duckdb.DuckDBPyConnection, rel: str, table: str, column: str
) -> str:
    """SQL giving the English values of one Turkish string column."""
    x = f"{ident(column)}::VARCHAR"
    try:
        form, domain = g.value_columns[table, column]
    except KeyError:
        raise gl.MissingEnglish(f"no rule for string column {table}.{column}") from None
    if form in UNCHANGED_FORMS:
        return x
    if form == gl.ID:
        return id_sql(g, domain, x)
    if form in MAPPED_FORMS:
        values = [r[0] for r in con.execute(f"select distinct {x} from {rel}").fetchall()]
        mapping = {v: g.value(table, column, v) for v in values if v is not None}
        return case_sql(x, mapping, f"{table}.{column}")
    raise ValueError(f"unknown form {form!r} for {table}.{column}")


def select_sql(g: gl.Glossary, con: duckdb.DuckDBPyConnection, rel: str, table: str) -> str:
    exprs = []
    for column, dtype in schema(con, rel):
        expr = column_sql(g, con, rel, table, column) if is_string(dtype) else ident(column)
        exprs.append(f"{expr} AS {ident(g.column(table, column))}")
    return f"SELECT {', '.join(exprs)} FROM {rel}"


def relabel(layer: str, source: Path, target: Path = OUTPUT_DIR / "en", g: gl.Glossary | None = None) -> None:
    g = g or gl.load()
    out_dir = target / layer
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    written = []
    for table in tables_in(source):
        t0 = time.perf_counter()
        rel = relation(con, source, table)
        path = out_dir / f"{g.table(table)}.parquet"
        con.execute(f"COPY ({select_sql(g, con, rel, table)}) TO {sql_str(path.as_posix())} (FORMAT parquet, COMPRESSION zstd)")
        written.append((g.table(table), path))
        print(f"{table:22s} → {g.table(table):20s} {time.perf_counter() - t0:6.1f} s")
    con.close()

    db_path = target / DUCKDB_NAMES[layer]
    db_path.unlink(missing_ok=True)
    with duckdb.connect(str(db_path)) as db:
        for name, path in written:
            db.execute(f"CREATE TABLE {ident(name)} AS SELECT * FROM read_parquet({sql_str(path.as_posix())})")
    print(f"DuckDB: {db_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layer", choices=sorted(DUCKDB_NAMES), default="retail")
    parser.add_argument("--source", type=Path, help="Turkish tables: Parquet folder or .duckdb")
    parser.add_argument("--target", type=Path, default=OUTPUT_DIR / "en")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    relabel(args.layer, args.source or OUTPUT_DIR / "tr" / args.layer, args.target)


if __name__ == "__main__":
    main()
