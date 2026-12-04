"""Relabelling changes names and labels, never a number.

For every Turkish table that has an English counterpart (output/tr/<layer> →
output/en/<layer>, written by build_tr and relabel):

- same number of rows, columns in the same order under their glossary names,
  same types (an ENUM may become VARCHAR);
- every non-string column identical, row by row (positional join, NULL = NULL);
- every string column equal, row by row, to the glossary's English for the Turkish
  value: through `Glossary.value` for labels, through `Glossary.id` for ids (all
  distinct values when there are at most ID_FULL_CHECK of them, else every value
  whose hash falls in a 1/ID_SAMPLE slice), and through the English id pattern for
  every row.

The English DuckDB file must hold the same tables as the English Parquet folder.

`test_turkish_build_equals_reference` compares this repo's Turkish build with the
Turkish site's published dataset when LUMODA_TR_REFERENCE names it (a .duckdb or a
Parquet folder; paths separated by os.pathsep): every row of every table, as
multisets. That is the link between numbers here and numbers on the Turkish site.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pytest

from retail_lab_data import glossary as gl
from retail_lab_data.relabel import DUCKDB_NAMES
from retail_lab_data.sources import LAYERS, OUTPUT_DIR, ident, is_string, relation, schema, tables_in

G = gl.load()
ID_FULL_CHECK = 200_000
ID_SAMPLE = 500


def turkish_source(layer: str) -> Path:
    return Path(os.environ.get(f"LUMODA_TR_{layer.upper()}", OUTPUT_DIR / "tr" / layer))


PAIRS = [
    (layer, table)
    for layer in LAYERS
    if (OUTPUT_DIR / "en" / layer).exists() and turkish_source(layer).exists()
    for table in tables_in(turkish_source(layer))
]


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect()
    yield c
    c.close()


def rels(con, layer: str, table: str) -> tuple[str, str]:
    en = OUTPUT_DIR / "en" / layer / f"{G.table(table)}.parquet"
    assert en.exists(), f"no English table for {table}: {en}"
    return relation(con, turkish_source(layer), table), f"read_parquet('{en.as_posix()}')"


def test_pairs_found():
    if not PAIRS:
        pytest.skip("no Turkish and English output: run build_tr and relabel")


@pytest.mark.parametrize("layer,table", PAIRS, ids=[f"{l}:{t}" for l, t in PAIRS] or None)
def test_shape_names_and_types(con, layer, table):
    tr, en = rels(con, layer, table)
    tr_schema, en_schema = schema(con, tr), schema(con, en)
    assert [G.column(table, c) for c, _ in tr_schema] == [c for c, _ in en_schema]
    for (c, t_tr), (_, t_en) in zip(tr_schema, en_schema):
        assert t_en == ("VARCHAR" if is_string(t_tr) else t_tr), f"{table}.{c}: {t_tr} → {t_en}"
    n_tr = con.execute(f"select count(*) from {tr}").fetchone()[0]
    n_en = con.execute(f"select count(*) from {en}").fetchone()[0]
    assert n_tr == n_en


@pytest.mark.parametrize("layer,table", PAIRS, ids=[f"{l}:{t}" for l, t in PAIRS] or None)
def test_non_string_columns_identical(con, layer, table):
    tr, en = rels(con, layer, table)
    pairs = [(c, G.column(table, c)) for c, t in schema(con, tr) if not is_string(t)]
    if not pairs:
        pytest.skip(f"{table} has only string columns")
    differs = " OR ".join(f"t.{ident(c)} IS DISTINCT FROM e.{ident(e)}" for c, e in pairs)
    counts = ", ".join(f"count(*) FILTER (WHERE t.{ident(c)} IS DISTINCT FROM e.{ident(e)})" for c, e in pairs)
    row = con.execute(
        f"select count(*) FILTER (WHERE {differs}), {counts} "
        f"from (select * from {tr}) t positional join (select * from {en}) e"
    ).fetchone()
    assert row[0] == 0, {c: n for (c, _), n in zip(pairs, row[1:]) if n}


@pytest.mark.parametrize("layer,table", PAIRS, ids=[f"{l}:{t}" for l, t in PAIRS] or None)
def test_string_columns_follow_glossary(con, layer, table):
    tr, en = rels(con, layer, table)
    problems = []
    for column, dtype in schema(con, tr):
        if not is_string(dtype):
            continue
        form, domain = G.value_columns[table, column]
        c_tr, c_en = ident(column), ident(G.column(table, column))
        joined = (
            f"(select t.{c_tr}::VARCHAR as v_tr, e.{c_en} as v_en "
            f"from (select {c_tr} from {tr}) t positional join (select {c_en} from {en}) e)"
        )
        if form in (gl.VERBATIM, gl.FREE_TEXT):
            n = con.execute(f"select count(*) from {joined} where v_tr is distinct from v_en").fetchone()[0]
            if n:
                problems.append(f"{column}: {n} rows changed but the form is {form}")
            continue
        if form == gl.ID:
            pattern = G.id_pattern(domain, "en").replace("'", "''")
            bad = con.execute(
                f"select count(*) from {joined} where (v_tr is null) <> (v_en is null) "
                f"or (v_en is not null and not regexp_full_match(v_en, '{pattern}'))"
            ).fetchone()[0]
            if bad:
                problems.append(f"{column}: {bad} English ids off the pattern or with NULL changed")
            n_distinct = con.execute(f"select count(distinct v_tr) from {joined}").fetchone()[0]
            where = "" if n_distinct <= ID_FULL_CHECK else f"where hash(v_tr) % {ID_SAMPLE} = 0"
            pairs = con.execute(f"select distinct v_tr, v_en from {joined} {where}").fetchall()
            wrong = [(a, b) for a, b in pairs if a is not None and G.id(domain, a) != b]
            if wrong:
                problems.append(f"{column}: {len(wrong)} ids differ from Glossary.id, e.g. {wrong[:3]}")
            continue
        pairs = con.execute(f"select distinct v_tr, v_en from {joined}").fetchall()
        wrong = [(a, b) for a, b in pairs if G.value(table, column, a) != b]
        if wrong:
            problems.append(f"{column}: {wrong[:5]}")
    assert not problems, f"{layer}:{table}\n" + "\n".join(problems)


@pytest.mark.parametrize("layer", [l for l in LAYERS if (OUTPUT_DIR / "en" / DUCKDB_NAMES[l]).exists()])
def test_duckdb_equals_parquet(con, layer):
    db = OUTPUT_DIR / "en" / DUCKDB_NAMES[layer]
    folder = OUTPUT_DIR / "en" / layer
    assert tables_in(db) == tables_in(folder)
    for table in tables_in(folder):
        a, b = relation(con, db, table), relation(con, folder, table)
        assert schema(con, a) == schema(con, b), table
        diff = con.execute(
            f"select (select count(*) from (select * from {a} except all select * from {b})) + "
            f"(select count(*) from (select * from {b} except all select * from {a}))"
        ).fetchone()[0]
        assert diff == 0, f"{layer}:{table}: {diff} rows differ between DuckDB and Parquet"


# --- this repo's Turkish build against the Turkish site's published dataset ----------


def references() -> list[Path]:
    value = os.environ.get("LUMODA_TR_REFERENCE", "")
    return [Path(p) for p in value.split(os.pathsep) if p]


REFERENCE_TABLES = [(ref, t) for ref in references() for t in tables_in(ref)]


@pytest.mark.parametrize(
    "ref,table", REFERENCE_TABLES, ids=[f"{r.name}:{t}" for r, t in REFERENCE_TABLES] or None
)
def test_turkish_build_equals_reference(con, ref, table):
    layer = "crm" if table in {"musteri", "fis", "fis_satir", "online_liste_gunluk", "online_olay", "yorum"} else "retail"
    ours_src = OUTPUT_DIR / "tr" / layer
    if not (ours_src / f"{table}.parquet").exists():
        pytest.skip(f"no Turkish build of {table} in {ours_src}")
    ours, theirs = relation(con, ours_src, table), relation(con, ref, table)
    s_ours, s_theirs = schema(con, ours), schema(con, theirs)
    assert [c for c, _ in s_ours] == [c for c, _ in s_theirs]
    cols = ", ".join(f"{ident(c)}::VARCHAR" if is_string(t) else ident(c) for c, t in s_theirs)
    counts = con.execute(
        f"select (select count(*) from {ours}), (select count(*) from {theirs}), "
        f"(select count(*) from (select {cols} from {ours} except all select {cols} from {theirs})), "
        f"(select count(*) from (select {cols} from {theirs} except all select {cols} from {ours}))"
    ).fetchone()
    assert counts[0] == counts[1], f"rows: ours {counts[0]}, reference {counts[1]}"
    assert counts[2] == counts[3] == 0, f"rows only in ours {counts[2]}, only in reference {counts[3]}"
