"""The glossary covers the Turkish Lumoda v4 data, one English name per Turkish name.

Three layers of evidence:

1. The glossary files themselves: every English cell filled, and no English name
   given to two different Turkish names (tables, columns, values per domain, codes
   per id kind, names per kind, terms and slugs).
2. The pinned generator: its published schema (the Kaggle column list) equals
   columns.tsv, and every category it defines as a constant has an English value.
3. Generator output: every table, column and string value found in the Turkish
   tables translates, and distinct Turkish values stay distinct in English.
   Sources: LUMODA_TR_SOURCES (paths separated by os.pathsep; Parquet folders or
   .duckdb files), else data/output/tr/{retail,crm} from
   `python -m retail_lab_data.build_tr`.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path

import duckdb
import pytest

from retail_lab_data import glossary as gl
from retail_lab_data.sources import OUTPUT_DIR, is_string, relation, tables_in

G = gl.load()
OUTPUT_TR = OUTPUT_DIR / "tr"

HEADERS = {
    "columns.tsv": ["layer", "table_tr", "column_tr", "table_en", "column_en", "description_en"],
    "values.tsv": ["domain", "value_tr", "value_en", "note"],
    "value_columns.tsv": ["table_tr", "column_tr", "form", "domain", "note"],
    "codes.tsv": ["id_kind", "part", "code_tr", "code_en", "note"],
    "names.tsv": ["kind", "name_tr", "role_tr", "name_en", "role_en", "note"],
    "terms.tsv": ["slug_tr", "term_tr", "term_en", "slug_en", "note", "page_tr"],
    "site.tsv": ["kind", "slug_tr", "name_tr", "slug_en", "name_en", "note"],
    "hidden.tsv": ["name_tr", "name_en", "note"],
    "library.tsv": ["kind", "name_tr", "name_en", "note"],
}
REQUIRED = {
    "columns.tsv": ["table_tr", "table_en"],
    "values.tsv": ["domain", "value_tr", "value_en"],
    "value_columns.tsv": ["table_tr", "column_tr", "form"],
    "codes.tsv": ["id_kind", "part", "code_tr", "code_en"],
    "names.tsv": ["kind", "name_tr", "name_en"],
    "terms.tsv": ["slug_tr", "term_tr", "term_en", "slug_en"],
    "site.tsv": ["kind", "slug_tr", "name_tr", "slug_en", "name_en"],
    "hidden.tsv": ["name_tr", "name_en"],
    "library.tsv": ["kind", "name_tr", "name_en"],
}


def one_to_one(pairs, what: str) -> None:
    """Each Turkish name has one English name and each English name one Turkish name."""
    en_of, tr_of = defaultdict(set), defaultdict(set)
    for tr, en in pairs:
        en_of[tr].add(en)
        tr_of[en].add(tr)
    several_en = {tr: sorted(en) for tr, en in en_of.items() if len(en) > 1}
    shared_en = {en: sorted(tr) for en, tr in tr_of.items() if len(tr) > 1}
    assert not several_en, f"{what}: Turkish name with several English names: {several_en}"
    assert not shared_en, f"{what}: English name given to several Turkish names: {shared_en}"


# --- 1. the files -------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(HEADERS))
def test_header_and_required_cells(name):
    rows = G.rows(name)
    assert rows, name
    assert list(rows[0].keys()) == HEADERS[name]
    for i, r in enumerate(rows, start=2):
        for col in REQUIRED[name]:
            assert (r[col] or "").strip(), f"{name} line {i}: empty {col}"
        assert all(v == v.strip() for v in r.values() if v), f"{name} line {i}: stray whitespace"


def test_every_column_has_english():
    for r in G.rows("columns.tsv"):
        if r["column_tr"]:
            assert r["column_en"], f"{r['table_tr']}.{r['column_tr']}"
            assert re.fullmatch(r"[a-z][a-z0-9_]*", r["column_en"]), r["column_en"]
        assert re.fullmatch(r"[a-z][a-z0-9_]*", r["table_en"]), r["table_en"]


def test_tables_one_to_one():
    one_to_one(G.tables.items(), "table")


# Turkish column names that mean different things in different tables of the logistics
# layer, each with the English names it may take (2026-12-08). Every other Turkish column
# name has one English name in every table.
COLUMN_HOMONYMS = {
    "bolge": {"region", "zone"},            # a store's or node's region; a DC zone
    "sira": {"position", "sequence"},       # a place in a list; a stop's order on a route
    "agirlik_kg": {"weight_kg", "payload_kg"},  # a load's weight; a vehicle's payload
    "km": {"km", "road_km"},                # a trip's km; the distance table's road km
}


def test_columns_one_to_one_across_all_tables():
    # Same Turkish column name → same English name in every table (but for the homonyms
    # above), and no English column name serves two Turkish ones.
    pairs = [(c, en) for (_, c), en in G.columns.items()]
    homonyms = defaultdict(set)
    for c, en in pairs:
        if c in COLUMN_HOMONYMS:
            homonyms[c].add(en)
    assert dict(homonyms) == COLUMN_HOMONYMS
    one_to_one(((c, en) for c, en in pairs if c not in COLUMN_HOMONYMS), "column")
    tr_of = defaultdict(set)
    for c, en in pairs:
        tr_of[en].add(c)
    shared = {en: sorted(tr) for en, tr in tr_of.items() if len(tr) > 1}
    assert not shared, f"column: English name given to several Turkish names: {shared}"


def test_values_one_to_one_per_domain():
    seen = set()
    for r in G.rows("values.tsv"):
        key = (r["domain"], r["value_tr"])
        assert key not in seen, f"duplicate row {key}"
        seen.add(key)
    for domain, mapping in G.domains.items():
        one_to_one(mapping.items(), f"values.tsv domain {domain}")


def test_codes_one_to_one_per_id_kind():
    for kind, mapping in G.codes.items():
        one_to_one(((tr, en) for (_, tr), en in mapping.items()), f"codes.tsv {kind}")


def test_names_one_to_one_per_kind():
    for kind, mapping in G.names.items():
        one_to_one(mapping.items(), f"names.tsv {kind}")


def test_hidden_names_one_to_one():
    # The hidden truth the case library exposes (referee columns and files).
    rows = G.rows("hidden.tsv")
    one_to_one(((r["name_tr"], r["name_en"]) for r in rows), "hidden.tsv")
    for r in rows:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", r["name_en"]), r["name_en"]


def test_library_names_one_to_one_per_kind():
    # Names the case library gives to its own columns, values, keys and modules.
    kinds = defaultdict(list)
    for r in G.rows("library.tsv"):
        kinds[r["kind"]].append((r["name_tr"], r["name_en"]))
        # The two literal kinds hold the exact strings of a run's JSON (S001, "Ankara DC"), not identifiers.
        shape = r"[ -~]+" if r["kind"] in {"nd_key", "nd_value"} else r"[a-z][a-z0-9_]*"
        assert re.fullmatch(shape, r["name_en"]), r["name_en"]
    # In a run's JSON two Turkish keys in different places may share an English one; within one object
    # `turkish_run.translate` stops on that. Each Turkish key still has a single English name.
    keys = kinds.pop("nd_key")
    assert len({tr for tr, _ in keys}) == len(set(keys))
    for kind, pairs in kinds.items():
        one_to_one(pairs, f"library.tsv {kind}")
    # A library column never takes the English name of a hidden-truth column.
    hidden_en = {r["name_en"] for r in G.rows("hidden.tsv")}
    assert not hidden_en & {en for _, en in kinds["column"]}


def test_terms_and_slugs():
    rows = G.rows("terms.tsv")
    one_to_one(((r["slug_tr"], r["term_en"].lower()) for r in rows), "term")
    one_to_one(((r["slug_tr"], r["slug_en"]) for r in rows), "slug")
    for r in rows:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", r["slug_en"]), r["slug_en"]
        # "yes" when the Turkish edition has a page of its own for the term (hreflang).
        assert r["page_tr"] in ("", "yes"), r["slug_tr"]



def test_site_names():
    # Phases, stages, algorithms, series, pages and content values of the site.
    rows = G.rows("site.tsv")
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    for kind, rs in kinds.items():
        one_to_one(((r["slug_tr"], r["slug_en"]) for r in rs), f"site.tsv {kind} slug")
        one_to_one(((r["slug_tr"], r["name_en"].lower()) for r in rs), f"site.tsv {kind} name")
    slug = r"[a-z0-9]+(-[a-z0-9]+)*"
    for r in rows:
        pattern = {"series": f"{slug}/{slug}", "article": f"{slug}(/{slug}){{1,2}}",
                   "page": rf"{slug}(\.gif)?"}.get(r["kind"], slug)
        assert re.fullmatch(pattern, r["slug_en"]), f"site.tsv {r['kind']}: {r['slug_en']}"
    # A series sits under the English slug of its Turkish stage.
    area_en = {r["slug_tr"]: r["slug_en"] for r in kinds["stage"] + kinds["shelf"]}
    for r in kinds["series"] + kinds["article"]:
        area_tr = r["slug_tr"].split("/")[0]
        assert r["slug_en"].split("/")[0] == area_en[area_tr], r["slug_en"]
    # Stages, the off-map shelf, phases and pages share the site root.
    roots = [r["slug_en"] for k in ("stage", "shelf", "phase", "page") for r in kinds[k]]
    assert len(roots) == len(set(roots)), "site.tsv: two root paths share a slug"

def test_value_rules_point_at_existing_entries():
    columns = set(G.columns)
    for (table, column), (form, domain) in G.value_columns.items():
        assert (table, column) in columns, f"value_columns.tsv: unknown column {table}.{column}"
        assert form in gl.FORMS, f"{table}.{column}: unknown form {form!r}"
        if form in (gl.VALUE, gl.LIST, gl.STORE_NAME, gl.PRODUCT_NAME):
            assert domain in G.domains, f"{table}.{column}: unknown domain {domain!r}"
        elif form == gl.NAME:
            assert domain in G.names, f"{table}.{column}: unknown name kind {domain!r}"
        elif form == gl.ID:
            assert domain in G.codes or domain in (gl.OPTION_ID, gl.PRODUCT_ID), domain


def test_templates_translate_examples():
    assert G.value("urun", "urun_id", "MDL0012-SYH-M") == "MDL0012-BLK-M"
    assert G.value("urun", "urun_id", "MDL0101-KRM-STD") == "MDL0101-TER-OS"
    assert G.value("sevkiyat", "kaynak", "DEPO") == "DC"
    assert G.value("sevkiyat", "hedef", "M033") == "S033"
    assert G.value("satis", "kampanya_id", "IKI2024_02") == "SI2024_02"
    assert G.value("magaza", "ad", "İstanbul 4") == "Istanbul 4"
    assert G.value("urun", "ad", "Kadın Collection Örgü Desenli Kazak Gri Melanj XS") == (
        "Women's Collection Cable Knit Jumper Grey Marl XS"
    )
    assert G.value("online_olay", "liste", "kategori:Elbise & Tulum:Kadın") == (
        "category:Dresses & Jumpsuits:Women"
    )
    assert G.value("kampanya", "kapsam_bolge", "Ege,İç Anadolu") == "Aegean,Central Anatolia"
    assert G.value("kampanya", "kapsam_bolge", "") == ""
    with pytest.raises(gl.MissingEnglish):
        G.value("urun", "renk", "Mor")
    with pytest.raises(gl.MissingEnglish):
        G.value("satis", "urun_id", "MDL0012-MOR-M")
    assert re.fullmatch(G.id_pattern("product_id"), "MDL0012-SYH-M")
    assert not re.fullmatch(G.id_pattern("product_id"), "MDL0012-MOR-M")
    assert re.fullmatch(G.id_pattern("location"), "DEPO")
    assert not re.fullmatch(G.id_pattern("store_id"), "DEPO")
    assert re.fullmatch(G.id_pattern("product_id", "en"), "MDL0012-BLK-OS")


# --- 2. the pinned generator ------------------------------------------------------------


def test_schema_equals_pinned_generator():
    from perakende_veri.kaggle.sutunlar import TABLOLAR

    # The Kaggle schema covers the retail and CRM layers; the logistics layer is not
    # published there.
    layer = {r["table_tr"]: r["layer"] for r in G.rows("columns.tsv")}
    kaggle_tables = {t for t in G.tables if layer[t] != "logistics"}
    published = {(t, c) for t, (_, _, cols) in TABLOLAR.items() for c in cols}
    assert set(TABLOLAR) == kaggle_tables
    assert published == {k for k in G.columns if k[0] in kaggle_tables}


def generator_domains():
    from perakende_veri.v4 import sabitler as S
    from perakende_veri.v4 import tablolar as T
    from perakende_veri.v4.crm import sabitler as CS
    from perakende_veri.v4.crm import tablolar as CT
    from perakende_veri.v4.crm.online_olay import OLAY_TIPLERI

    sets = [v for v in S.BEDEN_SETLERI.values()] + [S.AKSESUAR_BEDEN_SETI]
    return {
        "category": list(S.KATEGORILER),
        "subcategory": [a for v in S.KATEGORILER.values() for a in v],
        "product_gender": S.CINSIYETLER,
        "product_name_gender": S.CINSIYETLER,
        "size_set": [name for name, _ in sets],
        "size": [s for _, sizes in sets for s in sizes],
        "fabric": S.OZNITELIKLER["kumas"],
        "fit": S.OZNITELIKLER["kalip"],
        "pattern": S.OZNITELIKLER["desen"],
        "price_segment": S.OZNITELIKLER["fiyat_segmenti"],
        "detail_area": [area for area, _ in S.DETAY.values()],
        "detail": [d for _, ds in S.DETAY.values() for d in ds],
        "model_name": [f"{cut} {sub}" for sub, cuts in S.KESIMLER.items() for cut in cuts],
        "colour": list(S.RENKLER),
        "colour_code": list(S.RENKLER.values()),
        "city": [c[0] for c in S.SEHIRLER],
        "region": [c[1] for c in S.SEHIRLER],
        "country": [t[1] for t in S.TEDARIKCI_TANIMLARI],
        "origin": [t[2] for t in S.TEDARIKCI_TANIMLARI] + list(S.MENSE_V4),
        "specialism": [t[3] for t in S.TEDARIKCI_TANIMLARI] + list(S.UZMANLIK_ALANLARI),
        "season_code": list(S.SEZONLAR) + [S.DEVAMLI],
        "line": list(S.LINE_TALEP_CARPANI),
        "shipment_type": list(T.YAYIMLANAN_SEVK_TIPLERI),
        "order_type": list(T.SIPARIS_TIPLERI),
        "price_lane": list(T.HATLAR),
        "customer_gender": CS.CINSIYETLER,
        "age_group": CS.YAS_GRUPLARI,
        "channel": CS.KAYIT_KANALLARI + CT.KANALLAR,
        "receipt_type": CT.FIS_TIPLERI,
        "event_type": OLAY_TIPLERI,
    }


@pytest.mark.parametrize("domain", sorted(generator_domains()))
def test_generator_constants_have_english(domain):
    missing = sorted(set(generator_domains()[domain]) - set(G.domains.get(domain, {})))
    assert not missing, f"{domain}: no English for {missing}"


def test_generator_names_and_words_have_english():
    from perakende_veri.v4 import sabitler as S
    from perakende_veri.v4 import tablolar as T

    suppliers = {t[0] for t in S.TEDARIKCI_TANIMLARI}
    assert suppliers <= set(G.names["supplier"]), suppliers - set(G.names["supplier"])
    assert S.MARKA in G.names["brand"]
    assert ("word", T.DEPO) in G.codes["location"]


# --- 3. generator output ---------------------------------------------------------------


def sources() -> list[Path]:
    if os.environ.get("LUMODA_TR_SOURCES"):
        return [Path(p) for p in os.environ["LUMODA_TR_SOURCES"].split(os.pathsep) if p]
    return [p for p in (OUTPUT_TR / "retail", OUTPUT_TR / "crm") if p.exists()]


def source_tables() -> list[tuple[Path, str]]:
    return [(src, t) for src in sources() for t in tables_in(src)]


SOURCE_TABLES = source_tables()


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect()
    yield c
    c.close()


def test_output_found():
    if not SOURCE_TABLES:
        pytest.skip("no Turkish output: run `python -m retail_lab_data.build_tr` or set LUMODA_TR_SOURCES")
    found = {t for _, t in SOURCE_TABLES}
    assert found <= set(G.tables), f"tables without English: {found - set(G.tables)}"


@pytest.mark.parametrize(
    "src,table", SOURCE_TABLES, ids=[f"{s.name}:{t}" for s, t in SOURCE_TABLES] or None
)
def test_output_table_translates(con, src, table):
    rel = relation(con, src, table)
    schema = con.execute(f"describe select * from {rel}").fetchall()
    problems = []
    for column, dtype, *_ in schema:
        if (table, column) not in G.columns:
            problems.append(f"{column}: no English column name")
            continue
        if not is_string(dtype):
            continue
        rule = G.value_columns.get((table, column))
        if rule is None:
            problems.append(f"{column}: string column without a rule in value_columns.tsv")
            continue
        form, domain = rule
        col = f'"{column}"::VARCHAR'
        if form == gl.FREE_TEXT:
            continue
        if form == gl.VERBATIM:
            bad = con.execute(
                f"select distinct {col} from {rel} where regexp_matches({col}, '[^0-9:+\\- ]') limit 5"
            ).fetchall()
        elif form == gl.ID:
            pattern = G.id_pattern(domain).replace("'", "''")
            bad = con.execute(
                f"select distinct {col} from {rel} where {col} is not null "
                f"and not regexp_full_match({col}, '{pattern}') limit 5"
            ).fetchall()
        else:
            values = [r[0] for r in con.execute(f"select distinct {col} from {rel}").fetchall()]
            bad, english = [], {}
            for v in values:
                try:
                    english[v] = G.value(table, column, v)
                except gl.MissingEnglish as e:
                    bad.append((v, str(e)))
            if not bad and len(set(english.values())) != len(english):
                problems.append(f"{column}: distinct Turkish values merge in English")
        if bad:
            problems.append(f"{column} ({form} {domain}): {bad}")
    assert not problems, f"{src.name}:{table}\n" + "\n".join(problems)
