"""The Foundations figures: English run = Turkish article = Turkish run.

(a) Every figure `report.py` computes from the English dataset equals the number the
    Turkish article prints, and the same SQL run on the Turkish dataset (its tables
    exposed under the glossary's English column names, its values passed in Turkish)
    gives the same figure.
(b) Every number in the two English articles is a report figure or sits in the short
    allowlist below.

    ..\\..\\.venv\\Scripts\\python -m pytest -q tests

Environment: `LUMODA_V4_DB` (English dataset, default data/output/en/lumoda-v4.duckdb),
`LUMODA_TR_REFERENCE` (the Turkish published dataset, default
../perakendeanalitigi/veri/cikti/lumoda-v4.duckdb next to this repo). A missing
dataset skips the tests that need it and says so.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import duckdb
import pytest

import report
from retail_lab_data.glossary import Glossary

REPO_ROOT = report.REPO_ROOT
TR_REPO = REPO_ROOT.parent / "perakendeanalitigi"
TR_DB = Path(os.environ.get("LUMODA_TR_REFERENCE") or TR_REPO / "veri" / "cikti" / "lumoda-v4.duckdb")
TR_ARTICLES = TR_REPO / "site" / "src" / "content" / "yazi" / "temeller"
EN_ARTICLES = REPO_ROOT / "site" / "src" / "content" / "article" / "foundations"

WHAT_IS = "what-is-retail-analytics"
HIERARCHY = "product-hierarchy"
ARTICLE_SECTION = {WHAT_IS: "what_is", HIERARCHY: "hierarchy"}
TR_FILE = {WHAT_IS: "perakende-analitigi-nedir.mdx", HIERARCHY: "urun-hiyerarsisi.mdx"}

GLOSSARY = Glossary()


# --- fixtures ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def en() -> dict:
    path = report.db_path()
    if not path.exists():
        pytest.skip(f"{path} missing; build the English dataset (data/README.md)")
    return report.report(report.connect(path))


def turkish_connection(path: Path) -> duckdb.DuckDBPyConnection:
    """The Turkish tables under the glossary's English table and column names.

    Columns are only renamed (`magaza_id as store_id`); every value stays Turkish,
    so the report's SQL runs on the Turkish data as published."""
    con = duckdb.connect()
    con.execute(f"attach '{path.as_posix()}' as tr (read_only)")
    present = {r[0] for r in con.execute(
        "select table_name from information_schema.tables where table_catalog = 'tr'").fetchall()}
    for table_tr, table_en in GLOSSARY.tables.items():
        if table_tr not in present:
            continue
        columns = [r[0] for r in con.execute(
            "select column_name from information_schema.columns "
            "where table_catalog = 'tr' and table_name = ? order by ordinal_position",
            [table_tr]).fetchall()]
        select = ", ".join(f'"{c}" as "{GLOSSARY.column(table_tr, c)}"' for c in columns)
        con.execute(f'create view "{table_en}" as select {select} from tr."{table_tr}"')
    return con


def turkish_codes() -> report.Codes:
    """The report's filter values in Turkish, each checked against the glossary."""
    online = "ONL"
    continuity = "DEVAMLI"
    example = "MDL0012-SYH-M"          # the SKU the Turkish article reads
    assert GLOSSARY.id("store_id", online) == report.EN.online_store
    assert GLOSSARY.value("urun", "sezon_kodu", continuity) == report.EN.continuity
    assert GLOSSARY.value("urun", "urun_id", example) == report.EN.example_sku
    return report.Codes(online_store=online, continuity=continuity, example_sku=example)


@pytest.fixture(scope="module")
def tr() -> dict:
    if not TR_DB.exists():
        pytest.skip(f"{TR_DB} missing; set LUMODA_TR_REFERENCE to the Turkish lumoda-v4.duckdb")
    return report.report(turkish_connection(TR_DB), turkish_codes())


def get(figures: dict, key: str):
    section, name = key.split(".", 1)
    value = figures[section]
    for part in name.split("."):
        value = value[part]
    return value


# --- (a) the Turkish article's numbers -------------------------------------------

# (article, figure, the text the Turkish article prints, its value). The text is
# looked up in the Turkish article so a later edit there shows up here.
TURKISH_PRINTED = [
    (WHAT_IS, "hierarchy.physical_stores", "84 mağaza", 84),
    (WHAT_IS, "what_is.season_options", "250\n<T k=\"option\">option</T> aldık", 250),
    (WHAT_IS, "what_is.season_skus", "1.166 ürün", 1166),
    (WHAT_IS, "what_is.stores_open", "79 mağazamız", 79),
    (WHAT_IS, "what_is.monday_store_options", "**14.457**", 14457),
    (WHAT_IS, "what_is.monday_store_skus", "**59.794**", 59794),
    (WHAT_IS, "what_is.season_mondays", "29 pazartesi", 29),
    (WHAT_IS, "what_is.season_store_options", "**350.414**", 350414),
    (WHAT_IS, "what_is.sales_rows_millions", "yaklaşık 18 milyon", 18),
    (HIERARCHY, "hierarchy.physical_stores", "84 mağaza ve bir online kanal", 84),
    (HIERARCHY, "hierarchy.models", "sayısı 148", 148),
    (HIERARCHY, "hierarchy.options", "370 option", 370),
    (HIERARCHY, "hierarchy.skus", "1.678 SKU", 1678),
    (HIERARCHY, "hierarchy.sku_cells", "1.678 × 84 = **140.952 hücre**", 140952),
    (HIERARCHY, "hierarchy.option_cells", "370 × 84 = **31.080 hücreye**", 31080),
    (HIERARCHY, "hierarchy.colours_per_model", "iki buçuk rengi", 2.5),
    (HIERARCHY, "hierarchy.size_set_count", "altı ayrı beden seti", 6),
    (HIERARCHY, "hierarchy.size_orders", "1'den 5'e", [1, 2, 3, 4, 5]),
]


def tr_article(slug: str) -> str:
    path = TR_ARTICLES / TR_FILE[slug]
    if not path.exists():
        pytest.skip(f"{path} missing (Turkish repository not next to this one)")
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("slug,key,printed,value", TURKISH_PRINTED,
                         ids=[f"{s}:{k}" for s, k, _, _ in TURKISH_PRINTED])
def test_figure_equals_the_turkish_article(en, slug, key, printed, value):
    assert printed in tr_article(slug), f"the Turkish article no longer prints {printed!r}"
    assert get(en, key) == value


@pytest.mark.parametrize("slug,key,printed,value", TURKISH_PRINTED,
                         ids=[f"{s}:{k}" for s, k, _, _ in TURKISH_PRINTED])
def test_turkish_run_gives_the_same_figure(tr, slug, key, printed, value):
    assert get(tr, key) == value


def test_size_table_equals_the_turkish_article_and_run(en, tr):
    """The size-set table: English names; the Turkish run, translated, is the same."""
    text = tr_article(HIERARCHY)
    for name_tr, sizes in [("Kadın Harf", "XS · S · M · L · XL"), ("Kadın Numara", "34 · 36 · 38 · 40 · 42"),
                           ("Erkek Harf", "S · M · L · XL · XXL"), ("Erkek Numara", "30 · 32 · 34 · 36 · 38")]:
        assert f"| {name_tr} | {sizes} |" in text
        name_en = GLOSSARY.value("urun", "beden_seti", name_tr)
        assert " · ".join(get(en, "hierarchy.size_sets")[name_en]) == sizes
    sets = get(en, "hierarchy.size_sets")
    assert sets["Unisex Alpha"] == sets["Men's Alpha"]       # "Erkek setleriyle aynı"
    assert sets["Unisex Numeric"] == sets["Men's Numeric"]
    translated = {
        GLOSSARY.value("urun", "beden_seti", name): [GLOSSARY.value("urun", "beden", s) for s in sizes]
        for name, sizes in get(tr, "hierarchy.size_sets").items()
    }
    assert translated == sets


def test_label_34_sits_at_both_ends(en, tr):
    """'34' is the smallest women's numeric size and the middle men's numeric size."""
    text = tr_article(HIERARCHY)
    assert "Kadın pantolonunda 34 en küçük beden" in text
    assert "Erkek pantolonunda 34 tam\nortada" in text
    for figures in (en, tr):
        where = get(figures, "hierarchy.labels_in_several_sets")["34"]
        positions = sorted(where.values())
        assert positions[0] == 1 and positions[-1] == 3


def test_example_sku_equals_the_turkish_article_and_run(en, tr):
    text = tr_article(HIERARCHY)
    for printed in ("MDL0012-SYH-M", "MDL0012-SYH", '"Balıkçı Yaka Kazak"'):
        assert printed in text
    example_en = get(en, "hierarchy.example")
    example_tr = get(tr, "hierarchy.example")
    columns = {"product_id": "urun_id", "option_id": "option_id", "model_code": "model_kodu",
               "model_name": "model_adi", "gender": "cinsiyet", "category": "ust_kategori",
               "subcategory": "alt_kategori", "line": "line", "colour": "renk", "size": "beden",
               "size_set": "beden_seti"}
    for key, column_tr in columns.items():
        assert GLOSSARY.value("urun", column_tr, example_tr[key]) == example_en[key], key
    assert example_tr["size_order"] == example_en["size_order"] == 3
    assert example_en["model_name"] == "Roll Neck Jumper"
    assert (example_en["colour"], example_en["size"]) == ("Black", "M")


def test_whole_report_equals_the_turkish_run(en, tr):
    """Every number in the report, not only the printed ones, is the same."""
    def numbers(value):
        if isinstance(value, dict):
            return {k: numbers(v) for k, v in value.items()
                    if isinstance(v, (dict, int, float, list))}
        if isinstance(value, list):
            return [numbers(v) for v in value if not isinstance(v, str)]
        return value
    # Strings (size-set names, example labels) are compared, translated, above.
    for section in ("what_is", "hierarchy"):
        en_n = numbers(en[section])
        tr_n = numbers(tr[section])
        for key in ("size_sets", "labels_in_several_sets", "example"):
            en_n.pop(key, None)
            tr_n.pop(key, None)
        assert en_n == tr_n, section
    for key in ("what_is.season_code", "what_is.mid_season_monday", "hierarchy.season_code"):
        assert get(en, key) == get(tr, key)


def test_mid_season_monday_is_the_only_one_with_the_articles_counts(en):
    """The Monday is the author's pick; only one Monday of the season fits."""
    weekly = get(en, "what_is.weekly")
    fits = [d for d, (options, skus) in weekly.items() if (options, skus) == (14457, 59794)]
    assert fits == [get(en, "what_is.mid_season_monday")]
    assert get(en, "what_is.season_store_options") == sum(o for o, _ in weekly.values())
    assert len(weekly) == get(en, "what_is.season_mondays")


def test_broken_pairs_equal_the_turkish_run_not_the_stale_turkish_article(en, tr):
    """The Turkish article's 528 came from v2 and was never updated for v4.

    The query the v2 dataset page published next to 528 gives the same v4 number on
    both datasets; that number, the Turkish run's on the data both editions use, is
    what the English article prints."""
    assert "**528** (mağaza, option) çifti kırık" in tr_article(HIERARCHY)
    pairs_en = get(en, "hierarchy.broken_pairs")
    pairs_tr = get(tr, "hierarchy.broken_pairs")
    assert pairs_en["pairs"] == pairs_tr["pairs"] == 2991
    assert pairs_en["date"] == pairs_tr["date"]
    text = en_article(HIERARCHY, strip_comments=True)
    assert "**2,991** (store, option) pairs are broken" in text
    assert "528" not in text


# --- (b) every number in the English articles -------------------------------------

# Numbers that are not dataset figures. Keep this short; derive a figure in the
# report instead whenever the text states something about Lumoda.
ALLOWLIST = {
    HIERARCHY: {
        4000: "a real chain's models (illustrative order of magnitude, not Lumoda)",
        400: "a real chain's stores (illustrative order of magnitude, not Lumoda)",
    },
    WHAT_IS: {},
}

# Dataset figures the English text spells out in words, with the figure they state.
SPELLED = {
    HIERARCHY: [
        ("two and a half colours", "hierarchy.colours_per_model", 2.5),
        ("six size sets", "hierarchy.size_set_count", 6),
    ],
    WHAT_IS: [],
}

# Not printed in any article: per-Monday counts and the stale Turkish 528 (kept for the record).
NOT_PRINTED = {"weekly", "turkish_article_v2_figure", "mid_season_monday_number"}

ID = re.compile(r"\bMDL\d{4}(?:-[A-Z]{2,3})?(?:-[A-Z0-9]{1,3})?\b")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def en_article(slug: str, strip_comments: bool = False) -> str:
    text = (EN_ARTICLES / f"{slug}.mdx").read_text(encoding="utf-8")
    body = text.split("---", 2)[2]                             # drop the frontmatter
    body = re.sub(r"^import .*$", "", body, flags=re.M)
    if strip_comments:
        body = re.sub(r"\{/\*.*?\*/\}", "", body, flags=re.S)
    return body


def report_numbers(figures: dict) -> set[float]:
    found: set[float] = set()

    def walk(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k not in NOT_PRINTED:
                    walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif isinstance(value, bool):
            pass
        elif isinstance(value, (int, float)):
            found.add(float(value))
        elif isinstance(value, str) and re.fullmatch(r"\d+", value):
            found.add(float(value))                               # size labels: "34"
    walk(figures)
    return found


@pytest.mark.parametrize("slug", [WHAT_IS, HIERARCHY])
def test_every_number_in_the_english_article_is_a_report_figure(en, slug):
    body = en_article(slug, strip_comments=True)
    for found in ID.findall(body):
        example = get(en, "hierarchy.example")
        assert found in (example["product_id"], example["option_id"], example["model_code"]), found
    body = ID.sub(" ", body)
    body = re.sub(r"^\s*\d+\.\s", " ", body, flags=re.M)        # ordered-list markers
    allowed = report_numbers(en)
    stray = []
    for token in NUMBER.findall(body):
        token = token.rstrip(",.")
        assert not re.fullmatch(r"\d{1,3}(\.\d{3})+", token), f"Turkish number format: {token}"
        if re.fullmatch(r"\d{4,}", token):
            stray.append(f"{token} (write thousands with a comma)")
            continue
        value = float(token.replace(",", ""))
        if value not in allowed and value not in ALLOWLIST[slug]:
            stray.append(token)
    assert stray == []


@pytest.mark.parametrize("slug", [WHAT_IS, HIERARCHY])
def test_spelled_out_figures_are_report_figures(en, slug):
    body = " ".join(en_article(slug).split())
    for phrase, key, value in SPELLED[slug]:
        assert phrase.lower() in body.lower(), phrase
        assert get(en, key) == value, key


def test_most_options_have_five_sizes_and_the_rest_one(en):
    """'Most options have five sizes and accessories come in one.'"""
    h = en["hierarchy"]
    assert h["five_size_options"] + h["one_size_options"] == h["options"]
    assert h["five_size_options"] > h["options"] / 2
    assert "Most options have five sizes" in " ".join(en_article(HIERARCHY).split())


def test_written_report_equals_a_fresh_run(en):
    if not report.OUTPUT.exists():
        pytest.skip(f"{report.OUTPUT} missing; run report.py")
    written = json.loads(report.OUTPUT.read_text(encoding="utf-8"))
    assert written == json.loads(json.dumps(en, ensure_ascii=False))
