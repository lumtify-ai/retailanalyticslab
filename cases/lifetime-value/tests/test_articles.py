"""The numbers of the six Lifetime value articles.

(a) Every number in the English articles is in the Turkish full run's report (`cikti/rapor.txt`, Turkish number format).
(b) The same numbers are in this repo's `output/report.txt`, when it has been printed (the same run, by `report.py`).
(c) Each English article prints the same numbers as its Turkish article, as many times (a translation never changes a number). A
    Turkish figure found stale against the report would be listed in STALE and the English article would print the report's.

The Turkish case is `LUMODA_TR_LTV_CASE` (see `turkish_run.py` for its default); the Turkish articles are read from the Turkish
repository's main checkout. A missing report or article folder skips the tests that need it and says so.
"""

import re
from collections import Counter
from pathlib import Path

import pytest

import number_check
from retail_analytics import number_check as shared

TR_ARTICLES = number_check.ROOT.parents[2] / "perakendeanalitigi" / "site" / "src" / "content" / "yazi" / "crm" / "yasam-boyu-deger"

# English article -> Turkish article (glossary/site.tsv, kind `article`)
ARTICLES = {
    "the-big-bag": "buyuk-poset",
    "what-is-a-customer-worth": "bir-musteri-kac-lira",
    "what-the-first-basket-says": "ilk-sepet-ne-soyler",
    "how-long-to-wait": "ne-kadar-beklemeli",
    "the-second-year": "ikinci-yil",
    "how-success-is-measured": "basari-nasil-olculur",
}

# {english article: {turkish figure: report figure}} (comparison form, `1234.5`); none found
STALE: dict[str, dict[str, str]] = {}


@pytest.fixture(scope="module")
def tr_report() -> Path:
    if not number_check.tr_report().exists():
        pytest.skip(f"no Turkish report: {number_check.tr_report()} (LUMODA_TR_LTV_CASE)")
    return number_check.tr_report()


def test_the_articles_are_there_and_named_as_the_glossary_names_them():
    from retail_lab_data import glossary
    assert sorted(p.stem for p in number_check.ARTICLES.glob("*.mdx")) == sorted(ARTICLES)
    rows = {r["slug_en"].split("/")[-1]: r["slug_tr"].split("/")[-1] for r in glossary.load().rows("site.tsv")
            if r["kind"] == "article" and r["slug_en"].startswith("crm/lifetime-value/")}
    assert rows == ARTICLES


def test_every_number_is_in_the_turkish_report(tr_report):
    found = shared.find(number_check.ARTICLES, tr_report, "tr")
    assert [f"{f.file.name}:{f.line}: {f.number} ({f.reason})" for f in found] == []
    assert number_check.main() == 0


def test_every_number_is_in_the_english_report_if_there_is_one():
    if not number_check.REPORT.exists():
        pytest.skip("no English report printed (report.py --run output/turkish_run > output/report.txt)")
    assert shared.find(number_check.ARTICLES, number_check.REPORT, "en") == []


def numbers(path: Path, fmt: str) -> Counter:
    """Every number the article prints (the check's own reading), in comparison form."""
    normal = shared.normalize_tr if fmt == "tr" else shared.normalize
    found = Counter()
    for _, line in shared.lines(path.read_text(encoding="utf-8")):
        if not re.match(r"^\s*(sira|order)\s*:", line):
            found.update(normal(m.group(1)) for m in shared.NUMBER.finditer(line))
    return found


@pytest.mark.parametrize("english", sorted(ARTICLES))
def test_the_same_numbers_as_the_turkish_article(english):
    turkish = TR_ARTICLES / f"{ARTICLES[english]}.mdx"
    if not turkish.exists():
        pytest.skip(f"Turkish article missing: {turkish}")
    tr = numbers(turkish, "tr")
    for old, new in STALE.get(english, {}).items():
        tr[old] -= 1
        tr[new] += 1
    en = numbers(number_check.ARTICLES / f"{english}.mdx", "en")
    assert (dict(+(tr - en)), dict(+(en - tr))) == ({}, {})
