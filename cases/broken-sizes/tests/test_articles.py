"""The Broken-Size Transfer and Broken Sizes and Slow-Moving Stock articles' numbers (rule B,
docs/STATUS.md 2026-12-04). One case backs both series.

(a) Every number in the eight English articles (six in Transfer, two concept articles in Business
    intelligence) is a number of the Turkish full run's report (`cikti/rapor.txt`, Turkish number
    format), as the Turkish edition checks its own two series (`perakende_analitik.sayi_denetimi --yazi
    ../../site/src/content/yazi/transfer/kiriklik-transferi --rapor cikti/rapor.txt`, and the same for
    `is-zekasi/kiriklik-atil-stok`; the Turkish README and `cikti/YEDEK-NOTU.md`). The Turkish case
    has no `rapor.txt` at its root. Its `cikti/` also holds `rapor_taslak.txt`, a draft printed with
    31 inputs missing and 4 sections skipped ("bu çıktı yazılara kaynak olamaz": it can be no
    article's source); it is not used.
(b) There is no English full run for this case (rule B); if one is ever made and
    `output/report.txt` exists, every number is in it too (extra evidence; not relied on).
(c) Each English article prints the same numbers as its Turkish article, as many times (a
    translation never changes a number). A Turkish figure found stale against the report would be
    listed in STALE and the English article would print the report's.

    ..\\..\\.venv\\Scripts\\python -m pytest -q tests\\test_articles.py

Environment: `LUMODA_TR_BS_CASE`, the Turkish broken-sizes case folder (default
../perakendeanalitigi/vakalar/kiriklik next to this repo); its report is `cikti/rapor.txt`. A missing
report or Turkish article folder skips the tests that need it and says so.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import pytest

from retail_analytics import number_check

REPO_ROOT = Path(__file__).resolve().parents[3]
TR_REPO = REPO_ROOT.parent / "perakendeanalitigi"
TR_CASE = Path(os.environ.get("LUMODA_TR_BS_CASE") or TR_REPO / "vakalar" / "kiriklik")
TR_CONTENT = TR_REPO / "site" / "src" / "content" / "yazi"
EN_CONTENT = REPO_ROOT / "site" / "src" / "content" / "article"
EN_REPORT = Path(__file__).resolve().parents[1] / "output" / "report.txt"

# English series folder -> Turkish series folder (glossary/site.tsv, kind `series`).
SERIES = {
    "transfer/broken-size-transfer": "transfer/kiriklik-transferi",
    "business-intelligence/broken-sizes-and-slow-moving-stock": "is-zekasi/kiriklik-atil-stok",
}

# English article -> Turkish article, per series (glossary/site.tsv, kind `article`).
ARTICLES = {
    "transfer/broken-size-transfer": {
        "the-sizes-left-behind": "tek-kalan-bedenler",
        "how-the-decision-is-made": "karar-nasil-verilir",
        "the-experts-rule": "kural-tabanli-yontem",
        "sales-potential": "satis-potansiyeli",
        "building-the-transfer": "transferi-kurmak",
        "how-success-is-measured": "basari-nasil-olculur",
    },
    "business-intelligence/broken-sizes-and-slow-moving-stock": {
        "what-is-a-broken-size": "kiriklik-nedir",
        "what-is-slow-moving-stock": "atil-stok-nedir",
    },
}

# Turkish article figures that are stale against the Turkish report:
# {"<series>/<english article>": {turkish figure: report figure}} (comparison form, `1234.5`).
# None found: every Turkish figure is the report's (checked 2026-12-05: each number of the eight
# Turkish articles is in cikti/rapor.txt, as cikti/YEDEK-NOTU.md records for the Turkish check on
# 2026-12-03).
STALE: dict[str, dict[str, str]] = {}

PAIRS = [(series, english) for series, articles in ARTICLES.items() for english in sorted(articles)]


def tr_report() -> Path:
    for path in (TR_CASE / "cikti" / "rapor.txt", TR_CASE / "rapor.txt"):
        if path.exists():
            return path
    pytest.skip(f"no Turkish broken-sizes report under {TR_CASE} (cikti/rapor.txt); "
                "set LUMODA_TR_BS_CASE to the Turkish case folder")


def describe(findings) -> list[str]:
    return [f"{f.file.name}:{f.line}: {f.number} ({f.reason})" for f in findings]


@pytest.mark.parametrize("series", sorted(SERIES))
def test_the_articles_are_there(series):
    assert sorted(p.stem for p in (EN_CONTENT / series).glob("*.mdx")) == sorted(ARTICLES[series])


@pytest.mark.parametrize("series", sorted(SERIES))
def test_every_number_is_in_the_turkish_report(series):
    findings = number_check.find(EN_CONTENT / series, tr_report(), "tr")
    assert describe(findings) == []


@pytest.mark.parametrize("series", sorted(SERIES))
def test_the_check_exits_clean_from_the_command_line(series):
    report = tr_report()
    assert number_check.main(["--articles", str(EN_CONTENT / series), "--report", str(report),
                              "--report-format", "tr"]) == 0


@pytest.mark.parametrize("series", sorted(SERIES))
def test_every_number_is_in_the_english_report_if_there_is_one(series):
    if not EN_REPORT.exists():
        pytest.skip(f"no English run report at {EN_REPORT} (no English full run, rule B)")
    findings = number_check.find(EN_CONTENT / series, EN_REPORT, "en")
    assert describe(findings) == []


def numbers(path: Path, fmt: str) -> Counter:
    """Every number the article prints (the check's own reading), in comparison form."""
    normal = number_check.normalize_tr if fmt == "tr" else number_check.normalize
    found = Counter()
    for _, line in number_check.lines(path.read_text(encoding="utf-8")):
        if re.match(r"^\s*(sira|order)\s*:", line):
            continue
        for m in number_check.NUMBER.finditer(line):
            found[normal(m.group(1))] += 1
    return found


@pytest.mark.parametrize("series,english", PAIRS)
def test_the_same_numbers_as_the_turkish_article(series, english):
    turkish = TR_CONTENT / SERIES[series] / f"{ARTICLES[series][english]}.mdx"
    if not turkish.exists():
        pytest.skip(f"Turkish article missing: {turkish}")
    tr = numbers(turkish, "tr")
    for old, new in STALE.get(f"{series}/{english}", {}).items():
        tr[old] -= 1
        tr[new] += 1
    en = numbers(EN_CONTENT / series / f"{english}.mdx", "en")
    assert (dict(+(tr - en)), dict(+(en - tr))) == ({}, {})
