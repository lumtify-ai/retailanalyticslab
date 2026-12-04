"""The lost-sales articles' numbers (rule B, docs/STATUS.md 2026-12-04).

(a) Every number in the five English articles is a number of the Turkish full run's
    report (`rapor.txt`, Turkish number format), as the Turkish edition checks its own
    lost-sales articles (`vakalar/yok-satma/sayi_denetimi.py`, the shared
    `perakende_analitik.sayi_denetimi` on `cikti/rapor.txt`). Every number of the
    Turkish articles comes from that one report; no other output is quoted.
(b) If this repo's English run has written `output/report.txt`, every number is in it
    too (extra evidence; not relied on, and no English full run is planned).
(c) Each English article prints the same numbers as its Turkish article, as many times
    (a translation never changes a number). A Turkish figure found stale against the
    report would be listed in STALE and the English article would print the report's.

    ..\\..\\.venv\\Scripts\\python -m pytest -q tests\\test_articles.py

Environment: `LUMODA_TR_LS_CASE`, the Turkish lost-sales case folder (default
../perakendeanalitigi/vakalar/yok-satma next to this repo); its report is
`cikti/rapor.txt`. A missing report or Turkish article folder skips the tests that need
it and says so.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import pytest

from retail_analytics import number_check

import number_check as case_check

REPO_ROOT = Path(__file__).resolve().parents[3]
TR_REPO = REPO_ROOT.parent / "perakendeanalitigi"
TR_CASE = Path(os.environ.get("LUMODA_TR_LS_CASE") or TR_REPO / "vakalar" / "yok-satma")
TR_ARTICLES = TR_REPO / "site" / "src" / "content" / "yazi" / "is-zekasi" / "satis-kaybi"
EN_ARTICLES = (REPO_ROOT / "site" / "src" / "content" / "article" / "business-intelligence"
               / "lost-sales")
EN_REPORT = Path(__file__).resolve().parents[1] / "output" / "report.txt"

# English article -> Turkish article (glossary/site.tsv, kind `article`).
ARTICLES = {
    "the-night-before": "onceki-gece",
    "how-lost-sales-are-calculated": "satis-kaybi-nasil-hesaplanir",
    "three-methods-one-referee": "uc-yontem-bir-hakem",
    "ali-or-veli": "ali-mi-veli-mi",
    "who-owns-the-loss": "kaybin-sahibi",
}

# Turkish article figures that are stale against the Turkish report:
# {english article: {turkish figure: report figure}} (comparison form, `1234.5`).
# None found: every Turkish figure is the report's, in the place the article quotes it.
STALE: dict[str, dict[str, str]] = {}


def tr_report() -> Path:
    for path in (TR_CASE / "cikti" / "rapor.txt", TR_CASE / "rapor.txt"):
        if path.exists():
            return path
    pytest.skip(f"no Turkish lost-sales report under {TR_CASE} (cikti/rapor.txt); "
                "set LUMODA_TR_LS_CASE to the Turkish case folder")


def describe(findings) -> list[str]:
    return [f"{f.file.name}:{f.line}: {f.number} ({f.reason})" for f in findings]


def test_the_five_articles_are_there():
    assert sorted(p.stem for p in EN_ARTICLES.glob("*.mdx")) == sorted(ARTICLES)


def test_every_number_is_in_the_turkish_report():
    findings = number_check.find(EN_ARTICLES, tr_report(), "tr")
    assert describe(findings) == []


def test_the_check_exits_clean_from_the_command_line():
    report = tr_report()
    assert number_check.main(["--articles", str(EN_ARTICLES), "--report", str(report),
                              "--report-format", "tr"]) == 0


def test_the_case_check_exits_clean(monkeypatch):
    # the case's own number_check.py, whose default is the Turkish report (rule B)
    monkeypatch.setattr(case_check, "TR_CASE", TR_CASE)
    tr_report()
    assert case_check.main([]) == 0


def test_every_number_is_in_the_english_report_if_there_is_one():
    if not EN_REPORT.exists():
        pytest.skip(f"no English run report at {EN_REPORT} (optional under rule B)")
    findings = number_check.find(EN_ARTICLES, EN_REPORT, "en")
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


@pytest.mark.parametrize("english", sorted(ARTICLES))
def test_the_same_numbers_as_the_turkish_article(english):
    turkish = TR_ARTICLES / f"{ARTICLES[english]}.mdx"
    if not turkish.exists():
        pytest.skip(f"Turkish article missing: {turkish}")
    tr = numbers(turkish, "tr")
    for old, new in STALE.get(english, {}).items():
        tr[old] -= 1
        tr[new] += 1
    en = numbers(EN_ARTICLES / f"{english}.mdx", "en")
    assert (dict(+(tr - en)), dict(+(en - tr))) == ({}, {})
