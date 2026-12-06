"""The Narrowing the Collection (SKU rationalisation) articles' numbers (rule B, docs/STATUS.md 2026-12-04).

(a) Every number in the six English articles (`site/src/content/article/collection/sku-rationalisation`) is a
    number of the Turkish full run's report (`cikti/rapor.txt`, Turkish number format), as the Turkish edition
    checks its own series (`perakende_analitik.sayi_denetimi --yazi ../../site/src/content/yazi/koleksiyon/
    sku-rasyonalizasyonu --rapor cikti/rapor.txt`). A `rapor_taslak.txt` (a draft printed with inputs missing), if one
    appears, is not used.
(b) There is no English full run for this case (rule B); if one is ever made and `output/report.txt` exists,
    every number is in it too (extra evidence; not relied on).
(c) Each English article prints the same numbers as its Turkish article, as many times (a translation never
    changes a number). A Turkish figure found stale against the report is listed in STALE and the English
    article prints the report's.

    ..\\..\\.venv\\Scripts\\python -m pytest -q tests\\test_articles.py

Environment: `LUMODA_TR_SR_CASE`, the Turkish SKU rationalisation case folder (default
C:/Claude/perakendeanalitigi/vakalar/rasyonalizasyon, the Turkish repo next to this one; the same variable
number_check.py reads); its report is
`cikti/rapor.txt`. A missing report or Turkish article folder skips the tests that need it and says so.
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
TR_CASE = Path(os.environ.get("LUMODA_TR_SR_CASE") or TR_REPO / "vakalar" / "rasyonalizasyon")
TR_SERIES = TR_REPO / "site" / "src" / "content" / "yazi" / "koleksiyon" / "sku-rasyonalizasyonu"
EN_SERIES = REPO_ROOT / "site" / "src" / "content" / "article" / "collection" / "sku-rationalisation"
EN_REPORT = Path(__file__).resolve().parents[1] / "output" / "report.txt"

# English article -> Turkish article (glossary/site.tsv, kind `article`).
ARTICLES = {
    "which-one-do-we-cut": "hangisini-cikaralim",
    "cutting-the-tail": "kural-tabanli-yontem",
    "where-does-the-demand-go": "talep-nereye-gider",
    "carry-or-cut": "kesmenin-hesabi",
    "how-the-decision-is-made": "karar-nasil-verilir",
    "how-success-is-measured": "basari-nasil-olculur",
}

# Turkish article figures that are stale against the Turkish report:
# {"<english article>": {turkish figure: report figure}} (comparison form, `1234.5`).
# Empty: every figure of the six Turkish articles is in the Turkish full run's final report (checked when the
# series was ported, 2026-12-06).
STALE: dict[str, dict[str, str]] = {}


def tr_report() -> Path:
    for path in (TR_CASE / "cikti" / "rapor.txt", TR_CASE / "rapor.txt"):
        if path.exists():
            return path
    pytest.skip(f"no Turkish SKU rationalisation report under {TR_CASE} (cikti/rapor.txt; the Turkish "
                "full run writes it); set LUMODA_TR_SR_CASE to the Turkish case folder")


def describe(findings) -> list[str]:
    return [f"{f.file.name}:{f.line}: {f.number} ({f.reason})" for f in findings]


def test_the_articles_are_there():
    assert sorted(p.stem for p in EN_SERIES.glob("*.mdx")) == sorted(ARTICLES)


def test_every_number_is_in_the_turkish_report():
    findings = number_check.find(EN_SERIES, tr_report(), "tr")
    assert describe(findings) == []


def test_the_check_exits_clean_from_the_command_line():
    report = tr_report()
    assert number_check.main(["--articles", str(EN_SERIES), "--report", str(report),
                              "--report-format", "tr"]) == 0


def test_every_number_is_in_the_english_report_if_there_is_one():
    if not EN_REPORT.exists():
        pytest.skip(f"no English run report at {EN_REPORT} (no English full run, rule B)")
    findings = number_check.find(EN_SERIES, EN_REPORT, "en")
    assert describe(findings) == []


def test_the_turkish_articles_themselves_are_in_the_report():
    # The check the Turkish edition runs on its own series; a failure here is a stale Turkish figure, to be
    # listed in STALE (and in docs/STATUS.md) with the report's value printed in English.
    if not TR_SERIES.is_dir():
        pytest.skip(f"Turkish article folder missing: {TR_SERIES}")
    known = number_check.report_numbers(tr_report().read_text(encoding="utf-8"), "tr")
    stale = []
    for path in sorted(TR_SERIES.glob("*.mdx")):
        for no, line in number_check.lines(path.read_text(encoding="utf-8")):
            if re.match(r"^\s*sira\s*:", line):
                continue
            for m in number_check.NUMBER.finditer(line):
                text = m.group(1)
                if not number_check.VALID_TR.fullmatch(text):
                    continue
                value = number_check.normalize_tr(text)
                if number_check._checked(value) and value not in known:
                    stale.append(f"{path.name}:{no}: {text}")
    flagged = {old for figures in STALE.values() for old in figures}
    assert [s for s in stale if number_check.normalize_tr(s.rsplit(" ", 1)[1]) not in flagged] == []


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
    turkish = TR_SERIES / f"{ARTICLES[english]}.mdx"
    if not turkish.exists():
        pytest.skip(f"Turkish article missing: {turkish}")
    english_path = EN_SERIES / f"{english}.mdx"
    if not english_path.exists():
        pytest.fail(f"English article missing: {english_path}")
    tr = numbers(turkish, "tr")
    for old, new in STALE.get(english, {}).items():
        tr[old] -= 1
        tr[new] += 1
    en = numbers(english_path, "en")
    assert (dict(+(tr - en)), dict(+(en - tr))) == ({}, {})


def test_the_turkish_report_is_final():
    # number_check.py rejects a draft (`TASLAK`): a draft skips the sections resting on a missing input, so its
    # survivors would look like a full source.
    assert "TASLAK" not in tr_report().read_text(encoding="utf-8")
