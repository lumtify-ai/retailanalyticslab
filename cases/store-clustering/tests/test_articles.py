"""The Store Grouping articles' numbers (rule B, docs/STATUS.md 2026-12-04).

(a) Every number in the six English articles is a number of the Turkish full runs' reports
    (Turkish number format): this case's own `cikti/rapor.txt` and Initial Allocation's
    `cikti/rapor.txt`, whose CLUSTER section (Turkish `KÜME`) holds the cluster arms'
    initial-allocation results that `how-success-is-measured` and `putting-the-clusters-to-use`
    print. The Turkish edition checks its Mağaza Gruplama articles against the two reports
    together (docs/STATUS.md, 2026-12-05); the check here reads them concatenated, as one report.
(b) There is no English full run for this case (rule B); if one is ever made and both English
    reports exist (`output/report.txt` here and Initial Allocation's), every number is in them too
    (extra evidence; not relied on).
(c) Each English article prints the same numbers as its Turkish article, as many times (a
    translation never changes a number). A Turkish figure found stale against the reports would be
    listed in STALE and the English article would print the reports'.

    ..\\..\\.venv\\Scripts\\python -m pytest -q tests\\test_articles.py

Environment: `LUMODA_TR_SC_CASE`, the Turkish store clustering case folder (default
../perakendeanalitigi/vakalar/kumeleme next to this repo), and `LUMODA_TR_IA_CASE`, the Turkish
Initial Allocation case folder (default ../perakendeanalitigi/vakalar/allocation); each report is
`cikti/rapor.txt`. A missing report or Turkish article folder skips the tests that need it and says
so.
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
TR_SC_CASE = Path(os.environ.get("LUMODA_TR_SC_CASE") or TR_REPO / "vakalar" / "kumeleme")
TR_IA_CASE = Path(os.environ.get("LUMODA_TR_IA_CASE") or TR_REPO / "vakalar" / "allocation")
TR_ARTICLES = TR_REPO / "site" / "src" / "content" / "yazi" / "magaza-kumeleme" / "magaza-gruplama"
EN_ARTICLES = REPO_ROOT / "site" / "src" / "content" / "article" / "store-clustering" / "store-grouping"
EN_REPORTS = (Path(__file__).resolve().parents[1] / "output" / "report.txt",
              REPO_ROOT / "cases" / "initial-allocation" / "output" / "report.txt")

# English article -> Turkish article (glossary/site.tsv, kind `article`).
ARTICLES = {
    "alis-anatolian-store": "ali-nin-anadolu-magazasi",
    "how-the-clustering-decision-is-made": "karar-nasil-verilir",
    "grouping-by-rule": "kural-tabanli-yontem",
    "grouping-with-machine-learning": "makine-ogrenmesiyle-gruplama",
    "putting-the-clusters-to-use": "kumeyi-kullanmak",
    "how-success-is-measured": "basari-nasil-olculur",
}

# Turkish article figures that are stale against the Turkish reports:
# {english article: {turkish figure: report figure}} (comparison form, `1234.5`).
# None found: every Turkish figure is the reports' (checked 2026-12-05: each number of the six
# Turkish articles is in the two reports together, and the figures read as the reports' lines; the
# allocation figures as the CLUSTER section's path 0 table, differences and paths block).
STALE: dict[str, dict[str, str]] = {}


def _report(case: Path, name: str, variable: str) -> Path:
    for path in (case / "cikti" / "rapor.txt", case / "rapor.txt"):
        if path.exists():
            return path
    pytest.skip(f"no Turkish {name} report under {case} (cikti/rapor.txt); set {variable} to the "
                "Turkish case folder")


@pytest.fixture(scope="module")
def tr_report(tmp_path_factory) -> Path:
    """The two Turkish reports concatenated: the clustering case's, then Initial Allocation's."""
    parts = [_report(TR_SC_CASE, "store clustering", "LUMODA_TR_SC_CASE"),
             _report(TR_IA_CASE, "Initial Allocation", "LUMODA_TR_IA_CASE")]
    out = tmp_path_factory.mktemp("reports") / "rapor.txt"
    out.write_text("\n".join(p.read_text(encoding="utf-8") for p in parts), encoding="utf-8")
    return out


def describe(findings) -> list[str]:
    return [f"{f.file.name}:{f.line}: {f.number} ({f.reason})" for f in findings]


def test_the_six_articles_are_there():
    assert sorted(p.stem for p in EN_ARTICLES.glob("*.mdx")) == sorted(ARTICLES)


def test_every_number_is_in_the_turkish_reports(tr_report):
    findings = number_check.find(EN_ARTICLES, tr_report, "tr")
    assert describe(findings) == []


def test_the_check_exits_clean_from_the_command_line(tr_report):
    assert number_check.main(["--articles", str(EN_ARTICLES), "--report", str(tr_report),
                              "--report-format", "tr"]) == 0


def test_every_number_is_in_the_english_reports_if_there_are_any(tmp_path):
    missing = [str(p) for p in EN_REPORTS if not p.exists()]
    if missing:
        pytest.skip(f"no English run report: {', '.join(missing)} (no English full run, rule B)")
    both = tmp_path / "report.txt"
    both.write_text("\n".join(p.read_text(encoding="utf-8") for p in EN_REPORTS), encoding="utf-8")
    assert describe(number_check.find(EN_ARTICLES, both, "en")) == []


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
