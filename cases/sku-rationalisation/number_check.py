"""Checks that every number in the SKU rationalisation articles appears in the report.

    ..\\..\\.venv\\Scripts\\python number_check.py              # the Turkish run's rapor.txt (rule B)
    ..\\..\\.venv\\Scripts\\python number_check.py --english    # this repo's output/report.txt

Exit code 1 if a number is missing, 2 if the report is a draft. Under the owner's rule B (docs/STATUS.md,
2026-12-04) the series' article numbers come from the Turkish full run's report, so that report, printed in
Turkish number format, is the default: `LUMODA_TR_SR_CASE` (the Turkish case folder, default
../perakendeanalitigi/vakalar/rasyonalizasyon next to this repo), file `cikti/rapor.txt`. `--english` checks
against this repo's own run instead (`output/report.txt`, English format; optional under rule B).

The counting rules live in the shared library (`retail_analytics.number_check`); this file holds only the
case's article directory, report files and report commands (the directory is the stage `collection` of
`glossary/site.tsv` and the algorithm slug `sku-rationalisation`, as its series and article rows there say; with no
directory the check passes with a warning). Other arguments go to the shared check and
override the defaults (a `--report` of another format needs its `--report-format` too); the shared check's
match is **not** weakened.

A draft report is **rejected** (the Turkish case's own rule): a draft passes the sections resting on a
missing input as "[missing: …]" ("[eksik: …]"), so the skipped section's numbers are not in the report at all
and the survivors look valid. Checking such a file would be the quietest way of saying "every number is
there". The draft mark is `TASLAK` in a Turkish report and `DRAFT` in an English one.
"""

import argparse
import os
import sys
from pathlib import Path

from retail_analytics import number_check as shared

ROOT = Path(__file__).resolve().parent
ARTICLES = ROOT.parents[1] / "site" / "src" / "content" / "article" / "collection" / "sku-rationalisation"
REPORT = ROOT / "output" / "report.txt"
REPORT_COMMAND = "..\\..\\.venv\\Scripts\\python report.py"
TR_CASE = Path(os.environ.get("LUMODA_TR_SR_CASE")
               or ROOT.parents[2] / "perakendeanalitigi" / "vakalar" / "rasyonalizasyon")
TR_REPORT_COMMAND = ("in the Turkish case folder: "
                     "PYTHONIOENCODING=utf-8 .venv/Scripts/python rapor.py > cikti/rapor.txt")
DRAFT_MARKS = {"tr": "TASLAK", "en": "DRAFT"}     # `rapor.py --taslak` / `report.py --draft`


def tr_report(case: Path | None = None) -> Path:
    """The Turkish run's report: `cikti/rapor.txt`, else `rapor.txt` (the first that exists; the first if
    neither does, so the shared check names it as missing)."""
    case = TR_CASE if case is None else case
    candidates = (case / "cikti" / "rapor.txt", case / "rapor.txt")
    return next((p for p in candidates if p.exists()), candidates[0])


def _given(argv: list[str]) -> tuple[Path | None, Path | None, str | None]:
    """`(articles, report, report format)` given on the command line, each None if not given. Parsed **with
    argparse**, not by scanning the list: `--report=FILE` and `--report FILE` (and argparse's abbreviations)
    do the same in the shared check, so the draft gate must see the same."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--articles", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--report-format")
    known, _ = p.parse_known_args(argv)
    return known.articles, known.report, known.report_format


def main(argv: list[str] | None = None) -> int:
    """Calls the shared check with the default directory, report and report command; the given arguments
    override them. A draft report is rejected (module note)."""
    argv = list(argv or [])
    english = "--english" in argv
    argv = [a for a in argv if a != "--english"]
    articles, report, report_format = _given(argv)
    report = (REPORT if english else tr_report()) if report is None else report
    # the format the shared check will apply: the given one, else this wrapper's default
    report_format = report_format or ("en" if english else "tr")
    mark = DRAFT_MARKS.get(report_format, DRAFT_MARKS["en"])
    if report.is_file() and mark in report.read_text(encoding="utf-8"):
        print(f"{report} is a DRAFT report ({mark!r} appears): it cannot be a source for the articles. "
              f"Produce the final report: {REPORT_COMMAND if english else TR_REPORT_COMMAND}", file=sys.stderr)
        return 2
    if articles is None and not ARTICLES.is_dir():
        # no published directory yet passes (no article); a directory given by hand that does not exist is
        # the shared check's error
        print(f"warning: no articles ({ARTICLES}); no number to check", file=sys.stderr)
        return 0
    if english:
        defaults = ["--report", str(REPORT), "--command", REPORT_COMMAND]
    else:
        defaults = ["--report", str(tr_report()), "--report-format", "tr", "--command", TR_REPORT_COMMAND]
    return shared.main(["--articles", str(ARTICLES), *defaults, *argv])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
