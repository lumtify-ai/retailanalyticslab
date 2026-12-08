"""Checks that every number in the Route Optimisation articles appears in the report.

    ..\\..\\.venv\\Scripts\\python number_check.py              # the Turkish run's rapor.txt (rule B)
    ..\\..\\.venv\\Scripts\\python number_check.py --english    # this repo's output/report.txt

Exit code 1 if a number is missing. Under the owner's rule B (docs/STATUS.md, 2026-12-04) the series' article
numbers come from the Turkish full run's report, so that report, printed in Turkish number format, is the default:
`LUMODA_TR_RO_CASE` (the Turkish case folder, default ../perakendeanalitigi/vakalar/rota-optimizasyonu next to
this repo), file `cikti/rapor.txt`. `--english` checks against this repo's own run instead (`output/report.txt`,
English format; optional under rule B).

The counting rules live in the shared library (`retail_analytics.number_check`); this file holds only the case's
article directory, report files and report commands (the directory is the stage `warehousing` of
`glossary/site.tsv` and the series slug `route-optimisation`, as its series and article rows there say; with no
directory the check passes with a warning). Other arguments go to the shared check and override the defaults (a
`--report` of another format needs its `--report-format` too); the shared check's match is **not** weakened. The
articles write the path median; a path-0 number is labelled "in the published data" (spec §6).

The Turkish report has no draft mode (its `rapor.py` prints all or nothing), so there is no draft gate here.
"""

import argparse
import os
import sys
from pathlib import Path

from retail_analytics import number_check as shared

ROOT = Path(__file__).resolve().parent
ARTICLES = ROOT.parents[1] / "site" / "src" / "content" / "article" / "warehousing" / "route-optimisation"
REPORT = ROOT / "output" / "report.txt"
REPORT_COMMAND = "..\\..\\.venv\\Scripts\\python report.py > output\\report.txt"
TR_CASE = Path(os.environ.get("LUMODA_TR_RO_CASE")
               or ROOT.parents[2] / "perakendeanalitigi" / "vakalar" / "rota-optimizasyonu")
TR_REPORT_COMMAND = ("in the Turkish case folder: "
                     "PYTHONIOENCODING=utf-8 .venv/Scripts/python rapor.py > cikti/rapor.txt")


def tr_report(case: Path | None = None) -> Path:
    """The Turkish run's report: `cikti/rapor.txt`, else `rapor.txt` (the first that exists; the first if
    neither does, so the shared check names it as missing)."""
    case = TR_CASE if case is None else case
    candidates = (case / "cikti" / "rapor.txt", case / "rapor.txt")
    return next((p for p in candidates if p.exists()), candidates[0])


def _given(argv: list[str]) -> Path | None:
    """The article directory given on the command line, None if not given (parsed with argparse, as the shared
    check parses it)."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--articles", type=Path)
    known, _ = p.parse_known_args(argv)
    return known.articles


def main(argv: list[str] | None = None) -> int:
    """Calls the shared check with the default directory, report and report command; the given arguments
    override them."""
    argv = list(argv or [])
    english = "--english" in argv
    argv = [a for a in argv if a != "--english"]
    if _given(argv) is None and not ARTICLES.is_dir():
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
