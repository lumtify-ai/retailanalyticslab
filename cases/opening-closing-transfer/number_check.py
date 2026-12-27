"""Checks that every number in the Opening and closing transfers articles appears in the report.

    ..\\..\\.venv\\Scripts\\python number_check.py              # the Turkish run's rapor.txt
    ..\\..\\.venv\\Scripts\\python number_check.py --english    # this repo's output/report.txt

Exit code 1 if a number is missing. The article numbers come from the Turkish full run's report, so that report, printed in Turkish
number format, is the default: `LUMODA_TR_OC_CASE` (the Turkish case folder, default ../perakendeanalitigi/vakalar/acma-kapama next to
this repo), file `cikti/rapor.txt`. `--english` checks against `output/report.txt` instead (the same run printed by `report.py`,
English format).

The counting rules live in the shared library (`retail_analytics.number_check`); this file holds only the case's article directory,
report files and report commands (the directory is the area `transfer` and the series slug `opening-closing-transfer` of
`glossary/site.tsv`; with no directory the check passes with a warning). Other arguments go to the shared check and override the
defaults; the shared check's match is **not** weakened. The articles write the path median; a path-0 number is labelled as such.
"""

import argparse
import os
import sys
from pathlib import Path

from retail_analytics import number_check as shared

ROOT = Path(__file__).resolve().parent
ARTICLES = ROOT.parents[1] / "site" / "src" / "content" / "article" / "transfer" / "opening-closing-transfer"
REPORT = ROOT / "output" / "report.txt"
REPORT_COMMAND = "..\\..\\.venv\\Scripts\\python report.py --run output\\turkish_run > output\\report.txt"
TR_CASE = Path(os.environ.get("LUMODA_TR_OC_CASE") or ROOT.parents[2] / "perakendeanalitigi" / "vakalar" / "acma-kapama")
TR_REPORT_COMMAND = "in the Turkish case folder: PYTHONIOENCODING=utf-8 .venv/Scripts/python rapor.py > cikti/rapor.txt"


def tr_report(case: Path | None = None) -> Path:
    return (TR_CASE if case is None else case) / "cikti" / "rapor.txt"


def _given(argv: list[str]) -> Path | None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--articles", type=Path)
    known, _ = p.parse_known_args(argv)
    return known.articles


def main(argv: list[str] | None = None) -> int:
    """Calls the shared check with the default directory, report and report command; the given arguments override them."""
    argv = list(argv or [])
    english = "--english" in argv
    argv = [a for a in argv if a != "--english"]
    if _given(argv) is None and not ARTICLES.is_dir():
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
