"""Checks that every number in the articles appears in the report file (`report.txt`)
(the block-transfer and lost-sales series use the same check).

    python -m retail_analytics.number_check --articles DIR --report FILE [--report-format tr] [--command "report command"]

Exit code: 0 clean; 1 a missing or badly formatted number; 2 no articles or no report.
`--command` is printed when the report is missing (the command that builds it).

`DIR/*.mdx` is scanned. Not counted: the frontmatter `order` line, fenced code blocks
(opened with ``` or ~~~), integers not greater than 10 and digits inside a word
(`MDL0388`, `SS24`). Numbers are written in English: thousands `,` (in groups of three
only, `1,234,567`), decimals `.` (`12.3`). A sign and `%` are not part of the number
(`−3.2%` → 3.2). Money is TRY; the unit is not part of the number.

The longest run of digits, points and commas counts as one number (trailing
punctuation excluded). A run that does not fit the English format (`1,5`, `12,34`,
`38,1`, `1,234,56`, `1.234.567`) is not trimmed; it is listed as a "format" error
(even below the threshold).

`--report-format tr` reads a report printed by the Turkish edition (`rapor.txt`):
thousands `.`, decimals `,` (`1.234,5`). Its numbers are put in the same comparison form,
so an article's `1,234.5` matches the Turkish report's `1.234,5`, digit for digit. Under
the owner's rule B (docs/STATUS.md, 2026-12-04) a series' article numbers come from the
Turkish full run's report.

Normalisation: thousands commas drop, trailing zeros go (`12.30` → 12.3; `1,000` and
`1000` → 1000). The same rule applies to the report; a number of the articles whose
normal form is not among the report's numbers is missing (a whole-number match, not a
substring: `123` in the report does not cover `12` in an article).
"""

import argparse
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

DEFAULT_COMMAND = "run the command that builds the report"
THRESHOLD = 10                     # integers not greater than this are not checked

NUMBER = re.compile(r"(?<![\w.,])(\d[\d.,]*\d|\d)(?!\w)(?![.,]\d)")    # the longest run
VALID = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")      # English format
VALID_TR = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?")    # Turkish format
REPORT_FORMATS = ("en", "tr")
_FENCE = re.compile(r"^\s*(```|~~~)")


def normalize(text: str) -> str:
    """English number text -> comparison form (`1,234.50` -> `1234.5`)."""
    d = Decimal(text.replace(",", "")).normalize()
    return format(d, "f")


def _checked(text: str) -> bool:
    d = Decimal(normalize(text))
    return not (d == d.to_integral_value() and d <= THRESHOLD)


def lines(text: str):
    """(line no, line) — except the frontmatter `order` line and fenced code blocks."""
    fence = None
    frontmatter = False
    for no, line in enumerate(text.splitlines(), start=1):
        if no == 1 and line.strip() == "---":
            frontmatter = True
            continue
        if frontmatter:
            if line.strip() == "---":
                frontmatter = False
            elif not re.match(r"^\s*order\s*:", line):
                yield no, line
            continue
        m = _FENCE.match(line)
        if m:
            if fence is None:
                fence = m.group(1)
            elif m.group(1) == fence:
                fence = None
            continue
        if fence is None:
            yield no, line


class Finding(NamedTuple):
    file: Path
    line: int
    number: str
    reason: str          # "missing" (not in report.txt) | "format" (not in English format)


def valid(text: str) -> bool:
    return VALID.fullmatch(text) is not None


def normalize_tr(text: str) -> str:
    """Turkish number text -> comparison form (`1.234,50` -> `1234.5`)."""
    return normalize(text.replace(".", "").replace(",", "."))


def report_numbers(text: str, fmt: str = "en") -> set[str]:
    """The normal forms of the numbers in the report, read in its format (malformed runs
    skipped). In Turkish format `1.234` is one thousand two hundred and thirty-four."""
    if fmt == "tr":
        return {normalize_tr(m.group(1)) for m in NUMBER.finditer(text)
                if VALID_TR.fullmatch(m.group(1))}
    return {normalize(m.group(1)) for m in NUMBER.finditer(text) if valid(m.group(1))}


def find(articles: Path, report: Path, fmt: str = "en") -> list[Finding]:
    """Malformed numbers and numbers missing from the report, in file and line order."""
    known = report_numbers(Path(report).read_text(encoding="utf-8"), fmt)
    findings = []
    for file in sorted(Path(articles).glob("*.mdx")):
        for no, line in lines(file.read_text(encoding="utf-8")):
            for m in NUMBER.finditer(line):
                number = m.group(1)
                if not valid(number):
                    findings.append(Finding(file, no, number, "format"))
                elif _checked(number) and normalize(number) not in known:
                    findings.append(Finding(file, no, number, "missing"))
    return findings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m retail_analytics.number_check",
                                description=__doc__.splitlines()[0])
    p.add_argument("--articles", type=Path, required=True, help="article directory (*.mdx)")
    p.add_argument("--report", type=Path, required=True, help="report file")
    p.add_argument("--report-format", choices=REPORT_FORMATS, default="en",
                   help="number format of the report: en (this repo's run) or tr "
                        "(the Turkish edition's rapor.txt)")
    p.add_argument("--command", default=DEFAULT_COMMAND,
                   help="the command to name if the report is missing")
    a = p.parse_args(argv)
    if not a.articles.is_dir() or not any(a.articles.glob("*.mdx")):
        print(f"warning: no articles ({a.articles}); no number to check", file=sys.stderr)
        return 2
    if not a.report.exists():
        print(f"{a.report} does not exist. Build the report first: {a.command}")
        return 2
    findings = find(a.articles, a.report, a.report_format)
    for b in findings:
        note = f"not in {a.report.name}" if b.reason == "missing" else "not in English format"
        print(f"{b.file.name}:{b.line}: {b.number} ({note})")
    if findings:
        missing = sum(b.reason == "missing" for b in findings)
        print(f"{missing} numbers not in {a.report.name}, {len(findings) - missing} malformed")
        return 1
    print(f"every number is in {a.report.name}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
