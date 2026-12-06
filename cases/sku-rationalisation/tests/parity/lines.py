"""The numbers and ids of a report line, Turkish or English (tests only; the helper of
cases/initial-allocation/tests/parity/lines.py, plus spec references).

A Turkish report prints `1.234,5`, `%12,3`, `−%3,2`; the English one `1,234.5`, `12.3%`, `−3.2%`. A number is
the longest run of digits, points and commas that does not touch a word (digits inside `MDL0047`, `R24`, `AW24`,
`S022` or `p10` are part of an id or a label, not numbers; the ids are compared separately). Each number becomes
its value with the decimals it was printed with (`59.0` is not `59`), and its sign. A spec reference (`§3.4`,
`§0/3`) is not a number of the case and is dropped on both sides: the Turkish reading would take `3.4` for 34.

Ids: stores (`M022` / `S022`, `ONL`), options and SKUs (their option part, `MDL0047-IND`), order ids (`SP02361`
/ `PO02361`), the DC as a shipment source (`DEPO →` / `DC →`); the Turkish ones are translated through the
glossary.
"""

import re
from decimal import Decimal

from retail_lab_data import glossary

G = glossary.load()

_SPEC = re.compile(r"§[\d./]+")
_DIGEST = re.compile(r"(?<![\w])[0-9a-f]{12,64}(?![\w])")
_NUMBER = re.compile(r"(?<![\w.,])(\d[\d.,]*\d|\d)(?!\w)(?![.,]\d)")
_TR_STORE = re.compile(r"(?<!\w)(M\d{3}|ONL)(?!\w)")
_EN_STORE = re.compile(r"(?<!\w)(S\d{3}|ONL)(?!\w)")
_OPTION = re.compile(r"(?<!\w)(MDL\d{4}-[A-Z]{3})(?!\w)")
_TR_ORDER = re.compile(r"(?<!\w)(SP\d+)(?!\w)")
_EN_ORDER = re.compile(r"(?<!\w)(PO\d+)(?!\w)")
# the DC as a shipment source only ("DC" is English prose too)
_TR_DC = re.compile(r"(?<!\w)(DEPO)(?= →)")
_EN_DC = re.compile(r"(?<!\w)(DC)(?= →)")


def _sign(line: str, start: int, turkish: bool) -> str:
    """The sign in front of a number (Turkish puts `%` in between: `−%3,2`)."""
    i = start - 1
    if turkish and i >= 0 and line[i] == "%":
        i -= 1
    return "-" if i >= 0 and line[i] in "−-" else ""


def numbers(line: str, turkish: bool) -> list[str]:
    """The numbers of a report line, normalised, signs kept."""
    line = _DIGEST.sub("#", _SPEC.sub("§", line))
    out = []
    for m in _NUMBER.finditer(line):
        text = m.group(1)
        plain = text.replace(".", "").replace(",", ".") if turkish else text.replace(",", "")
        d = Decimal(plain)            # decimals kept as printed: 59.0 is not 59
        out.append(_sign(line, m.start(1), turkish) + format(d, "f"))
    return out


def ids(line: str, turkish: bool) -> list[str]:
    """The store, option, order and DC ids of a line, in order; Turkish ones in English."""
    store, order, dc = ((_TR_STORE, _TR_ORDER, _TR_DC) if turkish else (_EN_STORE, _EN_ORDER, _EN_DC))
    found = sorted([(m.start(), "store_id", m.group(1)) for m in store.finditer(line)]
                   + [(m.start(), "option_id", m.group(1)) for m in _OPTION.finditer(line)]
                   + [(m.start(), "order_id", m.group(1)) for m in order.finditer(line)]
                   + [(m.start(), "location", m.group(1)) for m in dc.finditer(line)])
    if not turkish:
        return [v for _, _, v in found]
    return [G.id(kind, v) for _, kind, v in found]


def compare(tr_text: str, en_text: str) -> list[str]:
    """The problems of an English report against the Turkish one: the line count, and on every line the numbers
    and ids in order. Empty: equal."""
    tr_lines, en_lines = tr_text.splitlines(), en_text.splitlines()
    if len(tr_lines) != len(en_lines):
        return [f"{len(en_lines)} English lines, {len(tr_lines)} Turkish lines"]
    problems = []
    for no, (t, e) in enumerate(zip(tr_lines, en_lines), start=1):
        nt, ne = numbers(t, True), numbers(e, False)
        if nt != ne:
            problems.append(f"line {no}: numbers {nt} != {ne}\n  tr: {t}\n  en: {e}")
        it, ie = ids(t, True), ids(e, False)
        if it != ie:
            problems.append(f"line {no}: ids {it} != {ie}\n  tr: {t}\n  en: {e}")
    return problems


def count(text: str, turkish: bool) -> int:
    """The number of numbers in a report (for the parity test's floor)."""
    return sum(len(numbers(line, turkish)) for line in text.splitlines())
