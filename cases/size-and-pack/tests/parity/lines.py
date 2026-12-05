"""The numbers and ids of a report line, Turkish or English (tests only; the Initial allocation
case's `tests/parity/lines.py` with this case's id kinds).

A Turkish report prints `1.234,5`, `%12,3`, `−%3,2`; the English one `1,234.5`, `12.3%`,
`−3.2%`. A number is the longest run of digits, points and commas that does not touch a
word (digits inside `MDL0047`, `R25`, `AW24` or `S022` are part of an id or a label, not
numbers; the ids are compared separately). Each number becomes its value with the
decimals it was printed with (`59.0` is not `59`), and its sign.

Ids: stores (`M022` / `S022`, `ONL`; the fake report's `M1` / `S1` too), options and SKUs (their
option part, `MDL0047-IND`), order ids (`SP02361` / `PO02361`), pack ids (`PKT01` / `PK01`; a designed
pack `PKD00-PKT01` / `PK01_00`), the fake report's option ids (`OPT-A`, kept as they are), the DC as a shipment source (`DEPO →` / `DC →`); the Turkish ones
are translated through the glossary. A Turkish `S<n>` is a label printed the same in both editions
(the Store clustering feature family `S1`): it is kept as it is, so it must equal the English one.
"""

import re
from decimal import Decimal

from retail_lab_data import glossary

G = glossary.load()

_NUMBER = re.compile(r"(?<![\w.,])(\d[\d.,]*\d|\d)(?!\w)(?![.,]\d)")
_TR_STORE = re.compile(r"(?<!\w)([MS]\d{1,3}|ONL)(?!\w)")
_EN_STORE = re.compile(r"(?<!\w)(S\d{1,3}|ONL)(?!\w)")
# the fake report's option ids (`OPT-A`), the same in both editions
_FAKE_OPTION = re.compile(r"(?<![\w-])(OPT-[A-Z0-9]+(?:-[A-Z0-9]+)*)(?![\w-])")
_TR_PACK = re.compile(r"(?<![\w-])(PKD\d+-PKT\d+|PKT\d+)(?![\w-])")
_EN_PACK = re.compile(r"(?<![\w-])(PK\d+(?:_\d+)?)(?![\w-])")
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
    out = []
    for m in _NUMBER.finditer(line):
        text = m.group(1)
        plain = text.replace(".", "").replace(",", ".") if turkish else text.replace(",", "")
        d = Decimal(plain)            # decimals kept as printed: 59.0 is not 59
        out.append(_sign(line, m.start(1), turkish) + format(d, "f"))
    return out


def ids(line: str, turkish: bool) -> list[str]:
    """The store, option, order and DC ids of a line, in order; Turkish ones in English."""
    store, order, dc, pack = ((_TR_STORE, _TR_ORDER, _TR_DC, _TR_PACK) if turkish
                              else (_EN_STORE, _EN_ORDER, _EN_DC, _EN_PACK))
    found = sorted([(m.start(), "store_id", m.group(1)) for m in store.finditer(line)]
                   + [(m.start(), "option_id", m.group(1)) for m in _OPTION.finditer(line)]
                   + [(m.start(), "order_id", m.group(1)) for m in order.finditer(line)]
                   + [(m.start(), "location", m.group(1)) for m in dc.finditer(line)]
                   + [(m.start(), "pack_id", m.group(1)) for m in pack.finditer(line)]
                   + [(m.start(), "verbatim", m.group(1)) for m in _FAKE_OPTION.finditer(line)])
    if not turkish:
        return [v for _, _, v in found]
    return [_turkish_id(kind, v) for _, kind, v in found]


def _turkish_id(kind: str, v: str) -> str:
    """A Turkish id in English: a store label `S<n>` stays (module note); a designed pack
    `PKD<d>-PKT<n>` becomes `PK<n>_<d>` (glossary library.tsv `sp_value` PKD)."""
    if kind == "verbatim" or (kind == "store_id" and v.startswith("S")):
        return v
    m = re.fullmatch(r"PKD(\d+)-(PKT\d+)", v)
    if m:
        return f"{G.id('pack_id', m[2])}_{m[1]}"
    return G.id(kind, v)


def counts(text: str, turkish: bool) -> tuple[int, int, int]:
    """(lines, numbers, ids) of a report."""
    ls = text.splitlines()
    return len(ls), sum(len(numbers(x, turkish)) for x in ls), sum(len(ids(x, turkish)) for x in ls)


def compare(tr_text: str, en_text: str, skip: frozenset = frozenset()) -> list[str]:
    """The problems of an English report against the Turkish one: the line count, and on
    every line the numbers and ids in order. `skip`: line numbers (1-based) not compared.
    Empty: equal."""
    tr_lines, en_lines = tr_text.splitlines(), en_text.splitlines()
    if len(tr_lines) != len(en_lines):
        return [f"{len(en_lines)} English lines, {len(tr_lines)} Turkish lines"]
    problems = []
    for no, (t, e) in enumerate(zip(tr_lines, en_lines), start=1):
        if no in skip:
            continue
        nt, ne = numbers(t, True), numbers(e, False)
        if nt != ne:
            problems.append(f"line {no}: numbers {nt} != {ne}\n  tr: {t}\n  en: {e}")
        it, ie = ids(t, True), ids(e, False)
        if it != ie:
            problems.append(f"line {no}: ids {it} != {ie}\n  tr: {t}\n  en: {e}")
    return problems
