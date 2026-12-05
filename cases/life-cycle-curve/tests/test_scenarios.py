"""The demo scenarios (`scenarios.py`) written from an English report.

Under rule B the site's file is translated from the Turkish run's (`site_demo.py`, `tests/test_site_demo.py`);
`scenarios.py` stays the code that writes the dial from an English report. Here it reads a report printed from
the fake inputs (`fake_report`), so every rule of the Turkish demo tests runs on an English report: the
combinations and cards are complete, every value appears in the report **as printed**, every card comes from the
**right column** (counted a second, independent way), the file is rebuilt byte for byte, and a draft is refused.

Ported from the demo half of the Turkish `tests/test_hikaye.py`; there the tests read the Turkish site file and
the Turkish run's report.
"""

import json
import re
from pathlib import Path

import pytest
from markdown_calendar import game as md_game

import analysis
import fake_report as fr
import report
import scenarios


@pytest.fixture(scope="module")
def report_text(tmp_path_factory) -> str:
    tmp = tmp_path_factory.mktemp("scenarios")
    setup = md_game.Setup(scale="full", cache=tmp / "runs", output=tmp / "output", learning=tmp / "learning")
    fr.write(Path(setup.output), analysis_code=analysis.code_digest())
    return report.write(setup)


@pytest.fixture(scope="module")
def content(report_text) -> dict:
    return scenarios.build(report_text)


def test_combinations_and_cards_complete(content):
    """The demo contract: as many keys as the product of the parameter values, the card set `CARDS`."""
    expected = 1
    for p in content["parameters"]:
        expected *= len(p["values"])
    assert len(content["results"]) == expected
    for k, cell in content["results"].items():
        assert list(cell["summary"]) == list(scenarios.CARDS), k


def test_no_season_code_or_date(content):
    """Site writing rule: no season code, year or calendar date in the demo file (it enters the page's HTML)."""
    text = scenarios.text(content)
    for banned in ("AW24", "SS25", "AW23", "SS24", "AW", "SS"):
        assert banned not in text, banned
    assert not re.search(r"\b(19|20)\d{2}\b", text), re.search(r"\b(19|20)\d{2}\b", text)


def test_values_from_the_report(content, report_text):
    """**Every** demo value appears in the report as printed: the demo reads the report and computes nothing. A
    made-up number, or one rounded to other decimals, fails here."""
    for k, cell in content["results"].items():
        for card, value in cell["summary"].items():
            printed = scenarios.english(value, scenarios.CARDS[card]["decimals"])
            assert re.search(rf"(?<![\d,.]){re.escape(printed)}(?![\d,.])", report_text), \
                f"{k} {card}: {printed} not in the report"


#  card → (the report's block, how many numbers end the line, which of those it is). `scenarios` finds the
#  column by its **heading**; counting positions here is the independent second way, so the error the "the value
#  is in the report" test would miss (reading the wrong column — the neighbouring cell is a printed number too) is
#  caught. The `arm × measure` tail: WAPE, symmetric WAPE, phase 1 and phase 2 bias, tail mean, tail median,
#  tail n, coverage. The `opt` contribution tail: five paths + the path median.
CARD_POSITIONS = {"wape": ("arm × measure", 8, 0), "symmetric_wape": ("arm × measure", 8, 1),
                  "phase2_bias": ("arm × measure", 8, 3), "tail_mean": ("arm × measure", 8, 4),
                  "contribution_mtry": ("`opt` contribution (TRY m)", 6, 0)}


def test_cards_from_the_right_column(content, report_text):
    """The value appearing in the report is not enough, it must be the **right cell**: the neighbouring column
    is a printed number too. This test reads the same cell an independent way (counting from the line's end);
    `scenarios` finds the column by its heading."""
    assert set(CARD_POSITIONS) == set(scenarios.CARDS)
    for k, cell in content["results"].items():
        arm, season = k.split("|")
        for card, value in cell["summary"].items():
            block_name, tail, position = CARD_POSITIONS[card]
            block = scenarios.block(report_text, f"{block_name} — {scenarios.SEASONS[season]}")
            line = [x for x in block.splitlines() if x.split()[:1] == [arm]][0]
            numbers = [p for p in line.split() if scenarios.NUMBER.match(p)][-tail:]
            assert scenarios.number(numbers[position]) == value, (k, card, numbers)


def test_rebuilt_byte_for_byte(content, report_text):
    """Rebuilt from the report the file is byte for byte the same (the version is a digest of the content)."""
    assert scenarios.text(scenarios.build(report_text)) == scenarios.text(content)
    assert content["version"] == scenarios._version({k: content[k] for k in ("parameters", "twins", "results")})


def test_a_draft_is_refused(tmp_path, report_text):
    path = tmp_path / "report.txt"
    path.write_text(report_text + "\nDRAFT: 1 missing or old input\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="draft"):
        scenarios.read_report(path)
    path.write_text(report_text.replace("checks held", "checks"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="conservation count"):
        scenarios.read_report(path)
    path.write_text(report_text, encoding="utf-8")
    assert scenarios.read_report(path) == report_text
    with pytest.raises(RuntimeError, match="no "):
        scenarios.read_report(tmp_path / "none.txt")


def test_a_missing_column_is_an_error(report_text):
    block = scenarios.block(report_text, "arm × measure — AW24 (winter)")
    with pytest.raises(RuntimeError, match="column"):
        scenarios.cell(block, "E1", "no such column")


def test_the_written_file_ends_with_a_newline(tmp_path, content):
    path = scenarios.write(content, tmp_path / "demo.json")
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n") and json.loads(text) == content
