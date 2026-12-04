"""Tests of `retail_analytics.number_check`: a temporary article directory and a temporary
`report.txt`."""

from pathlib import Path

import pytest

from retail_analytics import number_check

REPORT = """=== LUMODA ===
  2025 lost 1,234,567 units (12.3%), mean 0.55; −3.2 deviation
  weekend 1.54 times; 2025
"""


def _write(directory: Path, name: str, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def _report(tmp_path: Path) -> Path:
    return _write(tmp_path, "report.txt", REPORT)


def _argv(articles: Path, report: Path, *extra: str) -> list[str]:
    return ["--articles", str(articles), "--report", str(report), *extra]


def test_normalize():
    assert number_check.normalize("1,234,567") == "1234567"
    assert number_check.normalize("12.30") == "12.3"
    assert number_check.normalize("1000") == number_check.normalize("1,000") == "1000"


def test_check_catches_a_missing_number(tmp_path, capsys):
    articles = tmp_path / "articles"
    _write(articles, "one.mdx", "---\ntitle: Lost sales\norder: 12\n---\n\n"
                                "Lumoda lost 1,234,567 units in 2025 (12.3%).\n"
                                "One day 12,345 units, the weekend 1.54 times; 3 stores, 10 days.\n"
                                "A deviation of 3.2 per cent.\n")
    missing = number_check.find(articles, _report(tmp_path))
    assert [(b.file.name, b.line, b.number, b.reason) for b in missing] == [
        ("one.mdx", 7, "12,345", "missing")]
    assert number_check.main(_argv(articles, tmp_path / "report.txt")) == 1
    assert "one.mdx:7" in capsys.readouterr().out


def test_check_skips_code_blocks(tmp_path):
    articles = tmp_path / "articles"
    _write(articles, "two.mdx", "---\norder: 99\n---\n\nLost 1,234,567 units.\n\n"
                                "```python\nthreshold = 98,765\nn = 4321\n```\n\n"
                                "~~~\n55,555\n~~~\n\nLast: 0.55.\n")
    assert number_check.find(articles, _report(tmp_path)) == []
    assert number_check.main(_argv(articles, tmp_path / "report.txt")) == 0


def test_warns_without_articles(tmp_path, capsys):
    assert number_check.main(_argv(tmp_path / "none", _report(tmp_path))) != 0
    assert "no articles" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert number_check.main(_argv(empty, _report(tmp_path))) != 0
    assert "no articles" in capsys.readouterr().err


def test_malformed_number_is_not_trimmed_but_an_error(tmp_path, capsys):
    articles = tmp_path / "articles"
    _write(articles, "three.mdx", "Rate 1,5, then 12,34 and 38,1; series 1,234,56; "
                                  "Turkish style 1.234.567.\n"
                                  "Valid: 1,234,567 and 0.55. End of sentence 12,345.\n")
    findings = number_check.find(articles, _report(tmp_path))
    assert [(b.line, b.number, b.reason) for b in findings] == [
        (1, "1,5", "format"), (1, "12,34", "format"), (1, "38,1", "format"),
        (1, "1,234,56", "format"), (1, "1.234.567", "format"), (2, "12,345", "missing")]
    assert number_check.main(_argv(articles, tmp_path / "report.txt")) == 1
    assert "three.mdx:1: 1,5 (not in English format)" in capsys.readouterr().out


def test_names_the_command_without_a_report(tmp_path, capsys):
    articles = tmp_path / "articles"
    _write(articles, "one.mdx", "Lost 1,234,567.\n")
    command = "python report.py > output/report.txt"
    assert number_check.main(_argv(articles, tmp_path / "none.txt", "--command", command)) != 0
    assert command in capsys.readouterr().out


def test_articles_and_report_are_required(capsys):
    with pytest.raises(SystemExit) as c:
        number_check.main([])
    assert c.value.code == 2
    assert "--articles" in capsys.readouterr().err


def test_turkish_report_is_read_in_turkish_format(tmp_path, capsys):
    # Rule B (docs/STATUS.md, 2026-12-04): articles quote the Turkish full run's rapor.txt.
    articles = tmp_path / "articles"
    _write(articles, "one.mdx", "Lost 1,234,567 units, a rate of 38.1%, 12.30 days; "
                                "1,234 options; 2,991 pairs.\n")
    report = _write(tmp_path, "rapor.txt", "kayıp 1.234.567 adet, oran %38,1, 12,3 gün\n"
                                           "seçenek 1.234\n2.99 kırık\n")
    findings = number_check.find(articles, report, "tr")
    assert [(b.number, b.reason) for b in findings] == [("2,991", "missing")]
    assert number_check.main(_argv(articles, report, "--report-format", "tr")) == 1
    assert "one.mdx:1: 2,991 (not in rapor.txt)" in capsys.readouterr().out


def test_english_reading_of_a_turkish_report_misses_its_numbers(tmp_path):
    articles = tmp_path / "articles"
    _write(articles, "one.mdx", "Lost 1,234,567 units.\n")
    report = _write(tmp_path, "rapor.txt", "kayıp 1.234.567 adet\n")
    assert [b.number for b in number_check.find(articles, report)] == ["1,234,567"]
    assert number_check.find(articles, report, "tr") == []
