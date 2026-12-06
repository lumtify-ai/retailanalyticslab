"""The `number_check.py` wrapper: the counting rules are the shared library's
(`cases/shared/tests/test_number_check.py`)."""

import number_check


def test_wrapper_passes_the_turkish_report_by_default(monkeypatch, tmp_path):
    # rule B: the article numbers come from the Turkish run's rapor.txt (Turkish format)
    calls = []
    monkeypatch.setattr(number_check.shared, "main", lambda argv=None: calls.append(argv) or 0)
    monkeypatch.setattr(number_check, "ARTICLES", tmp_path)          # an existing directory
    assert number_check.main([]) == 0
    assert calls == [["--articles", str(tmp_path),
                      "--report", str(number_check.tr_report()),
                      "--report-format", "tr",
                      "--command", number_check.TR_REPORT_COMMAND]]


def test_english_flag_passes_this_repos_report(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(number_check.shared, "main", lambda argv=None: calls.append(argv) or 0)
    monkeypatch.setattr(number_check, "ARTICLES", tmp_path)
    assert number_check.main(["--english"]) == 0
    assert calls == [["--articles", str(tmp_path),
                      "--report", str(number_check.REPORT),
                      "--command", number_check.REPORT_COMMAND]]


def test_given_arguments_override_the_defaults(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(number_check.shared, "main", lambda argv=None: calls.append(argv) or 0)
    monkeypatch.setattr(number_check, "ARTICLES", tmp_path)
    number_check.main(["--report", "x.txt", "--report-format", "en"])
    assert calls[0][-4:] == ["--report", "x.txt", "--report-format", "en"]


def test_turkish_report_location(tmp_path):
    assert number_check.tr_report(tmp_path) == tmp_path / "cikti" / "rapor.txt"   # neither exists
    (tmp_path / "rapor.txt").write_text("1", encoding="utf-8")
    assert number_check.tr_report(tmp_path) == tmp_path / "rapor.txt"
    (tmp_path / "cikti").mkdir()
    (tmp_path / "cikti" / "rapor.txt").write_text("1", encoding="utf-8")
    assert number_check.tr_report(tmp_path) == tmp_path / "cikti" / "rapor.txt"


def test_no_article_directory_passes(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setattr(number_check.shared, "main", lambda argv=None: calls.append(argv) or 0)
    monkeypatch.setattr(number_check, "ARTICLES", tmp_path / "none")
    monkeypatch.setattr(number_check, "TR_CASE", tmp_path / "no-case")
    assert number_check.main([]) == 0
    assert calls == [] and "no articles" in capsys.readouterr().err


def test_default_articles_are_the_english_series():
    assert number_check.ARTICLES.as_posix().endswith("site/src/content/article/collection/sku-rationalisation")


def test_a_turkish_draft_is_rejected(monkeypatch, tmp_path, capsys):
    # A draft skips sections as "[eksik: …]": its survivors would look valid (the Turkish wrapper's rule)
    calls = []
    monkeypatch.setattr(number_check.shared, "main", lambda argv=None: calls.append(argv) or 0)
    monkeypatch.setattr(number_check, "ARTICLES", tmp_path)
    (tmp_path / "cikti").mkdir()
    (tmp_path / "cikti" / "rapor.txt").write_text("1.234\nTASLAK: 2 eksik\n", encoding="utf-8")
    monkeypatch.setattr(number_check, "TR_CASE", tmp_path)
    assert number_check.main([]) == 2
    assert calls == [] and "DRAFT" in capsys.readouterr().err


def test_an_english_draft_is_rejected_in_either_argument_form(monkeypatch, tmp_path):
    # `--report=FILE` and `--report FILE` are the same to the shared check, so to the gate too
    calls = []
    monkeypatch.setattr(number_check.shared, "main", lambda argv=None: calls.append(argv) or 0)
    monkeypatch.setattr(number_check, "ARTICLES", tmp_path)
    draft = tmp_path / "report-draft.txt"
    draft.write_text("1,234\nDRAFT: 2 missing\n", encoding="utf-8")
    assert number_check.main(["--english", "--report", str(draft)]) == 2
    assert number_check.main(["--english", f"--report={draft}"]) == 2
    assert number_check.main(["--report", str(draft), "--report-format", "en"]) == 2
    assert calls == []


def test_a_final_report_passes_the_gate(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(number_check.shared, "main", lambda argv=None: calls.append(argv) or 0)
    monkeypatch.setattr(number_check, "ARTICLES", tmp_path)
    final = tmp_path / "report.txt"
    final.write_text("1,234\n3,040 checks held\n", encoding="utf-8")
    assert number_check.main(["--english", "--report", str(final)]) == 0
    assert len(calls) == 1
