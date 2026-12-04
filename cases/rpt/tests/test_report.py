"""report.py's inner functions: format, differences / ratios from the printed values,
buffer + conservation, the referee gate, the narrative assumptions. No real data and no
referee here (the referee folder is an empty temporary folder); the end-to-end run is
not marked `data`, it is run by hand (`report.py > output/report.txt`)."""

import pandas as pd
import pytest

import report

# --------------------------------------------------------------------------- format


def test_english_format():
    assert report.s(1234567.891, 2) == "1,234,567.89"
    assert report.s(1234567) == "1,234,567"
    assert report.s(12345) == "12,345"
    assert report.s(0.555, 2) == "0.56"
    assert report.s(-3.2, 1) == "−3.2"
    assert report.s(float("nan")) == "—" and report.s(None) == "—"
    assert report.y(0.1234) == "12.3%"
    assert report.y(-0.032) == "−3.2%"
    assert report.y(0.5, 0) == "50%"
    assert report.y(None) == "—"
    assert report.try_(4978979.4) == "TRY 4,978,979"
    assert report.try_(-8688769.97) == "TRY −8,688,770"
    assert report.mn(-8688769.97, 1) == "−8.7 million"
    assert report.d_(pd.Timestamp("2025-05-12")) == "2025-05-12" and report.d_(pd.NaT) == "—"


def test_no_minus_zero():
    # −0.0 must not show as "−0" in print: a negative number that rounds to zero has no sign
    assert report.s(-0.004, 2) == "0.00"
    assert report.s(-0.4) == "0"
    assert report.y(-0.0004) == "0.0%"


# ------------------------------------------------- differences and ratios from printed values


def test_differences_from_printed_values():
    # printed operands 100 and 201 → difference 101 (the unrounded difference 100.2 would
    # give 100)
    assert report.diff(100.4, 200.6) == 101
    assert report.s(200.6) == "201" and report.s(100.4) == "100"
    for x in (1.005, 2.675, 38904608.50914, 0.0192 * 1000, 13.47):
        for n in (0, 1, 2):
            assert report.s(report.shown(x, n), n) == report.s(x, n)
    # ratio: printed 13.5 and 19.2
    assert report.ratio(13.47, 19.24, 1, 1) == pytest.approx(13.5 / 19.2)
    assert report.ratio(1, 0) is None
    # percentage ratio: from the printed percentages (22.4% / 39.4%), not the raw rates
    assert report.pct_ratio(0.22449, 0.39351) == pytest.approx(22.4 / 39.4)
    # share (from the printed counts): 930 / 1,850
    assert report.share(930.4, 1849.6) == pytest.approx(930 / 1850)


# ------------------------------------------------------------- buffer and conservation


def test_buffered_writes_nothing_to_stdout_if_conservation_breaks(capsys):
    def broken():
        print("=== STORY ===")
        raise AssertionError("conservation broken: trial")

    def sound():
        print("=== STORY ===")

    assert report.buffered(broken) == (1, "")
    captured = capsys.readouterr()
    assert captured.out == "" and "conservation broken: trial" in captured.err
    assert report.buffered(sound) == (0, "=== STORY ===\n")
    assert capsys.readouterr().out == ""


def test_conservation_counts_if_it_holds_names_the_failures_if_not():
    assert report.conservation([("a", True), ("b", True)]) == 2
    with pytest.raises(AssertionError, match="conservation broken") as e:
        report.conservation([("holds", True), ("buckets = entered", False), ("Σ Δprofit", False)])
    assert "buckets = entered" in str(e.value) and "Σ Δprofit" in str(e.value) and "holds" not in str(e.value)
    with pytest.raises(AssertionError, match="no checks"):
        report.conservation([])


def test_report_prints_nothing_if_conservation_breaks(capsys):
    def body():
        print("=== RESULT ===")
        report.conservation([("number does not hold", False)])

    assert report.buffered(body) == (1, "")
    captured = capsys.readouterr()
    assert captured.out == "" and "number does not hold" in captured.err


def test_fifo_checks():
    fa = pd.DataFrame({"option_id": ["A", "B"], "rpt_in": [190, 100], "rpt_to_exit": [40, 0],
                       "rpt_to_outlet": [130, 50], "rpt_dc_left": [20, 50], "rpt_to_stores_low": [26, 0],
                       "rpt_to_stores_high": [40, 0], "rpt_dc_at_exit": [150, 100], "dc_at_exit": [150, 300]})
    assert all(ok for _, ok in report.fifo_checks(fa, "trial"))
    broken = fa.assign(rpt_to_outlet=[131, 50])
    assert not all(ok for _, ok in report.fifo_checks(broken, "trial"))
    broken = fa.assign(rpt_to_stores_low=[41, 0])
    assert not all(ok for _, ok in report.fifo_checks(broken, "trial"))


def test_metric_checks():
    o = pd.DataFrame({"option_id": ["A", "B"], "d_profit": [100.0, -20.0], "recovered": [10.0, 3.0],
                      "recovered_permanent": [7.0, 1.0], "recovered_substituted": [3.0, 2.0],
                      "rpt": [500, 0], "rpt_in": [490, 0], "rpt_wasted": [30, 0]})
    sz = {"d_profit": 80.0, "recovered": 13.0, "recovered_permanent": 8.0, "recovered_substituted": 5.0}
    assert all(ok for _, ok in report.metric_checks(o, sz, "trial"))
    assert not all(ok for _, ok in report.metric_checks(o, {**sz, "d_profit": 81.5}, "trial"))
    assert not all(ok for _, ok in report.metric_checks(o.assign(rpt_wasted=[495, 0]), sz, "trial"))
    assert not all(ok for _, ok in report.metric_checks(o.assign(recovered_substituted=[2.0, 2.0]), sz, "trial"))


# ---------------------------------------------------------------------- referee gate


def test_without_referee_tells_the_command(tmp_path, capsys):
    assert report.main(["--referee", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert report.REFEREE_COMMAND in captured.err
    assert "unmet_demand.parquet" in captured.err


def test_referee_missing_list(tmp_path):
    assert report.referee_missing(tmp_path)
    for name in report.REFEREE_FILES:
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert report.referee_missing(tmp_path) == []


# ----------------------------------------------------------------- narrative assumptions


def test_narrative_assumptions_printed(capsys):
    assert report.NARRATIVE_ASSUMPTIONS == {
        "meeting_time": "09:15", "frr_first_two_weeks_error": 0.08, "frr_buying_committee_error": 0.55,
        "frr_year": 2001}
    report.narrative_section(0.22449, 0.39351)
    out = capsys.readouterr().out
    assert "=== NARRATIVE ASSUMPTIONS ===" in out
    for key in report.NARRATIVE_ASSUMPTIONS:
        assert key in out
    assert "assumption" in out
    assert "09:15" in out and "2001" in out
    assert "8% / 55% = 0.15" in out                       # FRR's ratio
    assert "22.4% / 39.4% = 0.57" in out                  # Lumoda SS25 h=2, from the printed percentages
