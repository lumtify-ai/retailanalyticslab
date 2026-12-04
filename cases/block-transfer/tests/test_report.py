"""report.py's inner functions: format, the referee gate, narrative assumptions, conservation.

The fixture (`con`) plan moves SA → SC OPT2 (8 units; see test_scenarios.fake_loss).
No real data and no referee here: the loss tables are fake, the referee directory an
empty temporary directory.
"""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

import report
from block_transfer import evaluation, measure
from block_transfer.core.parameters import Parameters

DECISION = date(2025, 12, 29)


def fake_loss(column: str = "lost_sales") -> pd.DataFrame:
    """Inside the window and the universe: SC OPT2-1 1 · SC OPT2-3 5 · SB OPT1-3 14 →
    denominator 20; recovered min(2, 1) + min(2, 5) = 3. The ONL row is outside the
    universe and drops."""
    return pd.DataFrame(
        [("2026-01-05", "SC", "OPT2-1", 1), ("2026-01-12", "SC", "OPT2-3", 5),
         ("2026-01-12", "SB", "OPT1-3", 14), ("2026-01-05", "ONL", "OPT2-4", 9)],
        columns=["date", "store_id", "product_id", column],
    )


def _ground(con):
    p = Parameters()
    plan, summary = evaluation.pipeline(con, DECISION, p, "greedy")
    universe = set(con.execute("select store_id from bt_store").df()["store_id"].astype(str))
    kt = {
        "simple": measure.loss_table(fake_loss(), DECISION, 8, universe, "lost_sales"),
        "referee": measure.loss_table(fake_loss("unmet_demand"), DECISION, 8, universe,
                                      "unmet_demand"),
    }
    sales = measure.donor_sales(con, DECISION, 8)
    o = measure.measure(measure.moved(con, plan.moves, DECISION), kt["simple"], sales)
    return p, plan, summary, universe, kt, o


# --------------------------------------------------------------------------- format

def test_english_format():
    assert report.s(1234567.891, 2) == "1,234,567.89"
    assert report.s(1234567) == "1,234,567"
    assert report.s(-3.2, 1) == "−3.2"
    assert report.pct(0.1234) == "12.3%"
    assert report.pct(-0.032) == "−3.2%"
    assert report.pct(None) == "—"
    assert report.tr_(4978979.4) == "4,978,979 TRY"


# ---------------------------------------------------------------------- referee gate

def test_missing_referee_names_the_command(tmp_path, capsys):
    assert report.main(["--referee", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert report.REFEREE_COMMAND in err
    assert "unmet_demand.parquet" in err


# ----------------------------------------------------------------- narrative assumptions

def test_narrative_assumptions_printed(capsys):
    assert report.NARRATIVE_ASSUMPTIONS == {
        "minutes_per_pair": 10, "weekly_working_hours": 90, "pairs_solved_in_evening": 40}
    report.narrative_section(1234)
    out = capsys.readouterr().out
    assert "=== NARRATIVE ASSUMPTIONS ===" in out
    for key in report.NARRATIVE_ASSUMPTIONS:
        assert key in out
    assert "assumption" in out
    assert "= 205.7 hours" in out                                # 1,234 × 10 / 60
    assert "2.3 times the weekly working hours" in out           # 205.7 / 90
    assert "1,234 − solved in the evening 40 = 1,194" in out


# ------------------------------------------------- differences and ratios from printed values

def test_differences_from_printed_values():
    # the printed operands 100 and 201 → difference 101 (the unrounded 100.2 would print 100)
    assert report.diff(100.4, 200.6) == 101
    assert report.s(200.6) == "201" and report.s(100.4) == "100"
    # two decimals: 1.005 → rnd is whatever the formatting prints
    for x in (1.005, 2.675, 38904608.50914, 0.0192 * 1000, 13.47):
        for n in (0, 1, 2):
            assert report.s(report.rnd(x, n), n) == report.s(x, n)
    # ratio: the printed 13.5 and 19.2 → 0.703..., not the raw 13.47 / 19.24
    assert report.ratio(13.47, 19.24, 1, 1) == pytest.approx(13.5 / 19.2)
    assert report.ratio(1, 0) is None
    # percentage: the printed difference over the printed denominator
    assert report.ratio(report.diff(100.4, 200.6), 100.4) == pytest.approx(1.01)


def test_buffered_writes_nothing_to_stdout_if_conservation_breaks(capsys):
    def broken():
        print("=== DATA ===")
        raise AssertionError("conservation broken: test")

    def sound():
        print("=== DATA ===")

    assert report.buffered(broken) == (1, "")
    captured = capsys.readouterr()
    assert captured.out == "" and "conservation broken: test" in captured.err
    assert report.buffered(sound) == (0, "=== DATA ===\n")
    assert capsys.readouterr().out == ""


# ------------------------------------------------------------------------- conservation

def test_conservation_passes_on_consistent_input(con):
    p, plan, summary, universe, kt, o = _ground(con)
    assert o.recovered == 3 and o.denominator == 20
    n = report.conservation({"greedy": (plan.moves, summary)}, {"greedy simple": o}, universe, kt, p)
    assert n > 0


def test_conservation_breach_is_an_error(con):
    p, plan, summary, universe, kt, o = _ground(con)
    plans = {"greedy": (plan.moves, summary)}

    # summary ↔ move table: net gain does not hold
    broken = {"greedy": (plan.moves, {**summary, "net_gain_try": summary["net_gain_try"] + 1})}
    with pytest.raises(AssertionError, match="net_gain_try"):
        report.conservation(broken, {"greedy simple": o}, universe, kt, p)

    # summary ↔ move table: units moved do not hold
    broken = {"greedy": (plan.moves, {**summary, "units_moved": summary["units_moved"] + 1})}
    with pytest.raises(AssertionError, match="units_moved"):
        report.conservation(broken, {"greedy simple": o}, universe, kt, p)

    # recovered > denominator
    with pytest.raises(AssertionError, match="denominator"):
        report.conservation(plans, {"greedy simple": replace(o, denominator=2.0)}, universe, kt, p)

    # p ∉ [0, 1]
    with pytest.raises(AssertionError, match="p_receiver"):
        report.conservation(plans, {"greedy simple": replace(o, p_receiver=1.2)}, universe, kt, p)

    # the referee denominator spills outside Simple's universe
    outside = pd.concat([kt["referee"], pd.DataFrame(
        [("ONL", "OPT2-4", 9)], columns=["store_id", "product_id", "lost_sales"])], ignore_index=True)
    with pytest.raises(AssertionError, match="universe"):
        report.conservation(plans, {"greedy simple": o}, universe, {**kt, "referee": outside}, p)


# ------------------------------------------------------------------ plan comparison

def _h(rows):
    return pd.DataFrame(rows, columns=["donor", "receiver", "option_id", "units", "w"])


def test_plan_difference_and_example_route():
    g = _h([("V", "A", "O1", 5, 1.0), ("V", "B", "O2", 4, 1.0), ("V", "C", "O3", 3, 1.0),
            ("W", "A", "O4", 6, 1.0)])
    m = _h([("V", "A", "O1", 5, 1.0), ("V", "A", "O2", 4, 1.0), ("V", "A", "O3", 3, 1.0),
            ("V", "A", "O5", 2, 1.0), ("X", "A", "O6", 7, 1.0)])
    f = report.plan_difference(g, m)
    assert (f["shared"], f["shared_other_receiver"], f["only_a"], f["only_b"]) == (3, 2, 1, 2)
    assert not f["same_goods"]
    o = report.example_route(g, m)
    assert (o["donor"], o["receiver"], o["option"], o["units"]) == ("V", "A", 4, 14)
    assert {g_ for _, _, g_ in o["rows"]} == {"A", "B", "C", None}
    assert report.route_spread(m) == {1: 1, 4: 1}
