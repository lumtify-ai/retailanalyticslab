from datetime import date

import pandas as pd
import pytest

import profit
from block_transfer.measure import Measurement


def mini_plan() -> pd.DataFrame:
    """A plan of two moves, computable by hand.

    gross profit  10×600 + 5×120 = 6,600
    list          10×1000 + 5×200 = 11,000
    cost value    10×400 + 5×80  = 4,400
    units 15 · routes 2 (SA→SB, SA→SC)
    """
    return pd.DataFrame([
        dict(donor="SA", receiver="SB", units=10, list_price=1000.0, cost_price=400.0),
        dict(donor="SA", receiver="SC", units=5, list_price=200.0, cost_price=80.0),
    ])


def test_computation_checkable_by_hand():
    # medium package: picking 10×15=150 · carriage 500×2=1,000 · wear 0.05×4,400=220
    # cost 1,370 · gap (60−10)/100 = 0.50
    # net 0.50×6,600 − 1,370 = 1,930
    result = profit.compute(mini_plan(), profit.COST_PACKAGES["medium"], 60, 10)
    assert result["net_profit_try"] == pytest.approx(1930.0)
    assert result["revenue_effect_try"] == pytest.approx(5500.0)     # 0.50 × 11,000
    assert result["profit_per_move_try"] == pytest.approx(965.0)
    # The gap is independent of both dials: 1,370 / 6,600 × 100
    assert result["breakeven_gap_pts"] == pytest.approx(20.8)
    # The probability is the same threshold on top of the donor: 10 + 20.8
    assert result["breakeven_probability_pct"] == pytest.approx(30.8)
    assert set(result) == {
        "net_profit_try", "revenue_effect_try", "profit_per_move_try",
        "breakeven_gap_pts", "breakeven_probability_pct",
    }


def test_breakeven_gap_independent_of_probability_dials():
    """The property the article's table rests on: the gap depends on the cost package only."""
    package = profit.COST_PACKAGES["high"]
    expected = profit.compute(mini_plan(), package, 50, 0)["breakeven_gap_pts"]
    for receiver, donor in [(50, 20), (80, 0), (60, 10), (70, 5)]:
        result = profit.compute(mini_plan(), package, receiver, donor)
        assert result["breakeven_gap_pts"] == pytest.approx(expected)
        # The absolute threshold shifts with the donor; the two are separate numbers.
        assert result["breakeven_probability_pct"] == pytest.approx(expected + donor)


def test_breakeven_zeroes_net_profit():
    """The break-even probability is, by definition, the p_receiver that brings net profit to zero.

    The tolerance comes from rounding: the break-even is rounded to one decimal, so
    p_receiver deviates by at most 0.05 points, ~3.3 TRY on a 6,600 TRY gross profit.
    """
    package = profit.COST_PACKAGES["high"]
    bb = profit.compute(mini_plan(), package, 60, 10)["breakeven_probability_pct"]
    assert profit.compute(mini_plan(), package, bb, 10)["net_profit_try"] == pytest.approx(0.0, abs=5.0)


def test_receiver_worse_than_donor_is_a_loss():
    # The grid has no such combination, but the function accepts it and returns a loss.
    result = profit.compute(mini_plan(), profit.COST_PACKAGES["low"], 20, 40)
    assert result["net_profit_try"] < 0


def test_empty_plan_clear_error():
    empty = pd.DataFrame(columns=["donor", "receiver", "units", "list_price", "cost_price"])
    with pytest.raises(ValueError, match="empty"):
        profit.compute(empty, profit.COST_PACKAGES["medium"], 60, 10)


def test_packages_spec_values():
    assert profit.COST_PACKAGES["low"] == profit.CostPackage(5.0, 300.0, 0.03)
    assert profit.COST_PACKAGES["medium"] == profit.CostPackage(10.0, 500.0, 0.05)
    assert profit.COST_PACKAGES["high"] == profit.CostPackage(20.0, 900.0, 0.08)


def test_value_set_adds_the_measured():
    assert profit.value_set(33.0, [50, 60, 70, 80]) == [35, 50, 60, 70, 80]
    # 62 → 5·round(12.4) = 60, already in the base: the set does not change
    assert profit.value_set(62.0, [50, 60, 70, 80]) == [50, 60, 70, 80]
    # a measured value inside the base slots in; sorted and distinct
    assert profit.value_set(12.0, [0, 5, 10, 20]) == [0, 5, 10, 20]
    assert profit.value_set(14.3, [0, 5, 10, 20]) == [0, 5, 10, 15, 20]
    # outside the base (above): the range covers the measured value
    assert profit.value_set(93.0, [50, 60, 70, 80]) == [50, 60, 70, 80, 95]


def test_parameters_add_the_measured_points():
    # Measurement ratios are 0–1; the dial is per cent: 0.143 → 14.3 → 15 · 0.102 → 10.2 → 10 (in the base)
    parameters = profit.parameters(0.143, 0.102)
    values = {p["name"]: p["values"] for p in parameters}
    assert values["receiver_probability"] == [15, 50, 60, 70, 80]
    assert values["donor_probability"] == [0, 5, 10, 20]
    assert values["cost_package"] == ["low", "medium", "high"]
    assert parameters[2]["value_labels"]["high"] == "high"


def test_parameters_and_keys(con, tmp_path):
    import json
    import scenarios

    measured = Measurement(units_moved=8, recovered=3.0, denominator=22.0, capture=3 / 22,
                           p_receiver=0.33, p_donor=0.0)
    content = profit.build(con, date(2025, 12, 29), measured)
    assert [p["name"] for p in content["parameters"]] == [
        "receiver_probability", "donor_probability", "cost_package",
    ]
    assert content["parameters"][0]["values"] == [35, 50, 60, 70, 80]
    assert content["parameters"][1]["values"] == [0, 5, 10, 20]
    assert content["parameters"][2]["value_labels"]["high"] == "high"
    assert len(content["results"]) == 5 * 4 * 3
    assert "35|0|low" in content["results"]

    sample = content["results"]["60|10|medium"]
    assert set(sample["summary"]) == {
        "net_profit_try", "revenue_effect_try", "profit_per_move_try",
        "breakeven_gap_pts", "breakeven_probability_pct",
    }
    assert sample["rows"] == []

    target = tmp_path / "transfer-profit.json"
    scenarios.write(content, target)
    assert target.stat().st_size < 500 * 1024
    json.loads(target.read_text(encoding="utf-8"))


def test_profit_json_carries_the_measured_point(con):
    measured = Measurement(units_moved=8, recovered=3.0, denominator=22.0, capture=3 / 22,
                           p_receiver=0.33, p_donor=0.02)
    content = profit.build(con, date(2025, 12, 29), measured)
    # dial values: 33 → 35, 2 → 0 (in the base)
    assert content["measured"] == {"receiver_probability": 35, "donor_probability": 0}
    # the measured point is a cell the demo can click: every cost package has a result there
    for package in profit.COST_PACKAGES:
        assert f"35|0|{package}" in content["results"]
