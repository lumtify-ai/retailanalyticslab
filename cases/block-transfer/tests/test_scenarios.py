import json
from datetime import date
from itertools import product
from pathlib import Path

import pandas as pd
import pytest

import scenarios
from block_transfer import evaluation, prep
from block_transfer.core import data
from block_transfer.solvers.plan import Plan, empty_moves

DECISION = date(2025, 12, 29)
MEASURES = ["option_count", "units_moved", "route_count", "stores_emptied",
            "net_gain_try", "lost_sales_captured_pct", "solve_time_s"]


def fake_loss() -> pd.DataFrame:
    """Measurement window [2025-12-29, 2026-02-23). In the fixture the plan moves SA→SC
    OPT2 (OPT2-1: 2, -2: 1, -3: 2, -4: 1, -5: 2 units = 8).

    loss inside the window and the universe  SC OPT2-1: 1 · SC OPT2-3: 5 · SB OPT1-3: 14
    · SD OPT2-1: 2 → denominator 22; recovered min(2,1) + min(2,5) = 3 → capture 3/22 = 13.6%.
    Dropped: a row before the window, ONL (outside the universe), a row after the window."""
    return pd.DataFrame(
        [
            ("2026-01-05", "SC", "OPT2-1", 1),
            ("2026-01-12", "SC", "OPT2-3", 5),
            ("2026-01-12", "SB", "OPT1-3", 14),
            ("2026-02-02", "SD", "OPT2-1", 2),
            ("2025-12-01", "SC", "OPT2-2", 9),     # before the window
            ("2026-01-05", "ONL", "OPT2-4", 9),    # outside the universe
            ("2026-02-23", "SC", "OPT2-5", 9),     # after the window (the second end not included)
        ],
        columns=["date", "store_id", "product_id", "lost_sales"],
    )


def test_schema_and_complete_keys(con, tmp_path):
    content = scenarios.build(con, DECISION, fake_loss())
    assert [p["name"] for p in content["parameters"]] == [
        "donor_cover_floor", "receiver_cover_cap", "method",
    ]
    assert content["version"]
    assert len(content["results"]) == 4 * 4 * 2
    combinations = {f"{v}|{t}|{y}" for v, t, y in product(
        *[p["values"] for p in content["parameters"]])}
    assert set(content["results"]) == combinations
    assert "6|0|greedy" in content["results"]   # the articles' reference scenario
    sample = content["results"]["6|0|mip"]
    assert set(sample["summary"]) == set(MEASURES)
    assert sample["rows"] == []
    # status and gap at result level: Demo draws `summary` only
    assert sample["status"] == "optimal" and "gap_pct" in sample
    assert content["results"]["6|0|greedy"]["status"] == "heuristic"
    assert "gap_pct" not in content["results"]["6|0|greedy"]   # greedy has no bound
    assert "status" not in sample["summary"] and "gap_pct" not in sample["summary"]

    target = tmp_path / "block-transfer.json"
    scenarios.write(content, target)
    assert target.stat().st_size < 500 * 1024
    json.loads(target.read_text(encoding="utf-8"))


def test_measure_order_headline_on_top(con):
    """Demo.astro prints the measures in the dictionary's insertion order: the headline
    (net gain, capture) on top, the solve time at the bottom."""
    content = scenarios.build(con, DECISION, fake_loss())
    for key, result in content["results"].items():
        assert list(result["summary"]) == MEASURES, key


def test_capture_comes_from_the_forward_measurement(con):
    """Capture from the Simple loss without the referee, in the measurement window:
    3/22 → a percentage with one decimal."""
    content = scenarios.build(con, DECISION, fake_loss())
    for key, result in content["results"].items():
        share = result["summary"]["lost_sales_captured_pct"]
        assert share == pytest.approx(13.6), key
        assert len(str(share).partition(".")[2]) <= 1, key


def test_reference_scenario_is_the_first_tick(con):
    """The reader must find the article's number in the demo without turning anything."""
    content = scenarios.build(con, DECISION, fake_loss())
    first = "|".join(str(p["values"][0]) for p in content["parameters"])
    assert first == "6|0|greedy"
    assert list(content["results"])[0] == first


def test_off_cap_has_a_display_label(con):
    content = scenarios.build(con, DECISION, fake_loss())
    cap = content["parameters"][1]
    assert cap["value_labels"]["0"] == "off"


def test_size_guard(tmp_path):
    bloated = {"version": "x", "parameters": [],
               "results": {"k": {"summary": {"a": "b" * 600_000}, "rows": []}}}
    with pytest.raises(ValueError, match="500"):
        scenarios.write(bloated, tmp_path / "bloated.json")


def test_build_stops_on_error(con, monkeypatch):
    def failing(*args, **kwargs):
        return Plan(empty_moves(), "error", 0.0)

    monkeypatch.setitem(evaluation.SOLVERS, "mip", failing)
    with pytest.raises(RuntimeError, match=r"6\|0\|mip"):
        scenarios.build(con, DECISION, fake_loss())


def test_conservation_stops_if_mip_worse_than_greedy(con, monkeypatch):
    """MIP ≥ greedy is not a structural guarantee; it is checked when building: an
    'optimal' MIP plan more than 0.5 TRY worse than greedy fails with the cell's name."""
    def empty(*args, **kwargs):
        return Plan(empty_moves(), "optimal", 0.0, objective=0.0)

    monkeypatch.setitem(evaluation.SOLVERS, "mip", empty)
    with pytest.raises(RuntimeError, match=r"6\|0.*greedy"):
        scenarios.build(con, DECISION, fake_loss())


def result_dict(f) -> tuple[dict, list[dict]]:
    """MIP results built by hand with `f(floor, cap) -> (option_count, net_gain_try)`."""
    parameters = scenarios.PARAMETERS
    results = {}
    for v, t in product(parameters[0]["values"], parameters[1]["values"]):
        opt, net = f(v, t)
        for method in ("greedy", "mip"):
            results[f"{v}|{t}|{method}"] = {
                "summary": {"option_count": opt if method == "mip" else -1,
                            "net_gain_try": net if method == "mip" else -1.0},
                "rows": [],
            }
    return results, parameters


def test_dead_step_found():
    # floor 14 → 18 changes the plan at no cap; the other steps change it.
    def f(v, t):
        level = {6: 0, 14: 1, 18: 1, 26: 2}[v]
        return 10 * level + t, 1000.0 * level + 10 * t
    results, parameters = result_dict(f)
    dead = scenarios.dead_steps(results, parameters)
    assert len(dead) == 1
    assert "donor_cover_floor" in dead[0] and "14" in dead[0] and "18" in dead[0]


def test_step_that_changes_in_one_combination_is_not_dead():
    # cap 3 → 6 makes a difference only at floor 26: being the same elsewhere is not enough
    def f(v, t):
        return (7, 500.0) if not (v == 26 and t >= 6) else (8, 650.0)
    results, parameters = result_dict(f)
    dead = scenarios.dead_steps(results, parameters)
    assert not any("receiver_cover_cap" in s and "3" in s and "6" in s for s in dead)


def test_no_dead_step():
    results, parameters = result_dict(lambda v, t: (v + t, 100.0 * v + t))
    assert scenarios.dead_steps(results, parameters) == []


def test_sweep_mip_rows(con):
    df = scenarios.sweep(con, DECISION, fake_loss(), [6, 14], [0, 3, 6])
    assert list(df.columns) == ["donor_floor", "receiver_cap", "option_count", "net_gain_try",
                                "lost_sales_captured_pct", "status", "gap_pct"]
    assert len(df) == 2 * 3
    assert set(zip(df.donor_floor, df.receiver_cap)) == set(product([6, 14], [0, 3, 6]))
    assert (df.status == "optimal").all()
    assert (df.option_count == 1).all() and (df.net_gain_try == 100.0).all()
    assert df.lost_sales_captured_pct.iloc[0] == pytest.approx(13.6)


@pytest.mark.data
def test_json_rebuilt_exactly_from_code():
    """The two JSONs on disk equal the content rebuilt from the code (with the cached plans)."""
    import profit

    targets = [scenarios.TARGET, profit.TARGET]
    if not all(Path(t).exists() for t in targets):
        pytest.skip("no scenario files on disk yet (run scenarios.py and profit.py)")
    con = data.connect()
    decision = data.decision_date(con)
    try:
        loss = prep.read_loss(scenarios.OUTPUT, con, decision, 8)
    except RuntimeError as e:
        pytest.skip(str(e))
    built = {
        scenarios.TARGET: scenarios.build(con, decision, loss, cache=scenarios.CACHE),
        profit.TARGET: profit.build(con, decision, scenarios.reference_measurement(con, decision, loss)),
    }
    for target, content in built.items():
        disk = json.loads(Path(target).read_text(encoding="utf-8"))
        code = json.loads(json.dumps(content, ensure_ascii=False))
        disk.pop("version"), code.pop("version")
        assert code == disk, target
