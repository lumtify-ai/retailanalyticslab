"""`warehouse_to_store.calibration`: choosing the parameters in the AW24 window (spec §4.4,
Ruling R23).

The choice logic is tested with a fake `run_fn` (no run): the calibration leaves the run to
the injected function and does not import the engine (`tests/test_leak.py`). The
reference cap from the toy world's shipments.
"""

import json
import math
from datetime import date

import pandas as pd
import pytest
from conftest import day

from warehouse_to_store import calibration
from warehouse_to_store.allocation import PackRule
from warehouse_to_store.calibration import Calibration, calibrate, cost_choice, nearest, reference_cap
from warehouse_to_store.constants import CAL_END, CAL_START, GAME_END, GAME_START
from warehouse_to_store.need import SafetyStock
from warehouse_to_store.policy import Settings

# ---------------------------------------------------------------- pure choice


def test_nearest_smaller_value_on_a_tie():
    assert nearest({2: 90.0, 3: 96.0, 4: 94.0}, target=95.0) == 3
    assert nearest({2: 94.0, 4: 96.0}, target=95.0) == 2


def test_cost_choice_keeps_the_availability_threshold():
    rows = [
        {"name": "a", "availability": 95.0, "picking_cost_try": 900},
        {"name": "b", "availability": 94.5, "picking_cost_try": 500},
        {"name": "c", "availability": 93.0, "picking_cost_try": 100},
    ]
    assert cost_choice(rows)["name"] == "b"


def test_cost_choice_threshold_exactly_one_point():
    rows = [
        {"name": "a", "availability": 95.0, "picking_cost_try": 900},
        {"name": "b", "availability": 94.0, "picking_cost_try": 500},
    ]
    assert cost_choice(rows)["name"] == "b"


# ---------------------------------------------------------------- reference cap


def test_reference_cap(toy_con):
    """The toy's `replenishment` shipments to physical stores: d0 7, d7 12, d14 9 units (the
    `outlet_transfer` on d7 does not count). The mean is divided by the number of Mondays
    in the window (a week without shipments counts 0)."""
    assert reference_cap(toy_con, day(0).date(), day(13).date(), ratio=1.0) == 9     # 19 / 2
    assert reference_cap(toy_con, day(7).date(), day(13).date()) == 3               # ⌊0.25 × 12⌋
    assert reference_cap(toy_con, day(0).date(), day(20).date(), ratio=1.0) == 9     # ⌊28 / 3⌋
    assert reference_cap(toy_con, day(0).date(), day(27).date(), ratio=1.0) == 7     # 28 / 4 weeks


def test_reference_cap_default_calibration_window(toy_con):
    # the toy has no shipments in autumn 2024: cap 0 (window CAL_*)
    assert reference_cap(toy_con) == 0


# ---------------------------------------------------------------- calibrate (a fake run_fn)


class _Fake:
    """A `run_fn` that makes synthetic metrics from the Settings; records the calls.

    In the unconstrained (safety stock) runs: statistical 95.0; fixed d → 90 + 2d (nearest
    the target 2 → 94, 3 → 96: on a tie the smaller, 2); ros d → 88 + d (7 → 95).
    Store stock: fixed 2 → 900, ros 7 → 800, statistical 1000 → the chosen family ros.
    In the pack runs (finite cap): A and B from the tables."""

    def __init__(self):
        self.calls: list[tuple[str, Settings]] = []

    def __call__(self, name: str, settings: Settings) -> dict:
        self.calls.append((name, settings))
        ss = settings.safety_stock
        if settings.unconstrained:
            b = {"statistical": 95.0, "fixed": 90 + 2 * ss.value, "ros": 88 + ss.value}[ss.family]
            stock = {"statistical": 1000.0, "fixed": 2000.0 - 550 * ss.value, "ros": 1500.0 - 100 * ss.value}[ss.family]
            return {"availability": b, "picking_cost_try": 1e6, "store_stock_end": stock}
        k = settings.pack_rule()
        if k.name == "A":
            b, cost = self.A[(k.alpha, k.beta)]
        else:
            b, cost = self.B[k.gamma]
        return {"availability": b, "picking_cost_try": cost, "store_stock_end": 0.0}

    # (availability, cost): smaller α → more cartons, availability higher and expensive
    A = {(0.4, 2): (93.0, 1000), (0.4, 3): (93.5, 900), (0.6, 2): (92.0, 800), (0.6, 3): (92.5, 700),
         (0.4, 4): (93.0, 1100), (0.6, 4): (91.0, 1200)}
    B = {0.5: (93.0, 950), 0.75: (92.0, 850)}


def test_calibration_window_does_not_see_the_game():
    """In every calibration run the arm is active only in CAL_START…CAL_END; no call touches
    the game window; budget ≤ 18 runs; names unique."""
    s = _Fake()
    calibrate(s, cap=1234)
    assert 0 < len(s.calls) <= 18
    assert all(a.window == (CAL_START, CAL_END) for _, a in s.calls)
    assert all(a.window[1] < GAME_START for _, a in s.calls)
    names = [name for name, _ in s.calls]
    assert len(names) == len(set(names))
    assert all(name.startswith("cal_") for name in names)


def test_calibrate_choices():
    s = _Fake()
    k = calibrate(s, cap=1234)
    assert isinstance(k, Calibration)
    assert k.target_availability == 95.0
    assert k.safety_stock == {"fixed": SafetyStock("fixed", 2), "ros": SafetyStock("ros", 7),
                              "statistical": SafetyStock("statistical")}
    assert k.chosen_family == "ros"                  # the lowest store stock at the end of the window
    assert k.cap == 1234
    # A: the best 93.5 (α 0.4, β 3); threshold 92.5: α 0.6 β 3 (92.5; cost 700) the cheapest
    assert k.pack["A"] == PackRule("A", alpha=0.6, beta=3)
    # B: the best 93.0 (γ 0.5); γ 0.75 → 92.0 at the threshold, cost 850 < 950
    assert k.pack["B"] == PackRule("B", gamma=0.75)
    assert k.pack["C"] == PackRule("C", alpha=0.6, beta=3, gamma=0.75)
    # the chosen pack: between A* (92.5; 700) and B* (92.0; 850), threshold 91.5: A is cheaper
    assert k.chosen_pack == "A"


def test_grids_fixed():
    """Ruling R25: ros 6 and β 4 in the grid; budget 1 + 4 + 5 + 6 + 2 = 18 FULL runs."""
    assert calibration.FIXED_GRID == (1, 2, 3, 4)
    assert calibration.ROS_GRID == (3, 5, 6, 7, 10)
    assert calibration.ALPHA_GRID == (0.4, 0.6)
    assert calibration.BETA_GRID == (2, 3, 4)
    assert calibration.GAMMA_GRID == (0.5, 0.75)
    s = _Fake()
    calibrate(s, cap=1234)
    assert len(s.calls) == 18


def test_calibrate_settings():
    """The safety stock families unconstrained (cap ∞, no carton obligation); the pack grid
    with the chosen family's safety stock at the reference cap, constrained."""
    s = _Fake()
    calibrate(s, cap=1234)
    ss_calls = [a for _, a in s.calls if a.unconstrained]
    pack_calls = [a for _, a in s.calls if not a.unconstrained]
    assert len(ss_calls) == 1 + len(calibration.FIXED_GRID) + len(calibration.ROS_GRID)
    assert all(math.isinf(a.cap) for a in ss_calls)
    assert len(pack_calls) == len(calibration.ALPHA_GRID) * len(calibration.BETA_GRID) + len(
        calibration.GAMMA_GRID)
    assert all(a.cap == 1234 and a.safety_stock == SafetyStock("ros", 7) for a in pack_calls)
    assert {a.pack_rule().name for a in pack_calls} == {"A", "B"}


def test_calibrate_table():
    s = _Fake()
    k = calibrate(s, cap=1234)
    assert isinstance(k.table, pd.DataFrame)
    assert len(k.table) == len(s.calls)
    assert list(k.table["name"]) == [name for name, _ in s.calls]
    assert {"stage", "name", "family", "value", "pack", "availability", "picking_cost_try",
            "store_stock_end"} <= set(k.table.columns)
    assert set(k.table["stage"]) == {"target", "fixed", "ros", "pack_A", "pack_B"}


def test_calibration_json_round_trip(tmp_path):
    k = calibrate(_Fake(), cap=1234)
    path = tmp_path / "calibration.json"
    calibration.write(k, path, total_seconds=12.5)
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["window"] == [CAL_START.isoformat(), CAL_END.isoformat()]
    assert d["total_seconds"] == 12.5
    back = calibration.read(path)
    assert (back.safety_stock, back.pack, back.chosen_family, back.chosen_pack, back.cap,
            back.target_availability) == (k.safety_stock, k.pack, k.chosen_family, k.chosen_pack, k.cap,
                                          k.target_availability)
    pd.testing.assert_frame_equal(back.table, k.table, check_dtype=False)


def test_reference_settings():
    k = calibrate(_Fake(), cap=1234)
    a = k.reference_settings()
    assert a == Settings(pack=PackRule("A", alpha=0.6, beta=3), cap=1234, safety_stock=SafetyStock("ros", 7),
                         window=(GAME_START, GAME_END))
    assert k.reference_settings(priority="equal", cap=math.inf).cap == math.inf


def test_missing_metric_error():
    with pytest.raises(KeyError):
        calibrate(lambda name, settings: {"availability": 1.0}, cap=10)


def test_calibration_does_not_import_the_engine():
    from test_leak import PACKAGE, violations

    assert "calibration" not in violations(PACKAGE)


def test_cal_window_monday():
    assert CAL_START.weekday() == 0 and CAL_START == date(2024, 9, 2)
