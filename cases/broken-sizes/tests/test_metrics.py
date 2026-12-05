"""`broken_sizes.metrics`: the conservation and measurement definitions on toy runs (`engine.Run`), and in the
SMALL world a cut plan row and the shape of the measurement (`data`).

**Toy world** (AW24: decision Monday 2024-12-09, markdown Thursday 2025-01-02, exit Monday 2025-02-24; the
outlet window up to 2025-05-19). Stores S1 Mall (receiver), S2 High Street and S3 Mall (donors), OUT Outlet,
ONL Online. Options: `A`, `B` (AW24 Collection, five sizes; A list 500 / cost 200, B 400 / 150), `OS` (AW24
Collection One Size: out of scope), `Z` (SS24 Collection: off test).

**Plan** (3 moves, 4 units, 2 routes): A-2 S2 → S1 (2), A-3 S3 → S1 (1), B-2 S2 → S1 (1). The S2 → S1 route
carries two options (one carriage). The plan's rows are `manual_transfer` in the decision day's `shipment`,
arriving 2024-12-12; both runs carry one manual transfer of Lumoda's own (S3 → S2, Z-1, 4).

Ported from the Turkish `tests/test_olcutler.py`: the same tests and numbers. The toy's One Size option is
`OS` (Turkish `STD`), the DC `DC` (Turkish `DEPO`); the data tests' plan helper picks its cells in the
canonical order (`broken_sizes.ordering`), as the Turkish helper does by sorting the ids as text.
"""

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine

import broken_sizes
from broken_sizes import constants, measures, metrics, ordering, simulation
from broken_sizes import plan as plan_module
from broken_sizes.plan import Plan

SEASON = "AW24"
DECISION = constants.DECISION[SEASON]


def _df(rows, columns, dates=()) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=columns)
    for c in dates:
        df[c] = pd.to_datetime(df[c])
    return df


# ---------------------------------------------------------------------------
# Toy world
# ---------------------------------------------------------------------------

_OPTIONS = [  # option_id, line, season, size_set, size count, list price, cost price
    ("A", "Collection", "AW24", "Women's Alpha", 5, 500.0, 200.0),
    ("B", "Collection", "AW24", "Women's Alpha", 5, 400.0, 150.0),
    ("OS", "Collection", "AW24", "One Size", 1, 100.0, 40.0),
    ("Z", "Collection", "SS24", "Women's Alpha", 5, 600.0, 250.0),
]


def _product() -> pd.DataFrame:
    return _df([(f"{o}-{i}", o, line, season, size_set, i, price, cost)
                for o, line, season, size_set, n, price, cost in _OPTIONS for i in range(1, n + 1)],
               ["product_id", "option_id", "line", "season_code", "size_set", "size_order", "list_price",
                "cost_price"])


def _store() -> pd.DataFrame:
    return _df([("S1", "Mall"), ("S2", "High Street"), ("S3", "Mall"), ("OUT", "Outlet"), ("ONL", "Online")],
               ["store_id", "type"])


def _season() -> pd.DataFrame:
    return _df([("AW24", 1, "2024-08-19", "2025-01-02", "2025-02-24"),
                ("AW24", 2, "2024-09-16", "2025-01-02", "2025-02-24"),
                ("SS24", 1, "2024-02-19", "2024-06-27", "2024-08-26")],
               ["season_code", "wave", "launch_date", "markdown_start", "exit_date"],
               ["launch_date", "markdown_start", "exit_date"])


SALES = ["date", "store_id", "product_id", "units", "revenue"]
SHIPMENT = ["date", "arrival_date", "source", "destination", "product_id", "units", "type", "pack_id"]
STOCK = ["date", "store_id", "product_id", "units", "in_stock_days"]
DC = ["date", "product_id", "units"]
TRUTH = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand", "substituted", "permanent_loss"]

_COMMON_SALES = [
    ("2024-12-05", "S1", "A-1", 1, 500.0),          # before the decision
    ("2024-12-10", "S1", "A-2", 1, 500.0),          # in the receiver cell before the arrival (same in both runs)
    ("2024-12-20", "ONL", "A-1", 1, 500.0),         # online
    ("2024-12-20", "S1", "Z-1", 2, 1200.0),         # off test
]
_LUMODA_SALES = [
    ("2024-12-15", "S2", "A-2", 2, 1000.0),         # the donor sells 2 in Lumoda
    ("2025-03-10", "OUT", "A-4", 1, 150.0),         # outlet window
]
_ARM_SALES = [
    ("2024-12-14", "S1", "A-2", 3, 1500.0),         # 2 received: field min(3, 2) = 2
    ("2024-12-20", "S1", "A-2", -1, -500.0),        # return: the field counts gross positive sales, the effect net
    ("2025-01-10", "S1", "A-2", 1, 350.0),          # markdown window
    ("2025-01-15", "S1", "A-3", 1, 350.0),          # 1 received: 0 to the markdown, 1 to the exit
    ("2024-12-20", "S1", "B-2", 1, 400.0),          # 1 received: 1 to the markdown
    ("2024-12-15", "S2", "A-2", 1, 500.0),          # the donor sells 1 in the arm (−1)
    ("2024-12-21", "S1", "Z-1", 1, 300.0),          # off-test revenue difference +300
    ("2025-06-01", "S1", "Z-1", 1, 300.0),          # outside the window
]


def _snapshot(day, cells: dict) -> list[tuple]:
    """{(store, option): size stocks} → stock rows (no row for a zero size)."""
    return [(day, s, f"{o}-{i + 1}", u, 7) for (s, o), st in cells.items() for i, u in enumerate(st) if u]


_DECISION_SNAPSHOT = {("S1", "A"): (1, 0, 0, 1, 1), ("S2", "A"): (1, 2, 0, 1, 1), ("S3", "A"): (0, 0, 1, 0, 0),
                      ("S1", "B"): (1, 0, 2, 0, 1), ("S2", "B"): (0, 1, 0, 0, 0), ("S3", "B"): (1, 2, 2, 1, 1),
                      ("OUT", "A"): (3, 0, 0, 0, 0), ("S1", "OS"): (5,)}
_ARM_ARRIVAL_SNAPSHOT = {("S1", "A"): (1, 2, 1, 1, 1), ("S2", "A"): (1, 0, 0, 1, 1), ("S1", "B"): (1, 1, 2, 0, 1),
                         ("S3", "B"): (1, 2, 2, 1, 1), ("OUT", "A"): (3, 0, 0, 0, 0)}


def _stock(arm: bool) -> list[tuple]:
    rows = _snapshot("2024-12-02", _DECISION_SNAPSHOT) + _snapshot("2024-12-09", _DECISION_SNAPSHOT)
    rows += _snapshot("2024-12-16", _ARM_ARRIVAL_SNAPSHOT if arm else _DECISION_SNAPSHOT)
    rows += [("2025-02-17", "OUT", "A-1", 2, 7)] + ([] if arm else [("2025-02-17", "S2", "A-2", 1, 7)])
    return rows


def _dc(arm: bool) -> list[tuple]:
    """Dead-stock day exit + 120 = 2025-06-24; 2025-08-01 is the scope's last DC snapshot (not counted as dead
    stock)."""
    return [("2024-12-09", "A-1", 5), ("2025-02-17", "A-1", 5), ("2025-06-24", "A-1", 3 if arm else 4),
            ("2025-06-24", "Z-1", 9), ("2025-08-01", "A-1", 1)]


PLAN_ROWS = [  # option_id, product_id, size_order, donor, receiver, units
    ("A", "A-2", 2, "S2", "S1", 2), ("A", "A-3", 3, "S3", "S1", 1), ("B", "B-2", 2, "S2", "S1", 1)]


def _plan(rows=PLAN_ROWS, arm="rule", info=None) -> Plan:
    return Plan(arm=arm, season=SEASON, moves=pd.DataFrame(rows, columns=plan_module.COLUMNS), info=info or {})


def _manual(rows, day="2024-12-09", arrival="2024-12-12") -> list[tuple]:
    return [(day, arrival, s, d, p, u, "manual_transfer", None) for s, d, p, u in rows]


_LUMODA_MANUAL = [("S3", "S2", "Z-1", 4)]


def _plan_shipment(plan: Plan) -> list[tuple]:
    return [(r.donor, r.receiver, r.product_id, int(r.units)) for r in plan.moves.itertuples()]


def _shipment(arm: bool, decision_rows=None) -> list[tuple]:
    decision = _plan_shipment(_plan()) + _LUMODA_MANUAL if arm else _LUMODA_MANUAL
    rows = _manual(decision if decision_rows is None else decision_rows)
    rows += _manual([("S1", "S2", "A-5", 1)], day="2024-12-02", arrival="2024-12-05")      # before the decision
    rows += [("2024-12-16", "2024-12-17", "DC", "S2", "A-3", 3 if arm else 2, "replenishment", None),
             ("2024-12-16", "2024-12-17", "DC", "S1", "Z-1", 1, "replenishment", None)]
    if not arm:
        rows += _manual([("S2", "S3", "A-1", 1)], day="2024-12-23", arrival="2024-12-25")
        rows += [("2025-02-24", "2025-02-25", "S2", "OUT", "A-2", 1, "outlet_transfer", None)]
    return rows


def _truth(arm: bool) -> list[tuple]:
    return [("2024-12-20", "S1", "A-2", 3, 0 if not arm else 3, 3 if not arm else 0, 1, 2),
            ("2024-12-20", "ONL", "A-1", 5, 0, 5 if arm else 2, 0, 2),             # online: out of scope
            ("2024-12-01", "S1", "A-1", 1, 1, 0, 0, 0)]


def _logs(rpt=((1, 0, 10),)) -> dict:
    return {"rpt": _df(list(rpt), ["day", "index", "value"]),
            "markdown": _df([(1, 0, 0, 0.3)], ["day", "index", "column", "value"]),
            "initial_allocation": _df([(0, 1, 2)], ["day", "index", "value"])}


def _orders(units=10, extra=(), order_id="P1") -> pd.DataFrame:
    """One RPT order (`order_id`; `units` units) and the `extra` rows (such as continuous supply orders)."""
    return _df([(order_id, "repeat", "A", "A-1", "2024-10-01", "2024-11-01", units), *extra],
               ["order_id", "type", "option_id", "product_id", "order_date", "actual_delivery", "units"],
               ["order_date", "actual_delivery"])


def _run(arm: bool, plan: Plan | None = None, *, sales=None, stock=None, dc=None, shipment=None, logs=None,
         markdown_rate=0.3, orders=None, quality=None, truth=None, meta_extra=None) -> engine.Run:
    sales = _COMMON_SALES + (_ARM_SALES if arm else _LUMODA_SALES) if sales is None else sales
    tables = {
        "product": _product(), "store": _store(), "season": _season(),
        "sales": _df(sales, SALES, ["date"]),
        "stock": _df(_stock(arm) if stock is None else stock, STOCK, ["date"]),
        "dc_stock": _df(_dc(arm) if dc is None else dc, DC, ["date"]),
        "shipment": _df(_shipment(arm) if shipment is None else shipment, SHIPMENT, ["date", "arrival_date"]),
        "price": _df([("2024-12-30", "A", "mainline", markdown_rate)], ["week_start", "option_id", "price_lane",
                                                                        "markdown_rate"], ["week_start"]),
        "purchase_order": _orders() if orders is None else orders,
        "quality_control": _df([("P1", 1)] if quality is None else quality, ["order_id", "defective"]),
    }
    for name in ("sales", "stock", "shipment"):
        tables[name] = tables[name].sort_values(["date"], kind="stable").reset_index(drop=True)
    meta = {"scale": "small", "n_days": None, "parameters": {"path": 0}, "types": {},
            "key": "lumoda" + "0" * 58}
    if arm:
        plan = _plan() if plan is None else plan
        meta.update(types={"manual_transfer": "BrokenTransfer", "rpt": "Recorder", "markdown": "Recorder"},
                    parameters={"season": SEASON, "arm": plan.arm, "path": 0}, key="arm" + "0" * 61,
                    policies={"manual_transfer": {"parameters": {"plan": plan.identity, "decision_day": 1}}})
    meta.update(meta_extra or {})
    return engine.Run(tables=tables, truth=_df(_truth(arm) if truth is None else truth, TRUTH, ["date"]),
                      meta=meta, logs=_logs() if logs is None else logs)


@pytest.fixture(scope="module")
def lum():
    return _run(False)


@pytest.fixture(scope="module")
def arm():
    return _run(True)


@pytest.fixture(scope="module")
def measurement(arm, lum):
    return metrics.measure(arm, lum, _plan(), SEASON)


# ---------------------------------------------------------------------------
# Sell-through
# ---------------------------------------------------------------------------


def test_field_measure_capped_at_received(measurement):
    """Field measure = Σ min(the receiver cell's gross positive sales from the arrival to [snapshot), received) ÷
    Σ received: A-2 (2 received) sells 3 from the arrival to the markdown → 2 count, the return is not
    deducted, a sale before the arrival does not enter; A-3 (1) 0 to the markdown, 1 to the exit; B-2 (1) 1 to
    the markdown. To the markdown (2 + 0 + 1) ÷ 4, to the exit (2 + 1 + 1) ÷ 4."""
    s = measurement["sell_through"]
    assert s["received_units"] == 4
    assert s["sold_to_markdown"] == 3 and s["sold_to_exit"] == 4
    assert s["field_to_markdown"] == pytest.approx(0.75) and s["field_to_exit"] == pytest.approx(1.0)


def test_effect_includes_the_donor(measurement):
    """True effect = the net sales difference (arm − lumoda) of the transferred options in every store and
    channel, window by window: full price (receiver +2 net, B +1, donor −1) = 2, markdown 2, outlet −1 (less
    was left for the outlet in the arm) → 3; rate 3 ÷ 4. Lost at the donor −1, gained at the receiver 5; the
    field sees only the receiver."""
    s = measurement["sell_through"]
    assert s["effect_units"] == {"full_price": 2, "markdown": 2, "outlet": -1, "total": 3}
    assert s["effect_units_physical"] == {"full_price": 2, "markdown": 2, "outlet": 0, "total": 4}
    assert s["effect_rate"] == pytest.approx(0.75)
    assert s["donor_loss_units"] == -1 and s["receiver_gain_units"] == 5
    # the physical in-season effect = the receiver's gain + the donor's loss (no other cell changes in the toy)
    f = s["effect_units_physical"]
    assert f["full_price"] + f["markdown"] == s["receiver_gain_units"] + s["donor_loss_units"]


# ---------------------------------------------------------------------------
# Money and cost
# ---------------------------------------------------------------------------


def test_money_windows_and_gross_profit(measurement):
    """Revenue difference in net TRY (returns included): full price 1,900 − 1,000 = 900, markdown 700, outlet
    −150; the season scope the same (the other season's option Z is out of scope). Gross profit difference =
    revenue difference − Σ cost × net units difference = 1,450 − (2 × 200 + 1 × 150)."""
    r = measurement["money"]["revenue"]
    expected = {"full_price": 900.0, "markdown": 700.0, "outlet": -150.0, "total": 1450.0}
    assert r["transferred"]["difference"] == expected and r["season"]["difference"] == expected
    assert r["season"]["lumoda"]["full_price"] == pytest.approx(500.0 + 500.0 + 1000.0)   # 12-05 before the decision
    assert measurement["money"]["gross_profit_difference"] == {"transferred": 900.0, "season": 900.0}


def test_measurement_route_distinct(measurement):
    """A route is a distinct (donor, receiver) store pair over all options: S2 → S1 carries two options, one
    carriage (2 routes, not 3). Cost = picking × units + carriage × routes + wear × Σ cost × units; net = season
    revenue difference − cost."""
    p = measurement["plan"]
    assert p["routes"] == 2 and p["moves"] == 3 and p["units"] == 4
    cost_value = 2 * 200.0 + 1 * 200.0 + 1 * 150.0
    for name, package in constants.COST_PACKAGES.items():
        c = measurement["money"]["cost"][name]
        assert c["carriage"] == pytest.approx(package.carriage_route_try * 2)
        assert c["total"] == pytest.approx(package.picking_unit_try * 4 + package.carriage_route_try * 2
                                           + package.wear_rate * cost_value)
        assert measurement["money"]["net"][name] == pytest.approx(1450.0 - c["total"])
    assert measurement["money"]["net"]["medium"] == pytest.approx(1450.0 - (40.0 + 1000.0 + 37.5))
    # the same units, each move on its own route: carriage three times
    separate = metrics.measure(_run(True, _plan([("A", "A-2", 2, "S2", "S1", 2), ("A", "A-3", 3, "S3", "S1", 1),
                                                 ("B", "B-2", 2, "S2", "S3", 1)])), _run(False),
                               _plan([("A", "A-2", 2, "S2", "S1", 2), ("A", "A-3", 3, "S3", "S1", 1),
                                      ("B", "B-2", 2, "S2", "S3", 1)]), SEASON)
    assert separate["plan"]["routes"] == 3 and separate["money"]["cost"]["medium"]["carriage"] == pytest.approx(1500.0)


def test_cost_packages_same_as_block_transfer():
    """`constants.COST_PACKAGES` is a copy of Block transfer's `profit.COST_PACKAGES`: that file is read as text
    (not imported) and its three `CostPackage(...)` constants are compared."""
    profit = Path(broken_sizes.__file__).resolve().parents[2] / "block-transfer" / "profit.py"
    text = profit.read_text(encoding="utf-8")
    block = re.search(r"COST_PACKAGES\s*=\s*\{(.*?)\}", text, re.S)
    assert block, "no COST_PACKAGES in profit.py"
    packages = {name: tuple(float(x) for x in arg.split(","))
                for name, arg in re.findall(r'"(\w+)"\s*:\s*CostPackage\(([^)]*)\)', block.group(1))}
    assert packages == {name: (p.picking_unit_try, p.carriage_route_try, p.wear_rate)
                        for name, p in constants.COST_PACKAGES.items()}
    assert sorted(packages) == ["high", "low", "medium"]


# ---------------------------------------------------------------------------
# Broken sizes, stock, side effects, plan
# ---------------------------------------------------------------------------


def test_snapshot_dates(measurement):
    """Snapshots: the decision morning, the first Monday from decision + 7, the last Monday before the markdown
    (the markdown is a Thursday), the exit − 7 Monday."""
    assert {k: v["date"] for k, v in measurement["broken_sizes"].items()} == {
        "decision": "2024-12-09", "after_arrival": "2024-12-16", "before_markdown": "2024-12-30",
        "before_exit": "2025-02-17"}
    assert measurement["dates"] == {"decision": "2024-12-09", "markdown": "2025-01-02", "exit": "2025-02-24",
                                    "outlet_end": "2025-05-19", "last_day": "2025-12-31"}


def test_broken_size_scopes(measurement):
    """In the after-arrival snapshot: the receiver pairs (S1-A, S1-B) 4 broken sizes in Lumoda, 1 in the arm;
    the donor pairs (S2-A, S3-A, S2-B) 9 → 2 (S3-A and S2-B empty out and leave the denominator: stocked pairs
    3 → 1); the whole scope is the physical stores without One Size (OUT and S1-OS do not enter). Each summary
    is `measures.summary`; the difference in absolute counts, arm − lumoda."""
    k = measurement["broken_sizes"]["after_arrival"]["scopes"]
    r, d, t, a = (k[x] for x in ("transferred_receiver", "transferred_donor", "transferred", "all"))
    assert (r["lumoda"]["broken_sizes"], r["arm"]["broken_sizes"], r["arm"]["broken_pairs"]) == (4, 1, 1)
    assert r["difference"] == {"broken_sizes": -3, "broken_pairs": -1, "stocked_pairs": 0,
                               "missing_units": r["arm"]["missing_units"] - r["lumoda"]["missing_units"]}
    assert (d["lumoda"]["broken_sizes"], d["arm"]["broken_sizes"]) == (9, 2)
    assert (d["lumoda"]["stocked_pairs"], d["arm"]["stocked_pairs"]) == (3, 1)
    assert (t["lumoda"]["broken_sizes"], t["arm"]["broken_sizes"]) == (13, 3)
    assert (a["lumoda"]["stocked_pairs"], a["arm"]["stocked_pairs"]) == (6, 4)
    assert a["lumoda"]["broken_sizes"] == 13
    cell = pd.DataFrame([("S1", "A", i + 1, s) for i, s in enumerate((1, 0, 0, 1, 1))],
                        columns=["store_id", "option_id", "size_order", "stock"])
    decision_receiver = measurement["broken_sizes"]["decision"]["scopes"]["transferred_receiver"]["lumoda"]
    assert (decision_receiver["broken_sizes"] == 4
            and set(decision_receiver) == set(measures.summary(measures.pair_table(cell))))
    # the decision morning is the same in both runs
    assert all(v == 0 for x in measurement["broken_sizes"]["decision"]["scopes"].values()
               for v in x["difference"].values())


def test_stock_left_at_exit_outlet_dead(measurement):
    """Left at exit = the store stock in the exit − 7 snapshot (every store type, the Markdown calendar's
    definition) + the DC; to the outlet the `shipment` rows of type `outlet_transfer`; dead stock = the DC on
    exit + 120 (not the last DC snapshot)."""
    s = measurement["stock"]["season"]
    assert s["left_at_exit"]["lumoda"] == {"store_units": 3, "dc_units": 5, "units": 8, "list_value": 4000.0,
                                           "cost_value": 1600.0}
    assert s["left_at_exit"]["difference"]["units"] == -1 and s["left_at_exit"]["difference"]["cost_value"] == -200.0
    assert s["to_outlet"]["lumoda"]["units"] == 1 and s["to_outlet"]["difference"] == {
        "units": -1, "list_value": -500.0, "cost_value": -200.0}
    assert s["dead_stock"]["lumoda"]["units"] == 4 and s["dead_stock"]["difference"] == {
        "units": -1, "cost_value": -200.0}
    assert measurement["stock"]["dates"] == {"exit_snapshot": "2025-02-17", "dead_stock": "2025-06-24"}


def test_dead_stock_not_covered_none():
    """If the run does not cover exit + 120, dead stock is not measured (None in both runs, date None); it does
    not fall back to a short run's last DC snapshot. The exit − 7 snapshot is covered, so left at exit is
    measured."""
    last = (pd.Timestamp("2025-05-31") - pd.Timestamp("2022-07-04")).days + 1      # 2025-05-31 included
    o = metrics.measure(_run(True, meta_extra={"n_days": last}), _run(False, meta_extra={"n_days": last}),
                        _plan(), SEASON)
    s = o["stock"]["season"]
    assert s["dead_stock"] is None and o["stock"]["dates"]["dead_stock"] is None
    assert s["left_at_exit"]["lumoda"]["units"] == 8


def test_side_effects(measurement):
    """The replenishment units difference (season scope and every SKU), the difference of Lumoda's manual
    transfer net of the plan's own rows, the unmet demand difference (physical stores; online does not enter),
    the off-test revenue difference [decision, exit + 84)."""
    y = measurement["side_effects"]
    assert y["replenishment_units_difference"] == {"season": 1, "all": 1}
    assert y["manual_transfer_units_difference"] == {"season": -1, "all": -1}
    assert y["unmet_demand_difference"] == -3 and y["unmet_demand_lumoda"] == 3
    assert y["off_test_revenue_difference"] == pytest.approx(300.0)
    assert y["off_test_revenue_lumoda"] == pytest.approx(1200.0)


def test_manual_transfer_difference_with_shipped_plan_units():
    """The plan's rows actually shipped on the decision day are deducted from Lumoda's manual transfer
    difference (not the planned units): if the A-2 row ships 1 instead of 2, the arm's manual transfer drops by
    1 and so does the deduction; the difference is still −1 (the difference of Lumoda's own manual transfer)."""
    cut = [("S2", "S1", "A-2", 1)] + _plan_shipment(_plan())[1:] + _LUMODA_MANUAL
    o = metrics.measure(_run(True, shipment=_shipment(True, cut)), _run(False), _plan(), SEASON)
    assert o["side_effects"]["manual_transfer_units_difference"] == {"season": -1, "all": -1}


def test_plan_summary(measurement):
    """Moves, routes, units, options, receiver and donor pairs; completed sets (the decision morning's stock +
    the units received, every size ≥ 1: S1-A is completed, S1-B's fourth size stays empty); the median of the
    donors per receiver (2 and 1), the median of the units per route (3 and 1); empty without solver fields."""
    p = measurement["plan"]
    assert {k: p[k] for k in ("moves", "units", "routes", "options", "receiver_pairs", "receiver_stores",
                              "donor_pairs", "donor_stores", "completed_sets")} == {
        "moves": 3, "units": 4, "routes": 2, "options": 2, "receiver_pairs": 2, "receiver_stores": 1,
        "donor_pairs": 3, "donor_stores": 2, "completed_sets": 1}
    assert p["donors_per_receiver_median"] == 1.5 and p["units_per_route_median"] == 2.0
    assert p["solver"] == {}
    info = {"status": "Optimal", "gap": np.float64(0.011), "source": "narrowed", "scores": [1, 2]}
    o = metrics.measure(_run(True, _plan(info=info)), _run(False), _plan(info=info), SEASON)
    assert o["plan"]["solver"] == {"status": "Optimal", "gap": 0.011, "source": "narrowed"}


def test_lumoda_differences_zero(lum):
    """`measure(lumoda, lumoda, empty)`: every difference zero, cost zero, rates undefined (None); the output
    goes to JSON."""
    o = metrics.measure(lum, lum, plan_module.empty("lumoda", SEASON, {}), SEASON)
    json.dumps(o, allow_nan=False)

    def differences(x, path=""):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "difference" or k.endswith("_difference") or k in (
                        "effect_units", "effect_units_physical", "net", "donor_loss_units", "receiver_gain_units"):
                    yield from _numbers(v, f"{path}.{k}")
                else:
                    yield from differences(v, f"{path}.{k}")

    found = list(differences(o))
    assert len(found) > 50
    assert all(v == 0 for _, v in found), [(p, v) for p, v in found if v != 0]
    assert all(c["total"] == 0 for c in o["money"]["cost"].values())
    assert o["sell_through"]["field_to_markdown"] is None and o["sell_through"]["effect_rate"] is None
    assert o["plan"]["moves"] == 0 and o["plan"]["donors_per_receiver_median"] is None
    assert all(metrics.conservation(lum, lum, plan_module.empty("lumoda", SEASON, {}), DECISION).values())


def _numbers(x, path):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _numbers(v, f"{path}.{k}")
    else:
        yield path, x


def test_measurement_validation(arm, lum):
    """Wrong input is a `ValueError`: a baseline that is not Lumoda, a plan identity other than the run's, a
    season mismatch, a different scale or number of days, a Lumoda run given as the arm with a non-empty
    plan."""
    with pytest.raises(ValueError, match="Lumoda"):
        metrics.measure(arm, arm, _plan(), SEASON)
    with pytest.raises(ValueError, match="identity"):
        metrics.measure(arm, lum, _plan(PLAN_ROWS[:2]), SEASON)
    with pytest.raises(ValueError, match="season"):
        metrics.measure(arm, lum, _plan(), "SS25")
    with pytest.raises(ValueError, match="n_days"):
        metrics.measure(_run(True, meta_extra={"n_days": 900}), lum, _plan(), SEASON)
    with pytest.raises(ValueError, match="empty"):
        metrics.measure(lum, lum, _plan(), SEASON)
    with pytest.raises(ValueError, match="decision"):
        metrics.conservation(arm, lum, _plan(), date(2024, 12, 16))


def test_short_run_uncovered_fields_none():
    """A window or snapshot reaching past the run's last day is not measured (None); the covered ones are."""
    last = (pd.Timestamp("2024-12-20") - pd.Timestamp("2022-07-04")).days + 1      # 2024-12-20 included
    o = metrics.measure(_run(True, meta_extra={"n_days": last}), _run(False, meta_extra={"n_days": last}),
                        _plan(), SEASON)
    assert o["dates"]["last_day"] == "2024-12-20"
    assert o["broken_sizes"]["after_arrival"]["scopes"] is not None
    assert o["broken_sizes"]["before_markdown"]["scopes"] is None
    assert o["sell_through"]["field_to_markdown"] is None and o["sell_through"]["effect_units"]["full_price"] is None
    assert o["money"]["net"]["medium"] is None and o["stock"]["season"]["left_at_exit"] is None
    json.dumps(o, allow_nan=False)


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def test_conservation_toy(arm, lum):
    """In the toy arm all five conditions hold; each one fails under its own breakage."""
    result = metrics.conservation(arm, lum, _plan(), DECISION)
    assert tuple(result) == metrics.CONSERVATION_CONDITIONS and all(result.values())

    def c(**extra):
        return metrics.conservation(_run(True, **extra), lum, _plan(), DECISION)

    sales = _COMMON_SALES + _ARM_SALES
    assert not c(sales=[("2024-12-08", "S1", "A-1", 1, 500.0)] + sales)["before_identical"]  # sale before decision
    assert c(sales=[("2024-12-09", "S1", "A-1", 1, 500.0)] + sales)["before_identical"]      # decision day: outside
    stock = _stock(True)
    assert not c(stock=stock + [("2024-12-09", "S2", "B-5", 1, 7)])["before_identical"]      # decision-morning snapshot
    assert not c(truth=_truth(True) + [("2024-12-02", "S1", "A-2", 1, 0, 1, 0, 1)])["before_identical"]
    assert not c(logs=_logs(rpt=((1, 0, 10), (500, 0, 3))))["rpt_identical"]                # short or foreign schedule
    assert not c(markdown_rate=0.4)["price_identical"]
    md = _logs()
    md["markdown"] = _df([(1, 0, 0, 0.5)], ["day", "index", "column", "value"])
    assert not c(logs=md)["price_identical"]
    assert not c(orders=_orders(units=11))["orders_identical"]
    assert not c(dc=_dc(True) + [("2024-12-09", "B-1", 2)])["before_identical"]             # decision-morning DC
    assert not c(shipment=_shipment(True) + [("2024-12-06", "2024-12-08", "DC", "S1", "B-1", 1, "replenishment",
                                              None)])["before_identical"]                   # shipment before decision
    assert not c(quality=[("P1", 0)])["orders_identical"]                                   # quality control


def test_continuous_supply_reactive():
    """The Basic/NOS continuous supply (`type == "continuous"`) reacts to the chain's sales inside the engine (it
    is not a hook): a different continuous order in the arm and its quality control do not break conservation
    and show in the side effects as `continuous_order_units_difference`. `order_id` is a sequence number (it
    shifts when continuous orders come in between): the initial and RPT orders are compared by content; if the
    RPT order's content or quality control changes, conservation breaks."""
    lum = _run(False, orders=_orders(order_id="P2"), quality=[("P2", 1)])
    continuous = [("P1", "continuous", "N", "N-1", "2025-01-06", "2025-03-03", 5)]
    arm = _run(True, orders=_orders(extra=continuous, order_id="P2"), quality=[("P2", 1), ("P1", 3)])
    result = metrics.conservation(arm, lum, _plan(), DECISION)
    assert all(result.values()), result
    assert metrics.measure(arm, lum, _plan(), SEASON)["side_effects"]["continuous_order_units_difference"] == 5
    assert metrics.measure(_run(True), _run(False), _plan(), SEASON)["side_effects"][
        "continuous_order_units_difference"] == 0
    assert not metrics.conservation(_run(True, orders=_orders(units=11, extra=continuous, order_id="P2"),
                                         quality=[("P2", 1), ("P1", 3)]), lum, _plan(), DECISION)["orders_identical"]
    assert not metrics.conservation(_run(True, orders=_orders(extra=continuous, order_id="P2"),
                                         quality=[("P2", 2), ("P1", 3)]), lum, _plan(), DECISION)["orders_identical"]


def _lazy(run: engine.Run, folder: Path) -> engine.RunRecord:
    """Writes the toy run to Parquet with the engine's writer and reads it back as a lazy record."""
    meta = {**run.meta, "tables": sorted(run.tables), "logs": sorted(run.logs)}
    engine._write(folder, engine.Run(tables=run.tables, truth=run.truth, meta=meta, logs=run.logs))
    return engine._read_lazy(folder, meta["key"])


def test_lazy_record_same_result(tmp_path, arm, lum, measurement):
    """With a lazy record (Parquet, DuckDB views and the Arrow fast path) the measurement and conservation equal
    those of the run in memory; a table whose rows are in another order but whose multiset is the same counts as
    identical, a table with one row different does not."""
    la, ll = _lazy(arm, tmp_path / "arm"), _lazy(lum, tmp_path / "lum")
    assert metrics.measure(la, ll, _plan(), SEASON) == measurement
    assert all(metrics.conservation(la, ll, _plan(), DECISION).values())
    shuffled = _run(True)
    shuffled.tables["sales"] = shuffled.tables["sales"].iloc[::-1].reset_index(drop=True)
    assert all(metrics.conservation(_lazy(shuffled, tmp_path / "shuffled"), ll, _plan(), DECISION).values())
    broken = _run(True, sales=[("2024-12-06", "S2", "B-1", 1, 400.0)] + _COMMON_SALES[1:] + _ARM_SALES)
    assert not metrics.conservation(_lazy(broken, tmp_path / "broken"), ll, _plan(), DECISION)["before_identical"]


def test_plan_not_cut_multiset(lum):
    """The arm's decision-day `manual_transfer` rows = the plan's rows + Lumoda's (possibly cut) rows. A plan
    row cut, dropped or sent elsewhere is False; a Lumoda row cut because the plan used up the stock (K6's
    reaction) is True."""
    full = _plan_shipment(_plan())

    def c(decision_rows):
        return metrics.conservation(_run(True, shipment=_shipment(True, decision_rows)), lum, _plan(),
                                    DECISION)["plan_not_cut"]

    assert c(full + _LUMODA_MANUAL)
    assert not c([("S2", "S1", "A-2", 1)] + full[1:] + _LUMODA_MANUAL)       # cut
    assert not c(full[1:] + _LUMODA_MANUAL)                                  # dropped
    assert not c([("S2", "S3", "A-2", 2)] + full[1:] + _LUMODA_MANUAL)       # to another destination
    assert not c(full + _LUMODA_MANUAL + [("S1", "S2", "A-1", 1)])           # an extra row
    # Lumoda's row from the same source was cut behind the plan: the plan was applied in full
    lum2 = _run(False, shipment=_shipment(False, [("S2", "S3", "A-2", 3)] + _LUMODA_MANUAL))
    arm2 = _run(True, shipment=_shipment(True, full + [("S2", "S3", "A-2", 1)] + _LUMODA_MANUAL))
    assert metrics.conservation(arm2, lum2, _plan(), DECISION)["plan_not_cut"]
    arm3 = _run(True, shipment=_shipment(True, full + _LUMODA_MANUAL))                          # cut entirely
    assert metrics.conservation(arm3, lum2, _plan(), DECISION)["plan_not_cut"]
    arm4 = _run(True, shipment=_shipment(True, full + [("S2", "S3", "A-2", 4)] + _LUMODA_MANUAL))  # more than Lumoda
    assert not metrics.conservation(arm4, lum2, _plan(), DECISION)["plan_not_cut"]


# ---------------------------------------------------------------------------
# SMALL world (data): a cut plan row and the shape of the measurement
# ---------------------------------------------------------------------------

DECISION_DAY = simulation.decision_day(SEASON)
N_DAYS = DECISION_DAY + 10          # the after-arrival snapshot (decision + 7) is covered


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(scope="module")
def small_lum(cache):
    return simulation.run("lumoda", parameters={}, cache=cache, n_days=N_DAYS, scale="small")


def _small_plan(lumoda, extra: int = 0, rows: int = 2) -> Plan:
    """From the (physical store, AW24 Collection SKU) cells with at least 2 units in the decision-day snapshot,
    1 unit each (`extra` more on the first row: beyond the donor's stock) to another physical store that has a
    cell of the same SKU. Cells and receivers in canonical order (`broken_sizes.ordering`)."""
    decision = pd.Timestamp(DECISION)
    store, product, stock = lumoda.table("store"), lumoda.table("product"), lumoda.table("stock")
    physical = set(store.loc[store["type"].isin(constants.PHYSICAL_TYPES), "store_id"].astype(str))
    u = product.astype({"product_id": str, "option_id": str})
    u = u[(u["season_code"] == SEASON) & (u["line"] == constants.LINE)
          & (u["size_set"] != constants.STANDARD_SIZE_SET)]
    st = stock[stock["date"] == decision].astype({"store_id": str, "product_id": str})
    st = st[st["store_id"].isin(physical) & st["product_id"].isin(set(u["product_id"]))]
    st = ordering.sort_frame(st, [("product_id", "product_id"), ("store_id", "store_id")])
    moves, used = [], set()
    for r in st[st["units"] >= 2].itertuples():
        receivers = ordering.sort_values(set(st.loc[st["product_id"] == r.product_id, "store_id"]) - {r.store_id},
                                         "store_id")
        info = u[u["product_id"] == r.product_id].iloc[0]
        if receivers and info.option_id not in used:
            units = 1 + (extra + int(r.units) if extra and not moves else 0)
            moves.append((info.option_id, r.product_id, int(info.size_order), r.store_id, receivers[0], units))
            used.add(info.option_id)
        if len(moves) == rows:
            break
    assert len(moves) == rows, "not enough cells in the decision-day snapshot"
    return _plan(moves, arm="toy")


def _small_arm(name, plan, lumoda, cache):
    return simulation.run(name, plan=simulation.transfer_plan(plan, engine.world("small")),
                          schedule=simulation.schedule(lumoda), decision_day=DECISION_DAY,
                          parameters={"season": SEASON, "arm": plan.arm}, cache=cache, n_days=N_DAYS,
                          scale="small")


@pytest.mark.data
def test_cut_plan_row_breaks_conservation(small_lum, cache):
    """SMALL path 0, AW24: one plan row exceeds the donor's decision-day stock → the engine cuts the row;
    `plan_not_cut` False (the run is not measured), the other conditions hold (the world up to the decision
    morning and the same goods identical)."""
    plan = _small_plan(small_lum, extra=50)
    r = _small_arm("cut", plan, small_lum, cache)
    result = metrics.conservation(r, small_lum, plan, DECISION)
    assert result == {"before_identical": True, "rpt_identical": True, "price_identical": True,
                      "orders_identical": True, "plan_not_cut": False}


@pytest.mark.data
def test_small_measurement(small_lum, cache):
    """SMALL path 0, AW24, a short run to decision + 10 days: conservation all True; the measurement's sections
    in place; the after-arrival snapshot measured, the later windows None; goes to JSON. Lumoda against itself
    zero difference."""
    plan = _small_plan(small_lum)
    r = _small_arm("toy", plan, small_lum, cache)
    assert all(metrics.conservation(r, small_lum, plan, DECISION).values())
    o = metrics.measure(r, small_lum, plan, SEASON)
    json.dumps(o, allow_nan=False)
    assert set(o) == {"season", "dates", "broken_sizes", "sell_through", "money", "stock", "side_effects", "plan"}
    assert o["plan"]["moves"] == 2 and o["plan"]["units"] == 2
    v = o["broken_sizes"]["after_arrival"]["scopes"]
    assert v is not None and v["all"]["lumoda"]["stocked_pairs"] > 10
    assert v["transferred"]["lumoda"]["stocked_pairs"] >= 2
    assert o["broken_sizes"]["before_exit"]["scopes"] is None
    assert o["sell_through"]["field_to_markdown"] is None and o["money"]["net"]["medium"] is None
    zero = metrics.measure(small_lum, small_lum, plan_module.empty("lumoda", SEASON, {}), SEASON)
    assert zero["broken_sizes"]["after_arrival"]["scopes"]["all"]["difference"] == {
        "broken_sizes": 0, "broken_pairs": 0, "stocked_pairs": 0, "missing_units": 0}


# ---------------------------------------------------------------------------
# Broken-size decomposition and where the goods come from (Ruling R37)
# ---------------------------------------------------------------------------


def _pair(*rows) -> pd.DataFrame:
    """(store, option, size stocks) rows → `measures.pair_table`."""
    return measures.pair_table(pd.DataFrame(
        [(s, o, i + 1, u) for s, o, st in rows for i, u in enumerate(st)],
        columns=["store_id", "option_id", "size_order", "stock"]))


def test_decomposition_three_sum_to_difference():
    """M1 stocked in both worlds (broken sizes 2 → 0: −2); M2 sold out in the arm (3 broken sizes in Lumoda: −3);
    M3 sold out in Lumoda (1 broken size in the arm: +1). Total −4 = the broken-size difference. A pair that
    sells out leaves the broken count."""
    lum = _pair(("M1", "A", (1, 0, 0, 1, 1)), ("M2", "A", (0, 0, 0, 1, 1)), ("M3", "A", (0, 0, 0, 0, 0)))
    arm = _pair(("M1", "A", (1, 1, 1, 1, 1)), ("M2", "A", (0, 0, 0, 0, 0)), ("M3", "A", (1, 1, 1, 1, 0)))
    a = metrics.broken_size_decomposition(arm, lum)
    assert a == {"common": -2, "sold_out_in_arm": -3, "sold_out_in_lumoda": 1, "sold_out_in_arm_pairs": 1,
                 "sold_out_in_lumoda_pairs": 1}
    assert (a["common"] + a["sold_out_in_arm"] + a["sold_out_in_lumoda"]
            == int(arm.broken_sizes.sum()) - int(lum.broken_sizes.sum()))
    empty = metrics.broken_size_decomposition(lum.iloc[:0], lum.iloc[:0])
    assert empty == {"common": 0, "sold_out_in_arm": 0, "sold_out_in_lumoda": 0, "sold_out_in_arm_pairs": 0,
                     "sold_out_in_lumoda_pairs": 0}


def test_measurement_decomposition(measurement):
    """After-arrival snapshot, all stock: S1-A −2, S2-A +1, S1-B −1, S3-B 0 common (−2); S3-A and S2-B sold out
    in the arm (4 + 4 broken sizes drop from the count: −8); difference −10. In every snapshot and scope the
    three add up to the difference."""
    b = measurement["broken_sizes"]["after_arrival"]["scopes"]["all"]
    assert b["difference"]["broken_sizes"] == -10
    assert b["decomposition"] == {"common": -2, "sold_out_in_arm": -8, "sold_out_in_lumoda": 0,
                                  "sold_out_in_arm_pairs": 2, "sold_out_in_lumoda_pairs": 0}
    for snap in measurement["broken_sizes"].values():
        for k in (snap["scopes"] or {}).values():
            a = k["decomposition"]
            assert a["common"] + a["sold_out_in_arm"] + a["sold_out_in_lumoda"] == k["difference"]["broken_sizes"]


def test_plan_source_full_set_share():
    """On the decision morning S3-B is a full set (1,2,2,1,1), S2-A broken. 3 units from the full set (both of
    B-2: goes to zero; one of B-3: does not), 1 unit from the broken pair (A-1's last unit: goes to zero). Share
    3/4; 2 donor pairs, 1 a full set; 3 cells, 2 emptied, 2 cells in the full set, 1 of them emptied; routes
    S3→S1 (3 units), S2→S1 (1 unit): single-unit routes 1. Empty plan: share None."""
    h = pd.DataFrame([("B", "B-2", 2, "S3", "S1", 2), ("B", "B-3", 3, "S3", "S1", 1), ("A", "A-1", 1, "S2", "S1", 1)],
                     columns=plan_module.COLUMNS)
    pair = _pair(("S3", "B", (1, 2, 2, 1, 1)), ("S2", "A", (1, 2, 0, 1, 1)))
    stock = pd.DataFrame([("S3", "B-2", 2), ("S3", "B-3", 2), ("S2", "A-1", 1)],
                         columns=["store_id", "product_id", "units"])
    assert metrics.plan_source(h, pair, stock) == {
        "from_full_set_units": 3, "from_full_set_share": 0.75, "full_set_donor_pairs": 1, "donor_cells": 3,
        "emptied_cells": 2, "full_set_donor_cells": 2, "full_set_emptied_cells": 1, "single_unit_routes": 1}
    b = metrics.plan_source(h.iloc[:0], pair, stock)
    assert (b["from_full_set_share"] is None and b["from_full_set_units"] == 0 and b["donor_cells"] == 0
            and b["single_unit_routes"] == 0)


def test_measurement_plan_source(measurement):
    """All three donors of the toy plan are broken pairs: 0 from full sets; A-2 (2 at S2), A-3 (1 at S3) and B-2
    (1 at S2) are zero after giving; the S3→S1 route carries a single unit, S2→S1 three units."""
    p = measurement["plan"]
    assert (p["from_full_set_units"], p["from_full_set_share"], p["full_set_donor_pairs"]) == (0, 0.0, 0)
    assert (p["donor_cells"], p["emptied_cells"], p["full_set_donor_cells"]) == (3, 3, 0)
    assert p["full_set_emptied_cells"] == 0 and p["single_unit_routes"] == 1
