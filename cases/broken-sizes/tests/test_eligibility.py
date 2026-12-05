"""`eligibility`: a broken pair's receiver candidacy (R4, R18) and the receiver's size-ratio need. Tested with
hand-built `DecisionInput`s; the test marked `data` checks the candidate counts of the published v4.

Ported from the Turkish `tests/test_uygunluk.py`.
"""

import ast
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from broken_sizes import eligibility, source

PAIR_COLUMNS = ["store_id", "option_id", "broken_sizes", "missing_units", "net", "gross", "eligible", "reason"]


def _input(rows, stores=None) -> source.DecisionInput:
    """`rows`: (store, option, size_order, stock, dc_stock, open_orders). `stores`: {store: eligible}
    (all eligible if not given)."""
    cells = pd.DataFrame(rows, columns=["store_id", "option_id", "size_order", "stock", "dc_stock", "open_orders"])
    cells["product_id"] = cells.option_id + "-" + cells.size_order.astype(str)
    cells["list_price"], cells["cost_price"] = 100.0, 40.0
    if stores is None:
        stores = {m: True for m in cells.store_id.unique()}
    store = pd.DataFrame({"store_id": list(stores), "name": list(stores), "city": "X", "region": "Y",
                          "type": "Mall", "eligible": list(stores.values())})
    empty = pd.DataFrame()
    return source.DecisionInput(season="AW24", decision=date(2024, 12, 9), markdown=date(2025, 1, 2),
                                exit=date(2025, 2, 24), cells=cells, sales=empty, in_stock=empty, stores=store,
                                options=empty, calendar=empty, promotions=empty)


def _pair(store, option, stocks, dc=(0,) * 5, on_order=(0,) * 5):
    return [(store, option, i + 1, s, d, a) for i, (s, d, a) in enumerate(zip(stocks, dc, on_order))]


def test_unfillable_dc_and_order():
    h = pd.DataFrame({"dc_stock": [0, 3, 0, 2], "open_orders": [0, 0, 5, 1]}, index=[10, 11, 12, 13])
    s = eligibility.unfillable(h)
    assert s.tolist() == [True, False, False, False] and s.index.tolist() == [10, 11, 12, 13]


def test_eligible_broken_pair_no_dc_no_order():
    g = _input(_pair("M1", "O1", (1, 0, 2, 1, 1)))
    a = eligibility.candidates(g)
    assert len(a) == 1
    r = a.iloc[0]
    assert (r.store_id, r.option_id, r.broken_sizes, r.missing_units) == ("M1", "O1", 1, 2)
    assert r.net == pytest.approx(1 / 5) and r.gross == pytest.approx(2 / 7)
    assert bool(r.eligible) is True and r.reason == "eligible"
    assert list(a.columns) == PAIR_COLUMNS


def test_unbroken_pair_not_a_candidate():
    g = _input(_pair("M1", "O1", (1, 2, 2, 1, 1)) + _pair("M2", "O1", (0, 0, 0, 0, 0)))
    a = eligibility.candidates(g)
    assert a.empty
    # an empty output carries the same schema too (column names and a bool `eligible`)
    assert list(a.columns) == PAIR_COLUMNS
    assert a.eligible.dtype == bool


def test_size_in_dc_not_eligible():
    # the second size is broken and the DC holds 6 units: replenishment closes it, not a transfer candidate
    g = _input(_pair("M1", "O1", (1, 0, 2, 1, 1), dc=(0, 6, 0, 0, 0)))
    r = eligibility.candidates(g).iloc[0]
    assert bool(r.eligible) is False and r.reason == "in_dc"


def test_one_broken_size_in_dc_excludes_the_pair():
    # two broken sizes (2 and 4); only the fourth has DC stock: the pair is still not eligible
    g = _input(_pair("M1", "O1", (1, 0, 2, 0, 1), dc=(0, 0, 0, 4, 0)))
    assert eligibility.candidates(g).iloc[0].reason == "in_dc"


def test_unbroken_size_in_dc_does_not_exclude():
    # the third size has DC stock but its stock is full (not broken); the broken second size is empty: eligible
    g = _input(_pair("M1", "O1", (1, 0, 2, 1, 1), dc=(0, 0, 9, 0, 0)))
    assert eligibility.candidates(g).iloc[0].reason == "eligible"


def test_open_order_not_eligible():
    # no DC stock, but an open order planned for delivery before the markdown (the source has already filtered it)
    g = _input(_pair("M1", "O1", (1, 0, 2, 1, 1), on_order=(0, 10, 0, 0, 0)))
    r = eligibility.candidates(g).iloc[0]
    assert bool(r.eligible) is False and r.reason == "open_order"


def test_reason_priority_store_dc_order():
    # DC stock and open orders are at SKU level: each case is built on its own option
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1), dc=(0, 6, 0, 0, 0), on_order=(0, 0, 0, 0, 0))
            + _pair("B", "O2", (1, 0, 2, 0, 1), dc=(0, 0, 0, 0, 0), on_order=(0, 5, 0, 5, 0))
            + _pair("C", "O3", (1, 0, 2, 0, 1), dc=(0, 0, 0, 3, 0), on_order=(0, 5, 0, 0, 0))
            + _pair("D", "O4", (1, 0, 2, 1, 1), dc=(0, 6, 0, 0, 0)))
    g = _input(rows, stores={"A": True, "B": True, "C": True, "D": False})
    n = eligibility.candidates(g).set_index("store_id").reason
    assert n["A"] == "in_dc"
    assert n["B"] == "open_order"
    assert n["C"] == "in_dc"        # one in the DC, one on order: the DC first
    assert n["D"] == "store"        # if the store is excluded, whatever the DC holds


def test_reason_labels_from_the_fixed_set():
    rows = (_pair("A", "O1", (1, 0, 2, 1, 1), dc=(0, 6, 0, 0, 0))
            + _pair("B", "O2", (1, 0, 2, 0, 1), on_order=(0, 5, 0, 5, 0))
            + _pair("C", "O3", (1, 0, 2, 1, 1))
            + _pair("D", "O4", (1, 0, 2, 1, 1)))
    g = _input(rows, stores={"A": True, "B": True, "C": True, "D": False})
    a = eligibility.candidates(g)
    assert set(a.reason) == set(eligibility.REASONS)


def test_store_with_closure_decided_left_out():
    # M2 has a closure decided (eligible=False): not a candidate even with no DC stock and no order, reason store
    g = _input(_pair("M1", "O1", (1, 0, 2, 1, 1)) + _pair("M2", "O1", (1, 0, 2, 1, 1)),
               stores={"M1": True, "M2": False})
    a = eligibility.candidates(g).set_index("store_id")
    assert bool(a.loc["M1", "eligible"]) is True
    assert bool(a.loc["M2", "eligible"]) is False and a.loc["M2", "reason"] == "store"


def test_store_with_closure_decided_from_source_toy(con):
    # in the toy world S5's closure is decided before the decision (it has single-size broken stock)
    g = source.decision_input(con, "AW24")
    a = eligibility.candidates(g).set_index("store_id")
    assert a.loc["S5", "reason"] == "store" and bool(a.loc["S5", "eligible"]) is False
    assert "S3" not in a.index          # Outlet is out of scope


def test_pair_whose_store_is_not_in_the_table_not_eligible():
    g = _input(_pair("M1", "O1", (1, 0, 2, 1, 1)), stores={"M9": True})
    assert eligibility.candidates(g).iloc[0].reason == "store"


def test_need_broken_size_at_least_one():
    g = _input(_pair("M1", "O1", (1, 0, 2, 1, 1)))
    assert eligibility.need(g, "M1", "O1") == {2: 2}   # the second size: ratio 2 - stock 0


def test_need_below_ratio_but_size_in_dc_left_out():
    # ratio 1-2-2-1-1, stock 0-1-2-1-1: the first size is broken (need 1), the second is 1 < 2 but has DC stock
    # (R18 second sentence): left to replenishment, not in the need
    g = _input(_pair("M1", "O1", (0, 1, 2, 1, 1), dc=(0, 8, 0, 0, 0)))
    assert eligibility.need(g, "M1", "O1") == {1: 1}
    # the same size is left out with an open order too
    g = _input(_pair("M1", "O1", (0, 1, 2, 1, 1), on_order=(0, 4, 0, 0, 0)))
    assert eligibility.need(g, "M1", "O1") == {1: 1}
    # with neither, a size below its ratio is a need too
    g = _input(_pair("M1", "O1", (0, 1, 2, 1, 1)))
    assert eligibility.need(g, "M1", "O1") == {1: 1, 2: 1}


def test_need_broken_size_in_dc_dropped():
    # a broken size with DC stock (even if the pair is not a candidate) is not in the need; `need` is meaningful
    # for a pair that is not a candidate too
    g = _input(_pair("M1", "O1", (0, 0, 2, 1, 1), dc=(5, 0, 0, 0, 0)))
    assert eligibility.need(g, "M1", "O1") == {2: 2}


def test_need_order_and_full_pair_empty():
    g = _input(_pair("M1", "O1", (1, 2, 2, 1, 1)) + _pair("M2", "O1", (0, 0, 0, 0, 0)))
    assert eligibility.need(g, "M1", "O1") == {}
    assert eligibility.need(g, "M2", "O1") == {1: 1, 2: 2, 3: 2, 4: 1, 5: 1}
    assert list(eligibility.need(g, "M2", "O1")) == [1, 2, 3, 4, 5]
    assert eligibility.need(g, "NONE", "O1") == {}


def test_dc_stock_at_sku_level_read_from_another_store():
    # M1 has no row for the second size; its DC stock is read from another store's row (SKU level, repeated)
    m1 = [r for r in _pair("M1", "O1", (1, 0, 2, 1, 1)) if r[2] != 2]
    m2 = _pair("M2", "O1", (1, 2, 2, 1, 1), dc=(0, 6, 0, 0, 0))
    g = _input(m1 + m2)
    assert eligibility.candidates(g).set_index("store_id").loc["M1", "reason"] == "in_dc"
    assert eligibility.need(g, "M1", "O1") == {}


def test_need_table_same_as_need():
    # for every (store, option) pair the table and a single `need` give the same result; only need > 0 in the table
    rows = (_pair("M1", "O1", (1, 0, 2, 1, 1)) + _pair("M2", "O1", (1, 2, 2, 1, 1))
            + _pair("M3", "O1", (0, 1, 2, 1, 1), dc=(0, 8, 0, 0, 0))
            + _pair("M4", "O1", (0, 0, 0, 0, 0))
            + _pair("M1", "O2", (0, 0, 2, 0, 1), dc=(5, 0, 0, 0, 0), on_order=(0, 0, 0, 3, 0))
            + _pair("M2", "O2", (1, 1, 1, 1, 1)))
    # M3's fifth-size row is missing: that size counts as stock 0
    rows = [r for r in rows if not (r[0] == "M3" and r[2] == 5)]
    g = _input(rows)
    t = eligibility.need_table(g)
    assert list(t.columns) == ["store_id", "option_id", "size_order", "need"]
    assert (t.need > 0).all()
    pairs = g.cells[["store_id", "option_id"]].drop_duplicates()
    for m, o in pairs.itertuples(index=False):
        expected = eligibility.need(g, m, o)
        sub = t[(t.store_id == m) & (t.option_id == o)].sort_values("size_order")
        assert dict(zip(sub.size_order, sub.need)) == expected, (m, o)
    assert len(t) == sum(len(eligibility.need(g, m, o)) for m, o in pairs.itertuples(index=False))


def test_need_table_empty_input():
    g = _input(_pair("M1", "O1", (1, 2, 2, 1, 1)))
    t = eligibility.need_table(g)
    assert t.empty and list(t.columns) == ["store_id", "option_id", "size_order", "need"]


def test_decision_module_import_lock():
    tree = ast.parse(Path(eligibility.__file__).read_text(encoding="utf-8"))
    taken = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            taken |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            taken.add(n.module or "")
            taken |= {f"{n.module}.{a.name}" for a in n.names}
    forbidden = ("perakende_veri", "initial_allocation", "broken_sizes.referee", "broken_sizes.simulation",
                 "broken_sizes.metrics", "broken_sizes.game")
    assert not [a for a in taken if any(a == y or a.startswith(y + ".") for y in forbidden)]


@pytest.mark.data
@pytest.mark.parametrize("season, broken, eligible", [("AW24", 1873, 819), ("SS25", 1985, 651)])
def test_eligible_candidate_count(data_con, season, broken, eligible):
    a = eligibility.candidates(source.decision_input(data_con, season))
    assert len(a) == broken
    assert int(a.eligible.sum()) == eligible, a.reason.value_counts().to_dict()
