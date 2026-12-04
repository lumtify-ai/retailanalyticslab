"""cause_tree.assign_causes: the cause tree of lost cell-days (spec §4.6)."""

import numpy as np
import pandas as pd
import pytest
from conftest import add, toy_connect, toy_tables

from retail_analytics import cause_tree, features, stock

T = pd.Timestamp

# ------------------------------------------------------------------ scenarios
# The base scenario is NOT touched (R2); new SKUs / stores are added. New SKUs need no
# `product` row: the tree looks only at shipments, dc_stock and purchase orders.
# S001 transit 1 day (base), S008 2 days (added below).
#
# A loss on Wednesday 2025-01-15, transit 1: x = 01-14 (Tuesday) -> opportunity Monday 01-13.

DAYS = pd.date_range("2025-01-06", "2025-01-27", freq="D")


def _dc(t, product: str, days: dict[str, int], default: int = 0) -> None:
    """dc_stock: 01-06 ... 01-27 daily; `days` gives the units of particular days."""
    add(t, "dc_stock", [(g, product, days.get(g.strftime("%Y-%m-%d"), default)) for g in DAYS])


def _order(t, oid: str, product: str, planned: str, actual, units: int = 50) -> None:
    add(t, "purchase_order", [(oid, "repeat", product.rsplit("-", 1)[0], product, "SUP01",
                               "2025-01-02", planned, actual, units)])


@pytest.fixture
def ct_con():
    t = toy_tables()
    # S008: transit 2 days (the most frequent value)
    add(t, "shipment", [("2024-12-30", "2025-01-01", "DC", "S008", "CT-PLN", 5,
                         "initial_allocation", "PK01")])

    # story: the DC is empty, the order planned for 01-08 arrived 01-14 (the night
    # after the opportunity)
    _dc(t, "CT-SUP", {"2025-01-15": 50, "2025-01-16": 50, "2025-01-17": 50}, 0)
    _order(t, "PO1", "CT-SUP", "2025-01-08", "2025-01-14")
    # goods in the DC
    _dc(t, "CT-ALL", {}, 20)
    # the DC empty on the opportunity morning, but a supplier delivery came in that day
    # (engine: delivery first)
    _dc(t, "CT-SAME", {}, 0)
    _order(t, "PO2", "CT-SAME", "2025-01-06", "2025-01-13", 30)
    # nothing at all
    _dc(t, "CT-PLN", {}, 0)
    # actual delivery empty (after the window)
    _dc(t, "CT-NULL", {}, 0)
    _order(t, "PO3", "CT-NULL", "2025-01-10", None)
    # planned delivery after the opportunity
    _dc(t, "CT-LATER", {}, 0)
    _order(t, "PO4", "CT-LATER", "2025-01-14", "2025-01-16", 5)
    # the order came before the opportunity (the DC is empty all the same)
    _dc(t, "CT-EARLIER", {}, 0)
    _order(t, "PO5", "CT-EARLIER", "2025-01-03", "2025-01-10")
    # logistics: goods in the DC but the shipment arrives late (transit 1: expected 01-11)
    _dc(t, "CT-LOG", {}, 20)
    add(t, "shipment", [("2025-01-10", "2025-01-14", "DC", "S001", "CT-LOG", 4,
                         "replenishment", None)])
    # a dirty one-sided transfer: no arrival -> not logistics
    _dc(t, "CT-MAN", {}, 0)
    add(t, "shipment", [("2025-01-10", None, "S002", "S001", "CT-MAN", 2,
                         "manual_transfer", None)])
    # the route S002 -> S001 always takes 3 days (3 shipments); the CT-R5 shipment once
    # takes 5 days. The expected time of a store-to-store route is that route's most
    # frequent value (R19), not the DC transit time
    for u in ("CT-R3", "CT-R3B", "CT-R3C", "CT-R5"):
        _dc(t, u, {}, 20)
    add(t, "shipment", [
        ("2025-01-08", "2025-01-11", "S002", "S001", "CT-R3", 1, "manual_transfer", None),
        ("2025-01-08", "2025-01-11", "S002", "S001", "CT-R3B", 1, "manual_transfer", None),
        ("2025-01-08", "2025-01-11", "S002", "S001", "CT-R3C", 1, "manual_transfer", None),
        ("2025-01-08", "2025-01-13", "S002", "S001", "CT-R5", 1, "manual_transfer", None)])
    # online
    _dc(t, "CT-ONL", {}, 20)
    _dc(t, "CT-ONLS", {}, 0)
    _order(t, "PO6", "CT-ONLS", "2025-01-10", "2025-01-16")
    con = toy_connect(t)
    yield con
    con.close()


def rows(*entries, index=None, categorical=True) -> pd.DataFrame:
    """A lost-sales table from (date, store, product) tuples, with the schema's columns."""
    n = len(entries)
    df = pd.DataFrame({
        "date": pd.to_datetime([g[0] for g in entries]).astype("datetime64[ns]"),
        "store_id": pd.Series([g[1] for g in entries], dtype=object),
        "product_id": pd.Series([g[2] for g in entries], dtype=object),
        "option_id": pd.Series([g[2].rsplit("-", 1)[0] for g in entries], dtype=object),
        "stock_before_sales": np.zeros(n, dtype="int32"),
        "gross_sales": np.zeros(n, dtype="int32"),
        "net_sales": np.zeros(n, dtype="int32"),
        "day_state": pd.Categorical(["out_of_stock"] * n, categories=stock.STATES),
        "estimated_demand": np.ones(n),
        "lost_sales": np.ones(n),
        "lost_sales_plain": np.ones(n),
        "sales": np.zeros(n, dtype="int32"),
    })
    if categorical:
        df["store_id"] = df["store_id"].astype("category")
        df["product_id"] = df["product_id"].astype("category")
    if index is not None:
        df.index = index
    return df


def cause_of(con, d, m, u) -> str:
    return str(cause_tree.assign_causes(rows((d, m, u)), con).cause.iloc[0])


# ------------------------------------------------------------------ branches

def test_branches_constant():
    assert cause_tree.BRANCHES == ("logistics", "store", "allocation", "supply", "planning",
                                   "unknown")


def test_goods_that_came_in_the_night_before_are_not_allocation(ct_con):
    # S001 transit 1; loss 2025-01-15 (Wednesday) -> opportunity Monday 2025-01-13;
    # the DC empty at the opportunity; order planned 01-08, delivered 01-14 (the night before)
    result = cause_tree.assign_causes(rows(("2025-01-15", "S001", "CT-SUP")), ct_con)
    assert result.cause.iloc[0] == "supply"
    assert result.opportunity.iloc[0] == T("2025-01-13")


def test_allocation_goods_in_the_dc_at_the_opportunity(ct_con):
    assert cause_of(ct_con, "2025-01-15", "S001", "CT-ALL") == "allocation"


def test_same_day_supplier_delivery_is_allocation(ct_con):
    # dc_stock's morning snapshot is 0, but the delivery enters on 01-13 BEFORE replenishment
    assert cause_of(ct_con, "2025-01-15", "S001", "CT-SAME") == "allocation"


def test_supply_delivery_empty(ct_con):
    assert cause_of(ct_con, "2025-01-15", "S001", "CT-NULL") == "supply"


def test_planning_no_order_at_all(ct_con):
    assert cause_of(ct_con, "2025-01-15", "S001", "CT-PLN") == "planning"


def test_planning_order_planned_after_the_opportunity(ct_con):
    assert cause_of(ct_con, "2025-01-15", "S001", "CT-LATER") == "planning"


def test_planning_order_arrived_before_the_opportunity(ct_con):
    assert cause_of(ct_con, "2025-01-15", "S001", "CT-EARLIER") == "planning"


def test_logistics_late_shipment(ct_con):
    # expected arrival 01-10 + 1 = 01-11, actual arrival 01-14: 01-11 <= d < 01-14
    for d in ("2025-01-11", "2025-01-12", "2025-01-13"):
        assert cause_of(ct_con, d, "S001", "CT-LOG") == "logistics", d
    # outside the span: the shipment not yet expected / arrived / another store
    assert cause_of(ct_con, "2025-01-10", "S001", "CT-LOG") == "allocation"
    assert cause_of(ct_con, "2025-01-14", "S001", "CT-LOG") == "allocation"
    assert cause_of(ct_con, "2025-01-12", "S002", "CT-LOG") == "allocation"


def test_logistics_comes_before_allocation_and_supply(ct_con):
    # CT-LOG has goods in the DC (it would be allocation); logistics holds first
    assert cause_of(ct_con, "2025-01-13", "S001", "CT-LOG") == "logistics"


def test_store_to_store_route_on_its_usual_time_is_not_logistics(ct_con):
    # the S002 -> S001 route always takes 3 days: against the DC transit (1) it would look "late"
    for d in ("2025-01-08", "2025-01-09", "2025-01-10", "2025-01-11", "2025-01-12"):
        assert cause_of(ct_con, d, "S001", "CT-R3") == "allocation", d


def test_store_to_store_route_late_once_is_logistics(ct_con):
    # the same route once took 5 days (most frequent 3): 01-08 + 3 = 01-11 <= d < 01-13
    for d in ("2025-01-11", "2025-01-12"):
        assert cause_of(ct_con, d, "S001", "CT-R5") == "logistics", d
    for d in ("2025-01-08", "2025-01-10", "2025-01-13"):
        assert cause_of(ct_con, d, "S001", "CT-R5") == "allocation", d


def test_one_sided_transfer_is_not_logistics(ct_con):
    # arrival_date empty: a data error, not counted as a late shipment
    assert cause_of(ct_con, "2025-01-12", "S001", "CT-MAN") == "planning"


def test_store_branch_never_fills(ct_con):
    g = rows(*[(d, m, u) for d in ("2025-01-12", "2025-01-13", "2025-01-15")
               for m in ("S001", "S002", "S008", "ONL")
               for u in ("CT-SUP", "CT-ALL", "CT-PLN", "CT-LOG", "CT-MAN")])
    assert "store" not in set(cause_tree.assign_causes(g, ct_con).cause.astype(str))


def test_unknown_at_the_start_of_the_window(ct_con):
    # store: opportunity before 2023-01-01
    #   Sunday 2023-01-01 -> x = 2022-12-31 -> opportunity 2022-12-26
    #   Monday 2023-01-02 (transit 1: x = 01-01 Sunday) -> opportunity 2022-12-26
    #   Tuesday 2023-01-03 -> x = 01-02 Monday -> opportunity 2023-01-02 (known)
    g = rows(("2023-01-01", "S001", "CT-ALL"), ("2023-01-02", "S001", "CT-ALL"),
             ("2023-01-03", "S001", "CT-ALL"), ("2023-01-01", "ONL", "CT-ALL"))
    s = cause_tree.assign_causes(g, ct_con)
    assert list(s.cause.astype(str)) == ["unknown", "unknown", "planning", "planning"]
    assert list(s.opportunity) == [T("2022-12-26"), T("2022-12-26"), T("2023-01-02"),
                                   T("2023-01-01")]


def test_logistics_comes_before_unknown():
    t = toy_tables()
    add(t, "shipment", [("2022-12-29", "2023-01-03", "DC", "S001", "CT-X", 3,
                         "replenishment", None)])
    con = toy_connect(t)
    # expected arrival 2022-12-30, actual 2023-01-03; d = 2023-01-01, opportunity 2022-12-26
    assert cause_of(con, "2023-01-01", "S001", "CT-X") == "logistics"
    con.close()


# ------------------------------------------------------------------ opportunity

def test_opportunity_last_monday_and_store_transit(ct_con):
    # S001 transit 1: x = d - 1. S008 transit 2: x = d - 2.
    expected = [
        ("2025-01-13", "S001", "2025-01-06"),  # Mon: x = Sunday -> the previous Monday
        ("2025-01-14", "S001", "2025-01-13"),  # Tue: x = Monday
        ("2025-01-15", "S001", "2025-01-13"),
        ("2025-01-19", "S001", "2025-01-13"),  # Sunday
        ("2025-01-20", "S001", "2025-01-13"),  # Mon: x = Sunday
        ("2025-01-14", "S008", "2025-01-06"),  # transit 2: x = Sunday
        ("2025-01-15", "S008", "2025-01-13"),  # transit 2: x = Monday
        ("2025-01-15", "ONL", "2025-01-15"),   # online: opportunity = d
    ]
    s = cause_tree.assign_causes(rows(*[(d, m, "CT-PLN") for d, m, _ in expected]), ct_con)
    assert list(s.opportunity) == [T(f) for _, _, f in expected]


def test_online_has_no_allocation_branch(ct_con):
    # the DC is full: allocation in a store, not online
    assert cause_of(ct_con, "2025-01-15", "S001", "CT-ALL") == "allocation"
    s = cause_tree.assign_causes(rows(("2025-01-15", "ONL", "CT-ALL")), ct_con)
    assert s.cause.iloc[0] == "planning"
    assert s.opportunity.iloc[0] == T("2025-01-15")


def test_online_supply_opportunity_same_day(ct_con):
    # planned 01-10 <= d = 01-15, actual 01-16 > d
    assert cause_of(ct_con, "2025-01-15", "ONL", "CT-ONLS") == "supply"
    # online, planned = d is supply too (PO4: planned 01-14, actual 01-16)
    assert cause_of(ct_con, "2025-01-14", "ONL", "CT-LATER") == "supply"
    # d = the actual delivery day: no delay any more
    assert cause_of(ct_con, "2025-01-16", "ONL", "CT-ONLS") == "planning"


# ------------------------------------------------------------------ contract

def test_output_contract(ct_con):
    g = rows(("2025-01-15", "S001", "CT-ALL"), ("2025-01-15", "S001", "CT-PLN"),
             ("2025-01-15", "S001", "CT-SUP"), ("2025-01-12", "S001", "CT-LOG"),
             index=pd.Index([40, 7, 22, 3]))
    copy = g.copy()
    s = cause_tree.assign_causes(g, ct_con)
    pd.testing.assert_frame_equal(g, copy)                  # the input does not change
    assert list(s.index) == [40, 7, 22, 3]                  # order and index kept
    assert list(s.columns) == list(g.columns) + ["cause", "opportunity"]
    for c in g.columns:
        pd.testing.assert_series_equal(s[c], g[c])
    assert isinstance(s.cause.dtype, pd.CategoricalDtype)
    assert list(s.cause.cat.categories) == list(cause_tree.BRANCHES)
    assert s.opportunity.dtype == np.dtype("datetime64[ns]")
    assert list(s.cause.astype(str)) == ["allocation", "planning", "supply", "logistics"]


def test_plain_text_ids_same_result(ct_con):
    entries = [("2025-01-15", "S001", "CT-ALL"), ("2025-01-15", "ONL", "CT-ONLS"),
               ("2025-01-15", "S001", "CT-SUP")]
    a = cause_tree.assign_causes(rows(*entries, categorical=True), ct_con)
    b = cause_tree.assign_causes(rows(*entries, categorical=False), ct_con)
    assert list(a.cause.astype(str)) == list(b.cause.astype(str))
    assert list(a.opportunity) == list(b.opportunity)


def test_empty_input(ct_con):
    s = cause_tree.assign_causes(rows(), ct_con)
    assert len(s) == 0
    assert list(s.cause.cat.categories) == list(cause_tree.BRANCHES)
    assert s.opportunity.dtype == np.dtype("datetime64[ns]")


def test_unknown_store_transit_uses_the_median(ct_con):
    # S099 never received a DC shipment; the upper median 1 of the known transits (1, 1, 2)
    assert "S099" not in features.transit_days(ct_con)
    s = cause_tree.assign_causes(rows(("2025-01-14", "S099", "CT-PLN")), ct_con)
    assert s.opportunity.iloc[0] == T("2025-01-13")


# ------------------------------------------------- random rows against a slow reference

def _reference(con, d, m, u) -> tuple[str, pd.Timestamp | None]:
    """Spec §4.6 row by row, in plain Python."""
    transit = features.transit_days(con)
    median = sorted(transit.values())[len(transit) // 2]
    shipments = con.execute("select date, arrival_date, source from shipment "
                            "where destination = ? and product_id = ?", [m, u]).fetchall()
    y = transit.get(m, median)
    if m != "ONL":
        for sent, arrival, src in shipments:
            if arrival is None:
                continue
            times = con.execute(
                "select date_diff('day', date::date, arrival_date::date) g from shipment "
                "where source = ? and destination = ? and arrival_date is not null "
                "group by g order by count(*) desc, g", [src, m]).fetchone()
            expected = times[0] if times else y
            if sent + pd.Timedelta(days=expected) <= d < arrival:
                return "logistics", None
    x = d if m == "ONL" else d - pd.Timedelta(days=y)
    f = x if m == "ONL" else x - pd.Timedelta(days=x.weekday())
    if f < T("2023-01-01"):
        return "unknown", f
    if m != "ONL":
        dc = con.execute("select coalesce(sum(units), 0) from dc_stock where product_id = ? "
                         "and date = ?", [u, f]).fetchone()[0]
        came = con.execute("select coalesce(sum(units), 0) from purchase_order "
                           "where product_id = ? and actual_delivery = ?", [u, f]).fetchone()[0]
        if dc + came > 0:
            return "allocation", f
    n = con.execute("select count(*) from purchase_order where product_id = ? "
                    "and planned_delivery <= ? "
                    "and (actual_delivery is null or actual_delivery > ?)",
                    [u, f, f]).fetchone()[0]
    return ("supply" if n else "planning"), f


def test_random_rows_equal_the_reference(ct_con):
    rng = np.random.default_rng(7)
    stores = ["S001", "S002", "S008", "ONL"]
    products = ["CT-SUP", "CT-ALL", "CT-SAME", "CT-PLN", "CT-NULL", "CT-LATER", "CT-EARLIER",
                "CT-LOG", "CT-MAN", "CT-ONL", "CT-ONLS", "CT-R3", "CT-R5"]
    days = list(pd.date_range("2025-01-06", "2025-01-26")) + [T("2023-01-01"), T("2023-01-03")]
    entries = [(days[rng.integers(len(days))], stores[rng.integers(4)],
                products[rng.integers(len(products))]) for _ in range(600)]
    s = cause_tree.assign_causes(rows(*entries), ct_con)
    for (d, m, u), k, f in zip(entries, s.cause.astype(str), s.opportunity):
        kk, ff = _reference(ct_con, d, m, u)
        assert k == kk, (d, m, u)
        if kk != "logistics":
            assert f == ff, (d, m, u)


# ------------------------------------------------------------------ real data

@pytest.mark.data
def test_real_v4_one_day_distribution(v4_con):
    day = pd.Timestamp("2025-03-05").date()
    g = stock.daily_store(v4_con, day, day)
    g = g[g["day_state"] != "in_stock"].head(50_000).copy()
    g["estimated_demand"] = 1.0
    g["lost_sales"] = 1.0
    g["lost_sales_plain"] = 1.0
    g["sales"] = g["gross_sales"]
    s = cause_tree.assign_causes(g, v4_con)
    dist = s.cause.value_counts()
    assert dist.get("store", 0) == 0 and dist.get("logistics", 0) == 0
    assert dist.sum() == len(g)
    assert (s.opportunity <= s.date).all()
