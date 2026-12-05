"""`initial_allocation.learning`: first arrivals, early demand corrected for censoring, the
learning table.

The early-demand tests use synthetic `[day, C]` matrices (the toy world's cell axis, day 0 =
2025-02-03); the learning-table tests use a long toy world that carries two past seasons
(`history_world`, `history_tables`; the flows are a stock chain built by hand, the Monday
snapshots come from it). The tests marked `data` read the published v4 file."""

import numpy as np
import pandas as pd
import pytest
from conftest import toy_tables, toy_world

from initial_allocation import constants, learning, source

S1, S2, S3, S4, SO, ONL = range(6)          # toy store indexes
GA, GB, A, B, C, X = range(6)               # toy option indexes
SKU = {GA: 0, GB: 5, A: 10, B: 15, C: 20, X: 25}   # the option's first SKU
DAY0 = pd.Timestamp("2025-02-03")           # day 0 of the toy world


def _d(date: str) -> int:
    return (pd.Timestamp(date) - DAY0).days


def _cell(w, m: int, sku: int) -> int:
    c = np.flatnonzero((np.asarray(w.cell_store) == m) & (np.asarray(w.cell_sku) == sku))
    assert len(c) == 1
    return int(c[0])


class _Matrix:
    """Builder of synthetic sales / in-stock matrices."""

    def __init__(self, w, days: int = 130):
        self.w = w
        C = len(w.cell_store)
        self.sales = np.zeros((days, C), dtype=np.int16)
        self.in_stock = np.zeros((days, C), dtype=bool)

    def put(self, m: int, sku: int, days, sales=0, in_stock=True):
        c = _cell(self.w, m, sku)
        g = np.asarray(list(days))
        self.sales[g, c] = sales
        self.in_stock[g, c] = in_stock
        return self


def _row(df: pd.DataFrame, o: int, m: int) -> pd.Series:
    s = df[(df["option"] == o) & (df["store"] == m)]
    assert len(s) == 1, (o, m)
    return s.iloc[0]


# ---------------------------------------------------------------- first arrivals


def test_first_arrivals_from_initial_allocation(world, tables):
    v = learning.first_arrivals(tables, world)
    # conftest: A-1's initial allocation to S1 and S2 on d0 (world day 7); replenishment does not count
    assert v == {(S1, A): 7, (S2, A): 7}
    assert all(isinstance(k, int) and isinstance(g, int) for (k, _), g in v.items())


def test_first_arrivals_earliest_per_option(world, tables):
    t = {**tables}
    s = t["shipment"]
    extra = s[s["type"] == "initial_allocation"].iloc[[0]].copy()     # S1, A-1
    extra["product_id"] = "OPT-A-3"
    extra["arrival_date"] = pd.Timestamp("2025-02-08")
    late = extra.copy()
    late["product_id"], late["arrival_date"] = "OPT-A-4", pd.Timestamp("2025-02-20")
    t["shipment"] = pd.concat([s, extra, late], ignore_index=True)
    v = learning.first_arrivals(t, world)
    assert v[(S1, A)] == 5 and v[(S2, A)] == 7


# ---------------------------------------------------------------- early demand


def test_early_demand_censoring(world):
    h = source.build_map(world)
    x0, a0 = _d("2025-04-21"), _d("2025-02-10")     # the launches of X (wave 3) and A (wave 1)
    mt = _Matrix(world)
    mt.put(S1, SKU[X], range(x0, x0 + 3), sales=2)          # 6 sales in 3 in-stock days
    mt.put(S2, SKU[X], range(x0, x0 + 2), sales=1)          # 2 in-stock days: as it is
    mt.put(S3, SKU[A], range(a0, a0 + 42), sales=0)
    mt.put(S3, SKU[A], range(a0, a0 + 21), sales=1)         # size 1: 42 in-stock days, 21 sales
    mt.put(S3, SKU[A] + 1, range(a0, a0 + 21), sales=2)     # size 2: 21 in-stock days, 42 sales
    mt.put(S3, SKU[A] + 2, [a0 + 5], sales=1)               # size 3: 1 in-stock day
    mt.put(S3, SKU[A] + 4, range(a0, a0 + 42), sales=0)     # size 5: in stock, no sales
    mt.put(S3, SKU[A], [a0 + 42, a0 + 43], sales=9)         # after the window: not counted
    mt.put(S3, SKU[A], [a0 - 1], sales=9, in_stock=False)   # before the window: not counted
    arrival = {(S1, X): x0, (S2, X): x0, (S3, A): a0}
    t = learning.early_demand(mt.sales, mt.in_stock, h, world, np.array([A, X]), arrival)

    assert list(t.columns) == list(learning.EARLY_COLUMNS)
    r = _row(t, X, S1)
    assert (r["sales"], r["in_stock_days"], r["demand"]) == (6, 3, pytest.approx(84.0))   # 6 / 3 × 42
    r = _row(t, X, S2)
    assert (r["sales"], r["in_stock_days"], r["demand"]) == (2, 2, pytest.approx(2.0))
    # option = the sum of the SKUs: 21 + 42/21×42 + 1 + 0 (size 4 out of stock, left out)
    r = _row(t, A, S3)
    assert (r["sales"], r["in_stock_days"]) == (21 + 42 + 1, 42)
    assert r["demand"] == pytest.approx(21 + 84 + 1 + 0)
    assert t[["option", "store"]].values.tolist() == [[A, S3], [X, S1], [X, S2]]   # sorted
    assert t["option"].dtype == t["store"].dtype == t["sales"].dtype == t["in_stock_days"].dtype == np.int64
    assert t["demand"].dtype == np.float64


def test_early_demand_cut_at_cutoff(world):
    h = source.build_map(world)
    cutoff = _d("2025-06-01")                   # SS25: markdown 2025-06-30 - 29
    assert cutoff == (source.early_cutoff(world, "SS25") - DAY0).days
    late = _d("2025-05-12")                     # a late arrival: a window of 21 days, not 42
    b0 = _d("2025-03-17")
    mt = _Matrix(world)
    mt.put(S4, SKU[A], range(late, 130), sales=1)               # still selling after the cutoff
    mt.put(S1, SKU[B], range(b0, b0 + 50), sales=1)             # a window not cut: 42 days
    mt.put(S2, SKU[X], range(_d("2025-04-21"), 130), sales=1)   # wave 3: exactly 42 days at the limit
    arrival = {(S4, A): late, (S1, B): b0, (S2, X): _d("2025-04-21"), (S3, A): cutoff + 1}
    t = learning.early_demand(mt.sales, mt.in_stock, h, world, np.array([A, B, X]), arrival)
    r = _row(t, A, S4)
    assert (r["sales"], r["in_stock_days"], r["demand"]) == (cutoff + 1 - late, 21, pytest.approx(21.0))
    r = _row(t, B, S1)
    assert (r["sales"], r["in_stock_days"], r["demand"]) == (42, 42, pytest.approx(42.0))
    r = _row(t, X, S2)
    assert (r["sales"], r["in_stock_days"]) == (42, 42)
    # arriving after the cutoff: no window, the cell is left out
    r = _row(t, A, S3)
    assert r["in_stock_days"] == 0 and r["sales"] == 0 and np.isnan(r["demand"])


def test_early_demand_matrix_must_cover_the_window(world):
    h = source.build_map(world)
    mt = _Matrix(world, days=100)               # the window [98, 119) runs out of the matrix
    with pytest.raises(ValueError, match="cover"):
        learning.early_demand(mt.sales, mt.in_stock, h, world, np.array([A]), {(S4, A): 98})


def test_early_demand_out_of_stock_cell_left_out(world):
    h = source.build_map(world)
    a0 = _d("2025-02-10")
    mt = _Matrix(world)
    mt.put(S1, SKU[A], range(a0, a0 + 42), sales=1)
    mt.put(S1, SKU[A] + 1, [a0 + 3, a0 + 4], sales=5, in_stock=False)   # sales on an out-of-stock day
    mt.put(S2, SKU[A], [a0 + 10], sales=3, in_stock=False)              # no size in stock
    mt.put(SO, SKU[C], range(a0, a0 + 42), sales=1)                     # an Outlet-type store
    mt.put(ONL, SKU[A], range(a0, a0 + 42), sales=1)                    # online
    arrival = {(S1, A): a0, (S2, A): a0, (SO, C): a0, (ONL, A): a0, (S3, GA): a0}
    t = learning.early_demand(mt.sales, mt.in_stock, h, world, np.array([A, C]), arrival)
    # an out-of-stock size does not enter the sum; its sales show in `sales`
    r = _row(t, A, S1)
    assert (r["sales"], r["in_stock_days"], r["demand"]) == (42 + 10, 42, pytest.approx(42.0))
    # every size out of stock: the row is there, in_stock_days 0, no demand
    r = _row(t, A, S2)
    assert (r["sales"], r["in_stock_days"]) == (3, 0) and np.isnan(r["demand"])
    # a non-physical store, an option not asked for, a store without an arrival are not in the table
    assert t[["option", "store"]].values.tolist() == [[A, S1], [A, S2]]


def test_early_demand_empty(world):
    h = source.build_map(world)
    mt = _Matrix(world)
    t = learning.early_demand(mt.sales, mt.in_stock, h, world, np.array([], dtype=np.int64), {})
    assert list(t.columns) == list(learning.EARLY_COLUMNS) and len(t) == 0


# ---------------------------------------------------------------- long toy world

HISTORY_START = pd.Timestamp("2023-01-02")    # a Monday; world day 0
HISTORY_END = pd.Timestamp("2025-03-09")      # a Sunday
_PACK = np.array([1, 2, 2, 1, 1])
# option -> (launch, end of flow, store -> (pack multiple, daily option rate))
_HISTORY = {
    GA: ("2023-02-13", "2023-11-12", {S1: (4, 3.0), S2: (2, 1.0), S3: (1, 2.0), S4: (3, 1.5)}),
    GB: ("2024-03-18", HISTORY_END, {S1: (2, 1.0), S2: (3, 2.5), S3: (2, 0.5), S4: (1, 1.0)}),
}
_SIZE_SHARE = _PACK / _PACK.sum()


def history_world():
    w = toy_world()
    date = pd.date_range(HISTORY_START, HISTORY_END, freq="D")
    w.calendar = pd.DataFrame({"date": date, "is_monday": date.weekday == 0})
    w.n_days = len(date)
    aw22 = pd.DataFrame([("AW22", d, pd.Timestamp(l), pd.Timestamp("2023-01-02"), pd.Timestamp("2023-02-27"))
                         for d, l in ((1, "2022-08-22"), (2, "2022-09-26"), (3, "2022-10-31"))],
                        columns=w.seasons.columns)
    w.seasons = pd.concat([aw22, w.seasons], ignore_index=True)
    return w


def _chain(arrival: dict[pd.Timestamp, int], rate: float, start: pd.Timestamp, end: pd.Timestamp,
           rng) -> tuple[list, list]:
    """A cell's daily flow: (sales rows [(day, units)], snapshots [(Monday, units,
    in_stock_days)]). Opening = the previous day's close + arrival; sales = min(demand, opening)."""
    sales, snap, last, open_ = [], [], 0, []
    for g in pd.date_range(start, end, freq="D"):
        if g.weekday() == 0:
            snap.append((g, last, sum(open_[-7:])))
        opening = last + arrival.get(g, 0)
        units = min(int(rng.poisson(rate)), opening)
        if units:
            sales.append((g, units))
        last = opening - units
        open_.append(opening > 0)
    after = end + pd.Timedelta(days=1)                      # the closing snapshot of the last week
    snap.append((after, last, sum(open_[-7:])))
    return sales, snap


def history_tables() -> dict[str, pd.DataFrame]:
    """The flow of two past seasons (GA SS23, GB SS24) in the four physical stores + conftest's
    SS25 A-1 flow. S4 never gets GA's 5th size; S1 gets a replenishment of GA's 3rd size 10
    days after launch. GB's flow goes on after the SS25 decision day."""
    t = toy_tables()
    rng = np.random.default_rng(20261019)
    store = ["S1", "S2", "S3", "S4", "SO", "ONL"]
    sales, stock, ship = [], [], []
    for o, (launch, end, stores) in _HISTORY.items():
        l, end = pd.Timestamp(launch), pd.Timestamp(end)
        oid = toy_world().options["option_id"].iloc[o]
        for m, (mult, rate) in stores.items():
            for b in range(5):
                if o == GA and m == S4 and b == 4:
                    continue
                p = f"{oid}-{b + 1}"
                arrival = {l: int(_PACK[b] * mult)}
                ship.append((l - pd.Timedelta(days=2), l, "DC", store[m], p, arrival[l], "initial_allocation", "PK"))
                if o == GA and m == S1 and b == 2:
                    r = l + pd.Timedelta(days=10)
                    arrival[r] = 6
                    ship.append((r - pd.Timedelta(days=1), r, "DC", store[m], p, 6, "replenishment", None))
                s, f = _chain(arrival, rate * _SIZE_SHARE[b], l - pd.Timedelta(days=l.weekday()), end, rng)
                sales += [(g, store[m], p, a, 100.0 * a, 0.0, None) for g, a in s]
                stock += [(g, store[m], p, a, sg) for g, a, sg in f]
    new = {"sales": sales, "stock": stock, "shipment": ship}
    for name, rows in new.items():
        extra = pd.DataFrame(rows, columns=t[name].columns).astype(t[name].dtypes.to_dict())
        t[name] = pd.concat([extra, t[name]], ignore_index=True)
    return t


@pytest.fixture(scope="module")
def history():
    return history_world(), history_tables()


def test_closed_seasons(history):
    w, t = history
    # the data starts on 2023-02-13 (the first snapshot): before AW22's launch, never in
    assert learning.closed_seasons(w, t, pd.Timestamp("2025-02-01")) == ["SS23", "SS24"]
    assert learning.closed_seasons(w, t, pd.Timestamp("2024-03-01")) == ["SS23"]
    assert learning.closed_seasons(w, t, pd.Timestamp("2023-08-28")) == []    # exit day: not closed
    assert learning.closed_seasons(w, t, pd.Timestamp("2023-08-29")) == ["SS23"]


def test_learning_closed_seasons_only(history):
    w, t = history
    full = learning.learning_table(t, w, pd.Timestamp("2025-02-01"))
    assert list(full.columns) == [*learning.EARLY_COLUMNS, *learning.ATTRIBUTES, "initial_buy"]
    assert sorted(set(full["option"])) == [GA, GB]
    assert sorted(set(full["season_code"])) == ["SS23", "SS24"]
    assert set(full["store"]) == {S1, S2, S3, S4}
    ss23_only = learning.learning_table(t, w, pd.Timestamp("2024-03-01"))
    assert set(ss23_only["option"]) == {GA}
    empty = learning.learning_table(t, w, pd.Timestamp("2023-08-28"))
    assert list(empty.columns) == list(full.columns) and len(empty) == 0


def test_learning_table_values_and_attributes(history):
    """The table's early demand is `early_demand` with the matrices built from every table
    (learning reads the tables narrowed to the option set); the attributes from `options`."""
    w, t = history
    decision = pd.Timestamp("2025-02-01")
    table = learning.learning_table(t, w, decision)
    s, f = source.daily_matrices(t, w, decision)
    direct = learning.early_demand(s, f, source.build_map(w), w, np.array([GA, GB]),
                                   learning.first_arrivals(t, w))
    pd.testing.assert_frame_equal(table[list(learning.EARLY_COLUMNS)], direct)
    assert len(table) == 8 and (table["in_stock_days"] > 0).all()
    assert (table["demand"] >= table["sales"]).all()
    r = table[table["option"] == GA].iloc[0]
    assert (r["subcategory"], r["price_segment"], r["fit"], r["season_code"]) == (
        "Blouse", "mid", "regular", "SS23")
    assert (r["wave"], r["initial_buy"], r["list_price"]) == (1, 700, pytest.approx(499.99))
    assert table["wave"].dtype == np.int64


def test_learning_does_not_see_after_decision(history):
    w, t = history
    for decision in (pd.Timestamp("2025-02-01"), pd.Timestamp("2024-09-02")):
        before = learning.learning_table(t, w, decision)
        broken = {name: df.copy() for name, df in t.items()}
        for name in ("sales", "stock"):
            d = broken[name]
            after = d["date"] >= decision
            assert after.any(), name                       # there are rows to break
            d.loc[after, "units"] = d.loc[after, "units"] * 7 + 3
        sh = broken["shipment"]
        after = sh["arrival_date"] >= decision
        sh.loc[after, "units"] = sh.loc[after, "units"] * 5 + 1
        sh.loc[after, "type"] = "initial_allocation"
        pd.testing.assert_frame_equal(before, learning.learning_table(broken, w, decision))


def test_learning_does_not_see_initial_allocation_after_decision(history):
    """An initial-allocation row of a closed season's option arriving after the decision day
    (it does not drop in the narrowing) does not enter the table. S4's GA initial allocation is
    deleted; a GA arrival at S4 after the decision is added: without the filter the (GA, S4)
    pair would enter the table (or the window would run out of the matrix)."""
    w, t = history
    decision = pd.Timestamp("2025-02-01")
    sh = t["shipment"]
    s4_ga = (sh["destination"] == "S4") & sh["product_id"].str.startswith("OPT-GA-") & (
        sh["type"] == "initial_allocation")
    assert s4_ga.any()
    no_arrival = {**t, "shipment": sh[~s4_ga.to_numpy(dtype=bool)].reset_index(drop=True)}
    before = learning.learning_table(no_arrival, w, decision)
    assert ((before["option"] == GA) & (before["store"] == S4)).sum() == 0
    late = sh[s4_ga.to_numpy(dtype=bool)].iloc[[0]].copy()
    late["date"], late["arrival_date"] = pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-05")
    after = {**no_arrival, "shipment": pd.concat([no_arrival["shipment"], late], ignore_index=True)}
    pd.testing.assert_frame_equal(before, learning.learning_table(after, w, decision))


# ---------------------------------------------------------------- real data


@pytest.mark.data
def test_narrowing_equivalent_on_published_data():
    """Narrowing the tables to an option set does not change the daily matrices in those
    options' cells (the stock build is per cell). SS23 wave 1, after the early window (late
    arrivals run to 17 days after launch; the windows run to 2023-04-12)."""
    from initial_allocation import engine

    w = engine.world("full")
    h = source.build_map(w)
    end = pd.Timestamp("2023-05-01")
    o = np.flatnonzero((h.option_season == "SS23") & (h.option_line == constants.LINE) & (h.option_wave == 1))
    con = source.connect()
    try:
        t = source.published_tables(con)
    finally:
        con.close()
    arrival = learning.first_arrivals(t, w)
    full = learning.early_demand(*source.daily_matrices(t, w, end), h, w, o, arrival)
    narrowed = learning.early_demand(*source.daily_matrices(learning.narrow(t, w, o), w, end), h, w, o, arrival)
    assert len(full) > 1000 and (full["in_stock_days"] > 0).mean() > 0.95
    pd.testing.assert_frame_equal(full, narrowed)


@pytest.mark.data
def test_learning_table_published_data():
    from initial_allocation import engine, lookalike

    w = engine.world("full")
    decision = pd.Timestamp("2025-02-01")
    con = source.connect()
    try:
        t = source.published_tables(con)
        expected = con.execute(f"""
            select p.season_code, count(distinct (s.destination, p.option_id)) as n
            from shipment s join product p using (product_id) join store m on m.store_id = s.destination
            where s.type = 'initial_allocation' and p.line = '{constants.LINE}'
              and m.type not in ('Outlet', 'Online')
              and p.season_code in ('SS23', 'AW23', 'SS24')
            group by 1 order by 1""").df()
    finally:
        con.close()
    table = learning.learning_table(t, w, decision)
    assert learning.closed_seasons(w, t, decision) == ["SS23", "AW23", "SS24"]
    n = table.groupby("season_code").size()
    assert n.to_dict() == dict(zip(expected["season_code"], expected["n"]))
    assert table["in_stock_days"].between(0, constants.EARLY_DAYS).all()
    observed = table["in_stock_days"] > 0
    assert observed.mean() > 0.95 and table.loc[observed, "demand"].notna().all()
    assert table.loc[~observed, "demand"].isna().all()
    assert (table.loc[observed, "demand"] >= 0).all() and table["initial_buy"].gt(0).all()
    assert not table[list(learning.ATTRIBUTES)].isna().any().any()

    # the lookalike index on the real table: an SS25 option, SS history
    e = lookalike.learn(table, min_count=5, season_kind="SS")
    o = int(source.game_options(w, constants.GAME_SEASON)[0])
    attrs = learning.option_attributes(w, np.array([o])).iloc[0].to_dict()
    candidate = source.build_map(w).store_physical
    index, level, absolute = e.index(attrs, candidate)
    assert index.shape == absolute.shape == (len(w.stores),)
    assert 0 <= level < len(lookalike.HIERARCHY)
    assert (index[candidate] > 0).all() and (absolute[candidate] > 0).all() and not index[~candidate].any()
    assert np.isfinite(lookalike.uncertainty(e, attrs, candidate))
