"""Store features: sales mix, size curve, seasonality, assortment adjustment, scale.

Rule: this is a decision module; it reads only the published `sales`, `stock`, `store`,
`product` tables and does not touch the hidden truth (`perakende_veri`, the hidden store table)
or the measurement modules (AST lock, `tests/test_leak.py`). Every row read is before the
decision day (window below).

**Window** (`window`). The last `FEATURE_WEEKS` = 104 **completed** Monday–Sunday weeks before
the decision day: `[start, end)`, `end` the Monday of the decision day's week (SS25: decision
Friday 2025-02-07, window 2023-02-06 … 2025-02-02). The days of the decision week before the
decision day are not read either (the week is not completed; the same week as the
`history_weeks` of `source.scope`). In stock, the Monday `d` photo describes the seven days
before it (`d−7 … d−1`, `in_stock_days`, v4 README); the window reads the photos with
`start < d <= end`, that is exactly the same 104 weeks. The `end` photo was taken before the
decision day (on Monday morning).

**Sales.** Gross units: rows with positive units (returns, negative units, are not netted off),
an identical row counted once (`select distinct`, the rule of the shared `clean_sales`, limited
to the window). Line groups: `Collection` and `Basic+NOS` (Basic and NOS together); the Outlet
line (the outlet stores' goods) is out of every block.

**Blocks** (column names `block/...`; the families are unions of blocks, `FAMILIES`):

    mix             in each line group the shares of subcategory, price segment and fit: within an
                    attribute the shares sum to one (`mix/<group>/<attribute>/<value>`). The two
                    groups' shares are built separately and put side by side (a union); the
                    group's share (Collection's share of the total) is not a feature of its own.
    size            the size-order 1–5 curve, within the size set: the order shares inside each
                    set, then the equally weighted mean of the curves of the sets the store sold
                    (`size/<order>`). So the store's women's / men's or alpha / numeric mix does
                    not shift the curve. A single-size set (One Size) carries no curve and is out.
    season          the share of the 12 calendar months (`season/01` … `season/12`): for each month
                    gross units **per selling day** (the window's two years together), turned into
                    shares. A rate per day keeps opening, refurbishment and the window's edge from
                    distorting the month shares. Selling day: a day with at least one gross sale
                    in the store.
    scale           log daily net revenue (the window's net `revenue`, returns included, ÷ selling
                    days), log m², log capacity. Not put into the mix's block.

Selling days (season and scale) and revenue count **all** the store's sales (every line, every
product; rows that do not match the `product` table too); the units in the shares are only the
three lines' (Collection, Basic, NOS).

**Assortment adjustment** (`*_in_stock` blocks, S4). A store carries an assortment chosen by its
hidden segment (in v4 by income, women's share and m²); the raw sales share therefore partly
reflects the assortment. In the adjusted block a share is built from the **rate of sale per
in-stock day** instead of raw units:

    mix_in_stock     gross units per value ÷ in-stock option-days
    size_in_stock    gross units per set × order ÷ in-stock SKU-days (size is a SKU attribute)
    season_in_stock  gross units per month ÷ in-stock option-days

In-stock days are read from the published `stock` photos (`in_stock_days`: the days of the week
that opened on the shelf with goods; the weekly sum of the engine's daily flag, exact). An
option-day in a week is the largest in-stock day count of the option's SKUs (a lower bound of the
union: the weekly photo does not say on which days the SKUs were in stock). For the season the
option-days of a photo week are split equally over the week's days and spread to their months.
Initial Allocation's `source.daily_matrices` and the shared `retail_analytics.stock` rebuild the
daily stock; it is not needed here: two years' rates at store × category level ask only for the
number of in-stock days, not the daily state, and that number is ready in the published table
(the shared module's two-year daily table is ~1.2 GB; the process peak memory measured here at
SS25 for S4 is ~0.6 GB, ~10 s).

**Memory.** Sales and stock are filtered and summed in DuckDB, read in 13-week slices (the two
copies of an identical row are on the same day, in the same slice); only store × category totals
come to Python. Revenue is summed as integer kuruş (hundredths of a lira): the result does not
depend on the summation order.

Ghost stock (v4 README "Dirty records": a single Monday photo of a SKU the store does not carry)
is weeded out inside the window by the same signature: a cell with a single photo in the window,
with units, and no gross sale in the window is not counted as in stock. In the real v4 at the
SS25 window, over all physical stores, this signature is exactly the 100 of the 150 ghosts the
shared `assortment_cells` finds in the whole table that fall in the window (in the adjusted
blocks of the 67 clustered stores it affects a few cells).

**Unobserved cell** (in the rate blocks: a category with 0 in-stock days, a month with 0 selling
days). The rate is undefined; counting it 0 would bring the assortment back. A cell with 0
in-stock days may still have sales (a cell without a photo in that window); those units do not
enter the rate and are counted per sub-block in `X.attrs["dropped_sales"]`. It is filled
neutrally: cell = (the column's median rate over the stores where it is observed) × (the store's
median ratio to the median over its observed columns), that is "in a category it does not carry,
the store is like an average store at its own level". The filled cell count per block is in
`X.attrs["filled"]`. A column observed in no store drops. The filling uses the given store set's
median (if the store set changes the filled value may change; the observed cells do not).

**Standardising** (`standardise`). Each column becomes a z-score over the stores (population
standard deviation); a constant column carries no information and drops. The weighting has two
layers (Ruling R7): the blocks are equal (each block's total variance is 1: the mix's ~45
columns do not drown the season's 12), and within a block the **sub-blocks** are equal. A
sub-block in the mix is a (group, attribute) pair: two line groups × subcategory, price segment,
fit = 6 sub-blocks, each 1/6 of the block's variance (the subcategory's ~17 columns do not drown
the price segment's 3); in size, season and scale the sub-block is the block itself. Each column
of an `n`-column sub-block of a block with `S` sub-blocks is divided by √(n·S). For the ablation
`weighting="column"`: within a block the columns are equal (the block is divided by √(number of
columns)).

**Identity** (`feature_identity`). The SHA-256 digest of the table sorted by row and column names
(values rounded to 10 decimals); independent of the row or column order.

**Order.** The column names are English; every place where the Turkish code sorts them as text
(the block's columns, a pivot's and a union's columns, the size sets, the identity) sorts them
with the case's canonical keys (`store_clustering.ordering`), so the columns stand in the Turkish
order and every floating-point sum runs as in the Turkish edition.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
from retail_analytics import order

from store_clustering import constants, ordering

SEPARATOR = "/"
LINE_GROUPS: dict[str, tuple[str, ...]] = {"Collection": ("Collection",), "Basic+NOS": ("Basic", "NOS")}
ATTRIBUTES = ("subcategory", "price_segment", "fit")
MONTHS = tuple(range(1, 13))
BLOCKS = ("mix", "size", "season", "scale", "mix_in_stock", "size_in_stock", "season_in_stock")
FAMILIES: dict[str, tuple[str, ...]] = {
    "S1": ("mix",),                                            # sales mix
    "S2": ("mix", "size", "season"),                           # + size curve + seasonality
    "S4": ("mix_in_stock", "size_in_stock", "season_in_stock"),  # S2, adjusted for assortment
    "S5": ("mix", "size", "season", "scale"),                  # S2 + scale (ablation)
}
_IN_STOCK = {"mix_in_stock", "size_in_stock", "season_in_stock"}
_WITH_SUB_BLOCKS = {"mix", "mix_in_stock"}      # blocks whose sub-blocks are (group, attribute)
_TABLES = ("sales", "stock", "store")
_ROUNDING = 10
_PREFIX = "_ft_"     # the prefix of temporary objects on the connection


def window(decision_day, weeks: int = constants.FEATURE_WEEKS) -> tuple[pd.Timestamp, pd.Timestamp]:
    """`[start, end)`: the last `weeks` completed Monday–Sunday weeks before the decision day."""
    k = pd.Timestamp(decision_day).normalize()
    end = k - pd.Timedelta(days=k.weekday())
    return end - pd.Timedelta(weeks=weeks), end


def _slices(start: pd.Timestamp, end: pd.Timestamp, weeks: int = 13):
    """Splits `[start, end)` into consecutive `weeks`-long slices (the last may be shorter)."""
    d = start
    while d < end:
        e = min(d + pd.Timedelta(weeks=weeks), end)
        yield d.to_pydatetime(), e.to_pydatetime()
        d = e


def _blocks(family: str) -> tuple[str, ...]:
    if family in FAMILIES:
        return FAMILIES[family]
    if family in BLOCKS:
        return (family,)
    raise ValueError(f"unknown family or block: {family!r} (families {list(FAMILIES)}, blocks {list(BLOCKS)})")


def _ids(stores) -> list[str]:
    if isinstance(stores, pd.DataFrame):
        stores = stores["store_id"]
    ids = ordering.sort_values({str(m) for m in stores}, "store_id")
    if not ids:
        raise ValueError("the store list is empty")
    return ids


# ---------------------------------------------------------------------------
# Reading: connection and totals (filtered and summed in DuckDB)
# ---------------------------------------------------------------------------


class _Reader:
    """Windowed totals on a connection; `close` drops the temporary objects."""

    def __init__(self, tables, products: pd.DataFrame, ids: list[str], start, end, in_stock: bool):
        if isinstance(tables, duckdb.DuckDBPyConnection):
            self.con, self._own = tables, False
        else:
            missing = [name for name in ("sales",) + (("stock",) if in_stock else ()) if name not in tables]
            if missing:
                raise KeyError(f"tables missing: {missing}")
            self.con, self._own = duckdb.connect(":memory:"), True
            for name in _TABLES:
                if name in tables:
                    self.con.register(name, tables[name])
        self.ids, self.start, self.end = ids, pd.Timestamp(start), pd.Timestamp(end)
        self._registered: list[str] = []
        self._temporary: list[str] = []
        try:
            self._build(products, in_stock)
        except BaseException:
            self.close()
            raise

    def _register(self, name: str, df: pd.DataFrame) -> None:
        self.con.register(_PREFIX + name, df)
        self._registered.append(_PREFIX + name)

    def _table(self, name: str, sql: str, params=()) -> None:
        self.con.execute(f"create or replace temp table {_PREFIX}{name} as {sql}", list(params))
        self._temporary.append(_PREFIX + name)

    def _build(self, products: pd.DataFrame, in_stock: bool) -> None:
        u = products.loc[products["line"].astype(str).isin(
            [line for lines in LINE_GROUPS.values() for line in lines])]
        group = {line: g for g, lines in LINE_GROUPS.items() for line in lines}
        single = u.groupby(u["size_set"].astype(str))["size_order"].nunique()
        self.product = pd.DataFrame({
            "product_id": u["product_id"].astype(str).to_numpy(),
            "option_id": u["option_id"].astype(str).to_numpy(),
            "group": u["line"].astype(str).map(group).to_numpy(),
            **{a: u[a].astype(str).to_numpy() for a in ATTRIBUTES},
            "size_set": u["size_set"].astype(str).to_numpy(),
            "size_order": u["size_order"].astype("int64").to_numpy(),
            "curve": u["size_set"].astype(str).map(single).gt(1).to_numpy(),
        })
        self._register("product", self.product)
        self._register("m", pd.DataFrame({"m": self.ids}))
        # Sales, slice by slice (a `distinct` in one query would take the whole window's rows into
        # memory): gross units per cell × month, selling days and net revenue (kuruş) per store × month.
        self._table("su", "select ''::varchar as m, ''::varchar as u, 0 as month, 0::bigint as units where false")
        self._table("sg", "select ''::varchar as m, 0 as month, 0::bigint as days, 0::bigint as kurus where false")
        for d0, d1 in _slices(self.start, self.end):
            clean = (f"(select distinct * from sales where date >= ? and date < ? "
                     f"and store_id::varchar in (select m from {_PREFIX}m))")
            self.con.execute(f"""
                insert into {_PREFIX}su
                select store_id::varchar, product_id::varchar, month(date), sum(units)::bigint
                from {clean} where units > 0 group by all""", [d0, d1])
            self.con.execute(f"""
                insert into {_PREFIX}sg
                select store_id::varchar, month(date),
                       count(distinct case when units > 0 then date::date end)::bigint,
                       sum(round(revenue * 100))::bigint
                from {clean} group by all""", [d0, d1])
        self.con.execute(f"create or replace temp table {_PREFIX}su as "
                         f"select m, u, month, sum(units)::bigint as units from {_PREFIX}su group by all")
        self.con.execute(f"create or replace temp table {_PREFIX}sg as select m, month, sum(days)::bigint as days, "
                         f"sum(kurus)::bigint as kurus from {_PREFIX}sg group by all")
        selling = {r[0] for r in self.con.execute(f"select distinct m from {_PREFIX}su").fetchall()}
        missing = [m for m in self.ids if m not in selling]
        if missing:
            raise ValueError(f"a store without gross sales in the window [{self.start.date()}, {self.end.date()}): "
                             f"{missing}")
        if in_stock:
            self._build_stock()

    def _build_stock(self) -> None:
        """In-stock days: option-days (per attribute and per photo week) and SKU-days (size).

        Photos `(start, end]`. Ghost: a cell with a single photo in the window, with units and no
        gross sale in the window. Option-days are summed slice by slice (the photo date separates
        the slices)."""
        photo = (f"(select store_id::varchar as m, product_id::varchar as u, date, units, in_stock_days "
                 f"from stock where date > ? and date <= ? "
                 f"and store_id::varchar in (select m from {_PREFIX}m))")
        self._table("cell", "select ''::varchar as m, ''::varchar as u, 0::bigint as n, 0 as units where false")
        for d0, d1 in _slices(self.start, self.end):
            self.con.execute(f"insert into {_PREFIX}cell select m, u, count(*), max(units) from {photo} f "
                             f"group by m, u", [d0, d1])
        self._table("ghost", f"""
            select m, u from {_PREFIX}cell f group by m, u
            having sum(n) = 1 and max(units) > 0
               and not exists (select 1 from {_PREFIX}su s where s.m = f.m and s.u = f.u)""")
        self.con.execute(f"drop table {_PREFIX}cell")
        self._temporary.remove(_PREFIX + "cell")
        clean = (f"(select f.*, x.option_id, x.curve, x.size_set, x.size_order from {photo} f "
                 f"join {_PREFIX}product x on x.product_id = f.u "
                 f"where not exists (select 1 from {_PREFIX}ghost h where h.m = f.m and h.u = f.u))")
        attrs = ", ".join(ATTRIBUTES)
        empty = ", ".join(f"''::varchar as {a}" for a in ATTRIBUTES)
        self._table("oda", f"select ''::varchar as m, ''::varchar as \"group\", {empty}, 0::bigint as days where false")
        self._table("odw", "select ''::varchar as m, null::timestamp as date, 0::bigint as days where false")
        self._table("sds", "select ''::varchar as m, ''::varchar as size_set, 0::bigint as size_order, "
                           "0::bigint as days where false")
        self._temporary.append(_PREFIX + "od")
        for d0, d1 in _slices(self.start, self.end):
            self.con.execute(f"""
                create or replace temp table {_PREFIX}od as
                select m, option_id, date, max(in_stock_days)::bigint as days
                from {clean} t group by all""", [d0, d1])
            self.con.execute(f"""
                insert into {_PREFIX}oda
                with o as (select distinct option_id, "group", {attrs} from {_PREFIX}product)
                select g.m, o."group", {", ".join("o." + a for a in ATTRIBUTES)}, sum(g.days)::bigint
                from {_PREFIX}od g join o using (option_id) group by all""")
            self.con.execute(f"insert into {_PREFIX}odw select m, date, sum(days)::bigint from {_PREFIX}od group by all")
            self.con.execute(f"""
                insert into {_PREFIX}sds
                select m, size_set, size_order, sum(in_stock_days)::bigint from {clean} t
                where curve group by all""", [d0, d1])
        self.con.execute(f"drop table {_PREFIX}od")
        self._temporary.remove(_PREFIX + "od")

    def df(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()

    def close(self) -> None:
        for name in reversed(self._temporary):
            self.con.execute(f"drop table if exists {name}")
        for name in self._registered:
            self.con.unregister(name)
        if self._own:
            self.con.close()

    # --- totals ---------------------------------------------------------

    def sales_attribute(self) -> pd.DataFrame:
        return self.df(f"""
            select s.m, x."group", {", ".join("x." + a for a in ATTRIBUTES)}, sum(s.units)::bigint as units
            from {_PREFIX}su s join {_PREFIX}product x on x.product_id = s.u group by all""")

    def days_attribute(self) -> pd.DataFrame:
        return self.df(f"select m, \"group\", {', '.join(ATTRIBUTES)}, sum(days)::bigint as days "
                       f"from {_PREFIX}oda group by all")

    def sales_size(self) -> pd.DataFrame:
        return self.df(f"""
            select s.m, x.size_set, x.size_order, sum(s.units)::bigint as units
            from {_PREFIX}su s join {_PREFIX}product x on x.product_id = s.u where x.curve group by all""")

    def days_size(self) -> pd.DataFrame:
        return self.df(f"select m, size_set, size_order, sum(days)::bigint as days from {_PREFIX}sds group by all")

    def sales_month(self) -> pd.DataFrame:
        return self.df(f"""
            select s.m, s.month, sum(s.units)::bigint as units
            from {_PREFIX}su s join {_PREFIX}product x on x.product_id = s.u group by all""")

    def days_month(self) -> pd.DataFrame:
        return self.df(f"select m, month, days from {_PREFIX}sg")

    def days_week(self) -> pd.DataFrame:
        # sorted: splitting into months sums fractions, the summation order must be fixed (identity)
        return self.df(f"select * from (select m, date, sum(days)::bigint as days from {_PREFIX}odw "
                       f"group by all) order by {order.sql('store_id', 'm')}, date")

    def revenue(self) -> pd.DataFrame:
        return self.df(f"select m, sum(kurus)::bigint as kurus, sum(days)::bigint as days "
                       f"from {_PREFIX}sg group by m")

    def store(self) -> pd.DataFrame:
        return self.df("select store_id::varchar as m, area_sqm, capacity from store "
                       f"where store_id::varchar in (select m from {_PREFIX}m)")


# ---------------------------------------------------------------------------
# Shares and neutral filling
# ---------------------------------------------------------------------------


def _ordered(columns: pd.Index, kind: str | None) -> list:
    """`columns` in the Turkish order of their values (`kind` None: as they are, sorted naturally)."""
    return list(columns) if kind is None else ordering.sort_values(columns, kind)


def _pivot(df: pd.DataFrame, column: str, value: str, ids: list[str], columns=None,
           kind: str | None = None) -> pd.DataFrame:
    if df.empty:
        p = pd.DataFrame(index=pd.Index(ids, name="m"))
    else:
        p = df.pivot_table(index="m", columns=column, values=value, aggfunc="sum", fill_value=0)
        p = p.reindex(index=ids, columns=_ordered(p.columns, kind), fill_value=0)
    if columns is not None:
        p = p.reindex(columns=columns, fill_value=0)
    return p.astype("float64")


def _to_shares(R: pd.DataFrame, name: str) -> pd.DataFrame:
    t = R.sum(axis=1)
    zero = list(t.index[~(t > 0)])
    if zero:
        raise ValueError(f"{name}: zero denominator (no sales or in-stock days): {zero}")
    return R.div(t, axis=0)


def _rate(units: pd.DataFrame, days: pd.DataFrame, kind: str | None = None) -> tuple[pd.DataFrame, int]:
    """Rate = units ÷ days; NaN where days are 0 (or missing) (unobserved). Second value: the sales
    of the cells with 0 days (gross units that do not enter the rate, dropped)."""
    columns = _ordered(days.columns.union(units.columns), kind)
    a = units.reindex(columns=columns, fill_value=0)
    g = days.reindex(index=a.index, columns=columns, fill_value=0)
    dropped = int(round(a.where(~(g > 0), 0).to_numpy().sum()))
    return (a / g.where(g > 0)).dropna(axis=1, how="all"), dropped


def _neutral_fill(R: pd.DataFrame, name: str) -> tuple[pd.DataFrame, int]:
    """NaN cell = the column's median rate × the median of the store's ratio to the median over its
    observed columns."""
    missing = R.isna()
    n = int(missing.to_numpy().sum())
    if n == 0:
        return R, 0
    med = R.median(axis=0, skipna=True)
    positive = med[med > 0].index
    level = R[positive].div(med[positive], axis=1).median(axis=1, skipna=True)
    undefined = list(level.index[level.isna() & missing.any(axis=1)])
    if undefined:
        raise ValueError(f"{name}: a store with no observed column: {undefined}")
    fill = pd.DataFrame(np.outer(level.fillna(0).to_numpy(), med.to_numpy()),
                        index=R.index, columns=R.columns)
    return R.where(~missing, fill), n


def _name(P: pd.DataFrame, *prefix: str) -> pd.DataFrame:
    P = P.copy()
    P.columns = [SEPARATOR.join([*prefix, str(c)]) for c in P.columns]
    return P


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _mix(o: _Reader, in_stock: bool) -> tuple[pd.DataFrame, int, dict]:
    block = "mix_in_stock" if in_stock else "mix"
    s = o.sales_attribute()
    g = o.days_attribute() if in_stock else None
    parts, n, dropped = [], 0, {}
    for group in LINE_GROUPS:
        for a in ATTRIBUTES:
            name = f"{block}/{group}/{a}"
            units = _pivot(s[s["group"] == group], a, "units", o.ids, kind=a)
            if in_stock:
                R, dropped[name] = _rate(units, _pivot(g[g["group"] == group], a, "days", o.ids, kind=a), a)
                R, k = _neutral_fill(R, name)
                n += k
            else:
                R = units
            parts.append(_name(_to_shares(R, name), block, group, a))
    return pd.concat(parts, axis=1), n, dropped


def _size(o: _Reader, in_stock: bool) -> tuple[pd.DataFrame, int, dict]:
    block = "size_in_stock" if in_stock else "size"
    orders = sorted(o.product.loc[o.product["curve"], "size_order"].unique())
    sets = ordering.sort_values(o.product.loc[o.product["curve"], "size_set"].unique(), "size_set")
    s = o.sales_size()
    g = o.days_size() if in_stock else None
    total = pd.DataFrame(0.0, index=o.ids, columns=orders)
    count = pd.Series(0, index=o.ids)
    n, dropped = 0, {}
    for b in sets:
        name = f"{block}/{b}"
        units = _pivot(s[s["size_set"] == b], "size_order", "units", o.ids)
        if in_stock:
            R, dropped[name] = _rate(units, _pivot(g[g["size_set"] == b], "size_order", "days", o.ids))
            R = R.loc[R.notna().any(axis=1)]                   # a store that never carried the set: no set
            R, k = _neutral_fill(R, name)
            n += k
        else:
            R = units.loc[units.sum(axis=1) > 0]               # a store that never sold the set: no set
        if R.empty:
            continue
        P = _to_shares(R, name).reindex(columns=orders, fill_value=0.0)
        total.loc[P.index] += P
        count.loc[P.index] += 1
    none = list(count.index[count == 0])
    if none:
        raise ValueError(f"{block}: a store with no sales/stock in any set that carries a size curve: {none}")
    return _name(total.div(count, axis=0), block), n, dropped


def _weeks_to_months(gw: pd.DataFrame) -> pd.DataFrame:
    """Splits photo `d`'s option-days equally over the days `d−7 … d−1` and sums them by month."""
    day = pd.to_datetime(gw["date"]).dt.normalize()
    parts = [pd.DataFrame({"m": gw["m"].to_numpy(), "month": (day - pd.Timedelta(days=k)).dt.month.to_numpy(),
                           "days": gw["days"].to_numpy() / 7.0}) for k in range(1, 8)]
    return pd.concat(parts, ignore_index=True).groupby(["m", "month"], as_index=False)["days"].sum()


def _season(o: _Reader, in_stock: bool) -> tuple[pd.DataFrame, int, dict]:
    block = "season_in_stock" if in_stock else "season"
    units = _pivot(o.sales_month(), "month", "units", o.ids, MONTHS)
    days = _weeks_to_months(o.days_week()) if in_stock else o.days_month()
    R, d = _rate(units, _pivot(days, "month", "days", o.ids, MONTHS))     # a month never observed drops
    R, n = _neutral_fill(R, block)
    P = _to_shares(R, block)
    P.columns = [f"{a:02d}" for a in P.columns]
    return _name(P, block), n, ({block: d} if in_stock else {})


def _scale(o: _Reader, in_stock: bool) -> tuple[pd.DataFrame, int, dict]:
    c = o.revenue().set_index("m").reindex(o.ids)
    m = o.store().set_index("m").reindex(o.ids)
    X = pd.DataFrame({"log_daily_revenue": (c["kurus"] / 100.0) / c["days"],
                      "log_capacity": m["capacity"].astype("float64"),
                      "log_area_sqm": m["area_sqm"].astype("float64")}, index=o.ids)
    bad = list(X.index[~(X > 0).all(axis=1)])
    if bad:
        raise ValueError(f"scale: revenue, m² or capacity not positive: {bad}")
    return _name(np.log(X), "scale"), 0, {}


_BUILDER = {"mix": (_mix, False), "size": (_size, False), "season": (_season, False),
            "scale": (_scale, False), "mix_in_stock": (_mix, True),
            "size_in_stock": (_size, True), "season_in_stock": (_season, True)}


def feature_table(tables: duckdb.DuckDBPyConnection | Mapping[str, pd.DataFrame],
                  stores: Iterable[str] | pd.DataFrame, products: pd.DataFrame, decision_day,
                  family: str, *, weeks: int = constants.FEATURE_WEEKS) -> pd.DataFrame:
    """Store × feature table (module note); rows in `store_id` order, columns in block order.

    tables      a connection to the published v4 (`source.connect`) or the `sales`, `stock`, `store`
                DataFrames (stock is needed only for the `*_in_stock` blocks)
    stores      store ids or a table with a `store_id` column (e.g. the clustered rows of
                `scope`)
    products    the published `product` table
    family      a `FAMILIES` key (S1, S2, S4, S5) or a single block name (`BLOCKS`)

    `attrs["filled"]`: block → the number of neutrally filled cells. `attrs["dropped_sales"]` (only in
    the `*_in_stock` blocks): sub-block (`block/group/attribute` in the mix, `block/set` in size, the
    block in season) → the gross units of the cells with 0 in-stock days that do not enter the rate. A
    store without gross sales in the window: `ValueError`."""
    blocks = _blocks(family)
    ids = _ids(stores)
    start, end = window(decision_day, weeks)
    o = _Reader(tables, products, ids, start, end, in_stock=bool(_IN_STOCK & set(blocks)))
    try:
        parts, filled, dropped = [], {}, {}
        for block in blocks:
            build, in_stock = _BUILDER[block]
            X, filled[block], d = build(o, in_stock)
            dropped.update(d)
            parts.append(ordering.sort_columns(X))
    finally:
        o.close()
    X = pd.concat(parts, axis=1)
    X.index.name = "store_id"
    X.columns.name = None
    X.attrs["filled"] = filled
    if dropped:
        X.attrs["dropped_sales"] = dropped
    return X


# ---------------------------------------------------------------------------
# Standardising and identity
# ---------------------------------------------------------------------------


def sub_block(column: str) -> str:
    """The column's sub-block: `block/group/attribute` in the mix (e.g. `mix/Collection/fit`), the
    block itself in the other blocks."""
    parts = str(column).split(SEPARATOR)
    return SEPARATOR.join(parts[:3]) if parts[0] in _WITH_SUB_BLOCKS else parts[0]


def standardise(X: pd.DataFrame, families: str | Sequence[str], *, weighting: str = "sub_block") -> pd.DataFrame:
    """Z-score (population deviation), a constant column drops; each block total variance 1.

    `families`: a `FAMILIES` key or block names; every column must belong to one of them (with the
    `block/...` prefix), every block must have at least one non-constant column.

    weighting   "sub_block" (default, Ruling R7): within a block each sub-block (`sub_block`) gets
                equal variance; an `n`-column sub-block of a block with `S` sub-blocks is divided
                by √(n·S) (in the mix two groups × three attributes: each 1/6). "column"
                (ablation): the block is divided by the square root of its number of columns; the
                columns are equal, the sub-blocks proportional to their number of columns (in the
                mix the subcategory's ~17 columns drown the price segment and the fit)."""
    if weighting not in ("sub_block", "column"):
        raise ValueError(f"unknown weighting: {weighting!r} (sub_block, column)")
    blocks = _blocks(families) if isinstance(families, str) else tuple(families)
    if X.isna().to_numpy().any():
        raise ValueError("the feature table has NaN")
    block_name = pd.Index([str(c).split(SEPARATOR, 1)[0] for c in X.columns])
    outside = ordering.sort_values(set(block_name) - set(blocks), "feature")
    if outside:
        raise ValueError(f"columns of an unlisted block: {outside}")
    parts = []
    for b in blocks:
        Z = X.loc[:, (block_name == b)].astype("float64")
        sd = Z.std(axis=0, ddof=0)
        Z = Z.loc[:, sd > 1e-12]
        if Z.shape[1] == 0:
            raise ValueError(f"{b}: no column or all constant")
        Z = (Z - Z.mean(axis=0)) / sd[Z.columns]
        if weighting == "column":
            divisor = pd.Series(np.sqrt(Z.shape[1]), index=Z.columns)
        else:
            sub = pd.Series([sub_block(c) for c in Z.columns], index=Z.columns)
            divisor = np.sqrt(sub.map(sub.value_counts()) * sub.nunique())
        parts.append(Z / divisor)
    return pd.concat(parts, axis=1)


def feature_identity(X: pd.DataFrame) -> str:
    """Content digest (SHA-256 hex): independent of the row / column order, values to 10 decimals."""
    if X.index.has_duplicates or X.columns.has_duplicates:
        raise ValueError("a duplicated row or column name")
    Y = ordering.sort_columns(ordering.sort_index(X, "store_id"))
    h = hashlib.sha256(json.dumps({"rows": [str(i) for i in Y.index], "columns": [str(c) for c in Y.columns]},
                                  ensure_ascii=False).encode("utf-8"))
    v = np.round(Y.to_numpy(dtype="float64"), _ROUNDING) + 0.0     # -0.0 -> 0.0
    v = np.where(np.isnan(v), np.nan, v)                            # a single NaN form
    h.update(np.ascontiguousarray(v, dtype="<f8").tobytes())
    return h.hexdigest()
