"""The cause tree of lost sales: which process is responsible for each lost cell-day (spec §4.6).

`assign_causes(lost_df, con)` gives every row of the lost-sales table
(stock.daily_* + the `lost_sales.write_losses` columns; `out_of_stock` / `sold_out`
days only, stores and `ONL`) a single branch and adds the `cause` and `opportunity`
columns. Row order, index and every input column are kept; the input is not changed.

Rules, in this order, the first that holds wins:

    1. logistics    for a shipment to the cell, `date + expected(source, m) <= d <
                    arrival_date` (it arrived later than expected). The expected time
                    is the most frequent `arrival - date` of the route (source,
                    destination) (ties: the smaller); if the route has no history,
                    `transit_days[m]` (R19). A shipment with an empty `arrival_date`
                    (a dirty one-sided transfer) is NOT logistics. `ONL` is never the
                    end of a shipment, so it never holds online
    2. store        the goods are in the store's stockroom; not measurable in v4, no
                    row lands here (the rule stays in the branch list)
    3. opportunity  in a store x = d - transit_days[m]; opportunity = the last Monday
                    on or before x. Online, opportunity = d.
                    `opportunity < 2023-01-01` -> unknown (dc_stock starts with the
                    window)
    4. allocation   (stores only) the DC had the SKU at the opportunity:
                    dc_stock(opportunity) + Σ purchase_order.units (actual_delivery =
                    opportunity) > 0. Engine order: on Monday, supplier deliveries
                    enter the DC BEFORE the replenishment DEPARTURE, while
                    `dc_stock(d)` is the morning snapshot BEFORE the deliveries; so
                    the opportunity day's delivery is added (gross; the defective rate
                    is not known from the published data). Goods that came in the day
                    before the opportunity (the night before) do not count
    5. supply       a purchase order for the SKU with `planned_delivery <=
                    opportunity` and (`actual_delivery > opportunity` or empty): on
                    time, it would have been in the DC at the opportunity
    6. planning     the rest (not bought enough, or no repeat order placed)

A store not in the `transit_days` dictionary (never received a DC shipment) uses the
upper median of the known transit times. Online's opportunity is `d`, so online gets
supply / planning only (and no `unknown` within the window).

Speed and memory: the input can reach ~16 M rows. No Python per row. The opportunity
is numpy integer arithmetic (day numbers); allocation and supply are computed in
DuckDB over the distinct (SKU, opportunity) pairs (at most SKU × Monday ~1.3 M pairs)
and spread over the rows; logistics only over the rows falling on the (store, SKU)
key of a late shipment, by an interval join.
"""

import duckdb
import numpy as np
import pandas as pd

from retail_analytics import features

BRANCHES = ("logistics", "store", "allocation", "supply", "planning", "unknown")
_LOGISTICS, _STORE, _ALLOCATION, _SUPPLY, _PLANNING, _UNKNOWN = range(6)

_ONLINE = "ONL"
_WINDOW_START = np.datetime64("2023-01-01", "D").astype(np.int64)   # days since 1970
_MONDAY_SHIFT = 3   # 1970-01-01 is a Thursday: (day + 3) % 7 == 0  <=>  Monday


def _category(series: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """(codes int32, categories) of a key column; a `category` is not re-encoded."""
    cat = series if isinstance(series.dtype, pd.CategoricalDtype) else series.astype("category")
    return cat.cat.codes.to_numpy().astype(np.int32), cat.cat.categories


def _transit_table(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, int], int]:
    """(store -> transit days, fallback for a store not in it: the upper median)."""
    transit = features.transit_days(con)
    fallback = int(sorted(transit.values())[len(transit) // 2]) if transit else 0
    return transit, fallback


def _late_shipments(con, transit: dict[str, int], fallback: int) -> pd.DataFrame:
    """Shipments that arrived later than expected: store_id, product_id, lo (expected
    arrival day number), hi (actual arrival). An empty `arrival_date` never arrives (a
    NULL comparison does not hold).

    The expected time is specific to the route (source, destination): the most
    frequent `arrival - date` among the route's shipments with an `arrival_date`
    (ties: the smaller). If the route has no history the destination store's DC
    transit time is used (R19)."""
    table = pd.DataFrame({"store_id": list(transit),
                          "transit": np.asarray(list(transit.values()), dtype=np.int32)})
    con.register("_transit_table", table)
    try:
        return con.execute(f"""
            with g as (
                select source::varchar as source, destination::varchar as destination,
                       product_id::varchar as product_id,
                       date_diff('day', date '1970-01-01', date::date) as t0,
                       date_diff('day', date '1970-01-01', arrival_date::date) as hi
                from shipment where arrival_date is not null),
            route as (
                select source, destination, hi - t0 as days from g
                group by source, destination, hi - t0
                qualify row_number() over (partition by source, destination
                                           order by count(*) desc, hi - t0) = 1),
            s as (
                select g.destination as store_id, g.product_id,
                       g.t0 + coalesce(r.days, y.transit, {fallback}) as lo, g.hi
                from g left join route r on r.source = g.source
                                        and r.destination = g.destination
                       left join _transit_table y on y.store_id = g.destination
                where g.destination not in ('{_ONLINE}', 'DC'))
            select store_id, product_id, lo::int as lo, hi::int as hi from s where lo < hi
        """).fetchdf()
    finally:
        con.unregister("_transit_table")


def _logistics(con, transit, fallback, mk, mcat, uk, ucat, day) -> np.ndarray:
    """For every row: does it fall in the [lo, hi) of a late shipment (bool)."""
    result = np.zeros(len(day), dtype=bool)
    late = _late_shipments(con, transit, fallback)
    if late.empty:
        return result
    m_code = mcat.get_indexer(late["store_id"])
    u_code = ucat.get_indexer(late["product_id"])
    hit = (m_code >= 0) & (u_code >= 0)
    if not hit.any():
        return result
    nu = np.int64(len(ucat))
    iv = pd.DataFrame({"key": m_code[hit].astype(np.int64) * nu + u_code[hit],
                       "lo": late["lo"].to_numpy()[hit], "hi": late["hi"].to_numpy()[hit]})
    key = mk.astype(np.int64) * nu + uk
    candidates = np.flatnonzero(np.isin(key, iv["key"].to_numpy()))
    if not len(candidates):
        return result
    rows = pd.DataFrame({"pos": candidates.astype(np.int64), "key": key[candidates],
                         "day": day[candidates]})
    con.register("_lg_rows", rows)
    con.register("_lg_spans", iv)
    try:
        found = con.execute("""
            select distinct s.pos from _lg_rows s
            join _lg_spans a on a.key = s.key and s.day >= a.lo and s.day < a.hi
        """).fetchnumpy()["pos"]
    finally:
        con.unregister("_lg_rows")
        con.unregister("_lg_spans")
    result[found] = True
    return result


def _dc_and_supply_at_opportunity(con, uk, ucat, opportunity) -> tuple[np.ndarray, np.ndarray]:
    """Per row (goods in the DC at the opportunity, a supply delay); computed over the
    distinct (SKU, opportunity) pairs and spread over the rows."""
    f0 = int(opportunity.min())
    span = np.int64(int(opportunity.max()) - f0 + 1)
    key = uk.astype(np.int64) * span + (opportunity - f0)
    pair, inverse = np.unique(key, return_inverse=True)
    pairs = pd.DataFrame({"pid": np.arange(len(pair), dtype=np.int64),
                          "uk": (pair // span).astype(np.int32),
                          "f": (pair % span + f0).astype(np.int32)})
    products = pd.DataFrame({"uk": np.arange(len(ucat), dtype=np.int32),
                             "product_id": np.asarray(ucat, dtype=object)})
    con.register("_ct_pairs", pairs)
    con.register("_ct_products", products)
    try:
        raw = con.execute("""
            with p as (
                select c.pid, u.product_id, date '1970-01-01' + c.f * interval 1 day as fd
                from _ct_pairs c join _ct_products u using (uk)),
            d as (select product_id::varchar as product_id, date::date as date,
                         sum(units) as units
                  from dc_stock group by 1, 2),
            g as (select product_id::varchar as product_id, actual_delivery::date as date,
                         sum(units) as units
                  from purchase_order where actual_delivery is not null group by 1, 2),
            t as (select p.pid, count(*) as n
                  from p join purchase_order s on s.product_id::varchar = p.product_id
                      and s.planned_delivery::date <= p.fd
                      and (s.actual_delivery is null or s.actual_delivery::date > p.fd)
                  group by 1)
            select p.pid, coalesce(d.units, 0) + coalesce(g.units, 0) > 0 as in_dc,
                   coalesce(t.n, 0) > 0 as supply
            from p
            left join d on d.product_id = p.product_id and d.date = p.fd
            left join g on g.product_id = p.product_id and g.date = p.fd
            left join t on t.pid = p.pid
        """).fetchnumpy()
    finally:
        con.unregister("_ct_pairs")
        con.unregister("_ct_products")
    in_dc = np.zeros(len(pair), dtype=bool)
    supply = np.zeros(len(pair), dtype=bool)
    in_dc[raw["pid"]] = raw["in_dc"]
    supply[raw["pid"]] = raw["supply"]
    return in_dc[inverse], supply[inverse]


def assign_causes(lost_df: pd.DataFrame, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Assigns every row a single cause; adds `cause` (category, categories `BRANCHES`)
    and `opportunity` (datetime64[ns]). Input columns are shared (not copied); row
    order and index stay as they are."""
    out = lost_df.copy(deep=False)
    n = len(lost_df)
    if n == 0:
        out["cause"] = pd.Categorical([], categories=BRANCHES)
        out["opportunity"] = pd.Series([], dtype="datetime64[ns]", index=out.index)
        return out

    day = (lost_df["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
           .astype(np.int32))
    mk, mcat = _category(lost_df["store_id"])
    uk, ucat = _category(lost_df["product_id"])

    transit, fallback = _transit_table(con)
    transit_cat = np.array([-1 if m == _ONLINE else transit.get(m, fallback) for m in mcat],
                           dtype=np.int32)
    transit_row = transit_cat[mk]
    online = transit_row < 0

    # opportunity: in a store, the last Monday on or before x = d - transit
    x = day - np.where(online, 0, transit_row)
    opportunity = np.where(online, day, x - (x + _MONDAY_SHIFT) % 7).astype(np.int32)

    unknown = opportunity < _WINDOW_START
    logistics = _logistics(con, transit, fallback, mk, mcat, uk, ucat, day)

    code = np.full(n, _PLANNING, dtype=np.int8)
    check = np.flatnonzero(~unknown)
    if len(check):
        in_dc, supply = _dc_and_supply_at_opportunity(con, uk[check], ucat, opportunity[check])
        sub = np.full(len(check), _PLANNING, dtype=np.int8)
        sub[supply] = _SUPPLY
        sub[in_dc & ~online[check]] = _ALLOCATION
        code[check] = sub
    code[unknown] = _UNKNOWN
    code[logistics] = _LOGISTICS

    out["cause"] = pd.Categorical.from_codes(code, categories=list(BRANCHES))
    out["opportunity"] = opportunity.astype("datetime64[D]").astype("datetime64[ns]")
    return out
