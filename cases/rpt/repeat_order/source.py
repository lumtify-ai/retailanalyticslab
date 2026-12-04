"""Reads the published v4 tables; builds cell-week and option-week panels for the
seasonal options.

The whole analysis of the case stands on these two panels:

    cell_week     (store × SKU × weeks since launch)  sales, in-stock days, open days,
                  initial allocation units
    option_panel  (option × week)  chain totals (store + online sales) + Monday
                  snapshots (DC, store stock, carrying / in-stock stores)

The raw tables are read from the English `lumoda-v4.duckdb` through the shared
library's connection and clean views (`retail_analytics.source`): `clean_sales`
(the duplicated row drops) and `assortment` (phantom stock drops). This module does
not touch the hidden truth (`perakende_veri`, the referee).

WEEK DEFINITION. A seasonal product launches on a Monday; week h is the days
[launch + 7h, launch + 7h + 7). The in-stock days of week h are in the snapshot of
Monday (launch + 7(h+1)) of v4's `stock` table (`in_stock_days` counts the previous 7
days). The Monday snapshot of week h (DC, store stock) is the state at the start of
the week, before any movement of that day: at h = 0 the stores are still empty (the
initial allocation leaves at most 3 days before launch, arrives on launch day and
counts on that day).

DIFFERENCES FROM V3.
  * No lost-sales columns (cell-week and panel) and no `demand`: v4 publishes no
    lost-sales table. The true demand comes only from the referee (and from the
    engine's hidden truth); the estimators never see it.
  * `shipment` carries `destination` + `arrival_date`. Arrival at a store = a
    shipment whose destination is a store and whose arrival is filled; it is written
    to the week of its ARRIVAL date. In transit (arrival empty) does not count. The
    panel's `store_arrivals` is only `initial_allocation` + `replenishment` (outlet transfer,
    recall, manual / opening / closure transfers, customer returns to the DC stay
    out); there is no recall-to-DC type.
  * `dc_stock` is DAILY; only Monday snapshots enter the panel (summing the days
    would inflate it about 7 times). The loader reads only Mondays anyway;
    `option_panel` still filters by each option's launch day.
  * Online (`ONL`) sales enter the option panel's `sales` (the STR share) and also
    show as `online_sales`. They are not in the cell universe: online has no stock
    rows and gets no store allocation, so `cell_week` and `carrying_stores` do not
    see it.
  * Supplier fields (`repeat_order_weeks`, `moq_per_option`, `origin`, `specialism`)
    come from the supplier table through `product.supplier_id`; the initial buy is
    the sum of the `purchase_order` rows of type 'initial'.
  * The plan is not this module's job (not published; it comes from the `engine`).

The panels take a dictionary of tables; the same functions apply to the engine's
movement tables (same schema as the published ones).

ORDER. Rows are read and sorted in the canonical order (`ordering`): the English ids
sort differently from the Turkish ones and the panels' row order follows the read
order.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from retail_analytics import order
from retail_analytics import source as shared

from . import ordering

DATABASE = shared.DEFAULT_PATH

ONLINE = "ONL"
GAME_SEASONS = ("AW24", "SS25")
# Seasons fully visible in the window (2023-01-01 → 2025-12-31) from launch to
# markdown, chronological. AW22 is cut at the start of the window (launched in 2022),
# AW25's markdown is outside the window (2026-01-02).
FULL_SEASONS = ("SS23", "AW23", "SS24", "AW24", "SS25")

TABLES = (
    "store", "product", "season", "supplier", "purchase_order", "quality_control", "sales",
    "stock", "dc_stock", "shipment", "calendar",
)

# Shipment types that enter the panel's `store_arrivals` (DC to store)
SHIPPED_TYPES = ("initial_allocation", "replenishment")
# Purchase-order types
INITIAL, REPEAT = "initial", "repeat"

_STORE = order.sql("store_id", "store_id::varchar")
_PRODUCT = order.sql("product_id", "product_id::varchar")


def connect(path: Path | str | None = None):
    """Read-only connection to the v4 DuckDB file (shared `source.connect`)."""
    return shared.connect(path)


def past_seasons(game_season: str) -> tuple[str, ...]:
    """The seasons fully closed before the game season, chronological.

    AW24 → SS23, AW23, SS24; SS25 → SS23, AW23, SS24, AW24."""
    if game_season not in FULL_SEASONS:
        raise ValueError(f"{game_season} is not a full season; options: {FULL_SEASONS}")
    return FULL_SEASONS[:FULL_SEASONS.index(game_season)]


def _objects(df: pd.DataFrame) -> pd.DataFrame:
    """Turns DuckDB ENUM columns (pandas category) into plain string columns.

    Groupby / merge on category columns can produce unobserved combinations;
    `astype(object)` shares the category objects, so the memory cost is one pointer
    per row."""
    for k in df.columns:
        if isinstance(df[k].dtype, pd.CategoricalDtype):
            df[k] = df[k].astype(object)
    return df


def load(path: Path | str | None = None, seasons=FULL_SEASONS) -> dict[str, pd.DataFrame]:
    """A dictionary of clean tables from the published v4.

    Cleaning uses the shared views over the WHOLE table (the phantom signature looks
    at the whole stock history); then the movement tables are limited to the products
    of `seasons` (memory). `dc_stock` only Monday snapshots. The master tables
    (store, product, season, supplier, purchase_order, quality_control, calendar) come
    whole."""
    seasons = list(seasons)
    marks = ", ".join("?" * len(seasons))
    scope = f"(select product_id from product where season_code in ({marks}))"
    with connect(path) as con:
        cs = shared.clean_sales(con)
        cells = shared.assortment_cells(con)
        sql = {
            "sales": f"select * from {cs} where product_id in {scope} "
                     f"order by date, {_STORE}, {_PRODUCT}",
            "stock": f"select s.* from stock s join {cells} c using (store_id, product_id) "
                     f"where s.product_id in {scope} "
                     f"order by s.date, {order.sql('store_id', 's.store_id::varchar')}, "
                     f"{order.sql('product_id', 's.product_id::varchar')}",
            "dc_stock": f"select * from dc_stock where dayofweek(date) = 1 and product_id in {scope} "
                        f"order by date, {_PRODUCT}",
            "shipment": f"select * from shipment where product_id in {scope} "
                        f"order by date, {_PRODUCT}, {ordering.location_sql('destination::varchar')}",
        }
        t = {}
        for name in TABLES:
            if name in sql:
                t[name] = con.execute(sql[name], seasons).df()
            else:
                t[name] = con.execute(f"select * from {name}").df()
    return {name: _objects(df) for name, df in t.items()}


def clean(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Cleans a dictionary of tables with the shared views (duplicated sales, phantom
    stock).

    `load` uses the same views on the raw DuckDB; this function is for dictionary
    inputs (tests, outside tables). It must hold `sales`, `stock`, `shipment` and
    `product`."""
    import duckdb

    con = duckdb.connect()
    try:
        for name in ("sales", "stock", "shipment", "product"):
            con.register(name, t[name])
        cs = shared.clean_sales(con)
        cells = shared.assortment_cells(con)
        t = dict(t)
        t["sales"] = _objects(con.execute(
            f"select * from {cs} order by date, {_STORE}, {_PRODUCT}").df())
        t["stock"] = _objects(con.execute(
            f"select s.* from stock s join {cells} c using (store_id, product_id) "
            f"order by s.date, {order.sql('store_id', 's.store_id::varchar')}, "
            f"{order.sql('product_id', 's.product_id::varchar')}").df())
    finally:
        con.close()
    return t


def options(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The attributes of the seasonal options (from the tables only).

    Supplier fields (`repeat_order_weeks`, `moq_per_option`, `origin`, `specialism`,
    `initial_order_weeks`) come from the supplier table through
    `product.supplier_id`. `initial_buy` is the sum of the 'initial' rows of the
    `purchase_order` table — the number the chain knows from its own records.
    """
    product = t["product"]
    opt = product[product["season_code"] != "CONTINUITY"].drop_duplicates("option_id")[
        ["option_id", "model_code", "model_name", "colour", "gender", "category",
         "subcategory", "line", "season_code", "wave", "launch_date", "exit_date",
         "supplier_id", "cost_price", "list_price"]
    ].copy()
    season = t["season"].drop_duplicates("season_code")[["season_code", "markdown_start"]]
    opt = opt.merge(season, on="season_code", how="left")
    opt = opt.merge(
        t["supplier"][["supplier_id", "name", "country", "origin", "repeat_order_weeks",
                       "moq_per_option", "initial_order_weeks", "specialism"]].rename(
            columns={"name": "supplier"}),
        on="supplier_id", how="left",
    )
    po = t["purchase_order"]
    initial = po[po["type"] == INITIAL].groupby("option_id")["units"].sum()
    opt["initial_buy"] = opt["option_id"].map(initial).fillna(0).astype(int)
    opt["wave"] = opt["wave"].astype(int)
    for k in ("launch_date", "exit_date", "markdown_start"):
        opt[k] = pd.to_datetime(opt[k])
    # Planned selling weeks: launch to markdown start (in AW the markdown starts on a
    # Thursday; a fractional week)
    opt["selling_weeks"] = (opt["markdown_start"] - opt["launch_date"]).dt.days / 7.0
    return opt.reset_index(drop=True)


def _week(date: pd.Series, launch: pd.Series) -> np.ndarray:
    return ((date - launch).dt.days // 7).to_numpy()


def cell_week(t: dict[str, pd.DataFrame], opt: pd.DataFrame, seasons=FULL_SEASONS) -> pd.DataFrame:
    """The (store_id, product_id, h) panel, from launch to exit.

    sales                gross sales (returns excluded), physical stores; no online
    in_stock_days        days of week h with stock > 0 at opening (0–7)
    open_days            days of week h the cell was open (the exit day is closed)
    sales_full_price, open_full_price
                         the same for the days BEFORE the markdown start only. In AW
                         the markdown starts on a Thursday; that week's sales split
                         in two. The season demand (curve and censoring) is launch →
                         markdown start.
    initial_allocation   units the cell received (arrived) in the initial allocation
                         (the same on every week row)

    Cell universe: the store × SKU pairs seen (open) in the clean `stock` snapshot;
    ONL has no stock rows and is not in the universe.
    """
    opt = opt[opt["season_code"].isin(seasons)]
    product = t["product"][["product_id", "option_id"]].merge(
        opt[["option_id", "launch_date", "exit_date", "markdown_start"]], on="option_id"
    )

    stock = t["stock"].merge(product, on="product_id")
    stock = stock[(stock["date"] > stock["launch_date"]) & (stock["date"] <= stock["exit_date"])]
    stock = stock.assign(h=_week(stock["date"], stock["launch_date"]) - 1)
    cells = stock[["store_id", "product_id", "option_id", "launch_date", "exit_date",
                   "markdown_start"]].drop_duplicates(["store_id", "product_id"])

    last_h = ((cells["exit_date"] - cells["launch_date"]).dt.days + 6) // 7
    idx = np.repeat(np.arange(len(cells)), last_h.to_numpy())
    panel = cells.iloc[idx].reset_index(drop=True)
    panel["h"] = np.concatenate([np.arange(n) for n in last_h.to_numpy()])
    week_start = panel["launch_date"] + pd.to_timedelta(7 * panel["h"], unit="D")
    panel["open_days"] = np.clip((panel["exit_date"] - week_start).dt.days, 0, 7)
    panel["open_full_price"] = np.clip((panel["markdown_start"] - week_start).dt.days, 0, 7)

    sales = t["sales"][(t["sales"]["units"] > 0) & (t["sales"]["store_id"] != ONLINE)]
    keys = ["store_id", "product_id", "h"]
    s = _weekly_sales(sales, product, ["store_id", "product_id", "h"], "sales")
    panel = panel.merge(s.reset_index(), on=keys, how="left")
    panel = panel.merge(stock[keys + ["in_stock_days"]], on=keys, how="left")
    sv = t["shipment"]
    initial = sv[(sv["type"] == "initial_allocation") & sv["arrival_date"].notna()].groupby(
        ["destination", "product_id"])["units"].sum()
    initial = initial.rename("initial_allocation").reset_index().rename(
        columns={"destination": "store_id"})
    panel = panel.merge(initial, on=["store_id", "product_id"], how="left")
    for k in ("sales", "sales_full_price", "in_stock_days", "initial_allocation"):
        panel[k] = panel[k].fillna(0).astype(int)
    return panel[["store_id", "product_id", "option_id", "h", "sales", "in_stock_days",
                  "open_days", "sales_full_price", "open_full_price", "initial_allocation"]]


def _weekly_sales(sales: pd.DataFrame, product: pd.DataFrame, keys: list[str], name: str) -> pd.DataFrame:
    """Puts the positive sales rows into weeks between launch and exit; returns `name`
    (the week total) and `<name>_full_price` (only the days before the markdown)."""
    df = sales.merge(product, on="product_id")
    df = df[(df["date"] >= df["launch_date"]) & (df["date"] < df["exit_date"])]
    df = df.assign(h=_week(df["date"], df["launch_date"]),
                   _fp=np.where(df["date"] < df["markdown_start"], df["units"], 0))
    g = df.groupby(keys)
    return pd.concat([g["units"].sum().rename(name), g["_fp"].sum().rename(name + "_full_price")], axis=1)


def option_panel(t: dict[str, pd.DataFrame], opt: pd.DataFrame, cw: pd.DataFrame | None = None,
                 seasons=FULL_SEASONS) -> pd.DataFrame:
    """The (option_id, h) panel: chain totals and start-of-week snapshots.

    store_sales, online_sales, sales (= the sum of the two; the STR share),
    sales_full_price (days before markdown, store + online), in_stock_days and
    open_days (cell-days, stores only), store_arrivals (initial allocation + replenishment
    ARRIVING at stores, units; in the arrival week), dc_stock and store_stock (Monday
    morning of week h), carrying_stores (stores with an open cell), in_stock_stores
    (stores with stock in at least one size on Monday morning), cum_sales, cum_store_arrivals
    (to the end of week h).

    Goods in transit between the DC and the stores on Monday morning are not in the
    snapshot (they arrive that day, may have left on earlier days).
    """
    if cw is None:
        cw = cell_week(t, opt, seasons)
    opt = opt[opt["season_code"].isin(seasons)]
    p = cw.groupby(["option_id", "h"])[["sales", "sales_full_price", "in_stock_days",
                                        "open_days"]].sum().reset_index()
    p = p.rename(columns={"sales": "store_sales", "sales_full_price": "store_sales_full_price"})
    p = p.merge(opt[["option_id", "launch_date"]], on="option_id")
    p["h_start"] = p["launch_date"] + pd.to_timedelta(7 * p["h"], unit="D")

    product = t["product"][["product_id", "option_id"]].merge(
        opt[["option_id", "launch_date", "exit_date", "markdown_start"]], on="option_id")

    # Online sales: no stock rows, not in the cell universe; they enter the option's sales
    onl = t["sales"][(t["sales"]["units"] > 0) & (t["sales"]["store_id"] == ONLINE)]
    o = _weekly_sales(onl, product, ["option_id", "h"], "online_sales").reset_index()
    p = p.merge(o, on=["option_id", "h"], how="left")
    for k in ("online_sales", "online_sales_full_price"):
        p[k] = p[k].fillna(0).astype(int)
    p["sales"] = p["store_sales"] + p["online_sales"]
    p["sales_full_price"] = p["store_sales_full_price"] + p["online_sales_full_price"]
    p = p.drop(columns=["store_sales_full_price", "online_sales_full_price"])

    sv = t["shipment"]
    shipped = sv[sv["type"].isin(SHIPPED_TYPES) & sv["arrival_date"].notna()].merge(product, on="product_id")
    shipped = shipped[shipped["arrival_date"] >= shipped["launch_date"]]
    shipped = shipped.assign(h=_week(shipped["arrival_date"], shipped["launch_date"]))
    p = p.merge(shipped.groupby(["option_id", "h"])["units"].sum().rename("store_arrivals").reset_index(),
                on=["option_id", "h"], how="left")

    def _snapshot(df):
        df = df.merge(product[["product_id", "option_id", "launch_date"]], on="product_id")
        df = df[df["date"] >= df["launch_date"]]
        return df.assign(h=_week(df["date"], df["launch_date"]))

    # From the daily DC stock only the Monday snapshots (launch day is a Monday)
    d = _snapshot(t["dc_stock"])
    d = d[(d["date"] - d["launch_date"]).dt.days % 7 == 0]
    dc = d.groupby(["option_id", "h"])["units"].sum().rename("dc_stock")
    ms = _snapshot(t["stock"])
    ms = ms[(ms["date"] - ms["launch_date"]).dt.days % 7 == 0]
    store_opt = ms.groupby(["option_id", "h", "store_id"])["units"].sum().reset_index()
    summary = store_opt.groupby(["option_id", "h"]).agg(
        store_stock=("units", "sum"),
        in_stock_stores=("units", lambda a: int((a > 0).sum())),
    )
    carrying = cw.groupby("option_id")["store_id"].nunique().rename("carrying_stores")
    p = p.merge(dc.reset_index(), on=["option_id", "h"], how="left")
    p = p.merge(summary.reset_index(), on=["option_id", "h"], how="left")
    p = p.merge(carrying.reset_index(), on="option_id", how="left")
    for k in ("store_arrivals", "dc_stock", "store_stock", "in_stock_stores"):
        p[k] = p[k].fillna(0).astype(int)
    p = ordering.sort_frame(p, [("option_id", "option_id"), "h"]).reset_index(drop=True)
    p["cum_sales"] = p.groupby("option_id")["sales"].cumsum()
    p["cum_store_arrivals"] = p.groupby("option_id")["store_arrivals"].cumsum()
    return p.drop(columns="launch_date")


def before_date(t: dict[str, pd.DataFrame], limit) -> dict[str, pd.DataFrame]:
    """Cuts the tables to the morning of day `limit`: what is known by then.

    Movements (sales, shipments) the days before `limit`; Monday snapshots (stock,
    dc_stock) including `limit` — the snapshot is taken before any movement of the
    day and is at hand on the decision morning.

    Future information is cut too: the `arrival_date` of a shipment not arrived by
    `limit` and the `actual_delivery` of an order not delivered by `limit` are
    emptied (in transit / pending; the departure and the order are known, the arrival
    is not); the planned delivery is known when the order is placed and stays.
    Quality control is cut by its delivery date.

    The base of the leak shield: everything learnt for a game season (curve,
    calibration) is learnt from these cut tables. The master tables (product, season,
    supplier, store) are known in advance like the calendar and are not cut. Orders
    are cut by their order date.
    """
    limit = pd.Timestamp(limit)
    t = dict(t)
    t["sales"] = t["sales"][t["sales"]["date"] < limit].reset_index(drop=True)
    sv = t["shipment"][t["shipment"]["date"] < limit].copy()
    sv["arrival_date"] = sv["arrival_date"].where(sv["arrival_date"] < limit, pd.NaT)
    t["shipment"] = sv.reset_index(drop=True)
    for name in ("stock", "dc_stock"):
        t[name] = t[name][t[name]["date"] <= limit].reset_index(drop=True)
    po = t["purchase_order"][t["purchase_order"]["order_date"] < limit].copy()
    po["actual_delivery"] = po["actual_delivery"].where(po["actual_delivery"] < limit, pd.NaT)
    t["purchase_order"] = po.reset_index(drop=True)
    if "quality_control" in t:
        k = t["quality_control"]
        t["quality_control"] = k[k["delivery_date"] < limit].reset_index(drop=True)
    return t


def season_start(t: dict[str, pd.DataFrame], season_code: str) -> pd.Timestamp:
    s = t["season"]
    return pd.Timestamp(s.loc[s["season_code"] == season_code, "launch_date"].min())
