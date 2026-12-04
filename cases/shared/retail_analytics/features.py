"""Observable features of cell-days (the estimators' input).

`add(con, cell_days)` adds to the daily table's keys (`date`, `store_id`,
`product_id`) the features that can be read from the published tables alone. It
does not touch the hidden truth; it knows nothing of lost sales.

Features and their definitions:

    weekday              0 = Monday ... 6 = Sunday
    holiday              `calendar.is_holiday` (a day not in the calendar: False)
    black_friday         the day lies in a promotion with `type = 'black_friday'`
                         (the day's traffic flag; independent of the cell's scope)
    markdown_start_week  the day lies in the 7-day window starting on
                         `season.markdown_start` for the product's (season_code, wave)
                         (False for continuity products)
    markdown_rate        from the `price` panel, the row of the Monday of the day's
                         week; 0 if no row. Price lane: `ONL` -> online; in an Outlet
                         store on days >= the product's `exit_date` -> outlet;
                         otherwise mainline
    promotion_rate       the largest `discount_rate` of the promotions covering the
                         cell that day (0 if none). An empty scope covers all;
                         `scope_category`, `scope_line`, `scope_region` are
                         comma-separated lists matched against the product's
                         `category` / `line` and the store's `region`. A promotion
                         with a region scope does not cover online
    promotion_id         the promotion that gives promotion_rate (empty if none)
    discount_rate        max(markdown_rate, promotion_rate): the ticket discount
    age_days             day - the product's launch date (days); -1 for continuity
    line, category, subcategory, price_segment, size_order,
    list_price, cost_price           product attributes (float32, model features
                                     only; TRY totals in `lost_sales.summary` read
                                     `product` as float64)
    store_type, city, area_sqm       store attributes (ONL: type Online)
    channel              "online" (ONL) or "store"

Memory and speed: the input can reach 50-70 M rows. DuckDB builds only the small
dimension tables (product, store, promotion × day, price panel); spreading them over
the rows is numpy array indexing with `category` codes (no Python per row). Columns
come back in compact types: category, `float32` rates/prices, `int8` / `int16` /
`int32` small integers, `bool`. `columns` computes only the requested features
(memory stays bounded).

Categorical features take their categories in canonical order (`order`), so their
codes are the Turkish edition's codes.
"""

import duckdb
import numpy as np
import pandas as pd

from retail_analytics import order

FEATURES = [
    "weekday", "holiday", "black_friday", "markdown_start_week",
    "markdown_rate", "promotion_rate", "promotion_id", "discount_rate", "age_days",
    "line", "category", "subcategory", "price_segment", "size_order",
    "store_type", "city", "area_sqm", "channel", "list_price", "cost_price",
]

_PRODUCT_CATEGORIES = ("line", "category", "subcategory", "price_segment")
_LANES = ("mainline", "outlet", "online")
CHANNELS = ["store", "online"]           # codes 0, 1
_SENTINEL_DAY = np.int32(2_000_000_000)  # "never" (no exit date)


def _encode(series: pd.Series, ids: pd.Index, name: str) -> np.ndarray:
    """Turns a key column into the row position in the dimension table (int32).

    For a `category` column only the category list is mapped; no text comparison per
    row. A key missing from the dimension raises ValueError."""
    cat = series if isinstance(series.dtype, pd.CategoricalDtype) else series.astype("category")
    lookup = ids.get_indexer(cat.cat.categories)
    codes = cat.cat.codes.to_numpy()
    if (codes < 0).any():
        raise ValueError(f"{name}: empty key")
    used = np.bincount(codes, minlength=len(lookup)) > 0
    missing = cat.cat.categories[(lookup < 0) & used]
    if len(missing):
        raise ValueError(f"{name}: not in the dimension table: {list(missing[:5])}")
    return lookup.astype(np.int32)[codes]


def _category(series: pd.Series, kind: str) -> tuple[np.ndarray, pd.Index]:
    """From a dimension column: (row -> category code, categories); empty -1."""
    k = order.categorical(kind, series)
    return k.codes, k.categories


def _categorical(codes: np.ndarray, categories: pd.Index) -> pd.Categorical:
    return pd.Categorical.from_codes(codes, categories=categories)


def _day_number(column: str) -> str:
    """SQL: a date column as days since 1970-01-01."""
    return f"date_diff('day', date '1970-01-01', {column}::date)"


def _list_contains(scope: str, value: str) -> str:
    """SQL: the comma-separated scope list is empty or contains `value`."""
    return (f"(coalesce(trim({scope}), '') = '' or "
            f"list_contains(list_transform(string_split({scope}, ','), lambda x: trim(x)), "
            f"{value}))")


class _Computation:
    """Shared intermediate values of one `add` call; lazy per feature."""

    def __init__(self, con: duckdb.DuckDBPyConnection, cell_days: pd.DataFrame):
        self.con = con
        self.product = con.execute(f"""
            select u.product_id::varchar as product_id, u.option_id::varchar as option_id,
                   u.category::varchar as category, u.subcategory::varchar as subcategory,
                   u.line::varchar as line, u.price_segment::varchar as price_segment,
                   coalesce(u.size_order, -1)::int as size_order,
                   u.cost_price::float as cost_price, u.list_price::float as list_price,
                   coalesce({_day_number('u.launch_date')}, 0) as launch,
                   (u.launch_date is not null and u.season_code::varchar <> 'CONTINUITY') as ages,
                   coalesce({_day_number('u.exit_date')}, {int(_SENTINEL_DAY)}) as exit,
                   (u.season_code::varchar <> 'CONTINUITY' and s.markdown_start is not null)
                       as has_ms,
                   coalesce({_day_number('s.markdown_start')}, 0) as ms
            from product u
            left join season s on s.season_code::varchar = u.season_code::varchar
                              and s.wave = u.wave
            order by {order.sql('product_id', 'u.product_id::varchar')}
        """).fetchdf()
        self.store = con.execute(f"""
            select store_id::varchar as store_id, type::varchar as type, city::varchar as city,
                   region::varchar as region, area_sqm::int as area_sqm
            from store order by {order.sql('store_id', 'store_id::varchar')}
        """).fetchdf()
        self.pk = _encode(cell_days["product_id"], pd.Index(self.product["product_id"]),
                          "product_id")
        self.sk = _encode(cell_days["store_id"], pd.Index(self.store["store_id"]), "store_id")
        dates = cell_days["date"]
        day = dates.to_numpy().astype("datetime64[D]").astype(np.int64)
        self.day = day.astype(np.int32)
        del day
        self.d0 = int(self.day.min()) if len(self.day) else 0
        self.d1 = int(self.day.max()) if len(self.day) else 0
        self._cache: dict = {}

    def _once(self, key: str, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    # ------------------------------------------------------------- calendar

    def weekday(self) -> np.ndarray:
        # 1970-01-01 is a Thursday; Monday = 0
        return self._once("weekday", lambda: ((self.day + 3) % 7).astype(np.int8))

    def _day_flag(self, sql: str) -> np.ndarray:
        """Bool array over [d0, d1] for the day numbers the SQL returns."""
        flags = np.zeros(self.d1 - self.d0 + 1, dtype=bool)
        days = self.con.execute(sql).fetchnumpy()["day"].astype(np.int64)
        days = days[(days >= self.d0) & (days <= self.d1)]
        flags[days - self.d0] = True
        return flags

    def holiday(self) -> np.ndarray:
        flags = self._day_flag(
            f"select {_day_number('date')} as day from calendar where is_holiday")
        return flags[self.day - self.d0]

    def black_friday(self) -> np.ndarray:
        flags = self._day_flag(f"""
            select g.i as day from range({self.d0}, {self.d1 + 1}) g(i)
            where exists (select 1 from promotion k where k.type::varchar = 'black_friday'
                          and g.i between {_day_number('k.start_date')}
                                      and {_day_number('k.end_date')})""")
        return flags[self.day - self.d0]

    def markdown_start_week(self) -> np.ndarray:
        ms = self.product["ms"].to_numpy(np.int32)[self.pk]
        has = self.product["has_ms"].to_numpy(bool)[self.pk]
        diff = self.day - ms
        return has & (diff >= 0) & (diff < 7)

    # ------------------------------------------------------------- price

    def markdown_rate(self) -> np.ndarray:
        def make():
            options = pd.Index(sorted(self.product["option_id"].unique()))
            opt_p = options.get_indexer(self.product["option_id"]).astype(np.int32)
            m0 = self.d0 - (self.d0 + 3) % 7        # Monday of d0
            m1 = self.d1 - (self.d1 + 3) % 7
            nweek = (m1 - m0) // 7 + 1
            panel = np.zeros((len(options), nweek, len(_LANES)), dtype=np.float32)
            raw = self.con.execute(f"""
                select o.code as opt, ({_day_number('f.week_start')} - {m0}) // 7 as week,
                       case f.price_lane::varchar when 'mainline' then 0 when 'outlet' then 1
                                                  else 2 end as lane,
                       f.markdown_rate::float as rate
                from price f
                join (select option_id::varchar as o,
                             row_number() over (order by option_id::varchar) - 1 as code
                      from (select distinct option_id from product)) o
                  on o.o = f.option_id::varchar
                where {_day_number('f.week_start')} between {m0} and {m1}
            """).fetchnumpy()
            panel[raw["opt"], raw["week"], raw["lane"]] = raw["rate"]

            online = (self.store["type"] == "Online").to_numpy()[self.sk]
            outlet_s = (self.store["type"] == "Outlet").to_numpy()[self.sk]
            exit_ = self.product["exit"].to_numpy(np.int32)[self.pk]
            lane = np.where(online, 2, np.where(outlet_s & (self.day >= exit_), 1, 0)
                            ).astype(np.int32)
            week = (self.day - (self.day + 3) % 7 - m0) // 7
            return panel.reshape(-1)[(opt_p[self.pk] * nweek + week) * len(_LANES) + lane]
        return self._once("markdown_rate", make)

    # ---------------------------------------------------------- promotion

    def _promotion(self) -> tuple[np.ndarray, np.ndarray, pd.Index]:
        """(promotion rate per row, promotion code (-1 none), promotion ids)."""
        def make():
            cl = self.product[["category", "line"]].drop_duplicates().reset_index(drop=True)
            cl["code"] = np.arange(len(cl), dtype=np.int32)
            cl_p = (self.product[["category", "line"]]
                    .merge(cl, on=["category", "line"], how="left")["code"].to_numpy(np.int32))
            rg = self.store[["region"]].drop_duplicates().reset_index(drop=True)
            rg["code"] = np.arange(len(rg), dtype=np.int32)
            rg["onl"] = False
            # online is closed to promotions with a region scope: it gets its own key
            onl = pd.DataFrame({"region": ["\0ONL"], "code": [len(rg)], "onl": [True]})
            rg = pd.concat([rg, onl], ignore_index=True)
            rg_s = np.where((self.store["type"] == "Online").to_numpy(), len(rg) - 1,
                            rg.set_index("region")["code"].reindex(self.store["region"]).fillna(-1)
                            .to_numpy()).astype(np.int32)
            ids = order.categories("promotion_id", (
                r[0] for r in self.con.execute(
                    "select promotion_id::varchar from promotion").fetchall()))
            ncl, nrg, nday = len(cl), len(rg), self.d1 - self.d0 + 1
            rate = np.zeros(nday * ncl * nrg, dtype=np.float32)
            code = np.full(nday * ncl * nrg, -1, dtype=np.int16)

            self.con.register("_cl", cl)
            self.con.register("_rg", rg)
            try:
                raw = self.con.execute(f"""
                    select g.i - {self.d0} as gi, cl.code as cl, rg.code as rg,
                           k.promotion_id::varchar as pid, k.discount_rate::float as rate
                    from range({self.d0}, {self.d1 + 1}) g(i)
                    join promotion k
                      on g.i between {_day_number('k.start_date')} and {_day_number('k.end_date')}
                    cross join _cl cl
                    cross join _rg rg
                    where {_list_contains('k.scope_category', 'cl.category')}
                      and {_list_contains('k.scope_line', 'cl.line')}
                      and (coalesce(trim(k.scope_region), '') = ''
                           or (not rg.onl and {_list_contains('k.scope_region', 'rg.region')}))
                    qualify row_number() over (
                        partition by g.i, cl.code, rg.code
                        order by k.discount_rate desc,
                                 {order.sql('promotion_id', 'k.promotion_id::varchar')}) = 1
                """).fetchnumpy()
            finally:
                self.con.unregister("_cl")
                self.con.unregister("_rg")
            cell = (raw["gi"].astype(np.int64) * ncl + raw["cl"]) * nrg + raw["rg"]
            rate[cell] = raw["rate"]
            code[cell] = ids.get_indexer(raw["pid"]).astype(np.int16)

            row = ((self.day - self.d0) * np.int32(ncl) + cl_p[self.pk]) * np.int32(nrg) \
                + rg_s[self.sk]
            return rate[row], code[row], ids
        return self._once("promotion", make)

    def promotion_rate(self) -> np.ndarray:
        return self._promotion()[0]

    def promotion_id(self) -> pd.Categorical:
        _, code, ids = self._promotion()
        return _categorical(code, ids)

    def discount_rate(self) -> np.ndarray:
        return np.maximum(self.markdown_rate(), self.promotion_rate())

    # ------------------------------------------------------------- product

    def age_days(self) -> np.ndarray:
        launch = self.product["launch"].to_numpy(np.int32)[self.pk]
        ages = self.product["ages"].to_numpy(bool)[self.pk]
        return np.where(ages, self.day - launch, -1).astype(np.int16)

    def product_category(self, name: str) -> pd.Categorical:
        codes, categories = _category(self.product[name], name)
        return _categorical(codes[self.pk], categories)

    def size_order(self) -> np.ndarray:
        return self.product["size_order"].to_numpy(np.int16)[self.pk]

    def list_price(self) -> np.ndarray:
        return self.product["list_price"].to_numpy(np.float32)[self.pk]

    def cost_price(self) -> np.ndarray:
        return self.product["cost_price"].to_numpy(np.float32)[self.pk]

    # ----------------------------------------------------------- store

    def store_category(self, column: str, kind: str) -> pd.Categorical:
        codes, categories = _category(self.store[column], kind)
        return _categorical(codes[self.sk], categories)

    def area_sqm(self) -> np.ndarray:
        return self.store["area_sqm"].to_numpy(np.int32)[self.sk]

    def channel(self) -> pd.Categorical:
        onl = (self.store["type"] == "Online").to_numpy()[self.sk]
        return _categorical(onl.astype(np.int8), pd.Index(CHANNELS))


def add(con: duckdb.DuckDBPyConnection, cell_days: pd.DataFrame,
        columns: list[str] | None = None) -> pd.DataFrame:
    """Adds the features to the (date, store_id, product_id) keys of `cell_days`.

    If `columns` is given only those features are computed (None: all `FEATURES`);
    the returned frame holds the input columns in the same order and the requested
    features in `FEATURES` order. Row order and index are kept and the input is not
    changed (the columns are in a new frame; input columns are shared, not copied).
    `store_id` and `product_id` may be `category` or plain text; a key missing from
    the dimension tables raises ValueError."""
    if columns is None:
        wanted = list(FEATURES)
    else:
        unknown = [s for s in columns if s not in FEATURES]
        if unknown:
            raise ValueError(f"unknown feature column: {unknown}; valid: {FEATURES}")
        wanted = [s for s in FEATURES if s in set(columns)]

    h = _Computation(con, cell_days)
    makers = {
        "weekday": h.weekday, "holiday": h.holiday, "black_friday": h.black_friday,
        "markdown_start_week": h.markdown_start_week, "markdown_rate": h.markdown_rate,
        "promotion_rate": h.promotion_rate, "promotion_id": h.promotion_id,
        "discount_rate": h.discount_rate, "age_days": h.age_days, "size_order": h.size_order,
        "list_price": h.list_price, "cost_price": h.cost_price, "area_sqm": h.area_sqm,
        "channel": h.channel,
        "store_type": lambda: h.store_category("type", "store_type"),
        "city": lambda: h.store_category("city", "city"),
    }
    for name in _PRODUCT_CATEGORIES:
        makers[name] = lambda name=name: h.product_category(name)

    out = cell_days.copy(deep=False)
    for name in wanted:
        out[name] = makers[name]()
    return out


def transit_days(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Transit days from the DC per store: the most frequent `arrival_date − date`.

    Only shipment rows with source `DC` and an arrival date count; ties pick the
    smaller value. A store that never received a DC shipment (e.g. `ONL`) is not in
    the dictionary."""
    rows = con.execute("""
        select destination::varchar as store_id,
               date_diff('day', date::date, arrival_date::date) as days, count(*) as n
        from shipment
        where source::varchar = 'DC' and arrival_date is not null
          and destination::varchar <> 'DC'
        group by 1, 2
        qualify row_number() over (partition by destination::varchar order by count(*) desc,
                                   date_diff('day', date::date, arrival_date::date)) = 1
    """).fetchall()
    return {m: int(g) for m, g, _ in rows}
