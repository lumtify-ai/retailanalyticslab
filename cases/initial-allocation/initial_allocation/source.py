"""Reading from the published v4 data, the cell map, daily sales / in-stock matrices.

Rule: this module does not touch the hidden truth (`perakende_veri`), the engine
(`initial_allocation.engine`) or the referee. The data are read from the English
`lumoda-v4.duckdb` (or `LUMODA_V4_DB`) through the shared library's connection; the map
reads only the public fields of the world object the caller hands over (`stores`,
`products`, `options`, `seasons`, `calendar`, `cell_*`, `sku_option`; the generator's
hidden fields and the engine's `native` world are never read).

**Day axis.** The world's day index: 0 = the first day of `calendar` (2022-07-04 in v4,
the start of the warm-up; a Monday), in `calendar` row order. The published tables start
only on 2023-01-01; earlier days have no rows and stay 0 / `False` in the matrices ("no
data", not a stockout).

**Daily matrices** (`daily_matrices`): `[day, C]`, C = the world's cell count (ONL
included). The same meaning as the engine's `View.sales_history` / `in_stock_history`,
but built from the published tables:

    sales      the gross (positive) rows of `sales`; returns (negative rows) are not
               netted; a duplicated row counts once (the shared `clean_sales`). In a
               physical cell a sale from the shelf, in ONL a sale from the DC. `int16`
               (as `View.sales_history`).
    in_stock   the cell-day's stock before sales > 0.

Rebuilding the in-stock day. The published `stock` table is only the Monday-morning
snapshot; daily stock is derived from it. That derivation lives in the shared
`retail_analytics.stock` module (`daily_store`: snapshot + arrivals − departures − the
earlier days' net sales; `daily_online`: the next morning's DC stock + the day's net online
sales) and this module calls it unchanged; it does not write its own rebuild. So
"in stock" is the same definition as `day_state != 'out_of_stock'` in the RPT and
warehouse-to-store cases' daily table and as the engine's `in_stock_history` (shelf
before sales > 0; `View.before_sales_history` > 0); a sold-out day (shelf emptied during
the day) counts as in stock. The only difference is eligibility: a cell-day the shared
table does not count as eligible (a week that is not full, a closed store, before launch,
outside the assortment, a cell never stocked) stays `False`; the engine's flag could be
`True` there if the shelf > 0. Two eligibility rules look at the whole table (independent
of `end`): whether the cell's next Monday snapshot exists and "a cell never stocked" (the
stock value itself never uses a day after `end`).

`tables` may be a run's `tables` or `published_tables(con)`; the tables needed are
`DAILY_TABLES`.

ORDER. Nothing here sorts ids or labels: the cell axis follows the world's cell arrays
(the same row order in both editions), `_CellIndex` keeps the order of first appearance,
and the matrices are filled by assignment.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from retail_analytics import source as shared
from retail_analytics import stock

from initial_allocation import constants

DATABASE = shared.DEFAULT_PATH

# The tables the daily stock rebuild reads (the shared `stock`, `clean_sales`, `assortment_cells`)
DAILY_TABLES = ("sales", "stock", "shipment", "store", "store_event", "product", "dc_stock",
                "purchase_order")
_NAME = re.compile(r"^[a-z_]+$")
_ISTANBUL = "Istanbul"


def connect(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """A read-only connection to the v4 DuckDB file (the shared `source.connect`)."""
    return shared.connect(path)


def published_tables(con, names: Sequence[str] = DAILY_TABLES) -> dict[str, pd.DataFrame]:
    """Reads the `names` tables as DataFrames (name -> table, in `names` order).

    In the big tables ids come as `category` (DuckDB ENUM); `daily_matrices` uses them as
    they are."""
    for name in names:
        if not _NAME.match(name):
            raise ValueError(f"invalid table name: {name!r}")
    return {name: con.execute(f"select * from {name}").df() for name in names}


# ---------------------------------------------------------------------------
# Cell map
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CellMap:
    """Read-only index arrays the policies use (only from the world's public fields).

    `eq=False`: field-by-field `==` on array fields is ambiguous; equality and `hash` are
    by identity.

    Index spaces: cell `c` [C], SKU `s` [S], option `o` [O], store `m` [M].

    cell_store, cell_option, cell_sku  [C]  the cell's store / option / SKU index
    cell_online                        [C]  bool; an ONL cell
    sku_option                         [S]  the SKU's option index
    sku_size_order                     [S]  the SKU's size order (1..; `products.size_order`)
    option_line, option_season         [O]  the option's line / season code (str)
    option_wave                        [O]  the option's wave (1..3; continuity stock 0)
    store_istanbul                     [M]  bool; the city is Istanbul (Ali; Anatolia Veli)
    store_physical                     [M]  bool; ONL and Outlet-type stores excluded
    """

    cell_store: np.ndarray
    cell_option: np.ndarray
    cell_sku: np.ndarray
    cell_online: np.ndarray
    sku_option: np.ndarray
    sku_size_order: np.ndarray
    option_line: np.ndarray
    option_season: np.ndarray
    option_wave: np.ndarray
    store_istanbul: np.ndarray
    store_physical: np.ndarray

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            a = getattr(self, name).view()
            a.flags.writeable = False
            object.__setattr__(self, name, a)


def build_map(w) -> CellMap:
    """Builds the map from the world's public fields (the arrays are copies; it does not
    stay tied to `w`)."""
    o, m = w.options, w.stores
    kind = m["type"].astype(str).to_numpy()
    return CellMap(
        cell_store=np.array(w.cell_store, dtype=np.int64),
        cell_option=np.array(w.cell_option, dtype=np.int64),
        cell_sku=np.array(w.cell_sku, dtype=np.int64),
        cell_online=np.array(w.cell_online, dtype=bool),
        sku_option=np.array(w.sku_option, dtype=np.int64),
        sku_size_order=w.products["size_order"].to_numpy().astype(np.int64),
        option_line=o["line"].to_numpy().astype(str),
        option_season=o["season_code"].to_numpy().astype(str),
        option_wave=o["wave"].fillna(0).to_numpy().astype(np.int64),
        store_istanbul=(m["city"].astype(str) == _ISTANBUL).to_numpy(dtype=bool),
        store_physical=~np.isin(kind, ("Online", "Outlet")),
    )


def game_options(w, season: str) -> np.ndarray:
    """The indexes of `season`'s `LINE` (Collection) options (in `options` row order)."""
    o = w.options
    return np.flatnonzero((o["line"].astype(str) == constants.LINE).to_numpy()
                          & (o["season_code"].astype(str) == season).to_numpy()).astype(np.int64)


def early_cutoff(w, season: str) -> pd.Timestamp:
    """The latest cutoff of the early demand window: the season's `markdown_start` − 29 days.

    Markdown can start 28 days before the markdown start; the cutoff is one day earlier
    (SS25: 2025-06-30 − 29 = 2025-06-01). `KeyError` if `season` does not exist."""
    s = w.seasons
    md = s.loc[s["season_code"].astype(str) == season, "markdown_start"].unique()
    if len(md) == 0:
        raise KeyError(season)
    if len(md) > 1:
        raise ValueError(f"{season}: the waves carry different markdown_start dates")
    return pd.Timestamp(md[0]).normalize() - pd.Timedelta(days=constants.EARLY_CUTOFF_DAYS)


# ---------------------------------------------------------------------------
# Daily matrices
# ---------------------------------------------------------------------------


def cell_key(w) -> pd.Index:
    """The world's cell axis: `"store_id|product_id"` strings, in `cell_store` /
    `cell_sku` order (from the `w.stores`, `w.products` tables)."""
    m = w.stores["store_id"].to_numpy().astype(str)[np.asarray(w.cell_store)]
    u = w.products["product_id"].to_numpy().astype(str)[np.asarray(w.cell_sku)]
    return pd.Index(np.char.add(np.char.add(m, "|"), u))


class _CellIndex:
    """From (store_id, product_id) ids to the cell index; outside the universe −1."""

    def __init__(self, key: pd.Index):
        parts = key.to_series().str.split("|", n=1, expand=True)
        self.stores = pd.Index(pd.unique(parts[0]))
        self.products = pd.Index(pd.unique(parts[1]))
        self.table = np.full((len(self.stores), len(self.products)), -1, dtype=np.int64)
        self.table[self.stores.get_indexer(parts[0]), self.products.get_indexer(parts[1])] = (
            np.arange(len(key)))

    def _match(self, mi: np.ndarray, ui: np.ndarray) -> np.ndarray:
        out = np.full(len(mi), -1, dtype=np.int64)
        known = (mi >= 0) & (ui >= 0)
        out[known] = self.table[mi[known], ui[known]]
        return out

    def cell(self, store, product) -> np.ndarray:
        """store / product: id arrays (str)."""
        return self._match(self.stores.get_indexer(store), self.products.get_indexer(product))

    def categorical(self, store: pd.Categorical, product: pd.Categorical) -> np.ndarray:
        """From category codes (millions of rows): maps the categories once."""
        mk = self.stores.get_indexer(pd.Index(store.categories.astype(str)))
        uk = self.products.get_indexer(pd.Index(product.categories.astype(str)))
        return self._match(mk[store.codes], uk[product.codes])


def _years(start: pd.Timestamp, last: pd.Timestamp):
    """Splits [start, last] into calendar years (memory: a yearly daily table)."""
    for year in range(start.year, last.year + 1):
        yield max(start, pd.Timestamp(year, 1, 1)), min(last, pd.Timestamp(year, 12, 31))


def daily_matrices(tables: Mapping[str, pd.DataFrame], w, end: pd.Timestamp
                   ) -> tuple[np.ndarray, np.ndarray]:
    """`(sales int16 [day, C], in_stock bool [day, C])` of the days before `end` (excluded).

    Day 0 = the first day of the world's `calendar`; the row count is `end − calendar[0]`
    days. Definitions in the module note. `ValueError` if `end` is outside the calendar
    (`end < calendar[0]` or `end > calendar[-1] + 1`). The cell axis is `cell_key(w)`; a
    row outside the key's universe (a phantom cell) drops silently."""
    missing = [name for name in DAILY_TABLES if name not in tables]
    if missing:
        raise KeyError(f"tables missing: {missing}")
    day0 = pd.Timestamp(w.calendar["date"].iloc[0]).normalize()
    end = pd.Timestamp(end).normalize()
    n = (end - day0).days
    if not 0 <= n <= len(w.calendar):
        raise ValueError(f"end ({end.date()}) is outside the world calendar ({day0.date()}, "
                         f"{len(w.calendar)} days)")
    key = cell_key(w)
    sales = np.zeros((n, len(key)), dtype=np.int16)
    in_stock = np.zeros((n, len(key)), dtype=bool)
    if n == 0:
        return sales, in_stock
    last = end - pd.Timedelta(days=1)
    idx = _CellIndex(key)

    con = duckdb.connect(":memory:")
    try:
        for name in DAILY_TABLES:
            con.register(name, tables[name])
        cs = shared.clean_sales(con)
        for start_y, last_y in _years(day0, last):
            df = con.execute(f"""
                select (date::date - date '{day0.date()}')::int as d, store_id::varchar as m,
                       product_id::varchar as u, sum(units)::bigint as units
                from {cs} where units > 0 and date::date between date '{start_y.date()}' and date '{last_y.date()}'
                group by 1, 2, 3
            """).df()
            h = idx.cell(df["m"].to_numpy().astype(str), df["u"].to_numpy().astype(str))
            known = h >= 0
            units = df["units"].to_numpy()[known]
            if units.size and units.max() > np.iinfo(np.int16).max:
                raise OverflowError("a cell-day's sales exceed int16")
            # (day, store, product) is unique in the query; assignment equals summing
            sales[df["d"].to_numpy()[known], h[known]] = units
            del df

        first = tables["stock"]["date"].min()
        if pd.notna(first):       # without snapshots in-stock cannot be built anywhere
            for start_y, last_y in _years(max(day0, pd.Timestamp(first).normalize()), last):
                for build in (stock.daily_store, stock.daily_online):   # one after the other: the tables are big
                    table = build(con, start_y.date(), last_y.date())
                    h = idx.categorical(table["store_id"].array, table["product_id"].array)
                    d = (table["date"] - day0).dt.days.to_numpy()
                    state = table["day_state"].cat
                    known = (h >= 0) & (state.codes.to_numpy() != state.categories.get_loc("out_of_stock"))
                    in_stock[d[known], h[known]] = True
                    del table
    finally:
        con.close()
    return sales, in_stock
