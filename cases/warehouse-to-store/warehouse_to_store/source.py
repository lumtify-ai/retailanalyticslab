"""Reading from the published v4 data and a cell map from the world's public fields.

Two jobs, one rule: this module does not touch the hidden truth (`perakende_veri`), the
engine (`warehouse_to_store.engine`) or the referee. The data are read from the English
`lumoda-v4.duckdb` (or `LUMODA_V4_DB`) through the shared library's connection and clean
views; the map reads only the public fields of the world object the caller hands over
(`cell_*`, `sku_option`, `sku_size_share`, `options`, `products`).

**Data.**

    physical_stores      84 physical stores; Ali (Istanbul) / Veli (Anatolia) split `istanbul`
    weekly_replenishment
                         `replenishment` shipments from the DC to physical stores, weekly
                         by departure Monday
    active_options       options with a life span overlapping the window (with line)
    line_map             option -> line

**Daily matrices** (`[day, C]`, C = the world's cell count, ONL cells included). The
same meaning as the engine's `View.sales_history` / `in_stock_history`; Task 7's offline
path is built from them:

    daily_sales_matrix      gross sales (positive rows; returns are not netted) over
                            `clean_sales`, so a duplicated row counts once. In a physical
                            cell a sale from the shelf, in ONL a sale from the DC.
    daily_in_stock_matrix   stock before sales > 0. A physical cell by the
                            `stock.daily_store` definition, ONL by `stock.daily_online`;
                            a cell-day the shared table does not count as eligible (a
                            week that is not full, a closed store, before launch, outside
                            the assortment) `False`.

The matrices' cell axis is the `"store_id|product_id"` order of `cell_key(w)`; a row
outside the key's universe drops silently.

**Cell map** (`build_cell_map`): read-only index arrays, built once so that the policies
do not derive cell / store–option / SKU / option indexes on every call.

ORDER. Store and option lists are read in canonical order (`retail_analytics.order`):
English store ids and option ids sort differently from the Turkish ones, and these lists'
order (`physical_stores`, `active_options`, `line_map`) is the order downstream code
iterates in. Everything else here is indexed by the world's cell axis.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from retail_analytics import order, stock
from retail_analytics import source as shared

DATABASE = shared.DEFAULT_PATH
ONLINE = "ONL"


def connect(path: Path | str | None = None):
    """A read-only connection to the v4 DuckDB file (the shared `source.connect`)."""
    return shared.connect(path)


def _day(d) -> date:
    return pd.Timestamp(d).date()


# ---------------------------------------------------------------------------
# Store, option, replenishment
# ---------------------------------------------------------------------------


def physical_stores(con) -> pd.DataFrame:
    """The stores except online: `store_id, name, city, region, istanbul`.

    `istanbul`: Ali's store if the city is Istanbul, otherwise Veli's. The split is made
    on the city; the Marmara region is wider than Istanbul (Bursa, Kocaeli)."""
    df = con.execute(f"""
        select store_id::varchar as store_id, name::varchar as name, city::varchar as city,
               region::varchar as region
        from store where type::varchar <> 'Online' order by {order.sql("store_id", "store_id::varchar")}
    """).df()
    df["istanbul"] = (df["city"] == "Istanbul").to_numpy(dtype=bool)
    return df


def weekly_replenishment(con, start, end) -> pd.DataFrame:
    """`replenishment` shipments departing in `[start, end]` whose destination is a physical
    store.

    Columns: `week` (the departure Monday, Timestamp), `units`. Destinations DC or ONL,
    and the `initial_allocation` / `outlet_transfer` / transfer types, do not count. A
    shipment still in transit (empty arrival date) counts in its departure week."""
    df = con.execute("""
        select date_trunc('week', s.date)::date as week, sum(s.units)::bigint as units
        from shipment s join store m on m.store_id::varchar = s.destination::varchar
        where s.type::varchar = 'replenishment' and m.type::varchar <> 'Online'
          and s.date::date between ? and ?
        group by 1 order by 1
    """, [_day(start), _day(end)]).df()
    df["week"] = pd.to_datetime(df["week"])
    return df


def active_options(con, start, end) -> pd.DataFrame:
    """Options whose life span overlaps `[start, end]`: `option_id, line`.

    Active: `launch_date <= end` and (`exit_date` empty or `> start`). Basic and NOS have
    no exit (continuous)."""
    return con.execute(f"""
        select option_id::varchar as option_id, any_value(line::varchar) as line
        from product
        where launch_date::date <= ? and (exit_date is null or exit_date::date > ?)
        group by option_id order by {order.sql("option_id", "option_id::varchar")}
    """, [_day(end), _day(start)]).df()


def line_map(con) -> dict[str, str]:
    """option_id -> line (every option; in canonical option order)."""
    return dict(con.execute(
        "select option_id::varchar, any_value(line::varchar) from product group by option_id "
        f"order by {order.sql('option_id', 'option_id::varchar')}"
    ).fetchall())


# ---------------------------------------------------------------------------
# Daily matrices
# ---------------------------------------------------------------------------


def cell_key(w) -> pd.Index:
    """The world's cell axis: `"store_id|product_id"` strings in `cell_store` /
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

    def cell(self, store, product) -> np.ndarray:
        """store / product: id arrays (str), not category codes."""
        mi, ui = self.stores.get_indexer(store), self.products.get_indexer(product)
        out = np.full(len(mi), -1, dtype=np.int64)
        known = (mi >= 0) & (ui >= 0)
        out[known] = self.table[mi[known], ui[known]]
        return out

    def categorical(self, store: pd.Categorical, product: pd.Categorical) -> np.ndarray:
        """From category codes (millions of rows): maps the categories once."""
        mk = self.stores.get_indexer(pd.Index(store.categories.astype(str)))
        uk = self.products.get_indexer(pd.Index(product.categories.astype(str)))
        mi, ui = mk[store.codes], uk[product.codes]
        out = np.full(len(mi), -1, dtype=np.int64)
        known = (mi >= 0) & (ui >= 0)
        out[known] = self.table[mi[known], ui[known]]
        return out


def _n_days(start: date, end: date) -> int:
    n = (end - start).days + 1
    if n < 1:
        raise ValueError(f"end ({end}) is before start ({start})")
    return n


def daily_sales_matrix(con, w_cell_key: pd.Index, start, end) -> np.ndarray:
    """int32 `[day, C]` gross sales, day 0 = `start`, `[start, end]` inclusive.

    Over `clean_sales`: a duplicated row counts once, a return (negative row) is not
    netted. A sale of a cell outside the key's universe (phantom) is dropped."""
    start, end = _day(start), _day(end)
    n, C = _n_days(start, end), len(w_cell_key)
    cs = shared.clean_sales(con)
    df = con.execute(f"""
        select (date::date - date '{start}')::int as d, store_id::varchar as m, product_id::varchar as u,
               sum(units)::int as units
        from {cs} where units > 0 and date::date between date '{start}' and date '{end}'
        group by 1, 2, 3
    """).df()
    out = np.zeros((n, C), dtype=np.int32)
    h = _CellIndex(w_cell_key).cell(df["m"].to_numpy().astype(str), df["u"].to_numpy().astype(str))
    known = h >= 0
    # (day, store, product) is unique in the query; assignment equals summing
    out[df["d"].to_numpy()[known], h[known]] = df["units"].to_numpy()[known]
    return out


def daily_in_stock_matrix(con, w_cell_key: pd.Index, start, end) -> np.ndarray:
    """bool `[day, C]`: the cell-day's stock before sales > 0 (`day_state != 'out_of_stock'`).

    Physical cells by `stock.daily_store`, ONL by `stock.daily_online`. A cell-day the
    shared table does not count as eligible is `False`."""
    start, end = _day(start), _day(end)
    n, C = _n_days(start, end), len(w_cell_key)
    idx = _CellIndex(w_cell_key)
    out = np.zeros((n, C), dtype=bool)
    for build in (stock.daily_store, stock.daily_online):   # one after the other: the tables are big
        table = build(con, start, end)
        h = idx.categorical(table["store_id"].array, table["product_id"].array)
        d = ((table["date"] - pd.Timestamp(start)).dt.days).to_numpy()
        state = table["day_state"].cat
        known = (h >= 0) & (state.codes.to_numpy() != state.categories.get_loc("out_of_stock"))
        out[d[known], h[known]] = True
    return out


# ---------------------------------------------------------------------------
# Cell map
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CellMap:
    """Read-only index arrays the policies use (only from the world's public fields).

    `eq=False`: field-by-field `==` on array fields is ambiguous; equality and `hash`
    are by identity.

    Index spaces: cell `c` [C], store–option pair `pair` [OC], SKU `s` [S], option `o`
    [O], store `m`.

    cell_store, cell_option, cell_sku      [C]  the cell's store / option / SKU index
    cell_online                            [C]  bool; an ONL cell
    pair                                   [C]  the cell's store–option pair index
    pair_store, pair_option                [OC] the pair's store / option index
                                                (pairs in increasing `(store, option)` order)
    pair_online                            [OC] bool; an ONL pair (physical pairs `~pair_online`)
    sku_option                             [S]  the SKU's option index
    line                                   [O]  the option's line (str)
    option_category                        [O]  the option's category (str)
    option_size_set                        [O]  the option's size set (str; "Women's Alpha", "One Size", ...)
    sku_size                               [S]  the SKU's size order (1..; `products.size_order`)
    sku_size_share                         [S]  the chain size-curve share (sums to 1 within an option)

    The last four fields are for the size split (`need`): a store's options in the same
    category and size set are pooled at the same size order.
    """

    cell_store: np.ndarray
    cell_option: np.ndarray
    cell_sku: np.ndarray
    cell_online: np.ndarray
    pair: np.ndarray
    pair_store: np.ndarray
    pair_option: np.ndarray
    pair_online: np.ndarray
    sku_option: np.ndarray
    line: np.ndarray
    option_category: np.ndarray
    option_size_set: np.ndarray
    sku_size: np.ndarray
    sku_size_share: np.ndarray

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            a = getattr(self, name).view()
            a.flags.writeable = False
            object.__setattr__(self, name, a)


def build_cell_map(w) -> CellMap:
    """Builds a cell map from the world's public fields (`cell_*`, `sku_option`,
    `sku_size_share`, `options`, `products`).

    `w` is a world object (this module does not import `perakende_veri`); it does not
    touch the hidden fields (`lam`, hidden `*`, elasticities, ...). Pairs are numbered by
    store and option index (the world's row order, the same in both editions), not by
    id."""
    hm = np.asarray(w.cell_store, dtype=np.int64)
    ho = np.asarray(w.cell_option, dtype=np.int64)
    O = len(w.options)
    pairs, pair = np.unique(hm * O + ho, return_inverse=True)
    cell_online = np.asarray(w.cell_online, dtype=bool)
    pair_online = np.zeros(len(pairs), dtype=bool)
    pair_online[pair] = cell_online
    return CellMap(
        cell_store=hm.copy(), cell_option=ho.copy(), cell_sku=np.asarray(w.cell_sku, dtype=np.int64).copy(),
        cell_online=cell_online.copy(), pair=pair.reshape(-1).astype(np.int64),
        pair_store=pairs // O, pair_option=pairs % O, pair_online=pair_online,
        sku_option=np.asarray(w.sku_option, dtype=np.int64).copy(),
        line=w.options["line"].to_numpy().astype(str),
        option_category=w.options["category"].to_numpy().astype(str),
        option_size_set=w.options["size_set"].to_numpy().astype(str),
        sku_size=w.products["size_order"].to_numpy().astype(np.int64),
        sku_size_share=np.asarray(w.sku_size_share, dtype=float).copy(),
    )
