"""Reading the published v4 data, the case's scope and the five-size SKUs.

Rule: this module does not touch the hidden truth (`perakende_veri`, the hidden store table,
the size shift) or the referee (AST lock, `tests/test_leak.py`). The data is read from the
English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`) through the shared library's
connection.

**Scope** (`scope`). The stores that receive packs on the decision day are the Store
clustering case's scope (`store_clustering.source.scope`): physical stores that are not
outlets and meet Initial allocation's candidate definition; 69 candidates on the SS25 decision
day. The same stores in the same order: Store clustering, Initial allocation and this case
compare the same set of stores. Here only the columns are chosen:

    istanbul        an Istanbul store (Ali's stores; the rest of Türkiye is Veli's)
    history_weeks   completed weeks with gross sales up to the decision day
    new             history_weeks below Store clustering's threshold
                    (`store_clustering.constants.HISTORY_WEEKS_THRESHOLD`); for information
                    only. `curve` decides whether a curve is readable (Ruling R7: five-size
                    sales in the window n ≥ `constants.CURVE_MIN_UNITS`); a `new` store that
                    has sold enough (S041) gets its own curve

`five_size`: the SKUs a size curve is defined on. Accessories and one-size sets (One Size)
are left out; what remains are the SKUs of the sets with `SIZE_COUNT` sizes (size_order 1..5).
"""

import re
from collections.abc import Sequence
from pathlib import Path

import duckdb
import pandas as pd
from retail_analytics import source as shared
from store_clustering import source as clustering_source

from size_and_pack import constants

DATABASE = shared.DEFAULT_PATH

_NAME = re.compile(r"^[a-z_]+$")
HIDDEN_TABLE_PREFIX = "hidden_"     # the hidden truth's tables (only the referee reads them); a deny list
ACCESSORIES = "Accessories"

SCOPE_COLUMNS = ["store_id", "name", "city", "region", "istanbul", "type", "area_sqm", "latitude",
                 "history_weeks", "new"]


def connect(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Read-only connection to the v4 DuckDB file (the shared `source.connect`)."""
    return shared.connect(path)


def published_tables(con, names: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Reads the `names` tables as DataFrames (name -> table, in `names` order).

    In the big tables ids come as `category` (DuckDB ENUM). A table name with the `hidden_`
    prefix is refused (a line of defence; the published data has none anyway)."""
    for name in names:
        if not _NAME.match(name):
            raise ValueError(f"invalid table name: {name!r}")
        if name.startswith(HIDDEN_TABLE_PREFIX):
            raise ValueError(f"a hidden table cannot be read: {name!r}")
    return {name: con.execute(f"select * from {name}").df() for name in names}


# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------


def scope_tables(con, decision_day) -> dict[str, pd.DataFrame]:
    """The three tables `scope` needs: `store`, `store_event` and the gross-sales days
    (date, store_id, units) before the decision day. The 18-million-row `sales` is not held in
    memory; the three columns the scope reads are made distinct at day level."""
    t = published_tables(con, ("store", "store_event"))
    t["sales"] = con.execute(
        "select distinct date::date::timestamp as date, store_id::varchar as store_id, "
        "1 as units from sales where units > 0 and date < ?", [pd.Timestamp(decision_day)]).df()
    return t


def scope(tables: dict[str, pd.DataFrame], decision_day) -> pd.DataFrame:
    """The stores that receive packs on the decision day (Store clustering's scope, in this
    case's columns).

    `tables`: `store`, `store_event`, `sales` (at least date, store_id, units). Columns
    `SCOPE_COLUMNS`; the row order is the `store` table's, that is Store clustering's. Only the
    sales before the decision day are read."""
    k = clustering_source.scope(tables["store"], tables["store_event"], tables["sales"], decision_day)
    return k[SCOPE_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Five-size SKUs
# ---------------------------------------------------------------------------

_PRODUCT_COLUMNS = ("product_id", "option_id", "category", "size_set", "size", "size_order")


def five_size(products: pd.DataFrame) -> pd.DataFrame:
    """The SKUs a size curve is defined on: accessories and one-size sets excluded.

    A size set is five-size if it has `SIZE_COUNT` distinct size orders (1..5). Returns the
    rows of `products` for these SKUs (same columns), `size_order` int64, in `products` order."""
    missing = [c for c in _PRODUCT_COLUMNS if c not in products.columns]
    if missing:
        raise KeyError(f"product columns missing: {missing}")
    orders = set(range(1, constants.SIZE_COUNT + 1))
    # a set membership test per size set: the group order does not matter
    sets = products.groupby(products["size_set"].astype(str))["size_order"].agg(set)
    five = {name for name, v in sets.items() if v == orders}
    mask = (products["size_set"].astype(str).isin(five)
            & (products["category"].astype(str) != ACCESSORIES))
    u = products.loc[mask].copy()
    u["size_order"] = u["size_order"].astype("int64")
    return u.reset_index(drop=True)
