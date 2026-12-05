"""Reading the published v4 data, the case's scope and the city → climate table.

Rule: this module does not touch the hidden truth (`perakende_veri`, the hidden store table) or
the referee (AST lock, `tests/test_leak.py`). The data is read from the English
`data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`) through the shared library's connection.

**Scope** (`scope`). The stores to cluster on the decision day: physical (not ONL), not an
outlet, and meeting the same conditions as Initial Allocation's candidate definition
(`initial_allocation.apportion.candidate_mask`):

    - the opening date is not after the launch (the first Monday after the decision day).
      "Open today" (opening <= decision day) is within it: a store opening by the launch is a
      candidate too;
    - no closure decided by the decision day (`store_event`: no `event = 'closure'` with
      `decision_date` <= decision day);
    - not closing before the launch (the launch day included) (`store.closing_date`).

A refurbishment does not change the scope: a store under refurbishment that opens by the launch
is a candidate.

`history_weeks`: the number of calendar weeks **completed** by the decision day (Monday–Sunday,
Sunday < decision day) with at least one gross (positive-unit) sale. The first week may be the
(partial) week the store opened; the decision day's week does not count (not completed). 19 for
S041 at SS25. `clusterable = history_weeks >= HISTORY_WEEKS_THRESHOLD`; the rest are `new` stores.

**City → climate.** `CITY_CLIMATE` is an explicit table written in the case; the classes were
written from general geography (Köppen / Türkiye's climate regions). It agrees with the
simulator's city climate labels in 24 of 25 cities (the difference is Izmir), because the
synthetic chain is built on real geography: the location rule's success is partly a property of
how the data was built (README). The classes:

    cold         the high cities of Eastern Anatolia with long winters
    warm_coast   the Mediterranean and Aegean coast (tourist resorts included)
    temperate    the Marmara and Black Sea coasts, inner Aegean (humid temperate)
    continental  Central Anatolia and the south-eastern / eastern interior (hot summer, cold winter)

`RESORTS` are the holiday resorts; all are `warm_coast`. `METRO` is the three big cities.
"""

import re
from collections.abc import Sequence
from pathlib import Path

import duckdb
import pandas as pd
from retail_analytics import source as shared

from store_clustering import constants

DATABASE = shared.DEFAULT_PATH

_NAME = re.compile(r"^[a-z_]+$")
HIDDEN_TABLE_PREFIX = "hidden_"        # the hidden truth's tables (only the referee reads them); a deny list
EXCLUDED_TYPES = ("Online", "Outlet")  # store types that are not clustered
_SALES_COLUMNS = ("date", "store_id", "units")

METRO = {"Istanbul", "Ankara", "Izmir"}

CITY_CLIMATE: dict[str, str] = {
    # cold: high altitude, long and hard winter
    "Erzurum": "cold",
    "Kars": "cold",
    "Van": "cold",
    "Sivas": "cold",
    # warm coast: Mediterranean and Aegean coast, a hot and long summer, a mild winter
    "Antalya": "warm_coast",
    "Alanya": "warm_coast",
    "Kemer": "warm_coast",
    "Fethiye": "warm_coast",
    "Bodrum": "warm_coast",
    "Mersin": "warm_coast",
    "Adana": "warm_coast",
    "Izmir": "warm_coast",
    # temperate: Marmara, the Black Sea coast, inner Aegean
    "Istanbul": "temperate",
    "Bursa": "temperate",
    "Kocaeli": "temperate",
    "Gebze": "temperate",
    "Samsun": "temperate",
    "Trabzon": "temperate",
    "Denizli": "temperate",
    # continental: Central Anatolia, the south-eastern and eastern interior
    "Ankara": "continental",
    "Eskisehir": "continental",
    "Konya": "continental",
    "Kayseri": "continental",
    "Malatya": "continental",
    "Diyarbakir": "continental",
    "Gaziantep": "continental",
}

RESORTS = {"Antalya", "Alanya", "Kemer", "Fethiye", "Bodrum"}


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


def launch_day(decision_day) -> pd.Timestamp:
    """The first Monday after the decision day (SS25: Friday 2025-02-07 → 2025-02-10)."""
    k = pd.Timestamp(decision_day).normalize()
    return k + pd.Timedelta(days=(7 - k.weekday()) % 7 or 7)


def _history_weeks(sales: pd.DataFrame, decision: pd.Timestamp) -> pd.Series:
    """store_id (str) -> the number of weeks completed by the decision day with gross sales."""
    missing = [c for c in _SALES_COLUMNS if c not in sales.columns]
    if missing:
        raise KeyError(f"sales columns missing: {missing}")
    s = sales.loc[(sales["units"] > 0) & (sales["date"] < decision), ["date", "store_id"]]
    day = s["date"].dt.normalize()
    week = day - pd.to_timedelta(day.dt.weekday, unit="D")             # the week's Monday
    complete = (week + pd.Timedelta(days=6)) < decision                 # Sunday before the decision day
    h = pd.DataFrame({"store_id": s["store_id"], "week": week})[complete].drop_duplicates()
    h["store_id"] = h["store_id"].astype(str)
    return h.groupby("store_id").size()


def scope(stores: pd.DataFrame, store_events: pd.DataFrame, sales: pd.DataFrame,
          decision_day, *, launch=None) -> pd.DataFrame:
    """The stores to cluster (or new) on the decision day; in `stores` row order.

    Columns: `store_id, name, city, region, type, area_sqm, latitude, istanbul, metro,
    history_weeks, clusterable, new` (definitions in the module note). `launch` defaults to the
    first Monday after the decision day. Only sales before the decision day are read."""
    decision = pd.Timestamp(decision_day).normalize()
    launch = launch_day(decision) if launch is None else pd.Timestamp(launch).normalize()
    m = stores.reset_index(drop=True)
    ids = m["store_id"].astype(str)

    physical = ~m["type"].astype(str).isin(EXCLUDED_TYPES)
    opening = pd.to_datetime(m["opening_date"])
    closing = pd.to_datetime(m["closing_date"])
    decided = set(store_events.loc[
        (store_events["event"].astype(str) == "closure")
        & (pd.to_datetime(store_events["decision_date"]) <= decision), "store_id"].astype(str))

    candidate = (physical & (opening <= launch) & ~ids.isin(decided)
                 & ~(closing.notna() & (closing <= launch)))

    k = m.loc[candidate, ["store_id", "name", "city", "region", "type", "area_sqm", "latitude"]].copy()
    k["store_id"] = k["store_id"].astype(str)
    for c in ("name", "city", "region", "type"):
        k[c] = k[c].astype(str)
    k["istanbul"] = (k["city"] == "Istanbul").to_numpy(dtype=bool)
    k["metro"] = k["city"].isin(METRO).to_numpy(dtype=bool)
    k["history_weeks"] = (k["store_id"].map(_history_weeks(sales, decision)).fillna(0)
                          .astype("int64").to_numpy())
    k["clusterable"] = (k["history_weeks"] >= constants.HISTORY_WEEKS_THRESHOLD).to_numpy(dtype=bool)
    k["new"] = ~k["clusterable"]
    return k.reset_index(drop=True)
