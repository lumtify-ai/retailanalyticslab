"""Reading the published v4 data, the test options and the decision window.

Rule: this module touches neither the hidden truth (`perakende_veri`, hidden tables) nor the
measurement side (referee, simulation, metrics, `initial_allocation.engine`) (AST lock,
`tests/test_leak.py`). The data is read from the English `data/output/en/lumoda-v4.duckdb` (or
`LUMODA_V4_DB`) through the shared library's connection.

**Day axis.** The world's day index 0 = 2022-07-04 (the start of the warm-up; a Monday),
`constants.DAY_ZERO`. The published tables only start on 2023-01-01, but the `launch_day` /
`markdown_day` / `exit_day` columns of `options` are on this axis. Day 0 is a Monday, so day `d` is
a Monday <=> `d % 7 == 0` (the code derives the weekday from `DAY_ZERO`; it does not rely on the
constant 7).

**The `end` cut.** The decision module and learning see the rows before the test season's earliest
decision day (spec §3.1). `published_tables(..., end)` cuts the observed event tables
(`PERIOD_COLUMNS`) to the days before `end`; it does not touch the forward-looking open tables
(`OPEN_TABLES`: promotion, season, calendar, store, product, pack, ...). A table in neither list
asked for with `end` raises `ValueError` (it is not passed through uncut; a new table is put into a
list on purpose). `store_event` is cut by its **decision date** (`decision_date`, the day the event
was announced): a row whose event (`event_date`) falls after the end is known if the decision was
taken before it; a decision taken later is not seen. The `actual_delivery` of an order placed before
the end but delivered after it cannot be known at decision time: it is blanked (`planned_delivery`
is an open plan and stays).
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pandas as pd
from retail_analytics import source as shared

from markdown_calendar import constants

DATABASE = shared.DEFAULT_PATH

_NAME = re.compile(r"^[a-z_]+$")
HIDDEN_TABLE_PREFIX = "hidden_"    # the hidden truth's tables (only the referee reads them); a blacklist

# Observed event tables -> the date column the cut applies to
PERIOD_COLUMNS = {
    "sales": "date",
    "stock": "date",
    "dc_stock": "date",
    "shipment": "date",
    "price": "week_start",
    "purchase_order": "order_date",
    "quality_control": "delivery_date",
    "store_event": "decision_date",
}
# Forward-looking or static open tables: not cut by `end`
OPEN_TABLES = frozenset({"store", "product", "pack", "supplier", "season", "calendar", "promotion",
                         "store_plan", "mfp_plan", "range_plan"})

ARM_KINDS = ("free", "calendar")


def connect(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """A read-only connection to the v4 DuckDB file (the shared `source.connect`)."""
    return shared.connect(path)


def published_tables(con, names: Sequence[str],
                     end: pd.Timestamp | str | None = None) -> dict[str, pd.DataFrame]:
    """Reads the `names` tables as DataFrames (name -> table, in `names` order).

    A table name with the `hidden_` prefix is rejected (a defence layer; the published data has
    none). With `end` the tables of `PERIOD_COLUMNS` are cut to the rows before that day (the end
    day excluded); `OPEN_TABLES` are not cut, a table in neither raises `ValueError` with `end`;
    `store_event` is cut by `decision_date`; in `purchase_order` a delivery date not yet realised at
    the end is blanked. In large tables the ids come as `category` (DuckDB ENUM)."""
    for name in names:
        if not _NAME.fullmatch(name):
            raise ValueError(f"invalid table name: {name!r}")
        if name.startswith(HIDDEN_TABLE_PREFIX):
            raise ValueError(f"a hidden table cannot be read: {name!r}")
    if end is not None:
        unknown = [name for name in names if name not in PERIOD_COLUMNS and name not in OPEN_TABLES]
        if unknown:
            raise ValueError(f"a table with no defined cut for end (add it to PERIOD_COLUMNS / "
                             f"OPEN_TABLES): {unknown}")
    result = {}
    for name in names:
        if end is None or name not in PERIOD_COLUMNS:
            result[name] = con.execute(f"select * from {name}").df()
            continue
        e = pd.Timestamp(end)
        column = PERIOD_COLUMNS[name]
        select = "*"
        parameters = [e]
        if name == "purchase_order":
            select = ("* replace (case when actual_delivery < ? then actual_delivery end "
                      "as actual_delivery)")
            parameters = [e, e]
        result[name] = con.execute(f"select {select} from {name} where {column} < ?", parameters).df()
    return result


# ---------------------------------------------------------------------------
# Test options and the decision window
# ---------------------------------------------------------------------------


def season_options(options: pd.DataFrame, seasons: Sequence[str] | str) -> np.ndarray:
    """The Collection options of `seasons`: row positions in `options` (the world's option index),
    increasing. `options` has the form of the world's `options` (`option_id`, `season_code`,
    `line`, `launch_day`, `markdown_day`, `exit_day`, `seasonal`, ...)."""
    if isinstance(seasons, str):
        seasons = (seasons,)
    m = (options["line"].astype(str) == constants.LINE) \
        & options["season_code"].astype(str).isin(list(seasons))
    return np.flatnonzero(m.to_numpy())


def _forward_to_monday(day: np.ndarray) -> np.ndarray:
    """Rounds the day forward to the first Monday (itself included); the weekday from `DAY_ZERO`."""
    weekday_0 = pd.Timestamp(constants.DAY_ZERO).weekday()      # Monday = 0
    return day + (7 - (day + weekday_0) % 7) % 7


def decision_window(options: pd.DataFrame, idx: np.ndarray,
                    arm_kind: Literal["free", "calendar"]) -> np.ndarray:
    """The earliest day the `idx` options may be marked down (world day index), in `idx` order.

    `free`: `max(markdown_day - EARLY_DAYS, launch_day + RPT_LAST_DAY)`, then its **Monday**: the
    first Monday from the computed day on (the day itself if it is a Monday). The second term is the
    last day of the option's own RPT window (spec §0/7). Decision days are Mondays, so the window is
    rounded to a Monday; forward, not back (we never decide earlier).
    `calendar`: `markdown_day` (no rounding; the engine also calls on the season's markdown day)."""
    if arm_kind not in ARM_KINDS:
        raise ValueError(f"the arm kind must be one of {ARM_KINDS}: {arm_kind!r}")
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size and not options["seasonal"].to_numpy(dtype=bool)[idx].all():
        raise ValueError("the decision window is defined only for seasonal options")
    markdown = options["markdown_day"].to_numpy(dtype=np.int64)[idx]
    if arm_kind == "calendar":
        return markdown
    launch = options["launch_day"].to_numpy(dtype=np.int64)[idx]
    return _forward_to_monday(np.maximum(markdown - constants.EARLY_DAYS, launch + constants.RPT_LAST_DAY))
