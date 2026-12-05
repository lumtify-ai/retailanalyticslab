"""The published value types passed to the curve arms. Deliberately light: only pandas and
`markdown_calendar.learning` (which has its own AST lock) are imported; `markdown_calendar.game`, the
engine and `perakende_veri` do not come with this module (`tests/test_leak.py` checks the import graph
in a fresh interpreter)."""

from dataclasses import dataclass
from datetime import date

import pandas as pd
from markdown_calendar import learning


@dataclass(frozen=True, eq=False)
class Records:
    """The common input of the curve arms for one (path, test season). Treated as immutable.

    `records`: the output of `learning.life_cycle_records` (cell × week from launch; in-stock days only,
    the day character divided out: `A` adjusted sales, `N` in-stock days) with the `cell` key opened up
    into `store_id`, `product_id`. `raw`: the same cell × week for E0; no in-stock/out-of-stock split and
    no character division: `A` raw gross sales units, `N` the cell's days in that week (out-of-stock
    days included)."""

    path: int
    season: str
    end: date
    seasons: tuple
    learnt: learning.Learnt
    records: pd.DataFrame
    raw: pd.DataFrame
