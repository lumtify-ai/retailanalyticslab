"""The arms: each builds the slotting table of a window.

- **S0** Lumoda's published slotting: subcategory, then product code; all of it again at the start of every season.
- **S1** the product with the most expected lines goes to the slot nearest the dispatch area. **S2** the same product to the slot with the lowest
  cost (`cost`).
- **S3** the cost of S2, but a product that stays moves only if the gain exceeds the move (`worthwhile`). **S4** is S3 with the same rule applied
  within the season too, on a Monday every `p` weeks. **S5** is S4 and, at the end of every decision night, products wanted together side by side on
  the same level (`together`).

Comparison arms, not candidates for the headline:

- **no_moves** a product that stays keeps its place, and a new product enters the empty slots in Lumoda's order;
- **level_only** every product keeps the aisle and bay Lumoda gives it in that period, and the eight slots of the bay are filled by expected lines,
  from the fastest level;
- **foresight** S2 reading the period's actual lines instead of the expected ones. It is the only arm that sees the future.

**The decision nights** are the first day of the window and the season boundaries inside it (the start of a season); the horizon runs to the end of the
period, even if the window ends earlier. Only S4 and S5 also have nights within the season, with a horizon of at most `h` days. The product list of
a period comes from the published `slotting` and is the same in every arm.

**Not seeing the future.** The arms take demand only from `Context.expected` and `Context.past_tours`; both cut at the days before the decision day.
`Context.actual` is for `foresight` only.

Every table carries the day before the window with **all** of Lumoda's slotting of that day (`table`): the moves of the first night are counted from it, and
the move of a missing product would stay free.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from retail_analytics import order as canonical

from .constants import HISTORY, MAX_SWAPS, METHODS
from .cost import cheapest_first, slot_cost
from .expected import expected
from .history import Daily, Tours, daily_lines, products, tours as build_tours
from .moving import _of_day, stocked
from .search import Estimate
from .slotting import COLUMNS, ONE_DAY, _sample, lumoda, product_order
from .together import pair_weight, side_by_side
from .worthwhile import distances, improve


@dataclass(frozen=True)
class SlottingSetting:
    """`alpha`: the share of the round trip that falls on a line (from S2 on). `p`: within the season, moves are made every how many weeks, `h`: the
    horizon of those nights (days, 0 is until the end of the period); only the arms that move within the season read the two."""
    alpha: float = 1.0
    p: int = 0
    h: int = 0

    def __post_init__(self):
        object.__setattr__(self, "alpha", float(self.alpha))  # 1 and 1.0 are the same identity
        if not (math.isfinite(self.alpha) and min(self.alpha, self.p, self.h) >= 0):
            raise ValueError(f"negative or infinite setting: {self}")

    @property
    def identity(self) -> str:
        return f"a{self.alpha!r}-p{self.p}-h{self.h}"


@dataclass(frozen=True, eq=False)
class Context:
    """Everything the arms see in a window (`context`). `ranges[i]`: the day of the decision night and the last day of the period,
    `listings[i]`: the products of that period, in code order."""
    window: tuple[pd.Timestamp, pd.Timestamp]
    ranges: tuple[tuple[pd.Timestamp, pd.Timestamp], ...]
    listings: tuple[pd.Index, ...]
    daily: Daily
    product: pd.DataFrame   # `history.products`
    location: pd.DataFrame  # the pick slots only, in `location_no` order
    lumoda: pd.DataFrame    # `slotting.lumoda`
    previous: pd.Series     # the slotting of the day before the window, product -> slot
    estimate: Estimate
    w: int
    method: str             # "O" or "F"; the method of `tours`
    last_read: pd.Timestamp  # the last order date read; after it `daily` can hold only that night's orders
    tours: Tours | None = None  # the tours under Lumoda's slotting; only S5 wants them

    def expected(self, day, last_day, listing) -> pd.Series:
        """The lines expected of the products in `[day, last_day]`; only from the lines before `day`."""
        return expected(self.daily.before(day), self.product, listing, day, last_day, self.w)

    def past_tours(self, day) -> Tours:
        """The tours of the `w` weeks before `day` (the days there are, if the data starts later)."""
        if self.tours is None:
            raise ValueError("no tours in the context: `context(…, tours=True)`")
        return self.tours.between(max(day - 7 * self.w * ONE_DAY, self.daily.days[0]), day - ONE_DAY)

    def actual(self, day, last_day, listing) -> pd.Series:
        """The products' actual lines in `[day, last_day]`: it **reads the future** and is for `foresight` only. If `last_day` is after the last
        day read, a `ValueError`: a clipped total would silently be too small."""
        day, last_day = map(pd.Timestamp, (day, last_day))
        if last_day < day:
            raise ValueError(f"reversed horizon: {day.date()} … {last_day.date()}")
        if last_day > self.last_read:
            raise ValueError(f"actual lines not read: after {self.last_read.date()}, asked for {last_day.date()}")
        a, b = self.daily.days.searchsorted([day, last_day + ONE_DAY])
        return pd.Series(self.daily.lines[self.daily.position(listing), a:b].sum(axis=1), index=pd.Index(listing), name="actual")


def context(data, window, estimate: Estimate, w: int, method: str, data_start=HISTORY[0], tours: bool = False) -> Context:
    """`data`: `pick_order` and `pick_line` read from the start of the data (`data_start`) at least up to the day before the last day of the window, the
    warehouse tables, the published `slotting` and `product` (`history.read_products`). A table read too short is a `ValueError`: products would silently
    get 0 lines. For `foresight` the tables must be read to the end of the period. `tours`: also build the tours S5 reads; the other arms do not need
    them, and over a long window it can take minutes."""
    if method not in METHODS:
        raise ValueError(f"unknown picking method: {method!r}")
    start, end = map(pd.Timestamp, window)
    daily = daily_lines(data)
    if daily.days[0] != pd.Timestamp(data_start):
        raise ValueError(f"the daily lines do not start at the start of the data ({pd.Timestamp(data_start).date()}): {daily.days[0].date()}")
    # on the picking day after the last date read there are only that night's orders: a decision cannot rest on the day before it
    if (last := data.tables["pick_order"].date.max()) < end - ONE_DAY:
        raise ValueError(f"the daily lines have not been read up to {(end - ONE_DAY).date()}, the rest is missing: {last.date()}")

    lum = lumoda(data, window)
    previous = _of_day(lum, start - ONE_DAY)
    if previous.empty:
        raise ValueError(f"the published slotting does not have the day before the window: {(start - ONE_DAY).date()}")
    period = lum[lum.valid_to >= start][["valid_from", "valid_to"]].drop_duplicates().sort_values("valid_from")
    ranges = tuple((max(a, start), b) for a, b in period.itertuples(index=False))
    loc = data.tables["dc_location"]
    return Context(window=(start, end), ranges=ranges, listings=tuple(_of_day(lum, a).index for a, _ in ranges),
                   daily=daily, product=products(data),
                   location=loc[loc.zone == "pick"].sort_values("location_no", ignore_index=True),
                   lumoda=lum, previous=previous, estimate=estimate, w=w, method=method, last_read=last,
                   tours=build_tours(method, (max(start - 7 * w * ONE_DAY, daily.days[0]), end - ONE_DAY), data) if tours else None)


# ---------------------------------------------------------------------------
# Shared parts
# ---------------------------------------------------------------------------


def table(b: Context, arrangements: Sequence[tuple[pd.Timestamp, pd.Series]]) -> pd.DataFrame:
    """The slotting table: all of Lumoda's on the day before, then each (day, product -> slot) arrangement until the next one; the last until
    the end of the period. The days are rising and the first is the first day of the window."""
    days = [day for day, _ in arrangements]
    ends = [*(day - ONE_DAY for day in days[1:]), b.ranges[-1][1]]
    day_before = b.window[0] - ONE_DAY
    rows = [(day_before, day_before, b.previous), *((g, end, y) for (g, y), end in zip(arrangements, ends, strict=True))]
    return pd.concat([pd.DataFrame({"product_id": y.index.to_numpy(object), "valid_from": g, "valid_to": end,
                                    "location_id": y.to_numpy(object)}) for g, end, y in rows], ignore_index=True)[COLUMNS]


def most_first(lines: pd.Series) -> pd.Index:
    """The products, the one with the most lines first; ties by product code."""
    lines = lines.iloc[product_order(lines.index)]
    return lines.index[np.argsort(-lines.to_numpy(float), kind="stable")]


def place(in_order, slots: np.ndarray) -> pd.Series:
    """The next product to the next slot; product -> slot. Too few slots is a `ValueError`."""
    if len(in_order) > len(slots):
        raise ValueError(f"not enough slots: {len(in_order)} products, {len(slots)} slots")
    return pd.Series(slots[:len(in_order)], index=pd.Index(in_order, dtype=object), dtype=object)


def empty(slots: np.ndarray, taken: pd.Series) -> np.ndarray:
    """Those of `slots` that `taken` (product -> slot) does not hold; the order is kept."""
    return slots[~pd.Index(slots).isin(taken)]


def lumoda_order(product: pd.DataFrame, listing) -> pd.Index:
    """Lumoda's order of placing: subcategory, then product code. A product not in the product table is a `ValueError`. Both sort as in the Turkish
    edition (`retail_analytics.order`)."""
    listing = pd.Index(listing)
    if len(missing := listing[~listing.isin(product.product_id)]):
        raise ValueError(f"product not in the product table: {_sample(missing)}")
    u = product[product.product_id.isin(listing)]
    return pd.Index(sorted(u.product_id, key=dict(zip(u.product_id, (
        (canonical.key("subcategory", a), canonical.key("product_id", i)) for a, i in zip(u.subcategory, u.product_id)))).get), dtype=object)


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


def _from_scratch(b: Context, cost: np.ndarray, lines: Callable[..., pd.Series]) -> pd.DataFrame:
    """Everything again on every decision night: the product with the most lines to the cheapest slot. With one slot per product this is the arrangement
    that minimises Σ lines × cost."""
    slots = cheapest_first(b.location, cost)
    return table(b, [(day, place(most_first(lines(day, last, listing)), slots))
                     for (day, last), listing in zip(b.ranges, b.listings, strict=True)])


def _s0(b: Context, setting: SlottingSetting) -> pd.DataFrame:
    return b.lumoda.copy()


def _s1(b: Context, setting: SlottingSetting) -> pd.DataFrame:
    return _from_scratch(b, slot_cost(b.location, b.estimate, 1.0, search=False), b.expected)


def _s2(b: Context, setting: SlottingSetting) -> pd.DataFrame:
    return _from_scratch(b, slot_cost(b.location, b.estimate, setting.alpha), b.expected)


def _foresight(b: Context, setting: SlottingSetting) -> pd.DataFrame:
    return _from_scratch(b, slot_cost(b.location, b.estimate, setting.alpha), b.actual)


def _no_moves(b: Context, setting: SlottingSetting) -> pd.DataFrame:
    placed, arrangements = b.previous, []
    for (day, _), listing in zip(b.ranges, b.listings, strict=True):
        staying = placed[placed.index.isin(listing)]
        new = lumoda_order(b.product, listing.difference(staying.index))
        placed = pd.concat([staying, place(new, empty(b.location.location_id.to_numpy(object), staying))])
        arrangements.append((day, placed))
    return table(b, arrangements)


def _level_only(b: Context, setting: SlottingSetting) -> pd.DataFrame:
    bay = pd.Series(list(zip(b.location.aisle, b.location.bay)), index=b.location.location_id)
    # the bay's next fastest slot to the bay's next best-selling product
    slot = pd.DataFrame({"location_id": cheapest_first(b.location, slot_cost(b.location, b.estimate, 0.0))})
    slot["bay"] = bay.loc[slot.location_id].to_numpy()
    slot["rank"] = slot.groupby("bay").cumcount()
    arrangements = []
    for (day, last), listing in zip(b.ranges, b.listings, strict=True):
        u = pd.DataFrame({"product_id": most_first(b.expected(day, last, listing))})
        u["bay"] = bay.loc[_of_day(b.lumoda, day).loc[u.product_id]].to_numpy()
        u["rank"] = u.groupby("bay").cumcount()
        u = u.merge(slot, how="left", on=["bay", "rank"], validate="1:1")
        arrangements.append((day, u.set_index("product_id").location_id))
    return table(b, arrangements)


def in_season(start: pd.Timestamp, last: pd.Timestamp, p: int) -> pd.DatetimeIndex:
    """The decision days within the period that starts at `start`, `last` included: a Monday every `p` weeks, the first at least `p` weeks after
    `start`."""
    return pd.date_range(start + 7 * p * ONE_DAY, last, freq="W-MON")[::p]


class Decision(NamedTuple):
    """The moving a decision night counts in its own sums. An upper bound of what is measured: the measurement sees only the net change of the night
    (`worthwhile`)."""
    date: pd.Timestamp
    moves: int       # `improve`
    move_sec: float
    swaps: int       # `side_by_side`, S5 only
    swap_sec: float


def _worthwhile(b: Context, setting: SlottingSetting, within: bool, most_swaps: int = 0, record: list[Decision] | None = None) -> pd.DataFrame:
    """S3, S4 and S5. At the start of a season a product that stays is in its place and a new product enters a cheap empty slot; every decision night
    `improve`, and in S5 then `side_by_side` with at most `most_swaps` swaps. If `record` is given, every decision night adds a `Decision` to it; the
    slotting is the same."""
    if within and setting.p < 1:
        raise ValueError(f"an arm that moves within the season needs at least 1 week (p): {setting}")
    cost = slot_cost(b.location, b.estimate, setting.alpha)
    cheap, distance = cheapest_first(b.location, cost), distances(b.location)
    ids, level = b.location.location_id.to_numpy(object), b.location.level.to_numpy()
    launch = b.product.set_index("product_id").launch

    def night(day: pd.Timestamp, last: pd.Timestamp, before: pd.Series, listing: pd.Index) -> pd.Series:
        lines = b.expected(day, last, listing)
        staying = before[before.index.isin(listing)]
        new = most_first(lines[~listing.isin(staying.index)])
        placed = pd.concat([staying, place(new, empty(cheap, staying))]).loc[listing]
        # the first placing of a new product is not a move, even if its goods have arrived: its slot is physically empty this night
        movable = listing.isin(stocked(day, b.daily.before(day).first_line_day, launch)) & listing.isin(staying.index)
        moves, swaps = [], []
        i = improve(pd.Index(ids).get_indexer(placed), lines.to_numpy(), cost, movable, distance, record=moves)
        if most_swaps:
            t = b.past_tours(day)
            # the pairs of the last `w` weeks, scaled to the night's horizon; in seconds per metre
            sec_m = b.estimate.walk_sec_m * ((last - day).days + 1) / len(t.days)
            i = side_by_side(i, lines.to_numpy(), cost, movable, sec_m * pair_weight(t, b.daily.position(listing)), distance, level,
                             most=most_swaps, record=swaps)
        if record is not None:
            record.append(Decision(day, len(moves), math.fsum(h.duration for h in moves), len(swaps), math.fsum(t.duration for t in swaps)))
        return pd.Series(ids[i], index=listing)

    placed, arrangements = b.previous, []
    for (start, last), listing in zip(b.ranges, b.listings, strict=True):
        placed = night(start, last, placed, listing)
        arrangements.append((start, placed))
        for day in in_season(start, min(last, b.window[1]), setting.p) if within else ():
            new = night(day, min(last, day + (setting.h - 1) * ONE_DAY) if setting.h else last, placed, listing)
            if not new.equals(placed):
                arrangements.append((day, placed := new))
    return table(b, arrangements)


def _s3(b: Context, setting: SlottingSetting, record: list[Decision] | None = None) -> pd.DataFrame:
    return _worthwhile(b, setting, within=False, record=record)


def _s4(b: Context, setting: SlottingSetting, record: list[Decision] | None = None) -> pd.DataFrame:
    return _worthwhile(b, setting, within=True, record=record)


def _s5(b: Context, setting: SlottingSetting, record: list[Decision] | None = None) -> pd.DataFrame:
    return _worthwhile(b, setting, within=True, most_swaps=MAX_SWAPS, record=record)


def _s5_unlimited(b: Context, setting: SlottingSetting, record: list[Decision] | None = None) -> pd.DataFrame:
    return _worthwhile(b, setting, within=True, most_swaps=sys.maxsize, record=record)


@dataclass(frozen=True)
class Arm:
    """`build(context, setting)`; the arms that price moving (`MOVING`) also take a list of `Decision` as the third argument."""
    name: str
    build: Callable[..., pd.DataFrame]


ARMS = {k.name: k for k in (Arm("S0", _s0), Arm("S1", _s1), Arm("S2", _s2), Arm("S3", _s3), Arm("S4", _s4), Arm("S5", _s5),
                            Arm("no_moves", _no_moves), Arm("level_only", _level_only), Arm("foresight", _foresight))}
# Neither on the ladder nor in the comparison: it measures whether S5's limit on swaps (`MAX_SWAPS`) hides the result
S5_UNLIMITED = Arm("S5_unlimited", _s5_unlimited)
MOVING = ("S3", "S4", "S5", S5_UNLIMITED.name)
