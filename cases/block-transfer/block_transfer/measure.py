"""Forward-looking measurement (spec §4.1–4.2): what did the plan recover in the window
after the decision date?

The plan is built with what is known at the decision date; the yardstick is the loss
inside the window. Four pieces:

    moved        the goods the plan moves, at SKU level (the donor's decision snapshot)
    loss_table   the loss in the window, per cell (the Simple table or the referee
                 table, an argument)
    donor_sales  what the donors sold in the window (the cost of the lost sale)
    measure      combines the three → `Measurement`

This module does not know the referee: its table comes from the caller as the `loss`
argument (`tests/test_leak.py`). Ids (store, product) are turned into `str` before
the joins: parquet/referee tables give `category`, DuckDB results give `object`, and
joining the two silently mismatches or fails.

Order: every grouped table comes out in canonical order (`ordering`), the Turkish
edition's order, so the floating-point sums run in the same order and give the same
bits.
"""

from dataclasses import dataclass
from datetime import date

import pandas as pd
from retail_analytics import order

from . import ordering
from .prep import window as _window

MOVED_COLUMNS = ["donor", "receiver", "option_id", "product_id", "units"]
LOSS_COLUMNS = ["store_id", "product_id", "lost_sales"]


def window(decision: date, weeks: int = 8) -> tuple[date, date]:
    """The measurement window `[decision, decision + 7·weeks days)`; the second end is
    not included. The definition is `prep.window`'s: preparation and measurement use
    the same window."""
    return _window(decision, weeks)


def _text(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """A copy; the given columns as plain `str` (the category/object difference must
    not break a join)."""
    df = df.copy()
    for column in columns:
        df[column] = df[column].astype(str)
    return df


def _group_sum(df: pd.DataFrame, by: list[str], column: str) -> pd.DataFrame:
    """`df.groupby(by)[column].sum()` as a frame, groups in canonical order (the sum
    inside each group runs in row order, as before)."""
    g = df.groupby(by, as_index=False, sort=False, observed=True)[column].sum()
    return ordering.sort(g, by).reset_index(drop=True)


def moved(con, moves: pd.DataFrame, decision: date) -> pd.DataFrame:
    """The goods the plan moves: for each move, the SKU units of that option in the
    donor's DECISION-DAY snapshot (units > 0). A move is a block: all of the donor's
    stock of the option goes to one destination, so the move's `units` equals the
    sum of the SKU units.

    Columns `donor, receiver, option_id, product_id, units`. The `bt_stock` view must be built."""
    if not len(moves):
        return pd.DataFrame(columns=MOVED_COLUMNS)
    blocks = _text(moves[["donor", "receiver", "option_id"]], ["donor", "receiver", "option_id"])
    con.register("bt_blocks", blocks.drop_duplicates())
    try:
        result = con.execute(
            f"""
            select b.donor, b.receiver, b.option_id, s.product_id, sum(s.units) as units
            from bt_blocks b
            join product u on u.option_id = b.option_id
            join bt_stock s on s.product_id = u.product_id and s.store_id = b.donor
            where s.date = ?::timestamp
            group by b.donor, b.receiver, b.option_id, s.product_id
            having sum(s.units) > 0
            order by {order.sql('store_id', 'b.donor')}, {order.sql('store_id', 'b.receiver')},
                     {order.sql('option_id', 'b.option_id')}, {order.sql('product_id', 's.product_id')}
            """,
            [decision.isoformat()],
        ).df()
    finally:
        con.unregister("bt_blocks")
    result["units"] = result["units"].astype("int64")
    return result[MOVED_COLUMNS]


def loss_table(
    loss: pd.DataFrame,
    decision: date,
    weeks: int,
    universe: set[str],
    column: str,
    cells: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Loss inside the window and the universe: `[store_id, product_id, lost_sales]`,
    the sum per cell (`float64`, fractional; not cut to an integer).

    `loss` must have `date, store_id, product_id` and `column`; `column="lost_sales"`
    for Simple, `"unmet_demand"` for the referee table. The window is
    `window(decision, weeks)`; stores outside `universe` (ONL included) drop. With
    `cells` (`store_id, product_id`) only those cells stay: so the referee loss is
    narrowed to the cell universe Simple looks at and the two compare on the same
    ground. The filter does not lift the universe filter; both apply."""
    start, end = window(decision, weeks)
    t = _text(loss[["date", "store_id", "product_id", column]], ["store_id", "product_id"])
    day = pd.to_datetime(t["date"])
    t = t[(day >= pd.Timestamp(start)) & (day < pd.Timestamp(end))]
    t = t[t["store_id"].isin({str(m) for m in universe})]
    if cells is not None:
        h = _text(cells[["store_id", "product_id"]], ["store_id", "product_id"]).drop_duplicates()
        t = t.merge(h, on=["store_id", "product_id"], how="inner")
    t = _group_sum(t, ["store_id", "product_id"], column).rename(columns={column: "lost_sales"})
    # Stays fractional: the Simple loss is a fractional estimate (0.6 + 0.6 = 1.2);
    # rounding happens only when printing (report); cutting per cell would shrink the
    # denominator by ~3%.
    t["lost_sales"] = t["lost_sales"].astype("float64")
    return t[LOSS_COLUMNS].reset_index(drop=True)


def donor_sales(con, decision: date, weeks: int) -> pd.DataFrame:
    """The NET sales of `bt_sales` in the window (returns netted):
    `[store_id, product_id, units]`. A net total can be negative; the clip is in
    `measure`. The view puts no date limit; the window is set here."""
    start, end = window(decision, weeks)
    result = con.execute(
        f"""
        select store_id, product_id, sum(units) as units
        from bt_sales
        where date >= ?::timestamp and date < ?::timestamp
        group by store_id, product_id
        order by {order.sql('store_id', 'store_id')}, {order.sql('product_id', 'product_id')}
        """,
        [start.isoformat(), end.isoformat()],
    ).df()
    result["units"] = result["units"].astype("int64")
    return result


@dataclass(frozen=True)
class Measurement:
    units_moved: int       # total units the plan moves
    recovered: float       # units of the window's loss the moved goods cover
    denominator: float     # total loss in the window (inside the universe)
    capture: float         # recovered / denominator (denominator 0 → 0)
    p_receiver: float      # recovered / units_moved: did the moved goods really meet a loss
    p_donor: float         # share of the moved goods the donor sold too (the donor's cost)


def measure(moved: pd.DataFrame, loss: pd.DataFrame, sales: pd.DataFrame) -> Measurement:
    """The measurement from the outputs of `moved`, `loss_table` and `donor_sales`.

    recovered    Σ_(receiver, SKU) min(Σ_donor moved, loss): if goods go to the same
                 receiver SKU from several donors they are summed first and then capped
                 by the loss; the same loss is not counted as recovered twice. Sizes
                 match at SKU level (XS moved, the loss in M: recovered 0).
    denominator  loss.lost_sales.sum()
    p_receiver   recovered / units_moved
    p_donor      Σ_(donor, SKU) min(moved, max(0, sales)) / units_moved: how much of
                 the moved goods the donor also sold in the window (the donor's cost).
                 Even if returns push net sales below zero, the clip stops at 0.
    With an empty plan (units_moved 0) every ratio is 0."""
    denominator = float(loss["lost_sales"].sum()) if len(loss) else 0.0
    units = int(moved["units"].sum()) if len(moved) else 0
    if units == 0:
        return Measurement(0, 0.0, denominator, 0.0, 0.0, 0.0)

    t = _text(moved[["donor", "receiver", "product_id", "units"]], ["donor", "receiver", "product_id"])

    receiver = (_group_sum(t, ["receiver", "product_id"], "units")
                .rename(columns={"receiver": "store_id"}))
    k = _text(loss[["store_id", "product_id", "lost_sales"]], ["store_id", "product_id"])
    k = _group_sum(k, ["store_id", "product_id"], "lost_sales")
    receiver = receiver.merge(k, on=["store_id", "product_id"], how="left")
    recovered = float(receiver[["units", "lost_sales"]].astype("float64").fillna(0)
                      .min(axis=1).sum())

    donor = (_group_sum(t, ["donor", "product_id"], "units")
             .rename(columns={"donor": "store_id"}))
    s = _text(sales[["store_id", "product_id", "units"]], ["store_id", "product_id"])
    s = _group_sum(s, ["store_id", "product_id"], "units")
    donor = donor.merge(s, on=["store_id", "product_id"], how="left", suffixes=("", "_sales"))
    sold = donor["units_sales"].astype("float64").fillna(0).clip(lower=0)
    sold_share = float(pd.concat([donor["units"], sold], axis=1).min(axis=1).sum())

    return Measurement(
        units_moved=units,
        recovered=recovered,
        denominator=denominator,
        capture=recovered / denominator if denominator else 0.0,
        p_receiver=recovered / units,
        p_donor=sold_share / units,
    )
