from datetime import date, timedelta

import duckdb
import pandas as pd

from .. import ordering
from . import metrics
from .parameters import Parameters


COLUMNS = ["donor", "receiver", "option_id", "units", "donor_rate", "receiver_rate",
           "list_price", "cost_price"]


def capacity_gap(con: duckdb.DuckDBPyConnection, decision: date, peak_weeks: int = 52) -> dict[str, int]:
    """Free space per store: `max(0, peak − stock(decision))` (spec §3.3).

    peak   the largest store total among the snapshots in
           `[decision − peak_weeks weeks, decision)` (the decision day and after do
           not enter the peak)
    stock  the store total in the decision-day snapshot

    The store's capacity column is not used: the highest stock observed is the
    evidence of the load the store actually carries. A store without history has a
    peak of 0 and a gap of 0. Only universe (`bt_store`) stores are returned."""
    start = decision - timedelta(weeks=peak_weeks)
    df = con.execute(
        """
        with snapshots as (
            select date, store_id, sum(units) as total
            from bt_stock
            where date >= ? and date < ?
            group by 1, 2
        ),
        peak as (select store_id, max(total) as peak from snapshots group by 1),
        today as (
            select store_id, sum(units) as stock
            from bt_stock
            where date = ?
            group by 1
        )
        select m.store_id,
               greatest(0, coalesce(t.peak, 0) - coalesce(b.stock, 0)) as gap
        from bt_store m
        left join peak t using (store_id)
        left join today b using (store_id)
        """,
        [start, decision, decision],
    ).df()
    return dict(zip(df.store_id, df.gap.astype(int)))


def _cooling(con, decision: date, cooling_weeks: int) -> set[tuple[str, str]]:
    """(store, option) cells with an arrival in `(decision − cooling_weeks, decision]`.

    Every shipment type (replenishment, manual transfer...) counts; the criterion is
    the ARRIVAL date, not the dispatch date; shipments in transit (empty arrival)
    are not in `bt_shipment`. Arrivals after the decision do not count as cooling."""
    # Upper end `≤ decision` on purpose: an arrival on the decision day is goods in
    # known at the decision (ruling R7).
    threshold = decision - timedelta(weeks=cooling_weeks)
    df = con.execute(
        """
        select distinct sv.store_id, u.option_id
        from bt_shipment sv join product u using (product_id)
        where sv.date > ? and sv.date <= ?
        """,
        [threshold, decision],
    ).df()
    return set(zip(df.store_id, df.option_id))


def generate(con, decision: date, p: Parameters) -> pd.DataFrame:
    covers = metrics.covers(con, decision, p)          # stock > 0 cells only
    rates = metrics.rates(con, decision, p.rate_window_weeks)
    broken = metrics.broken(con, decision)
    stock = metrics.stock_snapshot(con, decision)

    products = con.execute(
        "select option_id, any_value(line) as line, any_value(list_price) as list_price, "
        "any_value(cost_price) as cost_price from product group by 1"
    ).df()
    types = dict(con.execute("select store_id, type from bt_store").fetchall())

    cooling = _cooling(con, decision, p.cooling_weeks)
    donors = covers[covers.cover >= p.donor_cover_floor].copy()
    if len(donors):
        donors = donors[
            ~donors.apply(lambda s: (s.store_id, s.option_id) in cooling, axis=1)
        ]

    broken_set = set(zip(broken.store_id, broken.option_id))
    # Ruling R4: a broken cell cannot be a donor. A broken set stops selling, its
    # cover looks like ∞; cover alone would make it a donor. A broken rail needs
    # filling, not emptying (the same definition as on the receiver side:
    # `metrics.broken`).
    if len(donors):
        donors = donors[
            ~donors.apply(lambda s: (s.store_id, s.option_id) in broken_set, axis=1)
        ]
    stocked_set = set(zip(stock.store_id, stock.option_id))
    # Receiver cover: the computed cover on a stocked cell, 0 by definition on a cell
    # without stock. A cell missing from the map has no stock.
    cover_map = {
        (m, o): c for m, o, c in zip(covers.store_id, covers.option_id, covers.cover)
    }
    receivers = rates[rates.rate >= p.min_rate].copy()
    if len(receivers):
        # A three-gate union: structural need (broken or no stock) OR rate need
        # (selling, but with so little stock it stays under the cap). With the cap at
        # 0 the third gate brings no new receiver — a stocked cell always has
        # cover > 0 — so the original model is kept.
        receivers = receivers[
            receivers.apply(
                lambda s: (s.store_id, s.option_id) in broken_set
                or (s.store_id, s.option_id) not in stocked_set   # no stock
                or cover_map.get((s.store_id, s.option_id), 0.0)
                <= p.receiver_cover_cap,
                axis=1,
            )
        ]

    # Under tight thresholds one side can empty out entirely; merge then loses the
    # column names, so return early here.
    if not len(donors) or not len(receivers):
        return pd.DataFrame(columns=COLUMNS)

    df = donors.merge(
        receivers, on="option_id", suffixes=("_donor", "_receiver")
    ).merge(products, on="option_id")
    df = df[df.store_id_donor != df.store_id_receiver]
    df = df[
        (df.line != "Outlet")
        | (df.store_id_receiver.map(types) == "Outlet")
    ]
    df = df.rename(
        columns={"store_id_donor": "donor", "store_id_receiver": "receiver",
                 "rate_donor": "donor_rate", "rate_receiver": "receiver_rate"}
    )
    df["donor_rate"] = df["donor_rate"].fillna(0.0)
    # The sort is essential: the DuckDB queries have no ORDER BY, so the row order
    # can change from run to run. When it changes, the MIP's variable naming changes
    # and the solver returns another of several optima of equal value — the
    # objective stays, the plan moves. Determinism is a matter of trust. The order
    # is canonical (`ordering`): the Turkish edition's order, so the plans match it.
    df = ordering.sort(df[COLUMNS], ["donor", "receiver", "option_id"]).reset_index(drop=True)
    return store_categories(con, df)


def store_categories(con, df: pd.DataFrame) -> pd.DataFrame:
    """`donor` and `receiver` as categoricals over every store of the `store` table, in
    canonical order.

    The Turkish edition's store ids are DuckDB ENUMs over that list (its `stock`,
    `sales` and `shipment` tables), so its candidate frame carries them as pandas
    categoricals with every store as a category. That is part of the model: grouping
    by one categorical key yields every category, observed or not, so the Turkish MIP
    has a capacity row for every store, an empty one for a store that receives
    nothing (`mip.build`). The English tables hold plain text; this restores the
    same categories."""
    stores = [s for (s,) in con.execute("select store_id from store").fetchall()]
    categories = ordering.sorted_ids("store_id", stores)
    df = df.copy()
    for column in ("donor", "receiver"):
        df[column] = pd.Categorical(df[column].astype(object), categories=categories)
    return df
