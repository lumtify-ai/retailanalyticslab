"""The expert's rule (spec §0, the `rule` row of R8, and R20). A decision module: open information only (the
decision-day input).

**Score.** Within an option every store's window sales are ranked (larger sales = higher rank, equal sales
the average rank; stores without sales share the lowest rank); the score is the mean of the windows'
ranks. The windows are `std` (season to date: from the option's launch to the decision day) and the 7, 14,
28 days before the decision; only rows with positive sales count. The ranked set is every store of the
option in the cells. Ties by `store_id` ascending (canonical order).

**Rule (R20).** Per option, on the decision morning's snapshot: (a) the broken pairs by score, largest
first; (b) in turn every eligible candidate is tried as a receiver unless it is marked as a donor; (c) the
donor pool is the option's other broken pairs not marked as receiver or donor (the pair need not be
eligible if the store is), the lowest score first; (d) the need is the receiver's broken and below-ratio
unfillable sizes, and a donor gives only these sizes, up to its own snapshot stock; (e) if every broken
size cannot reach at least one, the receiver is skipped, no move is written and the pair stays in the
pool; if it can, the sizes are filled up to the ratio as far as supply goes, and the pairs the moves come
from are marked as donors; (f) it goes on until the candidates run out. Cost is not considered.

**Order.** The options in canonical order, the score ties by canonical store id (`ordering`): the Turkish
edition sorts the ids as text, and the order decides which store gives first.
"""

from collections.abc import Iterable
from datetime import timedelta

import numpy as np
import pandas as pd

from broken_sizes import eligibility, ordering, plan
from broken_sizes.source import DecisionInput

WINDOWS = ("std", 7, 14, 28)
_ORDERS = (1, 2, 3, 4, 5)


def _check_windows(windows: Iterable) -> tuple:
    windows = tuple(windows)
    if not windows:
        raise ValueError("at least one window is needed")
    for w in windows:
        if w != "std" and not (isinstance(w, (int, np.integer)) and not isinstance(w, bool) and w > 0):
            raise ValueError(f"a window must be 'std' or a positive number of days: {w!r}")
    return windows


def scores(g: DecisionInput, windows: tuple = WINDOWS) -> pd.DataFrame:
    """[store_id, option_id, score] for every (store, option) pair in the cells: within an option the rank of
    every window's sales total (larger sales a higher rank, ties the average rank), the score the mean of
    the ranks. `std` = from the option's launch to the decision day (the decision day excluded); N = the N
    days before the decision (the day N days before included). Only rows with positive sales (return rows
    do not count)."""
    windows = _check_windows(windows)
    pair = g.cells[["store_id", "option_id"]].drop_duplicates().reset_index(drop=True)
    if pair.empty:
        return pair.assign(score=pd.Series(dtype="float64"))
    decision = pd.Timestamp(g.decision)
    if g.sales.empty:
        s = pd.DataFrame({"store_id": [], "option_id": [], "date": pd.to_datetime([]), "units": []})
    else:
        s = g.sales.loc[g.sales.units > 0, ["store_id", "product_id", "date", "units"]].copy()
        s["date"] = pd.to_datetime(s.date)
        s = s[s.date < decision]
        s = s.merge(g.cells[["product_id", "option_id"]].drop_duplicates("product_id"), on="product_id")
    if "std" in windows and "launch_date" not in g.options:
        raise KeyError("the std window needs launch_date in options")
    launch = (pd.to_datetime(g.options.set_index("option_id").launch_date)
              if "std" in windows else None)
    ranks = []
    for w in windows:
        if w == "std":
            start = s.option_id.map(launch)
            inside = s[start.isna() | (s.date >= start)]
        else:
            inside = s[s.date >= decision - timedelta(days=int(w))]
        total = inside.groupby(["store_id", "option_id"], observed=True).units.sum()
        sales = pair.join(total.rename("sales"), on=["store_id", "option_id"])["sales"].fillna(0.0)
        ranks.append(sales.groupby(pair.option_id).rank(method="average"))
    pair["score"] = pd.concat(ranks, axis=1).mean(axis=1).astype("float64")
    return pair


def rule_plan(g: DecisionInput, windows: tuple = WINDOWS, arm: str = "rule") -> plan.Plan:
    """The transfer plan by the expert's rule (R20 a–f; module note). An option without donors gives no
    moves. `info`: windows, scores (a list), completed and skipped receivers ([option_id, store_id] lists)."""
    windows = _check_windows(windows)
    score_table = scores(g, windows)
    score = dict(zip(zip(score_table.store_id, score_table.option_id), score_table.score))
    cand = eligibility.candidates(g)
    nt = eligibility.need_table(g)
    need = {}
    for (m, o), part in nt.groupby(["store_id", "option_id"], sort=False):
        v = np.zeros(len(_ORDERS), dtype=np.int64)
        v[part.size_order.to_numpy() - 1] = part.need.to_numpy()
        need[(m, o)] = v
    stock = (g.cells.pivot_table(index=["store_id", "option_id"], columns="size_order", values="stock",
                                 aggfunc="sum", fill_value=0).reindex(columns=list(_ORDERS), fill_value=0))
    stock = {k: v for k, v in zip(stock.index, stock.to_numpy(dtype=np.int64))}
    product = g.cells.drop_duplicates(["option_id", "size_order"]).set_index(["option_id", "size_order"]).product_id

    def store_key(m):
        return ordering.key("store_id", m)

    rows, completed, skipped = [], [], []
    groups = dict(tuple(cand.groupby("option_id", sort=False)))
    for option in ordering.sort_values(groups, "option_id"):
        part = groups[option]
        score_o = {m: score[(m, option)] for m in part.store_id}
        pool = [m for m, n in sorted(zip(part.store_id, part.reason),
                                     key=lambda t: (score_o[t[0]], store_key(t[0])))
                if n != "store"]
        receivers = sorted(part.store_id[part.eligible], key=lambda m: (-score_o[m], store_key(m)))
        marked: set[str] = set()
        for receiver in receivers:
            if receiver in marked:                                               # became a donor: cannot receive
                continue
            left = need[(receiver, option)].copy()
            broken = stock[(receiver, option)] == 0
            donors = [d for d in pool if d not in marked and d != receiver]
            supply = np.zeros(len(_ORDERS), dtype=np.int64)
            for d in donors:
                supply += np.where(left > 0, stock[(d, option)], 0)
            if not (supply[broken] >= 1).all():
                skipped.append([option, receiver])                               # cannot be completed: untouched
                continue
            givers = set()
            for d in donors:
                give = np.minimum(left, stock[(d, option)])
                if give.sum() == 0:
                    continue
                for i in np.nonzero(give)[0]:
                    rows.append((option, product[(option, _ORDERS[i])], _ORDERS[i], d, receiver, int(give[i])))
                left -= give
                givers.add(d)
            marked.add(receiver)
            marked |= givers
            completed.append([option, receiver])
    if rows:
        moves = pd.DataFrame(rows, columns=plan.COLUMNS)
        moves = plan.sort_moves(moves.astype({"size_order": "int64", "units": "int64"})).reset_index(drop=True)
    else:
        moves = plan.empty(arm, g.season, {}).moves
    info = {"windows": [w if w == "std" else int(w) for w in windows], "solution": "rule",
            "completed_receivers": completed, "skipped_receivers": skipped,
            "scores": score_table.to_dict("records")}
    return plan.Plan(arm=arm, season=g.season, moves=moves, info=info)
