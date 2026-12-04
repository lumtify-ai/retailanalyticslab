"""The SHAPE of the life-cycle curve: h weeks after launch, how much of the season's
demand has passed (cumulative share k_h).

The information of the RPT decision comes from the current season (the user's
sentence: "RPT looks at this season, not at the past"). But to carry the first
weeks' sales over to the season the curve's shape is needed; the shape depends on the
calendar and the category, not on the product, and is learnt **from past seasons**.
The level (how well the product itself is doing) comes from this season's early
weeks — `censoring.py`.

THREE METHODS

    raw          past seasons' SALES (gross), summed within the group and spread over
                 the weeks (what FRR 2001's retailer did). Sales are censored: when a
                 hit runs out in its third week the tail of the curve thins
                 artificially and the early weeks swell.
    adjusted     sales + the shared Simple's loss (`censoring.decision_demand`): the
                 demand of out-of-stock and sold-out days is rebuilt from the in-stock
                 days of the same cell and option. Simple is in decision-date mode
                 (Ruling R4): the decision date is the morning of the game season's
                 first launch, the multipliers from the seasons closed then
                 (`prepare.multipliers_closed`); the past seasons are adjusted with
                 the data known that morning.
    true         the true demand. Only with a truth table given as an argument
                 (`truth=`; in the report from the referee) and only for the report /
                 tests; no decision uses this curve. The module does not read the
                 referee.

TARGET. `markdown`: season demand = launch → markdown start (FRR's "season"; the
full-price period). `exit`: launch → exit, markdown period included (to see the share
an RPT will sell at markdown).

SCOPE. Store and online cells (the same scope as `censoring`).

LEAK SHIELD. `game_curve` / `game_curves` use only the seasons fully closed before
the game season (`source.past_seasons`: AW24 ← SS23, AW23, SS24; SS25 ← + AW24) and
only the rows before the game's first launch morning
(`decision_demand(…, t0, …)`). The `exit` curve cannot see the last weeks of a past
season whose exit is after the game start (SS24 exit 2024-08-26, AW24 launch
2024-08-19; AW24 exit 2025-02-24, SS25 launch 2025-02-10); whatever the cut data show.

ORDER. The groups are keyed in canonical order (`ordering`): a category × wave curve
lists its groups as the Turkish edition does.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import ordering, source

METHODS = ("raw", "adjusted", "true")
TARGETS = ("markdown", "exit")
# group columns that carry labels with a canonical order
_GROUP_KINDS = {"category": "category", "subcategory": "subcategory", "line": "line"}


@dataclass(frozen=True)
class Curve:
    """A weekly share table per group.

    shares      {group key (tuple): array}; element h of the array is week h's share
                of the season demand (sums to 1)
    group       group columns, e.g. ("wave",) or ("category", "wave")
    fallback    the coarser curve used when a group is missing (or None)
    """

    shares: dict
    group: tuple
    method: str
    target: str
    seasons: tuple
    fallback: "Curve | None" = None

    def _row(self, key) -> np.ndarray:
        key = key if isinstance(key, tuple) else (key,)
        if key in self.shares:
            return self.shares[key]
        if self.fallback is not None:
            return self.fallback._row(key[-1:])
        raise KeyError(f"no {key} in the curve")

    def k(self, key, h: float) -> float:
        """The cumulative share of the first h weeks (up to the start of week h)."""
        share = self._row(key)
        whole = int(np.floor(h))
        k = share[:whole].sum()
        if whole < len(share):
            k += (h - whole) * share[whole]
        return float(min(k, 1.0))

    def remaining(self, key, h: float) -> float:
        """The share left from the start of week h to the end of the season."""
        return 1.0 - self.k(key, h)

    def table(self) -> pd.DataFrame:
        """The shares as a table (row: group, column: h)."""
        H = max(len(v) for v in self.shares.values())
        return pd.DataFrame({k: np.pad(v, (0, H - len(v))) for k, v in self.shares.items()}).T

    def cumulative(self, key) -> np.ndarray:
        """k_0 = 0, k_1, …, k_H = 1."""
        return np.concatenate([[0.0], np.cumsum(self._row(key))])


def _group_order(group: tuple, keys) -> list:
    """Group keys (tuples) in canonical order."""
    kinds = [_GROUP_KINDS.get(g) for g in group]

    def k(t):
        return tuple(ordering.key(kind, v) if kind else (v,) for kind, v in zip(kinds, t))

    return sorted(keys, key=k)


def _weekly(table: pd.DataFrame, value: str, opt: pd.DataFrame, group: tuple,
            target: str) -> pd.DataFrame:
    """Brings a cell-day table (date, option_id, `value`) down to group × week since
    launch totals; only the target window (launch ≤ date < markdown / exit)."""
    if target not in TARGETS:
        raise ValueError(target)
    end = "markdown_start" if target == "markdown" else "exit_date"
    o = opt[["option_id", "launch_date", end, *group]].drop_duplicates("option_id").copy()
    o["option_id"] = o["option_id"].astype(str)
    d = pd.DataFrame({"option_id": table["option_id"].astype(str).to_numpy(),
                      "date": table["date"].to_numpy("datetime64[ns]"),
                      "w": table[value].to_numpy(np.float64)})
    d = d.merge(o, on="option_id")
    d = d[(d["date"] >= d["launch_date"]) & (d["date"] < d[end])]
    d["h"] = (d["date"] - d["launch_date"]).dt.days // 7
    d["_g"] = list(zip(*[d[g] for g in group]))
    return d.groupby(["_g", "h"], sort=False)["w"].sum().reset_index()


def learn_curve(table: pd.DataFrame | None, opt: pd.DataFrame, seasons, method: str = "adjusted",
                group: tuple = ("wave",), target: str = "markdown", line: str = "Collection",
                truth: pd.DataFrame | None = None) -> Curve:
    """A curve from the `line` options of the given seasons.

    table   the output of `censoring.decision_demand` (cell-day; `gross_sales`,
            `demand`): raw → gross_sales, adjusted → demand
    truth   only `method="true"`: the cell-day true demand (date, option_id, demand);
            this method does not read `table`
    """
    if method not in METHODS:
        raise ValueError(method)
    if method == "true":
        if truth is None:
            raise ValueError("learn_curve: the 'true' method needs the truth table as an argument (truth=)")
        table, value = truth, "demand"
    else:
        value = "gross_sales" if method == "raw" else "demand"
    seasons = tuple(seasons)
    o = opt[opt["season_code"].isin(seasons) & (opt["line"] == line)]
    table = table[table["option_id"].astype(str).isin(set(o["option_id"].astype(str)))]
    w = _weekly(table, value, o, tuple(group), target)

    rows = {}
    groups = dict(tuple(w.groupby("_g", sort=False)))
    for g in _group_order(tuple(group), groups):
        wg = groups[g]
        H = int(wg["h"].max()) + 1
        v = wg.groupby("h")["w"].sum().reindex(range(H), fill_value=0.0).to_numpy(float)
        rows[g] = v / v.sum() if v.sum() > 0 else v

    fallback = None
    if tuple(group) != ("wave",) and "wave" in group:
        fallback = learn_curve(table if method != "true" else None, opt, seasons, method,
                               ("wave",), target, line, truth)
    return Curve(shares=rows, group=tuple(group), method=method, target=target,
                 seasons=seasons, fallback=fallback)


# ------------------------------------------------------------ game season


def past_seasons(game_season: str) -> tuple:
    """The seasons fully closed before the game season (`source.past_seasons`)."""
    return source.past_seasons(game_season)


def game_start(opt: pd.DataFrame, game_season: str) -> pd.Timestamp:
    """The game season's first launch morning (the learning's decision date, Ruling R4)."""
    s = opt.loc[opt["season_code"] == game_season, "launch_date"]
    if s.empty:
        raise ValueError(f"no {game_season} option")
    return pd.Timestamp(s.min()).normalize()


def past_pool(opt: pd.DataFrame, seasons, line: str = "Collection") -> pd.DataFrame:
    """The `line` options of the past seasons, launch to exit (the curve's decision pool)."""
    o = opt[opt["season_code"].isin(tuple(seasons)) & (opt["line"] == line)]
    return pd.DataFrame({"option_id": o["option_id"].astype(str).to_numpy(),
                         "start": pd.to_datetime(o["launch_date"]).to_numpy(),
                         "end": pd.to_datetime(o["exit_date"]).to_numpy()})


def past_demand(daily: pd.DataFrame, opt: pd.DataFrame, game_season: str, multipliers,
                line: str = "Collection") -> pd.DataFrame:
    """The past seasons' cell-day demand, as known on the game's first launch morning
    (`censoring.decision_demand(daily, t0, multipliers, past_pool)`). `multipliers`
    from the seasons closed at t0 (`prepare.multipliers_closed(…, t0)`)."""
    from .censoring import decision_demand

    past = past_seasons(game_season)
    t0 = game_start(opt, game_season)
    return decision_demand(daily, t0, multipliers, past_pool(opt, past, line))


def game_curve(daily: pd.DataFrame, opt: pd.DataFrame, game_season: str, multipliers,
               method: str = "adjusted", group: tuple = ("wave",),
               target: str = "markdown") -> Curve:
    """The curve for a game season: the past seasons, with the data known by the
    game's first launch morning (leak shield). `method` raw or adjusted."""
    if method == "true":
        raise ValueError("game_curve: 'true' is not a decision curve; learn_curve(truth=…)")
    demand = past_demand(daily, opt, game_season, multipliers)
    return learn_curve(demand, opt, past_seasons(game_season), method, group, target)


def game_curves(daily: pd.DataFrame, opt: pd.DataFrame, game_season: str, multipliers) -> dict:
    """The game season's four curves {(method, target): Curve}, from one estimate."""
    demand = past_demand(daily, opt, game_season, multipliers)
    past = past_seasons(game_season)
    return {(m, t): learn_curve(demand, opt, past, m, ("wave",), t)
            for m in ("raw", "adjusted") for t in TARGETS}
