"""Rule-based groups: Lumoda's current practice (K1 region, K2 sales volume grade, K3 region × grade)
and the location rule (K4).

Rule: this is a decision module; it reads only the `scope` and `sales` inputs that come from the
published tables and does not touch the hidden truth or the measurement modules (AST lock,
`tests/test_leak.py`). Each function labels **every** store in `scope` (clustered and new) and
returns a `Series` indexed by `store_id`; the `scope` row order is kept.

**K1 `region`.** The published `region` as it is.

**K2 `volume_grade`.** The net revenue of the last 12 months before the decision day
(`decision_day - 1 year <= date < decision_day`): sales minus returns, that is the sum of
`revenue` (a return row has negative revenue; the amount after discount). The stores are ranked
from largest to smallest among the clustered stores (`clusterable`); stores with equal revenue in
`store_id` order. For n clustered stores the first `round(GRADE_A · n)` stores are A, the next
`round(GRADE_B · n)` B, the rest C (rounding half up; 13 / 20 / 34 for 67 stores, 2 / 3 / 5 for 10
stores).

*New store* (`new`, below the history threshold `HISTORY_WEEKS_THRESHOLD`): it does not enter the
ranking and gets grade **C**; it has no history long enough for a revenue ranking, and in planning
a new store goes into the most cautious grade first. A store past the threshold but short of 12
months (26–51 weeks) enters the ranking, but its revenue is **annualised**: if `g` days passed from
its first sale day to the decision day, the revenue is multiplied by `window_days / g` (daily revenue
rate × window). Otherwise a store with a short history would fall to C only for its missing months.
The cost: a short history sees a single season, annualising does not correct seasonality (the
annualised revenue of a store opened in summer can come out inflated, of one opened in winter low).
`net_revenue` gives this annualised revenue (the report's thresholds come from it). Annualising
applies to **every** store below `FULL_YEAR_WEEKS` (52), the new store too: a new store's annualised
revenue is for reporting only (at SS25 S041: raw 45.4 M, annualised 125.9 M); its grade stays C
whatever it is, because it does not enter the ranking.

*Deduplication.* The real `sales` has identical rows: 200 pairs in the whole published table, 70
pairs in the 12-month revenue window before the SS25 decision day (each two copies). `net_revenue`
drops the identical repeats among the window's rows itself (the `select distinct` rule of the shared
`retail_analytics.source.clean_sales` view), so it does not depend on the caller's deduplication.
The rule works over **all the columns given**: give the raw row with `product_id`, `units` …; if
only (`date, store_id, revenue`) is given, two real sales of the same amount on the same day count as
one. If you give a daily total, the rows are already unique.

**K3 `region_grade`.** Lumoda's planning grid: the label is `region×grade` (e.g. `Marmara×A`). The
cells are laid out in grade order A-B-C; in each region a cell without at least `K3_MIN` stores
**merges into the neighbouring grade's** cell (neighbour: the filled, adjacent cell in the row; if B
is empty, A and C are adjacent). The merge rule, within a region, is this loop (until one group is
left in the region or every group reaches `K3_MIN`):

    1. the group with the fewest stores is chosen (on a tie the one on the A side);
    2. a group on the A or C side has a single neighbour, the group holding B: **B first**, that is
       a small end cell is added to B (or to the group holding B);
    3. if the middle group (holding B) is small, it merges with whichever of its two neighbours has
       fewer stores (on a tie A).

A merged group's label writes the grades side by side in order: `Marmara×AB`, `Marmara×ABC`. If the
whole region has fewer than `K3_MIN` stores it stays a single group (e.g. `Aegean×ABC`); regions do not
merge. A new store counts as C.

**K4 `location`.** From the published city field, with the case's explicit table
(`source.CITY_CLIMATE`, `source.RESORTS`, `source.METRO`): `metro` for a metro city; otherwise the
city's climate class; `warm_coast` for a holiday resort. A city not in the table is an error (it is not
assigned silently).
"""

import math

import pandas as pd

from store_clustering import constants, ordering, source

GRADES = ("A", "B", "C")
SEPARATOR = "×"
_HALF = 1e-9


def _by_id(scope: pd.DataFrame, values) -> pd.Series:
    s = pd.Series(list(values), index=pd.Index(scope["store_id"].astype(str), name="store_id"),
                  dtype=object)
    return s


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5 + _HALF))


def region(scope: pd.DataFrame) -> pd.Series:
    """K1: the published region."""
    return _by_id(scope, scope["region"].astype(str)).rename("k1")


def net_revenue(sales: pd.DataFrame, scope: pd.DataFrame, decision_day) -> pd.Series:
    """The net revenue of the last 12 months (the sum of `revenue` net of returns); the revenue of a store
    with less than 12 months of history past the history threshold is annualised (module note). One
    value for each store in `scope` (no sales: 0). `sales`: at least the `date, store_id, revenue`
    columns (raw rows or daily totals); identical repeated rows drop (module note); nothing after the
    decision day is read."""
    decision = pd.Timestamp(decision_day).normalize()
    start = decision - pd.DateOffset(years=1)
    window_days = (decision - start).days
    s = sales.loc[(sales["date"] >= start) & (sales["date"] < decision)].drop_duplicates()
    ids_ = s["store_id"].astype(str)
    revenue = s["revenue"].groupby(ids_.to_numpy()).sum()
    first = s["date"].dt.normalize().groupby(ids_.to_numpy()).min()
    ids = scope["store_id"].astype(str)
    c = ids.map(revenue).fillna(0.0).astype("float64")
    g = (decision - ids.map(first)).dt.days.astype("float64")          # no sales: NaN
    short = (scope["history_weeks"].to_numpy() < constants.FULL_YEAR_WEEKS) & g.notna().to_numpy()
    factor = (window_days / g.clip(lower=1.0, upper=window_days)).where(short, 1.0)
    return _by_id(scope, (c * factor).to_numpy()).astype("float64").rename("net_revenue")


def volume_grade(sales: pd.DataFrame, scope: pd.DataFrame, decision_day) -> pd.Series:
    """K2: A / B / C (module note). A new store does not enter the ranking and gets C."""
    revenue = net_revenue(sales, scope, decision_day)
    clusterable = pd.Series(scope["clusterable"].to_numpy(dtype=bool), index=revenue.index)
    ranked = ordering.sort_frame(
        pd.DataFrame({"revenue": revenue[clusterable], "store": revenue.index[clusterable]}),
        ["revenue", ("store", "store_id")], ascending=[False, True])
    n = len(ranked)
    n_a = _round_half_up(constants.GRADE_A * n)
    n_b = _round_half_up(constants.GRADE_B * n)
    grade = pd.Series("C", index=revenue.index, dtype=object, name="k2")
    grade.loc[ranked["store"].iloc[:n_a]] = "A"
    grade.loc[ranked["store"].iloc[n_a:n_a + n_b]] = "B"
    return grade


def _merge(counts: dict[str, int]) -> dict[str, str]:
    """From a region's grade → store count table, grade → the group's grades (`AB`, `ABC`)."""
    groups = [[s, n] for s, n in counts.items() if n > 0]       # the filled cells in A, B, C order
    while len(groups) > 1 and min(n for _, n in groups) < constants.K3_MIN:
        i = min(range(len(groups)), key=lambda j: (groups[j][1], j))        # the smallest, on a tie the A side
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:                                                   # the middle one: the neighbour with fewer stores, on a tie A
            j = i - 1 if groups[i - 1][1] <= groups[i + 1][1] else i + 1
        a, b = sorted((i, j))
        groups[a] = [groups[a][0] + groups[b][0], groups[a][1] + groups[b][1]]
        del groups[b]
    return {c: name for name, _ in groups for c in name}


def region_grade(scope: pd.DataFrame, grade: pd.Series) -> pd.Series:
    """K3: `region×grade`, small cells merged (module note). `grade`: the K2 grade (indexed by
    `store_id`)."""
    b = scope["region"].astype(str).to_numpy()
    g = grade.reindex(scope["store_id"].astype(str)).to_numpy()
    df = pd.DataFrame({"region": b, "grade": g})
    out = pd.Series(index=_by_id(scope, b).index, dtype=object, name="k3")
    for name, sub in df.groupby("region", sort=True):           # each region on its own: the order does not matter
        counts = sub["grade"].value_counts()
        mapping = _merge({c: int(counts.get(c, 0)) for c in GRADES})
        out.iloc[sub.index] = [f"{name}{SEPARATOR}{mapping[c]}" for c in sub["grade"]]
    return out


def location(scope: pd.DataFrame) -> pd.Series:
    """K4: `metro` or the city's climate class; holiday resorts `warm_coast`."""
    unknown = ordering.sort_values(set(scope["city"].astype(str)) - set(source.CITY_CLIMATE), "city")
    if unknown:
        raise ValueError(f"a city not in the city → climate table: {unknown}")

    def grade(city: str) -> str:
        if city in source.METRO:
            return "metro"
        return "warm_coast" if city in source.RESORTS else source.CITY_CLIMATE[city]

    return _by_id(scope, [grade(str(c)) for c in scope["city"]]).rename("k4")
