"""The scene of article 1: choosing the story (spec §6, Ruling R31).

    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.game story-input     # once: the input from the runs
    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.story [--story OPTION:SKU] [--candidates]

THE PLOT. Ali (the Istanbul stores) and Veli (Anatolia) collide one Monday over the
scarce DC stock of the same product; Veli entered first, so Ali's stores run out of sizes;
Pars, with a single morning picking order, says "send the scarce goods to where they sell
fastest". The scene is searched for in the published world (the `lumoda_unconstrained`
run = the published v4, Ruling R4), inside the game window.

THE UNIT. One (Monday, SKU): that morning Lumoda's physical store requests and the
`replenishment` shipments leaving the DC. Store sets (the person from the `istanbul` flag
of `source.physical_stores`: Istanbul = Ali, otherwise Veli):

    ali_not_shipped   Istanbul stores that requested and received nothing
    veli_shipped      Anatolian stores that received goods (shipment > 0)

RATE. In-stock-day rate = sales on in-stock days / in-stock days (the daily table
`stock.daily_store`: stock before sales > 0, i.e. `day_state != 'out_of_stock'`; gross
sales). A set's rate is pooled (Σ sales / Σ in-stock store-days). `after`: the `RATE_DAYS`
days from the Monday; `before`: the previous `RATE_DAYS` days (the history visible at the
decision).

CRITERIA (`CRITERIA`, in funnel order; Ruling R32):

    cut           Lumoda's requests exceeded the DC: total request > total shipped
                  (in unconstrained Lumoda the gap comes only from the DC stock: the
                  proportional cut)                                               never relaxed
    two_regions   both Istanbul and Anatolia requested and the direction is the story's:
                  ≥ 1 ali_not_shipped, ≥ 1 veli_shipped                            never relaxed
    before_too    in the `RATE_DAYS` days before the cut ali_not_shipped's in-stock-day
                  rate is above veli_shipped's: Pars's rule ("the scarce goods to the
                  fastest seller") would have sent the goods to Ali with what was known
                  at the decision                                                 relaxed 3rd
    after_too     in the next `RATE_DAYS` days too ali_not_shipped is faster (both sides
                  with at least one in-stock day)                                 relaxed 2nd
    sized         the product has sizes (size set not "One Size"): "the sizes run
                  out"                                                            relaxed 1st

Relaxing (the RPT / block-transfer `story` pattern): if the strict search has no
candidate, ONE criterion is relaxed (in `RELAXABLE` order), then pairs, then triples; the
first set that gives a candidate is chosen. `relaxed` is the criteria the chosen scene
fails. If none gives one, `LookupError` (the funnel in the message). Why the order:
`sized` is the story's ornament; `after_too` confirms the lesson; `before_too` is the
lesson itself (the information Pars's rule could use at the decision), relaxed last.

REPORT COLUMN `rule_better` (R31, R32: not on the ladder): on that option, in the game
window, `demo_rule_a100_unconstrained` (the rule, unconstrained DC) beats
`lumoda_unconstrained`: higher availability OR lower lost-sales rate (the
`metrics.customer_metrics` definition; the values come from the input). The whole
window's option metric mixes the rule's plain target level (R30) with that Monday's
allocation decision, so it stopped being a criterion; it is printed in the funnel and in
`story.json`.

ORDER (within the same set; R32): first the scale preference (`scale`: total request ≥
`SCALE_REQUEST` = one carton and shipped ≥ 1; not a filter), then the evidence
(`evidence`): the smaller of the Poisson z of the before and after windows,
z = (r_ali − r_veli) / √(max(s_ali, 1) / d_ali² + max(s_veli, 1) / d_veli²) (r rate, s
sales, d in-stock store-days): it weighs the rate gap, the in-stock days and the units
behind each rate in one number; then the total request (larger first), the Monday, the SKU.

`--story OPTION:SKU` forces the choice (the SKU's Monday that fails the fewest criteria);
the CLI's default is `EXECUTOR_CHOICE`. Alternative: the ladder's first place when the
chosen option is left out.

"SALES ON AN EMPTY SHELF" (`censoring_example`): the cell with the largest gap between the
calendar-day rate (sales / eligible days) and the in-stock-day rate (at least
`CENSORING_MIN_IN_STOCK` in-stock days and at least one empty day); the CLI searches the
scene's SKU, in the game window (otherwise its option).

LEAK. This module is on the list of decision modules (`tests/test_leak.py`): it imports
neither the engine nor the generator nor the referee. Everything from the runs (Lumoda's
request log, the shipments, the two arms' option metrics) is read as data from
`output/story_input/`, written by `python -m warehouse_to_store.game story-input`; the run
keys in `source.json` must match `output/game.json`'s (`check_input`). Sales and stock come
from the published DuckDB.

CANONICAL ORDER. The Turkish edition sorts store and product ids as text (the store
table, the (Monday, SKU) rows, the ties of the ladder and of the empty-shelf cell, the
store lists of the scene). English product ids sort differently (colour codes), so every
such sort goes through `ordering` (kinds `store_id`, `product_id`).
"""

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from retail_analytics import stock

from . import ordering, source
from .constants import GAME_END, GAME_START, OUTPUT

RATE_DAYS = 28                   # the in-stock-day rate window (the next / previous four weeks)
CENSORING_MIN_IN_STOCK = 7       # sales-on-an-empty-shelf cell: at least a week of in-stock days
RUNS = {"lumoda": "lumoda_unconstrained", "rule": "demo_rule_a100_unconstrained"}    # R31
INPUT_DIR = OUTPUT / "story_input"
GAME_FILE = OUTPUT / "game.json"
STORY_FILE = OUTPUT / "story.json"
DUCKDB_MEMORY = "6GB"

SCALE_REQUEST = 7                # scale preference: total request ≥ one carton (standard 7)

CRITERIA = ("cut", "two_regions", "before_too", "after_too", "sized")     # R32
RELAXABLE = ("sized", "after_too", "before_too")              # the relaxing order

ONE_SIZE = "One Size"            # the size set of single-size products

# The executor's choice (the user gave full authority; presented at the reading gate): the
# R32 ladder's first place, meeting every criterion, the strongest evidence in both windows
# (task 11 correction report). (option_id, SKU); the Monday is chosen from the SKU.
EXECUTOR_CHOICE = ("MDL0639-BGE", "MDL0639-BGE-XL")


@dataclass
class Story:
    option_id: str
    sku: str
    monday: date
    monday_index: int                      # which Monday of the game window (from 0)
    ali_stores: list[str]                  # the Istanbul stores that requested that morning
    veli_stores: list[str]                 # the Anatolian stores that requested that morning
    shipped: list[str]                     # the stores that received goods
    not_shipped: list[str]                 # the stores that requested and received nothing
    relaxed: list[str]                     # the criteria the scene fails
    alternative: str | None                # "OPTION:SKU"


# ------------------------------------------------------------- daily arrays


def _day(x) -> pd.Series:
    return pd.to_datetime(x).dt.normalize()


def _code(s: pd.Series, universe: pd.Index) -> np.ndarray:
    """The `universe` position of an id column (−1 outside it); a categorical column maps
    its categories once (millions of rows)."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        k = np.append(universe.get_indexer(s.cat.categories.astype(str)), -1)
        return k[s.cat.codes.to_numpy()]          # code −1 (missing) → the last item, −1
    return universe.get_indexer(s.astype(str))


def _daily_arrays(sales: pd.DataFrame, in_stock: pd.DataFrame, M: pd.Index, U: pd.Index, t0: pd.Timestamp):
    """Arrays for the eligible cell-days (`in_stock`'s rows; inside the universe M × U):
    cell `c` = m·|U| + u, day (from t0), the in-stock flag, that day's sales (`sales`
    summed on the same cell-day; sales without a row in `in_stock` dropped)."""
    C = len(M) * len(U)

    def key(df):
        m, u = _code(df["store_id"], M), _code(df["product_id"], U)
        d = (_day(df["date"]) - t0).dt.days.to_numpy(dtype=np.int64)
        ok = (m >= 0) & (u >= 0)
        c = m.astype(np.int64) * len(U) + u
        return ok, c, d

    ok, c, d = key(in_stock)
    st = in_stock["in_stock"].to_numpy(dtype=bool)[ok]
    c, d = c[ok], d[ok]
    sok, sc, sd = key(sales)
    sk = sd[sok] * C + sc[sok]
    sa = pd.Series(sales["units"].to_numpy(dtype=float)[sok]).groupby(sk).sum()
    i = pd.Index(sa.index).get_indexer(d * C + c)
    units = np.where(i >= 0, sa.to_numpy()[np.maximum(i, 0)], 0.0)
    return c, d, st, units


# ------------------------------------------------------------- store table and features


def store_table(requests: pd.DataFrame, shipments: pd.DataFrame, sales: pd.DataFrame,
                in_stock: pd.DataFrame, stores: pd.DataFrame, days: int = RATE_DAYS) -> pd.DataFrame:
    """One row per (Monday, SKU, requesting physical store).

    requests   date (Monday), store_id, product_id, option_id, size_set, request
    shipments  date (departure), store_id (destination), product_id, units: replenishment from the DC
    sales      date, store_id, product_id, units (daily gross sales)
    in_stock   date, store_id, product_id, in_stock (bool): the eligible cell-days
    stores     `source.physical_stores` (store_id, istanbul)

    Columns: date, product_id, store_id, option_id, size_set, request, shipped, istanbul,
    in_stock_days / sales (the next `days` days, in-stock days), before_in_stock_days /
    before_sales (the previous `days` days). A store not in `stores` (online) drops. Rows
    in canonical (date, product_id, store_id) order."""
    a = ["date", "store_id", "product_id"]
    req = requests.loc[requests["request"].to_numpy() > 0, a + ["option_id", "size_set", "request"]].copy()
    req["date"] = _day(req["date"])
    for c in ("store_id", "product_id"):
        req[c] = req[c].astype(str)
    req = req.groupby(a, as_index=False, sort=False).agg(
        option_id=("option_id", "first"), size_set=("size_set", "first"), request=("request", "sum"))
    sv = pd.DataFrame({"date": _day(shipments["date"]), "store_id": shipments["store_id"].astype(str),
                       "product_id": shipments["product_id"].astype(str), "shipped": shipments["units"].to_numpy()})
    sv = sv.groupby(a, as_index=False)["shipped"].sum()
    t = req.merge(sv, on=a, how="left")
    t["shipped"] = t["shipped"].fillna(0).astype(np.int64)
    t["request"] = t["request"].astype(np.int64)
    person = stores.assign(store_id=stores["store_id"].astype(str)).set_index("store_id")["istanbul"].astype(bool)
    t = t[t["store_id"].isin(person.index)].reset_index(drop=True)
    t["istanbul"] = t["store_id"].map(person).to_numpy(dtype=bool)
    for prefix in ("", "before_"):
        t[f"{prefix}in_stock_days"] = 0
        t[f"{prefix}sales"] = 0.0
    if t.empty:
        return t
    M = pd.Index(ordering.sort_values(t["store_id"].unique(), "store_id"))
    U = pd.Index(ordering.sort_values(t["product_id"].unique(), "product_id"))
    t0 = t["date"].min() - pd.Timedelta(days, unit="D")
    c, d, st, units = _daily_arrays(sales, in_stock, M, U, t0)
    C = len(M) * len(U)
    tc = M.get_indexer(t["store_id"]).astype(np.int64) * len(U) + U.get_indexer(t["product_id"])
    td = (t["date"] - t0).dt.days.to_numpy(dtype=np.int64)
    sd_a, sa_a = np.zeros(len(t), dtype=np.int64), np.zeros(len(t))
    sd_b, sa_b = np.zeros(len(t), dtype=np.int64), np.zeros(len(t))
    for p in np.unique(td):
        sel = td == p
        for sd_, sa_, lo, hi in ((sd_a, sa_a, p, p + days), (sd_b, sa_b, p - days, p)):
            m = st & (d >= lo) & (d < hi)
            sd_[sel] = np.bincount(c[m], minlength=C)[tc[sel]]
            sa_[sel] = np.bincount(c[m], weights=units[m], minlength=C)[tc[sel]]
    t["in_stock_days"], t["sales"], t["before_in_stock_days"], t["before_sales"] = sd_a, sa_a, sd_b, sa_b
    return ordering.sort_frame(t, ["date", ("product_id", "product_id"), ("store_id", "store_id")]
                               ).reset_index(drop=True)


def _first_monday(start) -> pd.Timestamp:
    b = pd.Timestamp(start).normalize()
    return b + pd.Timedelta((7 - b.dayofweek) % 7, unit="D")


def _rate(sales: pd.Series, days: pd.Series) -> pd.Series:
    return sales / days.where(days > 0)


def features(table: pd.DataFrame, rule_metrics: pd.DataFrame, start=GAME_START) -> pd.DataFrame:
    """The criteria inputs per (Monday, SKU). rule_metrics: option_id, availability_rule,
    availability_lumoda, lost_sales_rate_rule, lost_sales_rate_lumoda (the game window, R31).

    Columns: request_total, shipped_total, n_request, n_ali_request, n_veli_request,
    n_ali_not_shipped, n_veli_shipped; for the ali_not_shipped and veli_shipped sets
    `sd_*` (in-stock store-days), `sales_*`, `rate_*` (after) and their `before_`
    counterparts; monday_index; the rule metrics. Rows in canonical (date, product_id)
    order (the Turkish groupby sorts the ids as text)."""
    t = table
    ist = t["istanbul"].to_numpy(dtype=bool)
    went = t["shipped"].to_numpy() > 0
    ali, veli = ist & ~went, ~ist & went
    d = pd.DataFrame({
        "date": t["date"], "product_id": t["product_id"], "option_id": t["option_id"], "size_set": t["size_set"],
        "request": t["request"], "shipped": t["shipped"], "n_request": 1, "n_ali_request": ist.astype(int),
        "n_veli_request": (~ist).astype(int), "n_ali_not_shipped": ali.astype(int), "n_veli_shipped": veli.astype(int)})
    for prefix in ("", "before_"):
        for group, mask in (("ali", ali), ("veli", veli)):
            d[f"{prefix}sd_{group}"] = np.where(mask, t[f"{prefix}in_stock_days"], 0)
            d[f"{prefix}sales_{group}"] = np.where(mask, t[f"{prefix}sales"], 0.0)
    total = [c for c in d.columns if c not in ("date", "product_id", "option_id", "size_set", "request", "shipped")]
    # `table` is in canonical (date, product_id, store_id) order: with sort=False the groups
    # come in canonical (date, product_id) order and each group's rows (its stores) are
    # summed in canonical store order, as the Turkish sorted groupby does
    d = ordering.sort_frame(d, ["date", ("product_id", "product_id")])
    f = d.groupby(["date", "product_id"], as_index=False, sort=False).agg(
        option_id=("option_id", "first"), size_set=("size_set", "first"),
        request_total=("request", "sum"), shipped_total=("shipped", "sum"), **{c: (c, "sum") for c in total})
    for prefix in ("", "before_"):
        for group in ("ali", "veli"):
            f[f"{prefix}rate_{group}"] = _rate(f[f"{prefix}sales_{group}"], f[f"{prefix}sd_{group}"])
    f["monday_index"] = ((f["date"] - _first_monday(start)).dt.days // 7).astype(int)
    ko = rule_metrics[["option_id", "availability_rule", "availability_lumoda", "lost_sales_rate_rule",
                       "lost_sales_rate_lumoda"]].drop_duplicates("option_id")
    return f.merge(ko, on="option_id", how="left")


# ------------------------------------------------------------- pure criteria logic


def flags(f: pd.DataFrame) -> pd.DataFrame:
    """Criteria flags (bool, `CRITERIA` columns; the same index as f). An undefined value
    (a NaN rate) fails the criterion."""
    return pd.DataFrame({
        "cut": f["request_total"] > f["shipped_total"],
        "two_regions": (f["n_ali_not_shipped"] > 0) & (f["n_veli_shipped"] > 0),
        "before_too": f["before_rate_ali"] > f["before_rate_veli"],
        "after_too": f["rate_ali"] > f["rate_veli"],
        "sized": f["size_set"].fillna("").astype(str) != ONE_SIZE,
    }, index=f.index)[list(CRITERIA)].fillna(False).astype(bool)


def rule_better(f: pd.DataFrame) -> pd.Series:
    """Report column (not on the ladder; R31, R32): on the option the rule's availability is
    higher or its lost-sales rate lower. False without metrics."""
    return ((f["availability_rule"] > f["availability_lumoda"])
            | (f["lost_sales_rate_rule"] < f["lost_sales_rate_lumoda"])).fillna(False).astype(bool)


def _z(sales_a, sd_a, sales_v, sd_v) -> pd.Series:
    ra, rv = _rate(sales_a, sd_a), _rate(sales_v, sd_v)
    se = np.sqrt(np.maximum(sales_a, 1) / sd_a.where(sd_a > 0) ** 2 + np.maximum(sales_v, 1) / sd_v.where(sd_v > 0) ** 2)
    return (ra - rv) / se


def evidence(f: pd.DataFrame) -> pd.DataFrame:
    """Evidence columns: `z_before`, `z_after` (Poisson z; module note), `evidence` = the
    smaller, `scale` (total request ≥ `SCALE_REQUEST` and shipped ≥ 1)."""
    zb = _z(f["before_sales_ali"], f["before_sd_ali"], f["before_sales_veli"], f["before_sd_veli"])
    za = _z(f["sales_ali"], f["sd_ali"], f["sales_veli"], f["sd_veli"])
    return pd.DataFrame({"z_before": zb, "z_after": za, "evidence": np.fmin(zb, za),
                         "scale": (f["request_total"] >= SCALE_REQUEST) & (f["shipped_total"] >= 1)}, index=f.index)


def rank(f: pd.DataFrame) -> pd.DataFrame:
    """The order of the candidates in the same criteria set (module note): scale, evidence,
    request, Monday, SKU (the SKU in canonical order)."""
    k = evidence(f)
    x = f.assign(_scale=k["scale"], _evidence=k["evidence"].fillna(-np.inf),
                 _sku=ordering.rank("product_id", f["product_id"]))
    x = x.sort_values(["_scale", "_evidence", "request_total", "date", "_sku"],
                      ascending=[False, False, False, True, True], kind="stable")
    return x.drop(columns=["_scale", "_evidence", "_sku"])


def funnel(flag: pd.DataFrame) -> list[tuple[str, int]]:
    """The number of candidates left as the criteria are applied in column order."""
    left = pd.Series(True, index=flag.index)
    count = [("pool", int(len(flag)))]
    for c in flag.columns:
        left &= flag[c]
        count.append((c, int(left.sum())))
    return count


def _sets(relaxable: tuple[str, ...]):
    for size in range(len(relaxable) + 1):
        yield from combinations(relaxable, size)


def ladder_counts(flag: pd.DataFrame, relaxable: tuple[str, ...] = RELAXABLE) -> list[tuple[tuple[str, ...], int]]:
    """Relaxing set (in order) → the number of candidates with that set (the whole ladder)."""
    out = []
    for s in _sets(relaxable):
        need = [c for c in flag.columns if c not in s]
        out.append((s, int(flag[need].all(axis=1).sum())))
    return out


def ladder(f: pd.DataFrame, flag: pd.DataFrame, relaxable: tuple[str, ...] = RELAXABLE,
           rank_=rank) -> tuple[pd.DataFrame, list[str]]:
    """The candidates (ranked) of the first relaxing set that gives any, and the criteria the
    first candidate fails. The criteria never relaxed are required in every set. No
    candidate: LookupError (the funnel in the message)."""
    for s in _sets(tuple(relaxable)):
        need = [c for c in flag.columns if c not in s]
        mask = flag[need].all(axis=1)
        if mask.any():
            cand = rank_(f[mask])
            first = cand.index[0]
            return cand, [c for c in flag.columns if not flag.loc[first, c]]
    raise LookupError("no story found; the funnel: " + ", ".join(f"{a} {n}" for a, n in funnel(flag)))


def nearest(f: pd.DataFrame, flag: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """The nearest `n` candidates, from the fewest failed criteria (`--candidates`)."""
    d = rank(f)
    d = d.assign(failed=(~flag.loc[d.index]).sum(axis=1).to_numpy())
    d = d.sort_values("failed", kind="stable").head(n)
    return d.assign(relaxed=[", ".join(c for c in flag.columns if not flag.loc[i, c]) for i in d.index])


def parse_choice(text: str) -> tuple[str, str]:
    """`OPTION:SKU` → (option_id, SKU)."""
    part = text.split(":")
    if len(part) != 2 or not all(part):
        raise ValueError(f"--story must be OPTION:SKU, given: {text!r}")
    return part[0], part[1]


def choose_from_features(f: pd.DataFrame, force: tuple[str, str] | None = None) -> dict:
    """Pure choice: {"row", "relaxed", "first" (the ladder's first place or None),
    "alternative" ((row, relaxed) or None)}.

    force (option, SKU): the SKU's Monday that fails the fewest criteria (ties by `rank`);
    relaxed is EVERY criterion it fails (the never-relaxed ones included). The SKU not in
    the pool: LookupError; another option's: ValueError."""
    b = flags(f)
    first = None
    try:
        cand, rel = ladder(f, b)
        first = cand.iloc[0]
    except LookupError:
        if force is None:
            raise
    if force is None:
        row, relaxed = first, rel
    else:
        option, sku = force
        s = f[f["product_id"] == sku]
        if s.empty:
            raise LookupError(f"the forced SKU is not in the pool (Lumoda did not request it in the game window): {sku}")
        if (s["option_id"] != option).any():
            raise ValueError(f"{sku} is not option {option}'s: {s['option_id'].iloc[0]}")
        s = rank(s)
        s = s.assign(_t=(~b.loc[s.index]).sum(axis=1).to_numpy()).sort_values("_t", kind="stable")
        row = f.loc[s.index[0]]
        relaxed = [c for c in CRITERIA if not b.loc[row.name, c]]
    alternative = None
    other = f["option_id"] != row["option_id"]
    if other.any():
        try:
            cand, rel = ladder(f[other], b[other])
            alternative = (cand.iloc[0], rel)
        except LookupError:
            pass
    return {"row": row, "relaxed": relaxed, "first": first, "alternative": alternative}


def _store_rows(table: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    m = table[(table["date"] == row["date"]) & (table["product_id"] == row["product_id"])]
    return ordering.sort_frame(m, [("store_id", "store_id")])


def _story(row: pd.Series, relaxed: list[str], table: pd.DataFrame, alternative: str | None) -> Story:
    m = _store_rows(table, row)

    def ids(mask) -> list[str]:
        return [str(x) for x in m.loc[mask, "store_id"]]

    return Story(
        option_id=str(row["option_id"]), sku=str(row["product_id"]), monday=pd.Timestamp(row["date"]).date(),
        monday_index=int(row["monday_index"]),
        ali_stores=ids(m["istanbul"]), veli_stores=ids(~m["istanbul"]),
        shipped=ids(m["shipped"] > 0), not_shipped=ids(m["shipped"] == 0),
        relaxed=list(relaxed), alternative=alternative)


def _name(row: pd.Series) -> str:
    return f"{row['option_id']}:{row['product_id']}"


def choose(requests: pd.DataFrame, shipments: pd.DataFrame, sales: pd.DataFrame, in_stock: pd.DataFrame,
           stores: pd.DataFrame, rule_metrics: pd.DataFrame, force: tuple[str, str] | None = None, *,
           table: pd.DataFrame | None = None, f: pd.DataFrame | None = None) -> Story:
    """Chooses the scene (inputs as in `store_table` / `features`). Without force the
    ladder's first place. `table` / `f` are not built again if given."""
    if table is None:
        table = store_table(requests, shipments, sales, in_stock, stores)
    if f is None:
        f = features(table, rule_metrics)
    s = choose_from_features(f, force)
    alt = _name(s["alternative"][0]) if s["alternative"] is not None else None
    return _story(s["row"], s["relaxed"], table, alt)


# ------------------------------------------------------------- sales on an empty shelf


def cell_rates(sales: pd.DataFrame, in_stock: pd.DataFrame) -> pd.DataFrame:
    """Per cell (store_id, product_id): calendar_days (eligible days = `in_stock` rows),
    in_stock_days, sales (every eligible day), sales_in_stock, rate_calendar,
    rate_in_stock, gap (in stock − calendar). Rows in canonical (store, product) order."""
    M = pd.Index(ordering.sort_values(in_stock["store_id"].astype(str).unique(), "store_id"))
    U = pd.Index(ordering.sort_values(in_stock["product_id"].astype(str).unique(), "product_id"))
    t0 = _day(in_stock["date"]).min()
    c, _, st, units = _daily_arrays(sales, in_stock, M, U, t0)
    C = len(M) * len(U)
    calendar = np.bincount(c, minlength=C)
    h = pd.DataFrame({
        "store_id": np.repeat(M.to_numpy(), len(U)), "product_id": np.tile(U.to_numpy(), len(M)),
        "calendar_days": calendar, "in_stock_days": np.bincount(c[st], minlength=C),
        "sales": np.bincount(c, weights=units, minlength=C),
        "sales_in_stock": np.bincount(c[st], weights=units[st], minlength=C),
    })[calendar > 0].reset_index(drop=True)
    h["rate_calendar"] = h["sales"] / h["calendar_days"]
    h["rate_in_stock"] = _rate(h["sales_in_stock"], h["in_stock_days"])
    h["gap"] = h["rate_in_stock"] - h["rate_calendar"]
    return h


def censoring_example(sales: pd.DataFrame, in_stock: pd.DataFrame,
                      min_in_stock: int = CENSORING_MIN_IN_STOCK) -> tuple[str, str]:
    """Article 1's "sales on an empty shelf" trap: the cell with the largest gap between the
    calendar-day rate and the in-stock-day rate (at least `min_in_stock` in-stock days and
    at least one empty day; ties by store, SKU in canonical order). No candidate:
    LookupError."""
    h = cell_rates(sales, in_stock)
    h = h[(h["in_stock_days"] >= min_in_stock) & (h["calendar_days"] > h["in_stock_days"])]
    if h.empty:
        raise LookupError("no sales-on-an-empty-shelf cell (no cell with enough in-stock days and an empty day)")
    r = ordering.sort_frame(h, ["gap", ("store_id", "store_id"), ("product_id", "product_id")],
                            ascending=[False, True, True]).iloc[0]
    return str(r["store_id"]), str(r["product_id"])


# ------------------------------------------------------------- input


def check_input(source_json: dict, game_json: dict, runs: dict = RUNS) -> None:
    """The input's runs (`source.json`: role → {name, key}) must be the names in `runs`
    (R31) and their keys those of the measured runs in `game.json`."""
    record = game_json.get("runs", {})
    given = source_json.get("runs", {})
    for role, name in runs.items():
        expected = record.get(name, {}).get("key")
        if expected is None:
            raise RuntimeError(f"{name} is not in game.json: first `python -m warehouse_to_store.game grid`")
        e = given.get(role)
        if e is None or e.get("name") != name:
            raise RuntimeError(f"the story input's {role} run is not {name} (R31): {e}")
        if e.get("key") != expected:
            raise RuntimeError(f"the story input is stale: {name}'s key differs from game.json's; "
                               "rebuild it with `python -m warehouse_to_store.game story-input`")


def read_input(folder: Path = INPUT_DIR, game_path: Path = GAME_FILE, runs: dict = RUNS) -> dict:
    """The `story-input` output: {"requests", "shipments", "rule_metrics" (DataFrame),
    "source" (dict)}."""
    folder = Path(folder)
    if not (folder / "source.json").exists():
        raise FileNotFoundError(f"no story input ({folder}): first `python -m warehouse_to_store.game story-input`")
    source_json = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    check_input(source_json, json.loads(Path(game_path).read_text(encoding="utf-8")), runs)
    out = {name: pd.read_parquet(folder / f"{name}.parquet") for name in ("requests", "shipments", "rule_metrics")}
    out["source"] = source_json
    return out


# ------------------------------------------------------------- summary (the article's numbers)


def _number(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if np.isnan(v) else (int(v) if v.is_integer() and abs(v) < 2**53 else v)
    return x


def _json_value(x):
    if isinstance(x, (np.integer, np.floating)):
        return _number(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (date, pd.Timestamp)):
        return x.isoformat()
    raise TypeError(type(x).__name__)


def _rates(sd, sales) -> dict:
    return {"in_stock_days": _number(sd), "sales": _number(sales), "rate": (float(sales) / float(sd)) if sd else None}


def summary(h: Story, table: pd.DataFrame, f: pd.DataFrame, stores: pd.DataFrame, products: pd.DataFrame) -> dict:
    """The scene's numbers the article may quote (plain Python types). products: product_id,
    option_id, model_name, colour, subcategory, line, size, launch_date."""
    p = pd.Timestamp(h.monday)
    r = f[(f["date"] == p) & (f["product_id"] == h.sku)].iloc[0]
    u = products.assign(product_id=products["product_id"].astype(str)).set_index("product_id").loc[h.sku]
    m = _store_rows(table, pd.Series({"date": p, "product_id": h.sku}))
    info = stores.assign(store_id=stores["store_id"].astype(str)).set_index("store_id")
    launch = pd.Timestamp(u["launch_date"])
    b = flags(f.loc[[r.name]]).iloc[0]
    k = evidence(f.loc[[r.name]]).iloc[0]
    store_list = [{
        "store_id": x["store_id"], "name": info.loc[x["store_id"], "name"], "city": info.loc[x["store_id"], "city"],
        "person": "Ali" if x["istanbul"] else "Veli", "request": _number(x["request"]), "shipped": _number(x["shipped"]),
        "after": _rates(x["in_stock_days"], x["sales"]), "before": _rates(x["before_in_stock_days"], x["before_sales"]),
    } for _, x in m.iterrows()]

    def group(mask) -> dict:
        g = m[mask]
        return {"stores": list(g["store_id"]), **_rates(g["in_stock_days"].sum(), g["sales"].sum()),
                "before": _rates(g["before_in_stock_days"].sum(), g["before_sales"].sum())}

    rule = {k_: _number(r[k_]) for k_ in ("availability_rule", "availability_lumoda", "lost_sales_rate_rule",
                                          "lost_sales_rate_lumoda")}
    rule["better"] = [name for name, better in (
        ("availability", r["availability_rule"] > r["availability_lumoda"]),
        ("lost_sales_rate", r["lost_sales_rate_rule"] < r["lost_sales_rate_lumoda"])) if bool(better)]
    return {
        "option_id": h.option_id, "sku": h.sku, "model_name": u["model_name"], "colour": u["colour"],
        "subcategory": u["subcategory"], "line": u["line"], "size": u["size"], "size_set": r["size_set"],
        "launch": launch.date().isoformat(), "monday": p.date().isoformat(),
        "monday_index": h.monday_index, "monday_number": h.monday_index + 1,
        "days_since_launch": int((p - launch).days), "rate_window_days": RATE_DAYS,
        "request_total": _number(r["request_total"]), "shipped_total": _number(r["shipped_total"]),
        "n_request_stores": _number(r["n_request"]), "n_ali_request": _number(r["n_ali_request"]),
        "n_veli_request": _number(r["n_veli_request"]),
        "ali_stores": h.ali_stores, "veli_stores": h.veli_stores,
        "shipped": h.shipped, "not_shipped": h.not_shipped,
        "criteria": {c: bool(b[c]) for c in CRITERIA}, "relaxed": h.relaxed, "alternative": h.alternative,
        "rule_better": bool(rule_better(f.loc[[r.name]]).iloc[0]),
        "evidence": {"z_before": _number(k["z_before"]), "z_after": _number(k["z_after"]),
                     "evidence": _number(k["evidence"]), "scale": bool(k["scale"])},
        "groups": {"ali_not_shipped": group(m["istanbul"] & (m["shipped"] == 0)),
                   "veli_shipped": group(~m["istanbul"] & (m["shipped"] > 0))},
        "rule_metrics": rule, "stores": store_list,
    }


# ------------------------------------------------------------- CLI


def _censoring(sales: pd.DataFrame, in_stock: pd.DataFrame, h: Story, products: pd.DataFrame,
               stores: pd.DataFrame) -> dict:
    """The sales-on-an-empty-shelf cell of the scene's SKU (otherwise its option), in the
    game window."""
    win_st = (_day(in_stock["date"]) >= pd.Timestamp(GAME_START)) & (_day(in_stock["date"]) <= pd.Timestamp(GAME_END))
    win_sa = (_day(sales["date"]) >= pd.Timestamp(GAME_START)) & (_day(sales["date"]) <= pd.Timestamp(GAME_END))
    skus = products.loc[products["option_id"] == h.option_id, "product_id"].astype(str)
    for scope, group in (("sku", {h.sku}), ("option", set(skus))):
        st = in_stock[win_st & in_stock["product_id"].astype(str).isin(group)]
        sa = sales[win_sa & sales["product_id"].astype(str).isin(group)]
        try:
            store, sku = censoring_example(sa, st)
        except LookupError:
            continue
        hz = cell_rates(sa, st)
        x = hz[(hz["store_id"] == store) & (hz["product_id"] == sku)].iloc[0]
        info = stores.assign(store_id=stores["store_id"].astype(str)).set_index("store_id")
        return {"scope": scope, "store_id": store, "name": info.loc[store, "name"], "city": info.loc[store, "city"],
                "sku": sku, **{k: _number(x[k]) for k in ("calendar_days", "in_stock_days", "sales", "sales_in_stock",
                                                          "rate_calendar", "rate_in_stock", "gap")}}
    return {"scope": None}


def main(argv: list[str] | None = None) -> dict:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = argparse.ArgumentParser(prog="python -m warehouse_to_store.story", description=__doc__.split("\n")[0])
    a.add_argument("--story", metavar="OPTION:SKU", default=None,
                   help=f"forces the choice (default EXECUTOR_CHOICE {EXECUTOR_CHOICE})")
    a.add_argument("--candidates", action="store_true", help="list the scenes nearest the criteria ladder")
    a.add_argument("--input", type=Path, default=INPUT_DIR)
    a.add_argument("--game", type=Path, default=GAME_FILE)
    a.add_argument("--db", type=Path, default=None, help="the v4 DuckDB (default: the shared path)")
    a.add_argument("--output", type=Path, default=STORY_FILE)
    args = a.parse_args(argv)
    force = parse_choice(args.story) if args.story else EXECUTOR_CHOICE

    g = read_input(args.input, args.game)
    con = source.connect(args.db)
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'")
    con.execute("SET enable_progress_bar=false")
    stores = source.physical_stores(con)
    products = con.execute("""
        select product_id::varchar as product_id, option_id::varchar as option_id, model_name, colour, subcategory,
               line::varchar as line, size, size_set, launch_date from product""").df()
    requests = g["requests"].merge(products[["product_id", "option_id", "size_set"]], on="product_id", how="left")
    daily = stock.daily_store(con, GAME_START - timedelta(days=RATE_DAYS), GAME_END)
    sales = daily[["date", "store_id", "product_id"]].assign(units=daily["gross_sales"].to_numpy())
    in_stock = daily[["date", "store_id", "product_id"]].assign(
        in_stock=(daily["day_state"].astype(str) != "out_of_stock").to_numpy())
    del daily

    table = store_table(requests, g["shipments"], sales, in_stock, stores)
    f = features(table, g["rule_metrics"])
    b = flags(f)
    rb = rule_better(f)
    fun = funnel(b)
    sets = ladder_counts(b)
    single = {c: int(b[c].sum()) for c in CRITERIA} | {"rule_better (report)": int(rb.sum())}
    full = b.all(axis=1)
    report = {"full_match": int(full.sum()), "full_match_rule_better": int((full & rb).sum()),
              "full_match_scale": int((full & evidence(f)["scale"]).sum())}
    print(f"ladder funnel: {fun} + rule_better (report) {report['full_match_rule_better']}")
    print(f"single: {single}")
    print(f"candidates meeting every criterion: {report}")
    print("relaxing sets: " + ", ".join(f"{'+'.join(k) or 'strict'} {n}" for k, n in sets))
    if args.candidates:
        cols = ["date", "product_id", "failed", "relaxed", "request_total", "shipped_total", "n_ali_not_shipped",
                "n_veli_shipped", "before_sd_ali", "before_sales_ali", "before_sd_veli", "before_sales_veli", "sd_ali",
                "sales_ali", "sd_veli", "sales_veli", "z_before", "z_after", "rule_better"]
        x = f[b["cut"] & b["two_regions"]]
        x = nearest(x, b).join(evidence(x)[["z_before", "z_after"]]).assign(rule_better=rb)
        with pd.option_context("display.width", 300, "display.max_columns", 30):
            print(x[cols].to_string(index=False))

    s = choose_from_features(f, force)
    alt = s["alternative"]
    h = _story(s["row"], s["relaxed"], table, _name(alt[0]) if alt else None)
    first = _name(s["first"]) if s["first"] is not None else None
    o = {
        "scene": summary(h, table, f, stores, products),
        "alternative": summary(_story(alt[0], alt[1], table, None), table, f, stores, products) if alt else None,
        "choice": {"executor": ":".join(EXECUTOR_CHOICE), "forced": args.story, "ladder_first": first,
                   "ladder_first_monday": s["first"]["date"].date().isoformat() if s["first"] is not None else None},
        "ladder": {"criteria": list(CRITERIA), "relaxing_order": list(RELAXABLE), "funnel": fun, "single": single,
                   "report": report, "scale_request": SCALE_REQUEST,
                   "sets": [{"relaxed": list(k), "candidates": n} for k, n in sets]},
        "censoring": _censoring(sales, in_stock, h, products, stores),
        "source": g["source"],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(o, ensure_ascii=False, indent=1, default=_json_value), encoding="utf-8")
    sh = o["scene"]
    print(f"\nthe ladder's first place: {first}  (choice {h.option_id}:{h.sku}, alternative {h.alternative})")
    print(f"scene: {sh['model_name']} {sh['colour']} {sh['size']} ({sh['subcategory']}, {sh['line']}); "
          f"Monday {sh['monday_number']}, {sh['days_since_launch']} days after launch; request {sh['request_total']}, "
          f"shipped {sh['shipped_total']}; relaxed {h.relaxed or 'none'}")
    for k in ("ali_not_shipped", "veli_shipped"):
        gr = sh["groups"][k]
        print(f"  {k}: {gr['stores']} in-stock days {gr['in_stock_days']}, sales {gr['sales']}, rate {gr['rate']}; "
              f"rate before {gr['before']['rate']}")
    print(f"  evidence: {sh['evidence']}")
    print(f"  rule metric (report): {sh['rule_metrics']}")
    print(f"  censoring: {o['censoring']}")
    print(f"written: {args.output}")
    return o


if __name__ == "__main__":
    main()
