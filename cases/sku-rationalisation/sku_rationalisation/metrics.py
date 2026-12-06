"""Run metrics (spec §5): the chain contribution, the diagnosis, conservation, requested ↔ given increase, the
path cost, the transfer error.

    contribution(k, season)                       the chain contribution and its parts (the headline metric)
    diagnosis(k, lum, cut, season, w=None)        cut options, MOQ excess, leftover cost, markdown TRY, availability
    cut_table(k, cut, season)                     per cut option: demand, own sales, substituted, permanent loss
    conservation(k, lum, cut, season)             the contracts of the cut and of the measure (dict[str, bool])
    increase(k, lum, multipliers, season)         the extra initial buy the multiplier asked ↔ the capacity gave (Ruling R1, R3)
    cost(gaps)                                    the median and the paths ahead from the contribution gap per path
    transfer_error(estimate, truth)               the transfer share estimate's error against the true `IKAME_PAYI`

`k` is an arm run, `lum` the same path's Lumoda run: an `initial_allocation.engine.Run` or a lazy `RunRecord`
(both `table(name, columns, products)`). Tables are read with only the columns needed; the chain-wide sales
total is summed with DuckDB over the Parquet in a lazy record (a FULL run's `sales` is ~18 M rows and does
not come to memory); the other reads are filtered to the game season's Collection SKUs.

This module is on the measurement side (`tests/test_leak.py` `MEASURE_MODULES`; `simulation.RUN_EXCLUDED`): it
reads the run's hidden truth table (`truth`). Only `diagnosis` touches the world (the MOQ excess in `referee`,
the markdown TRY with the Markdown calendar's measure). The window is `referee.window` (season + outlet
transfers; one definition).

**Contribution** (`contribution`; spec §5, written in advance, not tuned). Window `[start, end)`:

    contribution = Σ all options (sales revenue − units sold × cost)
                   − Σ the game season's Collection options (units left at the window's end × cost)

Sales revenue is `sales.revenue`, units sold `sales.units` (net: return rows negative; every store, ONL and
the outlets), `date ∈ [start, end)`; the cost is the SKU's `cost_price`. The units **left** are the goods of
`end`'s morning (in the engine the snapshot is the day's first step; arrivals, recalls, departures and sales
are handled after it):

    store snapshot     `stock`, `date = end` (a Monday; only the cells whose window is open)
    recall             `shipment` type `recall`, `date = end`: the goods of the cells whose window closes on
                       `end`. The outlet transfer cells close exactly on `end` (exit + 84) and do not enter the
                       snapshot; that day the engine recalls the goods to the DC (FULL AW24 165,694, SS25
                       174,589 units: almost all of the leftover)
    DC snapshot        `dc_stock`, `date = end` (the goods leaving the DC on `end` are here)
    goods in transit   `shipment`, `date < end`, arriving on `end` or later (or after the data); goods
                       arriving on `end` at a (store, SKU) with a recall on `end` are in the recall row, so
                       they do not count as in transit

`conservation.leftover_balance` tests this with the conservation of goods. The other options (Basic, NOS,
the Outlet line, the other seasons) enter with their gross profit: the goods they buy in the window are not
a cost unless sold (they also sell after the window), so the replenishment at the window's end does not
change the contribution. Returns:

    contribution, revenue, cost_of_sold, leftover_cost, window [start, end] (ISO)
    game_season   revenue, cost_of_sold, leftover_cost, contribution, units_sold, units_left
    other         revenue, cost_of_sold, contribution, units_sold, line {line: contribution}

**Diagnosis** (`diagnosis`; not the headline). `cut` is the `option_id`s the arm cut (the game season's
Collection; otherwise `ValueError`).

    cut_count                 |cut|
    cut_plan_units            the cut options' Lumoda initial order units (the plan estimate, spec §4)
    cut_true_demand           the cut options' window demand in the arm run (units); = substituted +
                              permanent_loss
    substituted, permanent_loss   the totals of the same rows' `substituted`, `permanent_loss`
    cut_true_demand_lumoda    the same options' demand in the Lumoda run (`referee.true_demand`; the price
                              path's difference)
    moq_excess                the MOQ excess in the cut options' Lumoda initial buy (`referee.moq_excess`)
    leftover_cost             the arm run's game-season leftover cost (`contribution`)
    markdown_try              the markdown TRY of the game season's Collection: the Markdown calendar's
                              definition (`markdown_calendar.metrics.option_table`; the daily rate, no
                              promotion, the mainline/online lanes)
    availability              100 × |demand > 0 ∧ own_sales > 0| ÷ |demand > 0| cell-days: the game season's
                              Collection options, the physical stores (not Online and Outlet), the option's
                              `L ≤ day < C`; 0 if the denominator is 0. `availability_kept` the same without
                              the cut options

`w` is Initial allocation's Lumoda world (`engine.world(scale)`; built if not given): its open fields and the
plan λ summary are the same across arms.

**Conservation** (`conservation`): all must be True.

    cut_empty                 no sale, shipment or order row and no store or DC stock > 0 in the cut
                              options' SKUs (over the whole run)
    cut_not_marked_down       no `price` row (week × lane) of a cut option has a markdown rate > 0: an option
                              not carried is not marked down, its price stays at the list price (Ruling R16;
                              the wrapper's markdown contract)
    contribution_parts_sum    contribution = game season + other = revenue − cost of sold − leftover cost
                              (and revenue, cost separately)
    demand_balance            in the cut options' `truth` rows own sales 0 and demand = substituted +
                              permanent loss (row by row)
    other_season_buys_same    the initial orders of every option outside the game season's Collection (the
                              other seasons and the game season's Outlet line) are exactly Lumoda's (option,
                              SKU, supplier, dates, units)
    kept_buys_not_lower       the initial buy of the game season's options not cut is not below Lumoda's
                              (multiplier ≥ 1)
    leftover_balance          the contribution's units left = the orders delivered before `end` − the quality
                              rejects (`defective`) − the net sales before `end` (the game season's SKUs in
                              total; were the snapshot and the recall read right; equal in both seasons in
                              FULL Lumoda)

Assumption (Ruling R17): defective goods go back to the supplier and are not a cost. The quality rejects
(`defective`; FULL AW24 25,736, SS25 26,104 units) never enter the DC (v4 README); the supply, as in the
earlier series, is the goods received.

**Increase** (`increase`; Ruling R1, R3). The options with a multiplier > 1: requested = Lumoda's units ×
the multiplier, rounded up to a multiple of `ROUNDING_UNITS` as in the core (`plan.ilk_alim_olcekle`), minus
Lumoda's units; given = the arm run's initial order units − Lumoda's units. `options_increased`,
`requested_extra_units`, `given_extra_units`, `options_clipped` (given < requested).

**Cost** (`cost`): `{path: arm − lumoda contribution gap}` → `median`, `paths_ahead` (the number of paths with
a gap > 0), `paths` (the number of paths).

**Transfer error** (`transfer_error`): the `transfer_share` output ↔ `referee.true_share()`, per subcategory
`estimate, truth, error = estimate − truth, source` (the estimate's `source`: subcategory or chain). Only
reported; the estimator is not tuned to it (Ruling R8).

**Order.** The leftover's cost is summed over SKUs in canonical order and the transfer error lists
subcategories in canonical order (`ordering`), as the Turkish edition sorts its ids and labels.
"""

from collections.abc import Iterable, Mapping

import duckdb
import numpy as np
import pandas as pd
from initial_allocation import engine
from markdown_calendar import metrics as md_metrics
from perakende_veri.v4.sabitler import YUVARLAMA_ADET as ROUNDING_UNITS

from sku_rationalisation import ordering, referee

TRUTH = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand", "substituted",
         "permanent_loss"]
ORDER_COMPARE = ["option_id", "product_id", "supplier_id", "order_date", "planned_delivery",
                 "actual_delivery", "units"]
NOT_PHYSICAL = ("Online", "Outlet")
RECALL = "recall"                        # shipment.type of a recall (values.tsv: stok_devri)
_TOLERANCE = 1e-6


def _rate(part, whole) -> float:
    return 100.0 * float(part) / float(whole) if whole > 0 else 0.0


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _sales_total(k, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Σ units, Σ revenue per product_id in the [start, end) window of `sales` (chain-wide; from Parquet in a
    lazy record)."""
    query = ("select cast(product_id as varchar) as product_id, sum(units)::bigint as units, "
             "sum(revenue) as revenue from {t} where date >= ? and date < ? group by 1")
    con = duckdb.connect(":memory:")
    try:
        if isinstance(k, engine.RunRecord):
            path = str(k._path("sales")).replace("'", "''")
            src = f"read_parquet('{path}')"
        else:
            con.register("sales_t", k.tables["sales"])
            src = "sales_t"
        return con.execute(query.format(t=src), [start, end]).df()
    finally:
        con.close()


def _day(date: pd.Series) -> pd.Series:
    return pd.to_datetime(date).dt.normalize()


def _leftover_units(k, skus, end: pd.Timestamp) -> pd.Series:
    """product_id → the store + DC + in-transit units of `end`'s morning (module note, "units left"), in
    canonical product order."""
    st = k.table("stock", ["date", "product_id", "units"], products=skus)
    dc = k.table("dc_stock", ["date", "product_id", "units"], products=skus)
    sh = k.table("shipment", ["date", "arrival_date", "source", "destination", "product_id", "units", "type"],
                 products=skus)
    t, arrival = _day(sh["date"]), pd.to_datetime(sh["arrival_date"])
    recall = ((t == end) & (sh["type"].astype(str) == RECALL)).to_numpy()
    product = sh["product_id"].astype(str)
    recall_cells = set((sh["source"].astype(str) + "|" + product)[recall])
    in_transit = ((t < end) & (arrival.isna() | (arrival >= end))).to_numpy()
    # goods arriving on `end` and recalled the same day are in the recall row (arrival is step 3, recall step 6):
    # not counted as in transit
    recalled = ((arrival == end) & (sh["destination"].astype(str) + "|" + product).isin(recall_cells)).to_numpy()
    parts = [st[_day(st["date"]) == end], dc[_day(dc["date"]) == end], sh[in_transit & ~recalled], sh[recall]]
    a = pd.concat([p[["product_id", "units"]] for p in parts], ignore_index=True)
    s = a["units"].astype(np.int64).groupby(a["product_id"].astype(str)).sum()
    return s.reindex(ordering.sort_values(s.index, "product_id"))


def _leftover_balance(k, skus, end: pd.Timestamp) -> int:
    """The units left on `end`'s morning from the conservation of goods: the order units delivered before
    `end` − their quality rejects (`quality_control.defective`) − the net sales before `end` (the game season's
    SKUs in total)."""
    po = k.table("purchase_order", ["order_id", "actual_delivery", "units"], products=skus)
    po = po[(pd.to_datetime(po["actual_delivery"]) < end).to_numpy()]
    qc = k.table("quality_control", ["order_id", "defective"])
    defective = int(qc.loc[qc["order_id"].astype(str).isin(set(po["order_id"].astype(str))), "defective"].sum())
    s = k.table("sales", ["date", "units"], products=skus)
    sold = int(s.loc[(_day(s["date"]) < end).to_numpy(), "units"].sum())
    return int(po["units"].sum()) - defective - sold


def _cut_scope(cut: Iterable[str], scoped: pd.DataFrame) -> list[str]:
    c = ordering.sort_values(map(str, cut), "option_id")
    outside = ordering.sort_values(set(c) - set(scoped["option_id"]), "option_id")
    if outside:
        raise ValueError(f"cut options not in the game season's Collection: {outside[:5]}")
    return c


# ---------------------------------------------------------------------------
# Contribution
# ---------------------------------------------------------------------------


def contribution(k, season: str) -> dict:
    """The chain contribution and its parts (module note, spec §5)."""
    u = referee.product_table(k)
    sc = referee.scope(u, season)
    start, end = referee.window(k, season, u)
    s = _sales_total(k, start, end).merge(u[["product_id", "line", "cost_price"]], on="product_id", how="left")
    if s["cost_price"].isna().any():
        raise ValueError(f"an SKU in the sales not in the product table: "
                         f"{s.loc[s['cost_price'].isna(), 'product_id'].tolist()[:5]}")
    s["cost"] = s["units"].astype(float) * s["cost_price"]
    game = s["product_id"].isin(set(sc["product_id"])).to_numpy()
    left = _leftover_units(k, sc["product_id"], end)
    cost = sc.set_index("product_id")["cost_price"]
    leftover_cost = float((left * cost.reindex(left.index)).sum())

    sg, so = s[game], s[~game]
    g = {"revenue": float(sg["revenue"].sum()), "cost_of_sold": float(sg["cost"].sum()),
         "leftover_cost": leftover_cost, "units_sold": float(sg["units"].sum()), "units_left": float(left.sum())}
    g["contribution"] = g["revenue"] - g["cost_of_sold"] - g["leftover_cost"]
    line = (so["revenue"] - so["cost"]).groupby(so["line"]).sum()
    o = {"revenue": float(so["revenue"].sum()), "cost_of_sold": float(so["cost"].sum()),
         "units_sold": float(so["units"].sum()),
         "line": {str(a): float(line[a]) for a in ordering.sort_values(line.index, "line")}}
    o["contribution"] = o["revenue"] - o["cost_of_sold"]
    revenue, cost_of_sold = float(s["revenue"].sum()), float(s["cost"].sum())
    return {"contribution": revenue - cost_of_sold - leftover_cost, "revenue": revenue,
            "cost_of_sold": cost_of_sold, "leftover_cost": leftover_cost, "game_season": g, "other": o,
            "window": [start.date().isoformat(), end.date().isoformat()]}


# ---------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------


def _truth(k, skus) -> pd.DataFrame:
    skus = [str(x) for x in skus]
    if not skus:                          # a lazy record cannot build a Parquet filter from an empty list
        return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c == "date" else
                                          object if c in ("store_id", "product_id") else np.int64) for c in TRUTH})
    g = k.table("truth", TRUTH, products=skus)
    g["product_id"] = g["product_id"].astype(str)
    g["store_id"] = g["store_id"].astype(str)
    return g


def cut_table(k, cut: Iterable[str], season: str) -> pd.DataFrame:
    """Per cut option in the window `demand, own_sales, substituted, permanent_loss` (the arm run's truth)."""
    u = referee.product_table(k)
    sc = referee.scope(u, season)
    c = _cut_scope(cut, sc)
    start, end = referee.window(k, season, u)
    sk = sc[sc["option_id"].isin(c)]
    columns = ["demand", "own_sales", "substituted", "permanent_loss"]
    g = _truth(k, sk["product_id"])
    g = g[referee.in_window(g["date"], start, end)]
    t = g[columns].astype(np.int64).groupby(g["product_id"].map(sk.set_index("product_id")["option_id"])).sum()
    t = t.reindex(pd.Index(c, name="option_id"), fill_value=0).astype(np.int64)
    return t.reset_index()[["option_id"] + columns]


def markdown_try(k, season: str, w) -> float:
    """The markdown TRY of the game season's Collection (the Markdown calendar's `option_table` definition)."""
    return float(md_metrics.option_table(k, w, season)["markdown_try"].sum())


def _availability(k, sc: pd.DataFrame, excluded: set[str]) -> tuple[float, float]:
    m = k.table("store", ["store_id", "type"])
    physical = set(m.loc[~m["type"].astype(str).isin(NOT_PHYSICAL), "store_id"].astype(str))
    g = _truth(k, sc["product_id"])
    sk = sc.set_index("product_id")
    t = pd.to_datetime(g["date"])
    launch = pd.to_datetime(g["product_id"].map(sk["launch_date"]))
    exit_ = pd.to_datetime(g["product_id"].map(sk["exit_date"]))
    inside = (g["store_id"].isin(physical) & (t >= launch) & (t < exit_) & (g["demand"] > 0)).to_numpy()
    found = (g["own_sales"] > 0).to_numpy()
    kept = ~g["product_id"].map(sk["option_id"]).isin(excluded).to_numpy()
    return (_rate((inside & found).sum(), inside.sum()), _rate((inside & found & kept).sum(), (inside & kept).sum()))


def diagnosis(k, lum, cut: Iterable[str], season: str, *, w=None, contribution_k: dict | None = None) -> dict:
    """The diagnosis metrics (module note). `contribution_k`: the run's `contribution` for this season, computed
    beforehand."""
    u = referee.product_table(k)
    sc = referee.scope(u, season)
    c = _cut_scope(cut, sc)
    w = engine.world(lum.meta["scale"]) if w is None else w
    ct = cut_table(k, c, season)
    contribution_k = contribution(k, season) if contribution_k is None else contribution_k
    av, av_kept = _availability(k, sc, set(c))
    return {
        "cut_count": len(c),
        "cut_plan_units": int(referee.initial_buy(lum, season).reindex(c).sum()),
        "cut_true_demand": int(ct["demand"].sum()),
        "substituted": int(ct["substituted"].sum()),
        "permanent_loss": int(ct["permanent_loss"].sum()),
        "cut_true_demand_lumoda": int(referee.true_demand(lum, season).reindex(c).sum()),
        "moq_excess": int(referee.moq_excess(lum, season, w).reindex(c).sum()),
        "leftover_cost": float(contribution_k["leftover_cost"]),
        "markdown_try": markdown_try(k, season, w),
        "availability": av,
        "availability_kept": av_kept,
    }


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _TOLERANCE * max(1.0, abs(a), abs(b))


def _parts_sum(x: dict) -> bool:
    g, o = x["game_season"], x["other"]
    return (_close(x["contribution"], g["contribution"] + o["contribution"])
            and _close(x["contribution"], x["revenue"] - x["cost_of_sold"] - x["leftover_cost"])
            and _close(x["revenue"], g["revenue"] + o["revenue"])
            and _close(x["cost_of_sold"], g["cost_of_sold"] + o["cost_of_sold"])
            and _close(x["leftover_cost"], g["leftover_cost"])
            and _close(g["contribution"], g["revenue"] - g["cost_of_sold"] - g["leftover_cost"])
            and _close(o["contribution"], o["revenue"] - o["cost_of_sold"])
            and _close(o["contribution"], sum(o["line"].values())))


def _initial_orders(k, excluded_options: set[str]) -> pd.DataFrame:
    po = k.table("purchase_order", ["type"] + ORDER_COMPARE)
    po = po[(po["type"].astype(str) == referee.INITIAL) & ~po["option_id"].astype(str).isin(excluded_options)]
    po = po[ORDER_COMPARE].copy()
    for c in ("option_id", "product_id", "supplier_id"):
        po[c] = po[c].astype(str)
    po["units"] = po["units"].astype(np.int64)
    return po.sort_values(ORDER_COMPARE).reset_index(drop=True)


def conservation(k, lum, cut: Iterable[str], season: str, *, contribution_k: dict | None = None) -> dict[str, bool]:
    """The contracts of the cut and of the measure (module note). `contribution_k`: the run's `contribution` for
    this season, computed beforehand."""
    u = referee.product_table(k)
    sc = referee.scope(u, season)
    c = _cut_scope(cut, sc)
    sk = sc.loc[sc["option_id"].isin(c), "product_id"].tolist()
    result = {}

    if sk:
        empty = all(k.table(a, ["product_id"], products=sk).empty for a in ("sales", "shipment", "purchase_order"))
        empty = empty and all((k.table(a, ["units"], products=sk)["units"] <= 0).all() for a in ("stock", "dc_stock"))
    else:
        empty = True
    result["cut_empty"] = bool(empty)

    if c:
        f = k.table("price", ["option_id", "markdown_rate"])
        marked = f["option_id"].astype(str).isin(c).to_numpy() & (f["markdown_rate"].to_numpy(dtype=float) > 0)
        result["cut_not_marked_down"] = not bool(marked.any())
    else:
        result["cut_not_marked_down"] = True

    contribution_k = contribution(k, season) if contribution_k is None else contribution_k
    result["contribution_parts_sum"] = _parts_sum(contribution_k)

    g = _truth(k, sk) if sk else pd.DataFrame(columns=TRUTH)
    demand = g["demand"].to_numpy(dtype=np.int64)
    result["demand_balance"] = bool(
        (g["own_sales"].to_numpy(dtype=np.int64) == 0).all()
        and (g["unmet_demand"].to_numpy(dtype=np.int64) == demand).all()
        and (g["substituted"].to_numpy(dtype=np.int64) + g["permanent_loss"].to_numpy(dtype=np.int64) == demand).all())

    game_options = set(sc["option_id"])
    result["other_season_buys_same"] = bool(_initial_orders(k, game_options).equals(_initial_orders(lum, game_options)))

    ak, al = referee.initial_buy(k, season), referee.initial_buy(lum, season)
    kept = al.index.difference(pd.Index(c))
    result["kept_buys_not_lower"] = bool((ak.reindex(kept) >= al.reindex(kept)).all())

    _, end = referee.window(k, season, u)
    result["leftover_balance"] = bool(_leftover_balance(k, sc["product_id"], end)
                                      == contribution_k["game_season"]["units_left"])
    return result


# ---------------------------------------------------------------------------
# Increase, cost, transfer error
# ---------------------------------------------------------------------------


def increase(k, lum, multipliers: Mapping[str, float], season: str) -> dict:
    """The extra initial buy the multiplier asked ↔ the capacity gave (module note; Ruling R1, R3)."""
    al, ak = referee.initial_buy(lum, season), referee.initial_buy(k, season)
    outside = ordering.sort_values(set(map(str, multipliers)) - set(al.index), "option_id")
    if outside:
        raise ValueError(f"the multiplier carries options outside the game season's Collection: {outside[:5]}")
    increased = ordering.sort_values((str(o) for o, c in multipliers.items() if float(c) > 1.0), "option_id")
    y = ROUNDING_UNITS
    requested = {o: int(np.ceil(int(al[o]) * float(multipliers[o]) / y - 1e-9)) * y - int(al[o]) for o in increased}
    given = {o: int(ak[o]) - int(al[o]) for o in increased}
    return {"options_increased": len(increased), "requested_extra_units": int(sum(requested.values())),
            "given_extra_units": int(sum(given.values())),
            "options_clipped": sum(given[o] < requested[o] for o in increased)}


def cost(gaps: Mapping[int, float]) -> dict:
    """The median and the paths ahead from the contribution gap per path (module note)."""
    if not gaps:
        raise ValueError("cost: no gap")
    v = np.array([float(x) for x in gaps.values()])
    if not np.isfinite(v).all():
        raise ValueError(f"cost: a gap that is not finite {dict(gaps)}")
    return {"median": float(np.median(v)), "paths_ahead": int((v > 0).sum()), "paths": len(v)}


def transfer_error(estimate: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Estimate ↔ true share, per subcategory (module note)."""
    t = truth.set_index(truth["subcategory"].astype(str))["share"]
    sc = estimate["subcategory"].astype(str)
    missing = ordering.sort_values(set(sc) - set(t.index), "subcategory")
    if missing:
        raise ValueError(f"a subcategory with no true share: {missing}")
    h = pd.DataFrame({"subcategory": sc.to_numpy(), "estimate": estimate["share"].to_numpy(dtype=float),
                      "truth": t.reindex(sc).to_numpy(dtype=float), "source": estimate["source"].astype(str).to_numpy()})
    h["error"] = h["estimate"] - h["truth"]
    return ordering.sort_frame(h, [("subcategory", "subcategory")]).reset_index(drop=True)[
        ["subcategory", "estimate", "truth", "error", "source"]]
