"""Run metrics (spec §4.2–4.3): from a run's (`engine.Run` or the lazy `RunRecord`) hidden
truth, tables and initial allocation log, on the `LINE` (Collection) options of `season`.

    compute(run, w, cmap, season)                dict[str, float] (the metrics below)
    early_primary_demand(run, w, cmap, season)   option_id, store_id, demand (the oracle's input)
    availability(...), season_end_leftover_pct(...)   the two metrics the calibration uses too

This module is outside the run (`engine.RUN_EXCLUDED`; allowed to read the hidden truth,
`tests/test_leak.py`). It reads only the world's public fields. The tables are read with
only the needed columns and the game SKUs. Rates are percentages (except `share_wape`:
0–1, the calibration's scale); 0 when the denominator is 0.

**Scope.** For option `o` (a `LINE` option of the season) the window is `[b_o, c_o)`: `b_o`
the first store arrival day of the option's initial allocation (the run's `shipment`; the
launch day if it has no arrival at all, the option does not drop), `c_o` the exit day
(excluded; the outlet transfer on that day). A "physical" store: `CellMap.store_physical`
(Online and Outlet type excluded). Online in separate rows.

**Customer** (hidden truth, physical, in the window):

    availability             100 × |demand > 0 ∧ own_sales > 0| ÷ |demand > 0| (WTS R22)
    availability_first4      the same on `[b_o, b_o + 28)`
    lost_sales_rate          100 × Σ unmet demand ÷ Σ demand
    substitution_share       100 × Σ substituted ÷ Σ unmet demand (the rest permanent loss)
    permanent_loss_rate      100 × Σ permanent loss ÷ Σ demand
    demand_units, sales_units  Σ demand, Σ own_sales (substitute sales excluded)

**Money** (`sales`, sale date < exit; every store and online):

    full_price_str           the v4 calibration definition (`veri/tests/v4/test_kalibrasyon.py::collection_str`):
                             100 × units sold without a promotion, positive, on the sale's lane
                             (v4 `hat_indisi`: ONL online, an outlet transfer cell outlet, the
                             rest mainline) before the first markdown week ÷ the delivered
                             initial + RPT order units (the quality rejection not deducted; as
                             in v4)
    markdown_try             the discount from markdowns: the `discount_amount` of the positive
                             sales rows, the row without a promotion (`promotion_id` empty: the
                             price was not set by a promotion) and the option's weekly markdown
                             rate on that lane (`price.markdown_rate`) > 0. The promotion
                             discount (the row carries the promotion when the promotion rate
                             exceeds the markdown) and the transaction discount (only when
                             markdown and promotion are 0) do not enter. `_physical` (not
                             online) and `_online` separately
    gross_profit_try         Σ revenue − Σ units × cost price (`product.cost_price`), return
                             rows included (net); `_physical`, `_online` and the total
    online_sales             online's positive sales units

**Goods flow:**

    total_goods              into the DC: the delivered `initial` + `repeat` units of
                             `purchase_order` − the `defective` units of `quality_control` on
                             those orders
    rpt_units                the delivered RPT order units (before the quality rejection)
    initial_allocation_units `shipment` type `initial_allocation` units
    replenishment_units      `shipment` type `replenishment` units (DC → store)
    manual_transfer_units    `shipment` type `manual_transfer` units, before the exit
    season_end_leftover_pct  100 × (leftover_store_units + leftover_dc_units) ÷ total_goods
    leftover_store_units     the flow from the stores to the outlet at the exit + the recall
                             from the physical stores to the DC (after the exit; returns, late
                             arrivals). The outlet store's recall at the end of the outlet
                             window is what is left of the outlet transfer; it is not counted
                             twice
    leftover_dc_units        the flow from the DC to the outlet at the exit + what is added to
                             the DC after the exit (`leftover_dc_extra_units`: the stock in the
                             run's last DC snapshot − every recall after the exit that has
                             arrived by then; an RPT arrival after the exit, online returns). A
                             recall before the exit (a store closed in season) goes back to the
                             DC, is reallocated or flows at the exit: not leftover. An exited
                             option's DC stock stays in the DC (engine): the goods the hold arms
                             leave in the DC also enter here through the outlet transfer at the
                             exit. 0 extra for an option whose exit is not before the run's last
                             DC snapshot
    clipped_units            the initial allocation the engine clipped (`engine.clip_table`,
                             requested − shipped packs × pack units); must be 0 for an arm
                             other than `lumoda`
    cap_left_units           in the arm's log ⌊U(1−t)⌋ − the allocated packs × pack units
                             (what stays in the DC when the coverage cap binds everyone); 0 if
                             the log is not the arm's
    options_without_candidates  options without any candidate store in the arm's decision
                             (never allocated; the same in Lumoda)

**Allocation accuracy:**

    share_wape               per option `calibration.option_wape` between the store share
                             (initial allocation units) and the early primary demand share,
                             the mean weighted by the initial buy. The store set: the stores
                             with a physical cell of the option (0 without a share or demand)
    initial_cells            the (physical store, option) pairs that got an initial allocation
    sitting_cells            the pairs whose sales (positive `sales`, substitutes included)
                             in the 28 days from the first arrival stay below 20% of the
                             initial allocation units
    fast_sellout_cells       the pairs whose sales in 14 days are ≥ 80% of the initial
                             allocation units
    cap_binding              the sum of `at_cap` in the arm's log (stores with a cap applied and
                             packs equal to the cap; it also counts a store that would get that
                             many even without the cap)

**Size** (the daily table of the shared `retail_analytics.stock.daily_store`: stock before
sales, `day_state`; from the run's tables narrowed to the game SKUs. The definition is the
same as the daily table of RPT / WTS; a week without a next Monday snapshot, e.g. the last
week before the exit, is not eligible and does not enter):

    broken_pair_share_pct    WTS R29: among the (physical store, option, day) pairs with at
                             least two sizes in the table that are in stock (the sum of the size
                             shelves > 0), the share with an empty core size (`CORE_SIZES`, size
                             order 2–4; shelf ≤ 0)
    size_loss_share          100 × the part of the unmet demand on SKU-days when the size was
                             empty while another size of the same pair was in stock ÷ Σ unmet
                             demand
    left_in_dc_size_b        in five-size options, the share of size order b left in the DC after
                             the initial allocation: the option's DC stock on the morning after
                             its last initial allocation shipment ÷ (that stock + the initial
                             allocation units), summed over the options (what really stays in
                             the DC: the quality rejection deducted)
    left_from_buy_size_b     the share of the same size not shipped relative to the initial
                             buy: (the delivered `initial` order units − the initial allocation
                             units) ÷ the delivered `initial` order units (the quality rejection
                             counts as left; the scale of Lumoda's "we hold back 30%", spec §0/9)
    first_sold_out_size_b    in the five-size pairs that got an initial allocation, the
                             distribution of the size whose shelf ran out first after the arrival
                             (sold out during the day or empty; split equally when several sizes
                             run out on the same day); `sold_out_cell_pct` the pairs with at least
                             one size run out

**Conservation** (`RuntimeError`): own sales ≤ demand (cell-day); if the initial
allocation log is the arm's, `clipped_units` 0, the allocated packs per option ≤ ⌊U(1−t)⌋ and
equal to it if the cap did not bind (`at_cap` 0); `leftover_dc_extra_units` ≥ 0.

**Early primary demand** (spec §0/11). The window is `EARLY_DAYS` (42) days from the
launch, cut at the season's early cutoff (`source.early_cutoff`, included): `[launch,
min(launch + 42, cutoff + 1))`. The primary demand is the hidden truth's `demand` column:
the cell's own customers (v4 `kayit_talep` records the demand draw before sales and
substitution; a substitute sale from another cell does not enter `demand`). Physical stores;
the total per (option, store).
"""

import duckdb
import numpy as np
import pandas as pd
from retail_analytics import stock as shared_stock

from initial_allocation import calibration, constants, engine, ordering, source
from initial_allocation.apportion import pack_units

CORE_SIZES = (2, 3, 4)
FIVE_SIZES = 5
FIRST4_DAYS = 28
SITTING_DAYS, SITTING_SHARE = 28, 0.20
FAST_DAYS, FAST_SHARE = 14, 0.80
TRUTH_COLUMNS_USED = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand", "substituted",
                      "permanent_loss"]
SHIPMENT_COLUMNS = ["date", "arrival_date", "source", "destination", "product_id", "units", "type"]
SALES_COLUMNS = ["date", "store_id", "product_id", "units", "revenue", "discount_amount", "promotion_id"]
ORDER_COLUMNS = ["order_id", "type", "option_id", "product_id", "actual_delivery", "units"]
DAY = np.timedelta64(1, "D")
DC = "DC"                         # a shipment's source / destination: the central warehouse
TRUTH = "truth"                   # the run table of the hidden truth (`engine.TRUTH`)
# Shipment and order types (glossary/values.tsv, `shipment_type`, `order_type`)
INITIAL_ALLOCATION, REPLENISHMENT, MANUAL_TRANSFER = "initial_allocation", "replenishment", "manual_transfer"
OUTLET_TRANSFER, RECALL = "outlet_transfer", "recall"
INITIAL_ORDER, REPEAT_ORDER = "initial", "repeat"
# Price lanes (glossary/values.tsv, `price_lane`)
MAINLINE, OUTLET, ONLINE = "mainline", "outlet", "online"
# The day states of the shared daily table (`retail_analytics.stock.STATES`)
IN_STOCK = "in_stock"


def _rate(part, denominator) -> float:
    return 100.0 * float(part) / float(denominator) if denominator > 0 else 0.0


def _encode(s: pd.Series, universe: pd.Index) -> np.ndarray:
    """The position of an id column in `universe` (−1 if missing or empty); a categorical
    column maps its categories once."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        k = universe.get_indexer(pd.Index(s.cat.categories.astype(str)))
        code = s.cat.codes.to_numpy()
        return np.where(code >= 0, k[np.maximum(code, 0)], -1)
    return universe.get_indexer(s.astype(str))


def _day(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s).to_numpy().astype("datetime64[D]")


class Scope:
    """The season's `LINE` options and the id maps (public fields only)."""

    def __init__(self, w, cmap, options):
        self.w, self.cmap = w, cmap
        self.opt = np.asarray(options, dtype=np.int64)
        O = len(w.options)
        self.selected = np.zeros(O, dtype=bool)
        self.selected[self.opt] = True
        self.products = pd.Index(w.products["product_id"].astype(str))
        self.stores = pd.Index(w.stores["store_id"].astype(str))
        self.option_ids = pd.Index(w.options["option_id"].astype(str))
        sku = self.selected[cmap.sku_option]
        self.skus = self.products.to_numpy()[sku]
        self.launch = _day(w.options["launch_date"])
        self.exit = _day(w.options["exit_date"])
        self.size_count = np.bincount(cmap.sku_option, minlength=O)
        self.online = w.stores["type"].astype(str).to_numpy() == "Online"
        # outlet transfer cells (store × SKU key): v4's outlet price lane
        oc = np.asarray(w.cell_outlet_transfer, dtype=bool)
        self._outlet_cell = cmap.cell_store[oc] * len(self.products) + cmap.cell_sku[oc]

    def sku(self, product_id: pd.Series) -> np.ndarray:
        return _encode(product_id, self.products)

    def sku_option(self, s: np.ndarray) -> np.ndarray:
        """The option index of a SKU index (−1 → −1)."""
        return np.where(s >= 0, self.cmap.sku_option[np.maximum(s, 0)], -1)

    def option(self, product_id: pd.Series) -> np.ndarray:
        return self.sku_option(self.sku(product_id))

    def outlet_cell(self, m: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Are the (store, SKU) indexes an outlet transfer cell (`w.cell_outlet_transfer`)?"""
        k = m.astype(np.int64) * len(self.products) + s
        return (m >= 0) & (s >= 0) & np.isin(k, self._outlet_cell)

    def store(self, store_id: pd.Series) -> np.ndarray:
        return _encode(store_id, self.stores)

    def physical(self, m: np.ndarray) -> np.ndarray:
        return (m >= 0) & np.asarray(self.cmap.store_physical)[np.maximum(m, 0)]

    def in_scope(self, o: np.ndarray) -> np.ndarray:
        return (o >= 0) & self.selected[np.maximum(o, 0)]


# ---------------------------------------------------------------------------
# The two metrics shared with the calibration
# ---------------------------------------------------------------------------


def starts(shipment: pd.DataFrame, k: Scope) -> np.ndarray:
    """[O] datetime64[D]: the first arrival day of the option's initial allocation; the
    launch for a scope option without an arrival (module note)."""
    sv = shipment[(shipment["type"].astype(str) == INITIAL_ALLOCATION).to_numpy()
                  & shipment["arrival_date"].notna().to_numpy()]
    o = k.option(sv["product_id"])
    known = k.in_scope(o)
    start = k.launch.copy()
    first = np.full(len(start), np.datetime64("NaT"), dtype="datetime64[D]")
    if known.any():
        g = pd.Series(_day(sv["arrival_date"])[known]).groupby(o[known]).min()
        first[g.index.to_numpy()] = g.to_numpy().astype("datetime64[D]")
    return np.where(np.isnat(first), start, first)


def _customer_mask(truth: pd.DataFrame, k: Scope, start: np.ndarray, horizon: int | None = None):
    """(row mask, option) the truth's in-scope, physical, in-window rows."""
    o = k.option(truth["product_id"])
    m = k.store(truth["store_id"])
    selected = k.in_scope(o) & k.physical(m)
    t = _day(truth["date"])
    oo = np.maximum(o, 0)
    last = k.exit[oo] if horizon is None else np.minimum(k.exit[oo], start[oo] + horizon * DAY)
    return selected & (t >= start[oo]) & (t < last), o


def availability(truth: pd.DataFrame, shipment: pd.DataFrame, w, cmap, options,
                 horizon: int | None = None) -> float:
    """Module note. `truth`: `date, store_id, product_id, demand, own_sales`; `shipment`: at
    least `arrival_date, product_id, type`. With `horizon` days the window is `[b_o, b_o +
    horizon)`. 0 without cell-days with demand."""
    k = Scope(w, cmap, options)
    inside, _ = _customer_mask(truth, k, starts(shipment, k), horizon)
    with_demand = inside & (truth["demand"].to_numpy() > 0)
    served = with_demand & (truth["own_sales"].to_numpy() > 0)
    return _rate(int(served.sum()), int(with_demand.sum()))


def _received(orders: pd.DataFrame, quality: pd.DataFrame, k: Scope) -> dict[str, int]:
    """The delivered initial + RPT order units, the quality rejection, the RPT units (scope
    options)."""
    ids = set(k.option_ids.to_numpy()[k.opt])
    po = orders[orders["option_id"].astype(str).isin(ids).to_numpy()
                & orders["type"].astype(str).isin([INITIAL_ORDER, REPEAT_ORDER]).to_numpy()
                & orders["actual_delivery"].notna().to_numpy()]
    defective = quality[quality["order_id"].astype(str).isin(set(po["order_id"].astype(str))).to_numpy()]["defective"]
    units = po["units"].to_numpy(dtype=np.int64)
    return {"order": int(units.sum()), "defective": int(defective.to_numpy(dtype=np.int64).sum()),
            "rpt": int(units[(po["type"].astype(str) == REPEAT_ORDER).to_numpy()].sum())}


def _leftover(shipment: pd.DataFrame, k: Scope, dc: pd.DataFrame | None) -> dict[str, int]:
    """The components of the season-end leftover (module note)."""
    o = k.option(shipment["product_id"])
    sv = shipment[k.in_scope(o)]
    sv_o = o[k.in_scope(o)]
    kind = sv["type"].astype(str).to_numpy()
    units = sv["units"].to_numpy(dtype=np.int64)
    from_dc = (sv["source"].astype(str) == DC).to_numpy()
    flow = kind == OUTLET_TRANSFER
    # a recall before the exit (e.g. a store closed in season) goes back to the DC and is
    # reallocated: not leftover
    recall = (kind == RECALL) & (_day(sv["date"]) >= k.exit[sv_o])
    physical_recall = recall & k.physical(k.store(sv["source"]))
    result = {"flow_store": int(units[flow & ~from_dc].sum()), "flow_dc": int(units[flow & from_dc].sum()),
              "recall_physical": int(units[physical_recall].sum()), "dc_extra": 0}
    if dc is not None and len(dc):
        T = _day(dc["date"]).max()
        exited = k.selected & (k.exit < T)
        do = k.option(dc["product_id"])
        last = dc[(_day(dc["date"]) == T) & k.in_scope(do) & exited[np.maximum(do, 0)]]
        arrived = recall & sv["arrival_date"].notna().to_numpy()
        arrived &= _day(sv["arrival_date"].fillna(pd.Timestamp("2262-01-01"))) < T
        arrived &= exited[np.maximum(sv_o, 0)]
        extra = int(last["units"].to_numpy(dtype=np.int64).sum()) - int(units[arrived].sum())
        if extra < 0:
            raise RuntimeError(f"goods left the DC after the exit: the last DC stock is {-extra} short of "
                               "the recall that arrived")
        result["dc_extra"] = extra
    return result


def season_end_leftover_pct(shipment: pd.DataFrame, orders: pd.DataFrame, quality: pd.DataFrame,
                            w, cmap, options, dc: pd.DataFrame | None = None) -> float:
    """Module note. `orders`: `order_id, type, option_id, actual_delivery, units`; `quality`:
    `order_id, defective`; without `dc` (`dc_stock`: `date, product_id, units`) the DC extra
    after the exit is 0. 0 if no goods were received."""
    k = Scope(w, cmap, options)
    a = _received(orders, quality, k)
    leftover = sum(_leftover(shipment, k, dc).values())
    return _rate(leftover, a["order"] - a["defective"])


# ---------------------------------------------------------------------------
# Early primary demand
# ---------------------------------------------------------------------------


def early_window(w, k: Scope, season: str) -> tuple[np.ndarray, np.ndarray]:
    """[O] (start, end excluded) datetime64[D]: 42 days from the launch, cut at the early
    cutoff (included)."""
    cutoff = np.datetime64(source.early_cutoff(w, season).date(), "D")
    start = k.launch
    return start, np.minimum(start + constants.EARLY_DAYS * DAY, cutoff + DAY)


def early_cell_days(run, w, cmap, season: str = constants.GAME_SEASON) -> pd.DataFrame:
    """The primary demand of the physical cell-days in the early window: `date, store_id,
    product_id, demand` (rows with demand > 0, in the hidden truth's order). The table the
    oracle's independence test compares."""
    k = Scope(w, cmap, source.game_options(w, season))
    g = run.table(TRUTH, ["date", "store_id", "product_id", "demand"], products=k.skus)
    o = k.option(g["product_id"])
    start, end = early_window(w, k, season)
    t = _day(g["date"])
    oo = np.maximum(o, 0)
    sel = k.in_scope(o) & k.physical(k.store(g["store_id"])) & (t >= start[oo]) & (t < end[oo])
    g = g[sel & (g["demand"].to_numpy() > 0)].reset_index(drop=True)
    return pd.DataFrame({"date": pd.to_datetime(g["date"]).to_numpy(), "store_id": g["store_id"].astype(str).to_numpy(),
                         "product_id": g["product_id"].astype(str).to_numpy(),
                         "demand": g["demand"].to_numpy(dtype=np.int64)})


def early_primary_demand(run, w, cmap, season: str = constants.GAME_SEASON) -> pd.DataFrame:
    """The primary demand in the early window per (option, physical store) (module note):
    `option_id, store_id, demand` (int64; the pairs with demand; sorted by option_id,
    store_id in canonical order)."""
    g = early_cell_days(run, w, cmap, season)
    u = pd.Series(w.products["option_id"].astype(str).to_numpy(), index=w.products["product_id"].astype(str).to_numpy())
    g["option_id"] = g["product_id"].map(u).to_numpy()
    # the Turkish edition sorts the (option_id, store_id) groups as text: canonical keys here
    t = g.groupby(["option_id", "store_id"], as_index=False, sort=False)["demand"].sum()
    t = ordering.sort_frame(t, [("option_id", "option_id"), ("store_id", "store_id")]).reset_index(drop=True)
    return t.astype({"option_id": str, "store_id": str, "demand": np.int64})[["option_id", "store_id", "demand"]]


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------


def _customer(truth: pd.DataFrame, k: Scope, start: np.ndarray) -> dict[str, float]:
    if (truth["own_sales"].to_numpy() > truth["demand"].to_numpy()).any():
        raise RuntimeError("conservation: own sales exceed demand")
    inside, _ = _customer_mask(truth, k, start)
    first4, _ = _customer_mask(truth, k, start, FIRST4_DAYS)
    demand = truth["demand"].to_numpy(dtype=np.int64)
    own = truth["own_sales"].to_numpy(dtype=np.int64)
    result = {}
    for name, m in (("availability", inside), ("availability_first4", first4)):
        t = m & (demand > 0)
        result[name] = _rate(int((t & (own > 0)).sum()), int(t.sum()))
    T = int(demand[inside].sum())
    unmet = int(truth["unmet_demand"].to_numpy(dtype=np.int64)[inside].sum())
    result.update({
        "demand_units": float(T), "sales_units": float(own[inside].sum()),
        "lost_sales_rate": _rate(unmet, T),
        "substitution_share": _rate(int(truth["substituted"].to_numpy(dtype=np.int64)[inside].sum()), unmet),
        "permanent_loss_rate": _rate(int(truth["permanent_loss"].to_numpy(dtype=np.int64)[inside].sum()), T),
    })
    return result


def _lane(m: np.ndarray, s: np.ndarray, k: Scope) -> np.ndarray:
    """The sale's price lane (v4 `motor.satis.hat_indisi`): ONL online, an outlet transfer cell
    outlet, the rest mainline."""
    return np.where(k.online[np.maximum(m, 0)], ONLINE, np.where(k.outlet_cell(m, s), OUTLET, MAINLINE))


def _money(sales: pd.DataFrame, price: pd.DataFrame, k: Scope, received_orders: int) -> dict[str, float]:
    o = k.option(sales["product_id"])
    t = _day(sales["date"])
    sel = k.in_scope(o) & (t < k.exit[np.maximum(o, 0)])
    s, o, t = sales[sel].reset_index(drop=True), o[sel], t[sel]
    m = k.store(s["store_id"])
    onl = k.online[np.maximum(m, 0)]
    lane = _lane(m, k.sku(s["product_id"]), k)
    units = s["units"].to_numpy(dtype=np.int64)
    revenue = s["revenue"].to_numpy(dtype=float)
    discount = s["discount_amount"].to_numpy(dtype=float)
    no_promotion = s["promotion_id"].isna().to_numpy()
    positive = units > 0

    # markdown: the option × lane × week rate (looked up by key: the order of the lanes and
    # options does not change a number)
    f = price[price["option_id"].astype(str).isin(set(k.option_ids.to_numpy()[k.opt])).to_numpy()]
    fo = _encode(f["option_id"], k.option_ids)
    week = _day(f["week_start"])
    fl = f["price_lane"].astype(str).to_numpy()
    rate = pd.Series(f["markdown_rate"].to_numpy(dtype=float),
                     index=pd.MultiIndex.from_arrays([fo, fl, week.astype(np.int64)]))
    rate = rate[~rate.index.duplicated()]
    first_md = rate[rate > 0].reset_index().groupby(["level_0", "level_1"])["level_2"].min()
    monday = (t - ((t.astype(np.int64) - 4) % 7) * DAY).astype(np.int64)   # 1970-01-05 a Monday
    s_rate = rate.reindex(pd.MultiIndex.from_arrays([o, lane, monday])).fillna(0.0).to_numpy()
    s_first = first_md.reindex(pd.MultiIndex.from_arrays([o, lane])).to_numpy(dtype=float)
    full_price = positive & no_promotion & ~(t.astype(np.int64) >= np.nan_to_num(s_first, nan=np.inf))
    md = positive & no_promotion & (s_rate > 0)

    cost = np.asarray(k.w.products["cost_price"], dtype=float)[np.maximum(k.sku(s["product_id"]), 0)]
    profit = revenue - units * cost
    return {
        "full_price_str": _rate(int(units[full_price].sum()), received_orders),
        "markdown_try_physical": float(discount[md & ~onl].sum()), "markdown_try_online": float(discount[md & onl].sum()),
        "markdown_try": float(discount[md].sum()),
        "gross_profit_try_physical": float(profit[~onl].sum()), "gross_profit_try_online": float(profit[onl].sum()),
        "gross_profit_try": float(profit.sum()),
        "online_sales": float(units[onl & positive].sum()),
    }


def _initial_units(shipment: pd.DataFrame, k: Scope) -> pd.DataFrame:
    """The initial allocation units and first arrival day per (physical store, option)."""
    sv = shipment[(shipment["type"].astype(str) == INITIAL_ALLOCATION).to_numpy()]
    o, m = k.option(sv["product_id"]), k.store(sv["destination"])
    sel = k.in_scope(o) & k.physical(m)
    df = pd.DataFrame({"o": o[sel], "m": m[sel], "units": sv["units"].to_numpy(dtype=np.int64)[sel],
                       "arrival": pd.to_datetime(sv["arrival_date"]).to_numpy()[sel]})
    return df.groupby(["o", "m"], as_index=False).agg(units=("units", "sum"), arrival=("arrival", "min"))


def _accuracy(initial: pd.DataFrame, early: pd.DataFrame, sales: pd.DataFrame, k: Scope) -> dict[str, float]:
    h = k.cmap
    cell = k.selected[h.cell_option] & ~h.cell_online & np.asarray(h.store_physical)[h.cell_store]
    universe = pd.DataFrame({"option": h.cell_option[cell], "store": h.cell_store[cell]}).drop_duplicates()
    e = pd.DataFrame({"option": _encode(early["option_id"], k.option_ids), "store": k.store(early["store_id"]),
                      "demand": early["demand"].to_numpy(dtype=float)})
    truth = universe.merge(e, on=["option", "store"], how="left").fillna({"demand": 0.0})
    share = initial.rename(columns={"o": "option", "m": "store", "units": "share"})[["option", "store", "share"]]
    weight = pd.Series(np.asarray(k.w.initial_buy, dtype=float)[k.opt], index=k.opt)
    wape = calibration.share_wape(share.astype({"share": float}), truth, weight) if len(truth) else float("nan")

    # sitting / fast sellout: positive sales from the first arrival
    o, m = k.option(sales["product_id"]), k.store(sales["store_id"])
    positive = sales["units"].to_numpy() > 0
    sel = k.in_scope(o) & k.physical(m) & positive
    sa = pd.DataFrame({"o": o[sel], "m": m[sel], "t": pd.to_datetime(sales["date"]).to_numpy()[sel],
                       "units": sales["units"].to_numpy(dtype=np.int64)[sel]})
    sa = sa.merge(initial[["o", "m", "arrival"]], on=["o", "m"], how="inner")
    day = (sa["t"] - sa["arrival"]).dt.days.to_numpy()
    s28 = sa[(day >= 0) & (day < SITTING_DAYS)].groupby(["o", "m"])["units"].sum()
    s14 = sa[(day >= 0) & (day < FAST_DAYS)].groupby(["o", "m"])["units"].sum()
    idx = pd.MultiIndex.from_frame(initial[["o", "m"]])
    q = initial["units"].to_numpy(dtype=float)
    s28 = s28.reindex(idx, fill_value=0).to_numpy(dtype=float)
    s14 = s14.reindex(idx, fill_value=0).to_numpy(dtype=float)
    filled = q > 0
    return {"share_wape": float(wape), "initial_cells": float(filled.sum()),
            "sitting_cells": float((filled & (s28 < SITTING_SHARE * q)).sum()),
            "fast_sellout_cells": float((filled & (s14 >= FAST_SHARE * q)).sum())}


def _log_metrics(run, w, k: Scope) -> dict[str, float]:
    """Clipping, cap and conservation (if the log is the arm's)."""
    clip = engine.clip_table(run, w)
    clip = clip[clip["option_id"].isin(set(k.option_ids.to_numpy()[k.opt]))]
    pk = {o: pack_units(w, int(o)) for o in k.opt}
    ko = _encode(clip["option_id"], k.option_ids)
    clipped = int(sum((clip["requested_packs"] - clip["shipped_packs"]).to_numpy()
                      * np.array([pk[o] for o in ko], dtype=np.int64)))
    log = run.logs.get("initial_allocation")
    result = {"clipped_units": float(clipped), "cap_binding": 0.0, "cap_left_units": 0.0,
              "options_without_candidates": 0.0}
    if log is None or "arm" not in log.columns:
        return result
    own = log[log["arm"].to_numpy(dtype=bool) & k.selected[log["arg0"].to_numpy()]]
    if clipped or len(clip):
        raise RuntimeError(f"conservation: the engine clipped the arm's decision ({len(clip)} (option, store), "
                           f"{clipped} units)")
    if (own.groupby("arg0")["day"].nunique() > 1).any():
        raise RuntimeError("conservation: the arm made more than one initial allocation decision for an option")
    summary = own.groupby("arg0").agg(total=("total", "first"), at_cap=("at_cap", "first"),
                                      shipped=("value", "sum"), candidate=("index", lambda i: bool((i >= 0).any())))
    if (summary["shipped"] > summary["total"]).any():
        raise RuntimeError("conservation: the arm allocated more packs than ⌊U(1−t)⌋")
    unbound = summary["candidate"] & (summary["at_cap"] == 0)
    if (summary.loc[unbound, "shipped"] != summary.loc[unbound, "total"]).any():
        raise RuntimeError("conservation: fewer packs allocated than ⌊U(1−t)⌋ although the cap did not bind")
    pk_o = np.array([pk[int(o)] for o in summary.index], dtype=np.int64)
    left = (summary["total"] - summary["shipped"]).to_numpy() * pk_o
    candidate = summary["candidate"].to_numpy(dtype=bool)
    result.update(cap_binding=float(summary["at_cap"].sum()), cap_left_units=float(left[candidate].sum()),
                  options_without_candidates=float((~candidate).sum()))
    return result


def _daily(run, k: Scope, start, end) -> pd.DataFrame:
    """The daily store table of the game SKUs (the shared `stock.daily_store`), from the run's
    tables."""
    tables = {"sales": run.table("sales", SALES_COLUMNS, products=k.skus),
              "stock": run.table("stock", products=k.skus),
              "shipment": run.table("shipment", products=k.skus),
              "product": run.table("product", products=k.skus),
              "store": run.table("store"), "store_event": run.table("store_event")}
    con = duckdb.connect(":memory:")
    try:
        for name, df in tables.items():
            con.register(name, df)
        return shared_stock.daily_store(con, start, end)
    finally:
        con.close()


def _size(daily: pd.DataFrame, truth: pd.DataFrame, initial: pd.DataFrame, k: Scope, start: np.ndarray
          ) -> dict[str, float]:
    h = k.cmap
    s, m = k.sku(daily["product_id"]), k.store(daily["store_id"])
    o = k.sku_option(s)
    t = _day(daily["date"])
    oo = np.maximum(o, 0)
    sel = k.in_scope(o) & k.physical(m) & (t >= start[oo]) & (t < k.exit[oo]) & (k.size_count[oo] >= 2)
    g = pd.DataFrame({"m": m[sel], "o": o[sel], "s": s[sel], "b": h.sku_size_order[s[sel]],
                      "t": t[sel].astype(np.int64), "shelf": daily["stock_before_sales"].to_numpy(dtype=np.int64)[sel],
                      "state": daily["day_state"].cat.codes.to_numpy()[sel]})
    states = list(daily["day_state"].cat.categories)
    STOCKED = states.index(IN_STOCK)
    g["positive"] = np.maximum(g["shelf"].to_numpy(), 0)
    g["core_empty"] = np.isin(g["b"].to_numpy(), CORE_SIZES) & (g["shelf"].to_numpy() <= 0)
    pair = g.groupby(["m", "o", "t"]).agg(n=("s", "size"), total=("positive", "sum"), broken=("core_empty", "any"))
    pair = pair[pair["n"] >= 2]
    stocked = pair["total"] > 0
    result = {"in_stock_pair_days": float(stocked.sum()),
              "broken_pair_share_pct": _rate(int((stocked & pair["broken"]).sum()), int(stocked.sum()))}

    # size loss: the size empty while another size of the pair is in stock
    g = g.join(pair["total"].rename("pair_total"), on=["m", "o", "t"], how="inner")
    size_empty = (g["shelf"].to_numpy() <= 0) & (g["pair_total"].to_numpy() - g["positive"].to_numpy() > 0)
    se = g.loc[size_empty, ["m", "s", "t"]]
    inside, _ = _customer_mask(truth, k, start)
    gk = pd.DataFrame({"m": k.store(truth["store_id"])[inside], "s": k.sku(truth["product_id"])[inside],
                       "t": _day(truth["date"])[inside].astype(np.int64),
                       "unmet": truth["unmet_demand"].to_numpy(dtype=np.int64)[inside]})
    denominator = int(gk["unmet"].sum())
    part = int(gk.merge(se, on=["m", "s", "t"], how="inner")["unmet"].sum())
    result["size_loss_share"] = _rate(part, denominator)

    # first sold-out size: five-size pairs with an initial allocation, after the arrival
    five = initial[k.size_count[initial["o"].to_numpy()] == FIVE_SIZES]
    gg = g[k.size_count[g["o"].to_numpy()] == FIVE_SIZES].merge(
        five.assign(v=five["arrival"].to_numpy().astype("datetime64[D]").astype(np.int64))[["o", "m", "v"]],
        on=["o", "m"], how="inner")
    sold_out = gg[(gg["t"] >= gg["v"]) & (gg["state"] != STOCKED)]
    first_day = sold_out.groupby(["m", "o"])["t"].transform("min")
    first_out = sold_out[sold_out["t"] == first_day]
    weight = 1.0 / first_out.groupby(["m", "o"])["b"].transform("size")
    distribution = weight.groupby(first_out["b"]).sum()
    n_out = int(first_out.groupby(["m", "o"]).ngroups)
    for b in range(1, FIVE_SIZES + 1):
        result[f"first_sold_out_size_{b}"] = _rate(float(distribution.get(b, 0.0)), n_out)
    result["sold_out_cell_pct"] = _rate(n_out, int((five["units"] > 0).sum()))
    return result


def _left_in_dc_size(shipment: pd.DataFrame, dc: pd.DataFrame, orders: pd.DataFrame, k: Scope
                     ) -> dict[str, float]:
    h = k.cmap
    sv = shipment[(shipment["type"].astype(str) == INITIAL_ALLOCATION).to_numpy()]
    s = k.sku(sv["product_id"])
    o = k.sku_option(s)
    sel = k.in_scope(o) & (k.size_count[np.maximum(o, 0)] == FIVE_SIZES)
    sv = pd.DataFrame({"o": o[sel], "s": s[sel], "t": _day(sv["date"])[sel],
                       "units": sv["units"].to_numpy(dtype=np.int64)[sel]})
    last = sv.groupby("o")["t"].max() + DAY                     # the morning after the last shipment
    shipped = sv.groupby("s")["units"].sum()
    ds = k.sku(dc["product_id"])
    d = pd.DataFrame({"s": ds, "t": _day(dc["date"]), "units": dc["units"].to_numpy(dtype=np.int64)})
    d = d[ds >= 0]
    d["o"] = h.sku_option[d["s"].to_numpy()]
    d = d[d["o"].isin(last.index)]
    d = d[d["t"].to_numpy() == last.reindex(d["o"]).to_numpy()]
    left = d.groupby("s")["units"].sum().reindex(shipped.index, fill_value=0)
    b = h.sku_size_order[shipped.index.to_numpy()]
    # relative to the initial buy: the delivered `initial` order units (before the quality
    # rejection) − the initial allocation
    po = orders[(orders["type"].astype(str) == INITIAL_ORDER).to_numpy() & orders["actual_delivery"].notna().to_numpy()]
    ss = k.sku(po["product_id"])
    so = k.sku_option(ss)
    five = k.in_scope(so) & (k.size_count[np.maximum(so, 0)] == FIVE_SIZES)
    buy = pd.Series(po["units"].to_numpy(dtype=np.int64)[five]).groupby(ss[five]).sum()
    buy_b = buy.groupby(h.sku_size_order[buy.index.to_numpy()]).sum()
    shipped_b = shipped.groupby(b).sum()
    result = {}
    for bb in range(1, FIVE_SIZES + 1):
        m = b == bb
        result[f"left_in_dc_size_{bb}"] = _rate(int(left.to_numpy()[m].sum()),
                                                int(left.to_numpy()[m].sum() + shipped.to_numpy()[m].sum()))
        a = int(buy_b.get(bb, 0))
        result[f"left_from_buy_size_{bb}"] = _rate(a - int(shipped_b.get(bb, 0)), a)
    return result


# ---------------------------------------------------------------------------
# All
# ---------------------------------------------------------------------------


def compute(run, w, cmap, season: str = constants.GAME_SEASON) -> dict[str, float]:
    """The run's metrics (module note); every value a `float`."""
    k = Scope(w, cmap, source.game_options(w, season))
    ship = run.table("shipment", SHIPMENT_COLUMNS, products=k.skus)
    start = starts(ship, k)
    result = {}

    truth = run.table(TRUTH, TRUTH_COLUMNS_USED, products=k.skus)
    result |= _customer(truth, k, start)

    orders = run.table("purchase_order", ORDER_COLUMNS, products=k.skus)
    quality = run.table("quality_control", ["order_id", "defective"])
    dc = run.table("dc_stock", ["date", "product_id", "units"], products=k.skus)
    a = _received(orders, quality, k)
    lo = _leftover(ship, k, dc)
    total_goods = a["order"] - a["defective"]
    result.update({
        "total_goods": float(total_goods), "rpt_units": float(a["rpt"]),
        "leftover_store_units": float(lo["flow_store"] + lo["recall_physical"]),
        "leftover_dc_units": float(lo["flow_dc"] + lo["dc_extra"]), "leftover_dc_extra_units": float(lo["dc_extra"]),
        "season_end_leftover_pct": _rate(sum(lo.values()), total_goods),
    })
    o = k.option(ship["product_id"])
    kind = ship["type"].astype(str).to_numpy()
    units = ship["units"].to_numpy(dtype=np.int64)
    before = _day(ship["date"]) < k.exit[np.maximum(o, 0)]
    result.update({"initial_allocation_units": float(units[kind == INITIAL_ALLOCATION].sum()),
                   "replenishment_units": float(units[kind == REPLENISHMENT].sum()),
                   "manual_transfer_units": float(units[(kind == MANUAL_TRANSFER) & before].sum())})
    result |= _left_in_dc_size(ship, dc, orders, k)
    del orders, quality, dc

    sales = run.table("sales", SALES_COLUMNS, products=k.skus)
    result |= _money(sales, run.table("price", ["week_start", "option_id", "price_lane", "markdown_rate"]), k,
                     a["order"])
    initial = _initial_units(ship, k)
    result |= _accuracy(initial, early_primary_demand(run, w, cmap, season), sales, k)
    del sales
    result |= _log_metrics(run, w, k)

    if len(k.opt):
        day_start = pd.Timestamp(start[k.opt].min()).date()
        day_last = (pd.Timestamp(k.exit[k.opt].max()) - pd.Timedelta(days=1)).date()
        result |= _size(_daily(run, k, day_start, day_last), truth, initial, k, start)
    return {a: float(v) for a, v in result.items()}
