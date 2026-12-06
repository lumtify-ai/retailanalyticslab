"""Run metrics (spec §4.2, §3.5): from a run's (`engine.Run` or lazy `RunRecord`) tables, logs and
hidden truth, in the Collection options of the run's test season.

    compute(run, w, season)                   dict[str, float] (the metrics below)
    option_table(run, w, season)              per-option components (compute and quartiles sum them)
    markdown_start_str(run, w, season)        option_id → markdown-start STR (%; the quartiles' measure)
    quartiles(run, w, season, lumoda_str)     the metrics by Lumoda's markdown-start STR quartiles
    accuracy(run)                             forecast sales in the log ↔ realised (WAPE)
    conservation(run, lumoda_run, arm_kind)   the same goods and the arm's contracts (dict[str, bool])
    side_effects(run, lumoda_run, w, season)  non-test options, substitution, manual transfer

This module is on the measurement side (outside the run: `simulation.RUN_EXCLUDED`;
`tests/test_leak.py` `MEASURE_MODULES`). It reads the run's hidden-truth table (`truth`); it does not
touch the world's hidden fields (`lam`, the elasticities, `hidden_*`: those are the `referee`'s). Only
the world's public fields are read (the option calendar, product prices, store type, cell structure).
Tables are read with only the columns and scope SKUs needed. Rates are percentages; with a zero
denominator 0, not NaN (the allocation rule); an undefined distribution measure (the median with no
marked-down option) NaN.

**Scope.** The `LINE` (Collection) options of `season` (`source.season_options`; 210 at full scale).
Day indexes of option `o` (the `DAY_ZERO` axis): launch `L`, markdown `I`, exit `C`. A sales row's lane
as in v4: ONL `online`, an outlet-transfer cell (`w.cell_outlet_transfer`) `outlet`, the rest
`mainline`. A row's markdown rate is the option × lane × day rate (below, "Daily rate").

**Daily rate.** `price` is weekly: a week starts on Monday, the rate is the one of the week's last day.
The engine calls markdown on Mondays and on each season's markdown day J that is not a Monday. On the J
call Lumoda and the arms alike apply only the floor: the mainline and online rate, in an option with
`I ≤ J < C`; an option with I < J had its floor applied on day I, so an option whose rate may change on J
has I = J. The outlet lane changes only on Mondays. So the weekly value is the daily rate except on the
[W, I) days of the markdown week W of an option whose I is not a Monday (v4: AW23 Tuesday, AW24
Thursday). Those days' mainline and online rate is the W Monday call in the run's markdown log: in a
Lumoda run the recorder's row (0 if none), in an arm run the `rate` of the arm's W row (if there is no
row the option is outside its window and its rate did not change on W: the rate at the end of the
previous week). The arm's log keeps only Monday rows; the floor call on day I is not in the log and is
not needed (W's weekly value is its result). With the weekly rate, in AW24 (I a Thursday) the
Monday–Wednesday full-price sales of the arms with a floor on the markdown day and of Lumoda fell outside
the full-price STR and the transaction discount into markdown TRY; in the free arms they did not (an
artefact depending on the arm's kind; the last code review I1).

**Money** (`sales`; `revenue` net: return rows negative):

    season_revenue        Σ revenue, L ≤ day < C (every store and online)
    outlet_revenue        Σ revenue, C ≤ day < C + 84 (the outlet window; the returns of season
                          sales falling into this window are here too, the same rule in every arm)
    total_revenue         season_revenue + outlet_revenue
    gross_profit          total_revenue − Σ units × cost_price (the same rows, net units)
    contribution          total_revenue − supply_cost (season contribution; the supply is the same
                          across arms, R4: the contribution gap between arms = the revenue gap)
    markdown_try          the allocation `_money` definition: positive sales, no promotion
                          (`promotion_id` empty), lane mainline or online, the row's daily markdown rate
                          > 0, L ≤ day < C; Σ discount_amount. `markdown_try_online` the online lane
    promotion_try         positive, with a promotion, lane mainline/online, L ≤ day < C; Σ discount_amount
    transaction_discount_try  positive, no promotion, lane mainline/online, rate 0, L ≤ day < C (the
                          transaction discount)
    outlet_discount_try   positive, lane outlet, C ≤ day < C + 84; Σ discount_amount

**Goods:**

    supply_units, supply_cost  delivered (`actual_delivery` given) `initial` + `repeat` order units
                          (quality rejects not deducted; the v4 calibration STR denominator) and their
                          cost value
    full_price_str        the v4 calibration definition (allocation `_money`): 100 × positive sales
                          without a promotion, before the first markdown day of the row's lane (the first
                          day with a daily rate > 0; allocation cuts by the week, here by the day because
                          of AW24's Thursday markdown), day < C ÷ supply_units
    end_str               100 × positive sales (day < C) ÷ supply_units
    exit_left_*           the Monday snapshot of C − 7: store (`stock`, physical cells) and DC (`dc_stock`)
                          units; `_units` the total, `_store_units`, `_dc_units`, `_list_value` (× list
                          price), `_cost` (× cost price). Goods in transit are not included
    dead_stock_units/_cost the DC stock on min(C + 120, the run's last DC snapshot); × cost price

**Markdown behaviour** (`price`, mainline and online lane, the weeks starting before C):

    marked_down_options         the options whose rate is > 0 in some week
    first_markdown_week_median  in the marked-down options (the first markdown week − I's week) ÷ 7,
                                the median (negative: before the season markdown; NaN if none)
    mean_deepest                the mean of the deepest rate of the marked-down options (%; NaN if none)
    exempt_markdown_start_str   the markdown-start STR of the options never marked down (Σ ÷ Σ, %; NaN
                                if none)

The option table also carries `markdown_day` (I) and `first_md_day` (the first day the daily rate of the
mainline or online lane is > 0, < C; NaN if none; `analysis.py` DATA's "rate before the markdown day"
count).

Markdown-start STR (`markdown_start_str`): 100 × positive sales (day < I) ÷ supply_units, per option.

**Customer** (hidden truth, physical stores, decision window: free window ≤ day < C; the allocation
`_customer` definitions): `availability` 100 × |demand > 0 ∧ own_sales > 0| ÷ |demand > 0|,
`lost_sales_rate` 100 × Σ unmet ÷ Σ demand.

**Forecast accuracy** (`accuracy`): every (Monday d, option o) row of the arm's log, its
`forecast_sales` (horizon d → C), against the realised positive sales (mainline and online lane,
d ≤ day < C). `wape` 100 × Σ|f − r| ÷ Σ r; `bias` 100 × (Σ f − Σ r) ÷ Σ r; `wape_first` on each option's
first log row; `rows`. Rows whose forecast sales are NaN (uniform) are left out.

**Conservation** (`conservation`; spec §3.5): `rpt_identical` (the `repeat` rows of `purchase_order` —
option, SKU, order day, actual delivery, units — identical to the Lumoda run's), `initial_allocation_identical`
(the test options' `shipment` rows of type `initial_allocation` identical), `supply_identical` (the test
options' delivered initial + RPT units and quality rejects the same per option), from the arm's log and
the applied price `ladder` (rates only `STEPS`), `no_shallowing` (non-decreasing per option), `window`
(rate 0 before the decision window: the log rows inside the window, rate 0 in the `price` weeks whose
last day is before the window), `calendar_floor` (in a mode with a floor > 0 the rate ≥ the floor between
`I ≤ day < C`; True in a mode without a floor).

**Side effects** (`side_effects`; spec §0/13–14): the window `[min L, max C + 84)` (of the test options).
`revenue_gap_non_test` (run − Lumoda, every non-test option: other seasons, the Outlet line, Basic, NOS),
per line `revenue_gap_<line>`, `revenue_non_test_lumoda`; the sales the test options took through
substitution `substitute_received` (positive sales − the hidden truth's `own_sales`; substitute sales
received on a cell-day without demand are included) and `_lumoda`, `_gap`; `substituted` (substituted
away from the test options) and its gap; `manual_transfer_gap` (every option, units) and
`manual_transfer_gap_test`.
"""

import duckdb
import numpy as np
import pandas as pd
from initial_allocation import engine
from retail_lab_data import glossary as _glossary

from markdown_calendar import constants, ordering, source
from markdown_calendar.policy import _MODE_FLOOR, _MODE_WINDOW, LOG_COLUMNS, MODES

_G = _glossary.load()
SALES = ["date", "store_id", "product_id", "units", "revenue", "discount_amount", "promotion_id"]
PRICE = ["week_start", "option_id", "price_lane", "markdown_rate"]
ORDER = ["order_id", "type", "option_id", "product_id", "order_date", "actual_delivery", "units"]
TRUTH = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand", "substituted"]
SHIPMENT = ["date", "arrival_date", "source", "destination", "product_id", "units", "type", "pack_id"]
LANES = tuple(_G.value("fiyat", "hat", v) for v in ("normal", "outlet", "online"))   # mainline, outlet, online
MAINLINE, OUTLET, ONLINE = 0, 1, 2
# The published values the metrics filter on (glossary/values.tsv)
INITIAL, REPEAT = (_G.value("siparis", "tip", v) for v in ("ilk", "rpt"))           # initial, repeat
INITIAL_ALLOCATION = _G.value("sevkiyat", "tip", "ilk_dagitim")
MANUAL_TRANSFER = _G.value("sevkiyat", "tip", "elle_transfer")
ONLINE_TYPE, OUTLET_TYPE = (_G.value("magaza", "tip", v) for v in ("Online", "Outlet"))
OUTLET_DAYS = 84
DEAD_STOCK_DAYS = 120
EXIT_SNAPSHOT_DAYS = 7
_MARGIN = 1e-9
_LARGE = 10_000_000
_K = np.asarray(constants.STEPS, dtype=float)
_DAY0 = np.datetime64(constants.DAY_ZERO, "D")


def _rate(num, den) -> float:
    return 100.0 * float(num) / float(den) if den > 0 else 0.0


def _day(s) -> np.ndarray:
    """A date column → day index (the `DAY_ZERO` axis); NaT → the smallest int64."""
    t = pd.to_datetime(pd.Series(s)).to_numpy().astype("datetime64[D]")
    return np.where(np.isnat(t), np.iinfo(np.int64).min, (t - _DAY0).astype(np.int64))


def _encode(s: pd.Series, universe: pd.Index) -> np.ndarray:
    """An id column's position in `universe` (−1 if absent); in a categorical the categories are mapped once."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        k = universe.get_indexer(pd.Index(s.cat.categories.astype(str)))
        code = s.cat.codes.to_numpy()
        return np.where(code >= 0, k[np.maximum(code, 0)], -1)
    return universe.get_indexer(s.astype(str))


def _sum(where: np.ndarray, value, n: int) -> np.ndarray:
    """The `value` sum of the rows with `where` ≥ 0, per position [n]."""
    where = np.asarray(where, dtype=np.int64)
    m = where >= 0
    return np.bincount(where[m], weights=np.asarray(value, dtype=float)[m], minlength=n)


class _Structure:
    """The world's id indexes, store type and a row's price lane (public fields only)."""

    def __init__(self, w):
        self.w = w
        self.products = pd.Index(w.products["product_id"].astype(str))
        self.sku_option = np.asarray(w.sku_option, dtype=np.int64)
        self.list = w.products["list_price"].to_numpy(dtype=float)
        self.cost = w.products["cost_price"].to_numpy(dtype=float)
        self.stores = pd.Index(w.stores["store_id"].astype(str))
        kind = w.stores["type"].astype(str).to_numpy()
        self.online = kind == ONLINE_TYPE
        self.physical = ~np.isin(kind, (ONLINE_TYPE, OUTLET_TYPE))
        S = len(self.products)
        oc = np.asarray(w.cell_outlet_transfer, dtype=bool)
        self._outlet = np.unique(np.asarray(w.cell_store, dtype=np.int64)[oc] * S
                                 + np.asarray(w.cell_sku, dtype=np.int64)[oc])

    def sku(self, product_id: pd.Series) -> np.ndarray:
        return _encode(product_id, self.products)

    def store(self, store_id: pd.Series) -> np.ndarray:
        return _encode(store_id, self.stores)

    def lane(self, m: np.ndarray, s: np.ndarray) -> np.ndarray:
        """A row's price lane (v4 `hat_indisi`): ONL online, an outlet-transfer cell outlet, the rest mainline."""
        k = m.astype(np.int64) * len(self.products) + s
        outlet = (m >= 0) & (s >= 0) & np.isin(k, self._outlet)
        return np.where((m >= 0) & self.online[np.maximum(m, 0)], ONLINE, np.where(outlet, OUTLET, MAINLINE))


class Scope(_Structure):
    """The test season's Collection options and the id maps (public fields only)."""

    def __init__(self, w, season: str):
        super().__init__(w)
        opt = w.options
        self.opt = source.season_options(opt, season)
        self.n = len(self.opt)
        self.position = np.full(len(opt), -1, dtype=np.int64)
        self.position[self.opt] = np.arange(self.n)
        self.option_ids = pd.Index(opt["option_id"].astype(str))
        self.option_id = self.option_ids.to_numpy()[self.opt]
        self.launch = opt["launch_day"].to_numpy(dtype=np.int64)[self.opt]
        self.markdown = opt["markdown_day"].to_numpy(dtype=np.int64)[self.opt]
        self.exit = opt["exit_day"].to_numpy(dtype=np.int64)[self.opt]
        self.skus = self.products.to_numpy()[self.position[self.sku_option] >= 0]

    def where(self, s: np.ndarray) -> np.ndarray:
        """The in-scope option position of a SKU index (out of scope or −1 → −1)."""
        return np.where(s >= 0, self.position[self.sku_option[np.maximum(s, 0)]], -1)

    def window(self) -> np.ndarray:
        """The first day of the free decision window (per option)."""
        return source.decision_window(self.w.options, self.opt, "free")


# ---------------------------------------------------------------------------
# Price
# ---------------------------------------------------------------------------


class _Price:
    """The scope's `price` panel: rate[position, lane, week] (week = day // 7; 0 without a record; the
    rate of the week's last day) and its daily correction (`row_rate`, `first_md`; the module note
    "Daily rate").

    With `run`, in the options whose markdown day I is not a Monday, the mainline and online rate of the
    [W, I) range of I's week W is built from the W Monday call in the run's markdown log (`split_day`,
    `split_rate`); the log is read only if such an option exists."""

    def __init__(self, price: pd.DataFrame, k: Scope, run=None):
        i = _encode(price["option_id"], k.option_ids)
        o = np.where(i >= 0, k.position[np.maximum(i, 0)], -1)
        f = price[o >= 0]
        o = o[o >= 0]
        day = _day(f["week_start"])
        if len(day) and (day % 7 != 0).any():
            raise ValueError("a price week is not a Monday")
        week = day // 7
        self.start = int(week.min()) if len(week) else 0
        H = int(week.max()) - self.start + 1 if len(week) else 1
        h = pd.Index(LANES).get_indexer(f["price_lane"].astype(str))
        if (h < 0).any():
            raise ValueError(f"an unknown lane in price: {sorted(set(f['price_lane'].astype(str)) - set(LANES))}")
        self.rate = np.zeros((k.n, 3, H))
        self.rate[o, h, week - self.start] = f["markdown_rate"].to_numpy(dtype=float)
        self.k = k
        self._build_split(run)

    def _week(self, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(the panel week index, clipped; inside the panel)."""
        i = np.asarray(day, dtype=np.int64) // 7 - self.start
        return np.clip(i, 0, self.rate.shape[2] - 1), (i >= 0) & (i < self.rate.shape[2])

    def _build_split(self, run) -> None:
        """The [W, I) rate of the options whose markdown day is not a Monday (module note "Daily rate")."""
        k = self.k
        I = k.markdown
        W = I - I % 7
        j, inside = self._week(W)
        split = (I % 7 != 0) & inside
        self.split_day = np.where(split, I, -1)
        self.split_week = j
        self.split_rate = self.rate[np.arange(k.n), :, j].copy()              # [n, 3]; the outlet lane weekly
        if not split.any():
            return
        if run is None:
            raise ValueError("a markdown day that is not a Monday: the daily rate needs the run's markdown log")
        oo = np.flatnonzero(split)
        key = pd.Index(W[oo] * _LARGE + k.opt[oo])                  # (W Monday, world option)
        log = run.logs.get("markdown")
        if log is not None and list(log.columns) == list(LOG_COLUMNS):
            # The arm's log: the W row of the option in the window (floor and no-shallowing applied). With
            # no row the option is outside its window on W and its rate did not change on W: the rate at
            # the end of the previous week. This inference holds only in the arm's own test options (the
            # others' rate is Lumoda's, not in the log): an error if the measured option is not one of the
            # test options the arm declares.
            declared = _arm_declaration(run).get("test_options")
            arms = np.unique(np.asarray(declared if declared is not None else log["option"], dtype=np.int64))
            if not np.isin(k.opt[oo], arms).all():
                raise ValueError("daily rate: some measured options are not the arm's test options (the "
                                 "arm's log does not carry their rate; is the run measured for another season?)")
            previous = self.rate[oo, :, np.maximum(j[oo] - 1, 0)][:, [MAINLINE, ONLINE]]
            monday = np.where((j[oo] >= 1)[:, None], previous, 0.0)
            at = key.get_indexer(log["day"].to_numpy(dtype=np.int64) * _LARGE
                                 + log["option"].to_numpy(dtype=np.int64))
            m = at >= 0
            monday[at[m]] = log["rate"].to_numpy(dtype=float)[m][:, None]
        elif log is not None and {"day", "index", "column", "value"} <= set(log.columns):
            # A Lumoda run: the recorder's [O, 3] output on every call; an (option, lane) without a row is 0
            monday = np.zeros((len(oo), 2))
            at = key.get_indexer(log["day"].to_numpy(dtype=np.int64) * _LARGE
                                 + log["index"].to_numpy(dtype=np.int64))
            col = log["column"].to_numpy(dtype=np.int64)
            for c, lane in enumerate((MAINLINE, ONLINE)):
                m = (at >= 0) & (col == lane)
                monday[at[m], c] = log["value"].to_numpy(dtype=float)[m]
        else:
            raise ValueError("the run's markdown log is neither an arm's nor Lumoda's recorder's: "
                             f"{None if log is None else list(log.columns)}")
        self.split_rate[oo, MAINLINE], self.split_rate[oo, ONLINE] = monday[:, 0], monday[:, 1]

    def row_rate(self, where: np.ndarray, lane: np.ndarray, day: np.ndarray) -> np.ndarray:
        """A row's daily rate: the weekly panel, `split_rate` in the [W, I) range (module note)."""
        i, inside = self._week(day)
        inside &= where >= 0
        ww = np.maximum(where, 0)
        weekly = np.where(inside, self.rate[ww, lane, i], 0.0)
        split = inside & (self.split_day[ww] >= 0) & (day < self.split_day[ww]) & (i == self.split_week[ww])
        return np.where(split, self.split_rate[ww, lane], weekly)

    def weeks(self) -> np.ndarray:
        """[H] the weeks' first day (day index)."""
        return (self.start + np.arange(self.rate.shape[2])) * 7

    def in_season(self) -> np.ndarray:
        """[n, H] the week's first day < C."""
        return self.weeks()[None, :] < self.k.exit[:, None]

    def first_md(self, lane: int) -> np.ndarray:
        """[n] the first day the lane's daily rate is > 0 (else the largest int64): the first day of the
        first week with a rate; if I's week is split (`split_day`), I while the [W, I) rate is 0."""
        none = np.iinfo(np.int64).max
        H = self.weeks()
        md = self.rate[:, lane, :] > 0
        day = np.where(md, H[None, :], none)
        o = np.flatnonzero(self.split_day >= 0)
        j = self.split_week[o]
        day[o, j] = np.where(self.split_rate[o, lane] > 0, H[j], np.where(md[o, j], self.split_day[o], none))
        return day.min(axis=1) if day.shape[1] else np.full(len(day), none)


# ---------------------------------------------------------------------------
# Option table and summing
# ---------------------------------------------------------------------------


def _snapshot(df: pd.DataFrame, k: Scope, target: np.ndarray, price: np.ndarray | None = None) -> np.ndarray:
    """[n] from the `df` (date, product_id, units) rows the option's unit total on its `target` day
    (with `price` [S], units × SKU price)."""
    s = k.sku(df["product_id"])
    where = k.where(s)
    m = (where >= 0) & (_day(df["date"]) == target[np.maximum(where, 0)])
    units = df["units"].to_numpy(dtype=float)
    return _sum(np.where(m, where, -1), units if price is None else units * price[np.maximum(s, 0)], k.n)


def _supply(orders: pd.DataFrame, k: Scope) -> tuple[np.ndarray, np.ndarray]:
    s = k.sku(orders["product_id"])
    where = k.where(s)
    m = (where >= 0) & orders["type"].astype(str).isin([INITIAL, REPEAT]).to_numpy() \
        & orders["actual_delivery"].notna().to_numpy()
    units = orders["units"].to_numpy(dtype=float)
    return (_sum(np.where(m, where, -1), units, k.n),
            _sum(np.where(m, where, -1), units * k.cost[np.maximum(s, 0)], k.n))


def option_table(run, w, season: str) -> pd.DataFrame:
    """The components per option (module note; the `option_id` order is the world's option order)."""
    k = Scope(w, season)
    n = k.n
    t = {"option_id": k.option_id, "category": w.options["category"].astype(str).to_numpy()[k.opt]}

    orders = run.table("purchase_order", ORDER, products=k.skus)
    t["supply_units"], t["supply_cost"] = _supply(orders, k)
    del orders

    price = _Price(run.table("price", PRICE), k, run)
    sales = run.table("sales", SALES, products=k.skus)
    s = k.sku(sales["product_id"])
    where = k.where(s)
    day = _day(sales["date"])
    m = k.store(sales["store_id"])
    lane = k.lane(m, s)
    units = sales["units"].to_numpy(dtype=np.int64)
    revenue = sales["revenue"].to_numpy(dtype=float)
    discount = sales["discount_amount"].to_numpy(dtype=float)
    no_promotion = sales["promotion_id"].isna().to_numpy()
    del sales
    ww = np.maximum(where, 0)
    L, I, C = k.launch[ww], k.markdown[ww], k.exit[ww]
    known = where >= 0
    in_season = known & (day >= L) & (day < C)
    outlet_window = known & (day >= C) & (day < C + OUTLET_DAYS)
    positive = units > 0
    not_outlet = lane != OUTLET
    rate = price.row_rate(where, lane, day)
    first_md = np.stack([price.first_md(h) for h in range(3)], axis=1)        # [n, 3]
    full = known & positive & no_promotion & (day < C) & (day < first_md[ww, lane])
    cost = k.cost[np.maximum(s, 0)]

    def total(mask, value):
        return _sum(np.where(mask, where, -1), value, n)

    t["season_revenue"] = total(in_season, revenue)
    t["outlet_revenue"] = total(outlet_window, revenue)
    t["sold_cost"] = total(in_season | outlet_window, units * cost)
    md = in_season & positive & no_promotion & not_outlet & (rate > 0)
    t["markdown_try"] = total(md, discount)
    t["markdown_try_online"] = total(md & (lane == ONLINE), discount)
    t["promotion_try"] = total(in_season & positive & ~no_promotion & not_outlet, discount)
    t["transaction_discount_try"] = total(in_season & positive & no_promotion & not_outlet & (rate <= 0), discount)
    t["outlet_discount_try"] = total(outlet_window & positive & (lane == OUTLET), discount)
    t["full_price_units"] = total(full, units)
    t["sales_to_exit"] = total(known & positive & (day < C), units)
    t["sales_to_markdown"] = total(known & positive & (day < I), units)
    del where, day, m, lane, units, revenue, discount, no_promotion, s

    # Markdown behaviour: mainline and online lane, the weeks starting before C
    si = price.in_season()
    no = np.where(si[:, None, :], price.rate[:, [MAINLINE, ONLINE], :], 0.0).max(axis=1)     # [n, H]
    marked = (no > 0).any(1)
    t["first_markdown_day"] = np.where(marked, price.weeks()[np.argmax(no > 0, axis=1)], np.nan)
    t["markdown_week_day"] = (k.markdown - k.markdown % 7).astype(float)
    t["deepest"] = no.max(axis=1) if no.shape[1] else np.zeros(n)
    t["markdown_day"] = k.markdown.astype(float)
    first = np.minimum(first_md[:, MAINLINE], first_md[:, ONLINE])
    t["first_md_day"] = np.where(first < k.exit, first, np.nan).astype(float)

    # The exit snapshot (C − 7) and dead stock
    snap = k.exit - EXIT_SNAPSHOT_DAYS
    stock = run.table("stock", ["date", "product_id", "units"], products=k.skus)
    dc = run.table("dc_stock", ["date", "product_id", "units"], products=k.skus)
    t["exit_left_store_units"] = _snapshot(stock, k, snap)
    t["exit_left_dc_units"] = _snapshot(dc, k, snap)
    t["exit_left_list_value"] = _snapshot(stock, k, snap, k.list) + _snapshot(dc, k, snap, k.list)
    t["exit_left_cost"] = _snapshot(stock, k, snap, k.cost) + _snapshot(dc, k, snap, k.cost)
    del stock
    last = int(_day(dc["date"]).max()) if len(dc) else 0
    dead = np.minimum(k.exit + DEAD_STOCK_DAYS, last)
    t["dead_stock_units"] = _snapshot(dc, k, dead)
    t["dead_stock_cost"] = _snapshot(dc, k, dead, k.cost)
    del dc

    # Customer: physical stores, free decision window → C
    g = run.table("truth", TRUTH[:6], products=k.skus)
    where = k.where(k.sku(g["product_id"]))
    day = _day(g["date"])
    mg = k.store(g["store_id"])
    ww = np.maximum(where, 0)
    win = k.window()
    inside = (where >= 0) & (mg >= 0) & k.physical[np.maximum(mg, 0)] & (day >= win[ww]) & (day < k.exit[ww])
    demand = g["demand"].to_numpy(dtype=np.int64)
    own = g["own_sales"].to_numpy(dtype=np.int64)
    if (own > demand).any():
        raise RuntimeError("conservation: own sales exceed demand")
    t["demand_cell_days"] = _sum(np.where(inside & (demand > 0), where, -1), np.ones(len(g)), n)
    t["found_cell_days"] = _sum(np.where(inside & (demand > 0) & (own > 0), where, -1), np.ones(len(g)), n)
    t["demand"] = _sum(np.where(inside, where, -1), demand, n)
    t["unmet_demand"] = _sum(np.where(inside, where, -1), g["unmet_demand"].to_numpy(dtype=float), n)
    return pd.DataFrame(t)


def summarise(t: pd.DataFrame) -> dict[str, float]:
    """The metrics from the `option_table` rows (module note); every value a float."""
    revenue = float(t["season_revenue"].sum() + t["outlet_revenue"].sum())
    supply = float(t["supply_units"].sum())
    marked = t["first_markdown_day"].notna().to_numpy()
    exempt = t[~marked]
    week = (t["first_markdown_day"][marked] - t["markdown_week_day"][marked]) / 7.0
    store, dc = float(t["exit_left_store_units"].sum()), float(t["exit_left_dc_units"].sum())
    return {
        "option_count": float(len(t)),
        "season_revenue": float(t["season_revenue"].sum()), "outlet_revenue": float(t["outlet_revenue"].sum()),
        "total_revenue": revenue,
        "gross_profit": revenue - float(t["sold_cost"].sum()),
        "contribution": revenue - float(t["supply_cost"].sum()),
        "markdown_try": float(t["markdown_try"].sum()), "markdown_try_online": float(t["markdown_try_online"].sum()),
        "promotion_try": float(t["promotion_try"].sum()),
        "transaction_discount_try": float(t["transaction_discount_try"].sum()),
        "outlet_discount_try": float(t["outlet_discount_try"].sum()),
        "supply_units": supply, "supply_cost": float(t["supply_cost"].sum()),
        "full_price_str": _rate(t["full_price_units"].sum(), supply),
        "end_str": _rate(t["sales_to_exit"].sum(), supply),
        "exit_left_units": store + dc, "exit_left_store_units": store, "exit_left_dc_units": dc,
        "exit_left_list_value": float(t["exit_left_list_value"].sum()), "exit_left_cost": float(t["exit_left_cost"].sum()),
        "dead_stock_units": float(t["dead_stock_units"].sum()), "dead_stock_cost": float(t["dead_stock_cost"].sum()),
        "marked_down_options": float(marked.sum()),
        "first_markdown_week_median": float(np.median(week)) if marked.any() else float("nan"),
        "mean_deepest": 100.0 * float(t["deepest"][marked].mean()) if marked.any() else float("nan"),
        "exempt_markdown_start_str": _rate(exempt["sales_to_markdown"].sum(), exempt["supply_units"].sum())
        if len(exempt) else float("nan"),
        "availability": _rate(t["found_cell_days"].sum(), t["demand_cell_days"].sum()),
        "lost_sales_rate": _rate(t["unmet_demand"].sum(), t["demand"].sum()),
    }


def compute(run, w, season: str) -> dict[str, float]:
    """The run's `season` metrics (module note)."""
    return summarise(option_table(run, w, season))


def markdown_start_str(run, w, season: str, table: pd.DataFrame | None = None) -> pd.Series:
    """option_id → 100 × positive sales (day < markdown_day) ÷ supply (delivered initial + RPT). `table`:
    the run's `option_table` for this season, already built (not rebuilt)."""
    t = option_table(run, w, season) if table is None else table
    return _str_series(t)


def _str_series(t: pd.DataFrame) -> pd.Series:
    supply = t["supply_units"].to_numpy(dtype=float)
    v = np.divide(100.0 * t["sales_to_markdown"].to_numpy(dtype=float), supply, out=np.zeros(len(t)),
                  where=supply > 0)
    return pd.Series(v, index=pd.Index(t["option_id"], name="option_id"), name="markdown_start_str")


def quartiles(run, w, season: str, lumoda_str: pd.Series, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Quartiles by the Lumoda run's markdown-start STR (1 the lowest, 4 the highest; sorted by STR, ties
    by option_id in canonical order; `ceil(4 · rank ÷ n)`): per quartile the `summarise` metrics and
    `str_low`, `str_high` (the quartile's Lumoda STR range). `lumoda_str` must cover every scope option.
    `table`: the run's `option_table` for this season, already built (not rebuilt)."""
    t = option_table(run, w, season) if table is None else table
    missing = sorted(set(t["option_id"]) - set(map(str, lumoda_str.index)))
    if missing:
        raise ValueError(f"options not in lumoda_str: {missing[:5]}")
    s = pd.Series(lumoda_str.to_numpy(dtype=float), index=lumoda_str.index.astype(str)).reindex(t["option_id"])
    order = ordering.sort_frame(pd.DataFrame({"str": s.to_numpy(), "id": t["option_id"].to_numpy()}),
                                ["str", ("id", "option_id")]).index
    rank = np.empty(len(t), dtype=np.int64)
    rank[order.to_numpy()] = np.arange(1, len(t) + 1)
    q = np.ceil(4 * rank / max(len(t), 1)).astype(np.int64)
    rows = []
    for c in range(1, 5):
        m = q == c
        rows.append({"quartile": c, "str_low": float(s.to_numpy()[m].min()) if m.any() else float("nan"),
                     "str_high": float(s.to_numpy()[m].max()) if m.any() else float("nan"),
                     **summarise(t[m])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Forecast accuracy
# ---------------------------------------------------------------------------


def _arm_log(run) -> pd.DataFrame:
    log = run.logs.get("markdown")
    if log is None or list(log.columns) != list(LOG_COLUMNS):
        raise ValueError("the run's markdown log is not an arm's log (a Lumoda run?): "
                         f"{None if log is None else list(log.columns)}")
    return log


def accuracy(run, w=None) -> dict[str, float]:
    """The forecast sales in the arm's Monday log ↔ realised (module note)."""
    w = engine.world(run.meta["scale"]) if w is None else w
    log = _arm_log(run)
    log = log[np.isfinite(log["forecast_sales"].to_numpy(dtype=float))]
    if not len(log):
        return {"wape": float("nan"), "bias": float("nan"), "wape_first": float("nan"), "rows": 0.0}
    O = len(w.options)
    opt = np.unique(log["option"].to_numpy(dtype=np.int64))
    position = np.full(O, -1, dtype=np.int64)
    position[opt] = np.arange(len(opt))
    exit_ = w.options["exit_day"].to_numpy(dtype=np.int64)
    y = _Structure(w)
    sku_o = y.sku_option
    sales = run.table("sales", ["date", "store_id", "product_id", "units"],
                      products=y.products.to_numpy()[np.isin(sku_o, opt)])
    s = y.sku(sales["product_id"])
    where = np.where(s >= 0, position[sku_o[np.maximum(s, 0)]], -1)
    day = _day(sales["date"])
    units = sales["units"].to_numpy(dtype=np.int64)
    lane = y.lane(y.store(sales["store_id"]), s)
    m = (where >= 0) & (units > 0) & (lane != OUTLET)
    start = int(day[m].min()) if m.any() else 0
    D = int(max(day[m].max() if m.any() else 0, exit_[opt].max())) - start + 2
    daily = np.zeros((len(opt), D))
    np.add.at(daily, (where[m], day[m] - start), units[m])
    cum = np.concatenate([np.zeros((len(opt), 1)), np.cumsum(daily, axis=1)], axis=1)   # cum[:, i] = Σ < start+i
    ko = position[log["option"].to_numpy(dtype=np.int64)]
    d = np.clip(log["day"].to_numpy(dtype=np.int64) - start, 0, D)
    c = np.clip(exit_[log["option"].to_numpy(dtype=np.int64)] - start, 0, D)
    realised = cum[ko, c] - cum[ko, np.minimum(d, c)]
    forecast = log["forecast_sales"].to_numpy(dtype=float)
    first = log.groupby("option")["day"].transform("min").to_numpy() == log["day"].to_numpy()

    def wape(mm):
        g = realised[mm].sum()
        return _rate(np.abs(forecast[mm] - realised[mm]).sum(), g) if mm.any() else float("nan")

    every = np.ones(len(log), dtype=bool)
    return {"wape": wape(every), "bias": _rate(forecast.sum() - realised.sum(), realised.sum()),
            "wape_first": wape(first), "rows": float(len(log))}


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def _tables_equal(a: pd.DataFrame, b: pd.DataFrame, columns: list[str]) -> bool:
    def canon(df):
        df = df[columns].copy()
        for c in columns:
            if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].astype(str)
        return df.sort_values(columns).reset_index(drop=True)
    return len(a) == len(b) and canon(a).equals(canon(b))


def _arm_declaration(run) -> dict:
    return ((run.meta.get("policies") or {}).get("markdown") or {}).get("parameters") or {}


def conservation(run, lumoda_run, arm_kind: str, w=None) -> dict[str, bool]:
    """The same goods and the arm's contracts (module note). `arm_kind` the arm's mode (`policy.MODES`:
    free, calendar, no_early, floor; the rule and the oracle are free, uniform is calendar): the window and
    floor come from it; if the arm's declaration (the `meta` policy identity) carries a higher floor
    (uniform) that is checked too. An arm whose declared window contradicts the mode's: `ValueError`."""
    if arm_kind not in MODES:
        raise ValueError(f"arm_kind must be one of {MODES}: {arm_kind!r}")
    w = engine.world(run.meta["scale"]) if w is None else w
    declared = _arm_declaration(run)
    window_kind = _MODE_WINDOW[arm_kind]
    if declared.get("window", window_kind) != window_kind:
        raise ValueError(f"the arm's window is {declared.get('window')!r}, mode {arm_kind!r} wants {window_kind!r}")
    floor = max(_MODE_FLOOR[arm_kind], float(declared.get("floor", 0.0)))
    log = _arm_log(run)
    test = np.unique(np.asarray(declared["test_options"], dtype=np.int64)) if "test_options" in declared \
        else np.unique(log["option"].to_numpy(dtype=np.int64))
    opt = w.options
    ids = opt["option_id"].astype(str).to_numpy()
    test_id = set(ids[test])
    products = pd.Index(w.products["product_id"].astype(str))
    skus = products.to_numpy()[np.isin(np.asarray(w.sku_option, dtype=np.int64), test)]
    result = {}

    # The same goods
    po = [x.table("purchase_order", ORDER) for x in (run, lumoda_run)]
    rpt = [x[x["type"].astype(str) == REPEAT] for x in po]
    result["rpt_identical"] = _tables_equal(*rpt, ["option_id", "product_id", "order_date", "actual_delivery",
                                                   "units"])
    sv = [x.table("shipment", SHIPMENT, products=skus) for x in (run, lumoda_run)]
    initial = [x[x["type"].astype(str) == INITIAL_ALLOCATION] for x in sv]
    result["initial_allocation_identical"] = _tables_equal(*initial, SHIPMENT)
    supply = []
    for x, s in zip((run, lumoda_run), po):
        s = s[s["option_id"].astype(str).isin(test_id) & s["type"].astype(str).isin([INITIAL, REPEAT])
              & s["actual_delivery"].notna()]
        qc = x.table("quality_control", ["order_id", "defective"])
        qc = qc[qc["order_id"].astype(str).isin(set(s["order_id"].astype(str)))]
        bad = qc.merge(s[["order_id", "option_id"]].drop_duplicates("order_id").astype(str), on="order_id")
        supply.append((s.groupby(s["option_id"].astype(str))["units"].sum().sort_index().to_dict(),
                       bad.groupby("option_id")["defective"].sum().sort_index().to_dict()))
    result["supply_identical"] = supply[0] == supply[1]

    # The arm's log
    log = log.sort_values(["option", "day"], kind="stable")
    rate = log["rate"].to_numpy(dtype=float)
    o = log["option"].to_numpy(dtype=np.int64)
    day = log["day"].to_numpy(dtype=np.int64)
    ladder_k = bool(np.all(np.abs(rate[:, None] - _K[None, :]).min(axis=1) < _MARGIN)) if len(rate) else True
    same = o[1:] == o[:-1]
    no_shallowing_k = bool(np.all(rate[1:][same] >= rate[:-1][same] - _MARGIN))
    win = np.full(len(opt), np.iinfo(np.int64).max)
    win[test] = source.decision_window(opt, test, window_kind)
    window_k = bool(np.all(day >= win[o]))
    markdown = opt["markdown_day"].to_numpy(dtype=np.int64)
    exit_ = opt["exit_day"].to_numpy(dtype=np.int64)
    fl = (day >= markdown[o]) & (day < exit_[o])
    floor_k = bool(np.all(rate[fl] >= floor - _MARGIN)) if floor > 0 else True

    # The applied price: the test options' mainline and online lane
    f = run.table("price", PRICE)
    f = f[f["option_id"].astype(str).isin(test_id) & f["price_lane"].astype(str).isin([LANES[MAINLINE],
                                                                                    LANES[ONLINE]])]
    fo = pd.Index(ids).get_indexer(f["option_id"].astype(str))
    fg = _day(f["week_start"])
    fr = f["markdown_rate"].to_numpy(dtype=float)
    in_season = fg < exit_[fo]
    ladder_f = bool(np.all(np.abs(fr[:, None] - _K[None, :]).min(axis=1) < _MARGIN)) if len(fr) else True
    order = np.lexsort((fg, f["price_lane"].astype(str).to_numpy(), fo))
    a_o, a_h, a_g, a_r = fo[order], f["price_lane"].astype(str).to_numpy()[order], fg[order], fr[order]
    s_in = in_season[order]
    same = (a_o[1:] == a_o[:-1]) & (a_h[1:] == a_h[:-1]) & s_in[1:] & s_in[:-1]
    no_shallowing_f = bool(np.all(a_r[1:][same] >= a_r[:-1][same] - _MARGIN))
    window_f = bool(np.all((fr <= 0) | (fg + 6 >= win[fo])))         # the rate of the week's last day
    last_day = fg + 6
    flf = in_season & (last_day >= markdown[fo]) & (last_day < exit_[fo])
    floor_f = bool(np.all(fr[flf] >= floor - _MARGIN)) if floor > 0 else True

    result.update(ladder=ladder_k and ladder_f, no_shallowing=no_shallowing_k and no_shallowing_f,
                  window=window_k and window_f, calendar_floor=floor_k and floor_f)
    return result


# ---------------------------------------------------------------------------
# Side effects
# ---------------------------------------------------------------------------


def _sales_by_product(run, start: np.datetime64, end: np.datetime64) -> pd.DataFrame:
    """Σ revenue per product_id in the [start, end) window of `sales` (in a lazy record filtered from the
    Parquet)."""
    query = ("select cast(product_id as varchar) as product_id, sum(revenue) as revenue from {k} "
             "where date >= ? and date < ? group by 1")
    con = duckdb.connect(":memory:")
    try:
        prm = [pd.Timestamp(start), pd.Timestamp(end)]
        if isinstance(run, engine.RunRecord):
            path = str(run._path("sales")).replace("'", "''")
            return con.execute(query.format(k=f"read_parquet('{path}')"), prm).df()
        con.register("sales_t", run.tables["sales"][["date", "product_id", "revenue"]])
        return con.execute(query.format(k="sales_t"), prm).df()
    finally:
        con.close()


def _manual(run, start, end, skus=None) -> float:
    sv = run.table("shipment", ["date", "product_id", "units", "type"], products=skus)
    t = pd.to_datetime(sv["date"]).to_numpy()
    m = (sv["type"].astype(str) == MANUAL_TRANSFER).to_numpy() & (t >= start) & (t < end)
    return float(sv["units"].to_numpy(dtype=np.int64)[m].sum())


def _substitution(run, k: Scope, start, end) -> tuple[float, float]:
    """(the sales the test options took through substitution, substituted away) in the [start, end) window."""
    s = run.table("sales", ["date", "product_id", "units"], products=k.skus)
    t = pd.to_datetime(s["date"]).to_numpy()
    a = s["units"].to_numpy(dtype=np.int64)
    positive = float(a[(a > 0) & (t >= start) & (t < end)].sum())
    g = run.table("truth", ["date", "product_id", "own_sales", "substituted"], products=k.skus)
    tg = pd.to_datetime(g["date"]).to_numpy()
    mg = (tg >= start) & (tg < end)
    return (positive - float(g["own_sales"].to_numpy(dtype=np.int64)[mg].sum()),
            float(g["substituted"].to_numpy(dtype=np.int64)[mg].sum()))


def side_effects(run, lumoda_run, w, season: str) -> dict[str, float]:
    """The non-test options' revenue gap, substitution, manual transfer (module note)."""
    k = Scope(w, season)
    start = _DAY0 + np.timedelta64(int(k.launch.min()), "D")
    end = _DAY0 + np.timedelta64(int((k.exit + OUTLET_DAYS).max()), "D")
    start, end = start.astype("datetime64[ns]"), end.astype("datetime64[ns]")
    sku_line = pd.Series(w.options["line"].astype(str).to_numpy()[k.sku_option], index=k.products)
    test_sku = set(k.skus)
    revenue = []
    for x in (run, lumoda_run):
        u = _sales_by_product(x, start, end)
        u = u[~u["product_id"].isin(test_sku)]
        revenue.append(u.groupby(u["product_id"].map(sku_line))["revenue"].sum())
    gap = revenue[0].sub(revenue[1], fill_value=0.0)
    result = {"revenue_gap_non_test": float(gap.sum()), "revenue_non_test_lumoda": float(revenue[1].sum())}
    for line in ordering.sort_values(w.options["line"].astype(str), "line"):
        result[f"revenue_gap_{line.lower()}"] = float(gap.get(line, 0.0))
    (rec, away), (rec_l, away_l) = _substitution(run, k, start, end), _substitution(lumoda_run, k, start, end)
    result.update(substitute_received=rec, substitute_received_lumoda=rec_l, substitute_received_gap=rec - rec_l,
                  substituted=away, substituted_lumoda=away_l, substituted_gap=away - away_l)
    result["manual_transfer_gap"] = _manual(run, start, end) - _manual(lumoda_run, start, end)
    result["manual_transfer_gap_test"] = (_manual(run, start, end, k.skus)
                                          - _manual(lumoda_run, start, end, k.skus))
    return result
