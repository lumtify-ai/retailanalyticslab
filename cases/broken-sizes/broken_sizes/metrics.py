"""Metrics and conservation (spec §0 R1, R6, R11, R13): an arm's run compared with its path's Lumoda run.

    conservation(arm, lumoda, plan, decision)   dict[str, bool]   is the run valid (same world, same goods, plan not cut)
    measure(arm, lumoda, plan, season)          dict              the measurement (JSON-ready: int, float, str, None)

`arm` and `lumoda` are `engine.RunRecord`s (lazy, from the cache) or `engine.Run`s; `lumoda` is the same
path's Lumoda run (no injected hook), `plan` the arm's `broken_sizes.plan.Plan`. By construction the two
runs share the customer flow (the demand seed), the RPT orders and the price decisions (R6; the
`simulation` module note); the only difference is the transfer, and `conservation` checks it. Every number
goes from the report to the articles: the definitions here are complete.

This module is on the measurement side (`simulation.RUN_EXCLUDED`, `tests/test_leak.py` MEASURE): of the
hidden truth it reads only the run's `truth` table (`unmet_demand`); it touches neither the world nor its
hidden fields. Dimensions (product, store type, season dates) come from the run's own `product`, `store`,
`season` tables. The large tables (sales, stock, shipment, hidden truth) are summed in DuckDB, from the
Parquet files directly for a lazy record.

**Validation** (`ValueError`): `lumoda` is a Lumoda run (`meta["types"] == {}`); the two runs have the same
scale, number of days and path; `plan.season == season` (a test season). If the arm is a plan run,
`meta["parameters"]["season"] == season` and the hook's plan identity
(`meta["policies"]["manual_transfer"]["parameters"]["plan"]`) is `plan.identity`; if the arm is a Lumoda run
the plan must be empty (`measure(lumoda, lumoda, plan.empty(...), season)` is the baseline measured against
itself: every difference is zero).

**Scope.** Season scope = the test season's Collection SKUs, the One Size set excluded (the same filter as
`source`). Physical store = type Mall or High Street (`constants.PHYSICAL_TYPES`). Transferred scope = the
plan's options (all their SKUs). Cell = (store, SKU); pair = (store, option). Receiver cells are the plan's
(receiver, product_id)s, donor cells its (donor, product_id)s; receiver and donor pairs likewise (receiver |
donor, option_id).

**Dates.** The decision `constants.DECISION[season]` (a Monday); markdown and exit from the published
`season` table (`source.season_dates`). Windows (half-open): **full_price** [decision, markdown),
**markdown** [markdown, exit), **outlet** [exit, exit + 84) (the Markdown calendar's outlet window; returns
falling in it are there too); **total** the union of the three [decision, exit + 84). Before the decision the
two runs are identical, so the measurement starts on the decision day. **Coverage:** the run's last day is
`min(WARMUP_START + n_days − 1, WINDOW_END)` (WINDOW_END in a full run); a window ending after it and a
snapshot dated after it are not measured, the field is `None` (short test runs; a full run covers all). The
total is `None` if one of its windows is.

**Broken sizes** (R1, R11; `measures.pair_table` + `measures.summary`): four Monday stock snapshots (morning,
before sales): `decision` (the decision morning), `after_arrival` (the first Monday from decision + 7,
inclusive), `before_markdown` (the last Monday before the markdown day), `before_exit` (the last Monday up to
exit − 7, inclusive; in v4 exit − 7 itself). Physical stores, the season scope's SKUs. Scopes:
`transferred_receiver` (the plan's receiver pairs), `transferred_donor` (donor pairs), `transferred` (the
union), `all` (every pair of the season scope). For each, the arm's and Lumoda's `summary` and the difference
of the absolute counts (arm − lumoda): `broken_sizes`, `broken_pairs`, `stocked_pairs`, `missing_units`. A
pair whose stock reaches zero leaves the denominator (`measures.summary` note); so the absolute counts stand
beside the rates. A pair that sells out also leaves the broken count, so the broken-size difference is split
in three by `decomposition` (`broken_size_decomposition`): `common` arm − Lumoda on the pairs stocked in both
runs; `sold_out_in_arm` the contribution of the pairs stocked only in Lumoda (sold out in the arm; minus:
Lumoda's broken sizes drop from the count); `sold_out_in_lumoda` that of the pairs stocked only in the arm
(plus); `sold_out_in_arm_pairs`, `sold_out_in_lumoda_pairs` the pair counts. The three must add up to
`difference.broken_sizes` (else `ValueError`).

**Sell-through** (R11; sales = the `sales` table, `units` net: a return row is negative):
- *Field measure* (the arm run only; the only measure visible in the field): per receiver cell `received` =
  the plan's units to that cell; `arrival` = the earliest `arrival_date` of the plan's rows to that cell among
  the arm's decision-day `manual_transfer` shipment rows (source = donor, destination = receiver,
  product_id) (with no matching row the cell counts no sales and stays in the denominator).
  `field_to_markdown` = Σ min(the cell's gross positive sales in [arrival, markdown), received) ÷ Σ
  received; `field_to_exit` the same over [arrival, exit). Numerators `sold_to_markdown`, `sold_to_exit`;
  denominator `received_units`. The sales come from the cell's whole stock (the earlier stock below the ratio
  included); so the min caps them at the units received.
- *True effect* (only in simulation): `effect_units[window]` = the net units sold of the transferred options
  in every store and channel (physical, Outlet, Online), arm − lumoda; `effect_rate` = effect_units[total] ÷
  the units moved (Σ plan units). Every channel: the transfer's in-season gain lowers the goods left for the
  outlet at the exit, and that window is part of the effect. `effect_units_physical` the same in the physical
  stores only.
- `donor_loss_units` = Σ donor cells (arm − lumoda) net sales [decision, exit) (expected ≤ 0);
  `receiver_gain_units` the same for the receiver cells. The gap between the field measure and the effect is
  that the field does not see the donor (Q6).

**Money** (`sales.revenue` net TRY, returns included; every store and channel): `revenue[scope]` the arm's,
Lumoda's and the difference's (arm − lumoda) window totals; scopes `transferred` and `season`. Supply is the
same across the arms (R6: the same RPT, the same initial allocation), so the revenue difference is the
contribution difference (the Markdown calendar's R4: contribution = revenue − supply cost; the supply term
drops from the difference). `gross_profit_difference[scope]` = revenue difference[total] − Σ (cost price ×
net units difference) [decision, exit + 84). `cost[package]` (`constants.COST_PACKAGES`: low, medium, high) =
picking × units moved + carriage × routes + wear × Σ (cost price × units) over the plan's rows; a route = a
distinct (donor, receiver) store pair over all options (`plan.routes`, R19; one carriage even if the pair
carries many options). `net[package]` = revenue difference (season, total) − cost[package].

**Stock** (scopes `transferred`, `season`; arm, Lumoda, difference; the Markdown calendar's `option_table`
definitions): `left_at_exit` the store stock (`stock`, every store in the snapshot) and DC stock (`dc_stock`)
in the exit − 7 snapshot: `store_units`, `dc_units`, `units`, `list_value` (× list price), `cost_value` (× cost
price); goods in transit do not enter. `to_outlet` the `shipment` rows of type `outlet_transfer` [decision,
exit + 84): `units`, `list_value`, `cost_value`. `dead_stock` the DC stock on exit + 120 (the same day in both
runs; the DC snapshot is daily): `units`, `cost_value`. `None` if the run does not cover that day. The one
departure from the Markdown calendar is this coverage rule: there the day was min(exit + 120, the run's last
DC snapshot); a short run's last snapshot does not count as dead stock, and the two runs are not measured on
different days.

**Side effects** [decision, exit + 84), arm − lumoda: `replenishment_units_difference` (`shipment` type
`replenishment`; `season` scope and `all` SKUs); `manual_transfer_units_difference` Lumoda's area managers'
transfers, net of the plan's own rows: (the arm's `manual_transfer` units − the plan units actually shipped on
the decision day) − Lumoda's (`season`, `all`; the plan is in the season scope). The plan units shipped per
(source, destination, product_id) = min(plan units, the arm's decision-day `manual_transfer` units): a cut or
dropped plan row does not count as Lumoda's transfer (in a valid run the plan ships whole and the two are
equal); `unmet_demand_difference` the hidden truth's `unmet_demand`, season scope × physical stores
(`unmet_demand_lumoda` Lumoda's level); `off_test_revenue_difference` the revenue of every SKU outside the
season scope (other seasons, the Outlet line, Basic/NOS, One Size; `off_test_revenue_lumoda`);
`continuous_order_units_difference` the units of the Basic/NOS continuous supply orders (`purchase_order`
type `continuous`, order date [decision, exit + 84)).

**Plan** (from the plan itself): `moves`, `units` (moved), `routes`, `options`, `receiver_pairs`,
`receiver_stores`, `donor_pairs`, `donor_stores`; `completed_sets` = the receiver pairs whose every size (the
ratio's five) is ≥ 1 with the decision morning's stock + the units received (the state on arrival; the sales
of the days in transit are not deducted, the realised state is in the `after_arrival` snapshot);
`donors_per_receiver_median` (the median of the distinct donors per receiver pair),
`units_per_route_median` (`None` for an empty plan); `solver` `status`, `gap`, `source` from `plan.info` (if
there). Where the goods come from (`plan_source`; from the decision morning's snapshot): `from_full_set_units`
and `from_full_set_share` the units taken from donor pairs without a broken size and their share of the units
moved (share `None` for an empty plan), `full_set_donor_pairs`; `donor_cells` the donor cells touched (donor,
product_id), `emptied_cells` those whose decision-morning stock reaches zero after giving,
`full_set_donor_cells` and `full_set_emptied_cells` the same for the full-set donors; `single_unit_routes`
the routes carrying exactly one unit.

**Conservation** (R6; if not all True the run is invalid and is not measured):
- `before_identical`: `sales` (date < decision), the `stock` and `dc_stock` snapshots (date ≤ decision: a
  snapshot is taken at the start of the day, the decision day before the transfer), `shipment` (date <
  decision), the hidden truth (date < decision) row for row the same in the two runs (multiset equality; for
  two lazy records first the equality of the Parquet files in the same order: the fast path).
- `rpt_identical`: `logs["rpt"]` the same as Lumoda's for the whole run (a short schedule, or one built from
  another run, breaks it). `price_identical`: `logs["markdown"]` and the published `price` table the same for
  the whole run. `orders_identical`: the initial and RPT orders (`purchase_order`, type other than
  `continuous`) and their `quality_control` rows the same for the whole run (total supply). Compared by
  content (a multiset, without `order_id`; a quality-control row matched with the order-level fields of its
  order): `order_id` numbers the order of creation and shifts when the reactive continuous orders come in
  between. The Basic/NOS continuous supply (`type == "continuous"`) reacts to the chain's sales inside the
  engine (it is not a hook and cannot be replayed; a transfer changes the Basic/NOS sales through
  substitution): it counts as reactive like replenishment, its difference is a side effect
  (`continuous_order_units_difference`).
- `plan_not_cut`: the decision day's `manual_transfer` shipment rows (source, destination, product_id,
  units). The engine applies the plan before Lumoda's manual transfer (the `policy` note) and Lumoda's
  decision that day is the same in both runs (the world is the same up to the decision morning). So the arm's
  rows = the plan's rows (if not cut) + Lumoda's rows (possibly cut or dropped because of the stock the plan
  took; the reaction R6 allows). Condition: the multiset of the plan's rows is inside the arm's rows and every
  other (source, destination, product_id) row's units do not exceed Lumoda's same row. Any plan row cut,
  dropped or sent elsewhere breaks it (a cut plan row shows with fewer units in the arm, the next Lumoda row
  from the same source goes to zero). When Lumoda's rows are not cut the condition is the multiset equality
  "arm − Lumoda = plan".
"""

import contextlib
from collections import Counter
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads
from initial_allocation import engine
from perakende_veri.v4 import sabitler as _v4_constants

from broken_sizes import constants, measures, source
from broken_sizes.plan import Plan, routes

OUTLET_DAYS = 84
DEAD_STOCK_DAYS = 120
EXIT_SNAPSHOT_DAYS = 7
WINDOWS = ("full_price", "markdown", "outlet")
TOTAL = "total"
SNAPSHOTS = ("decision", "after_arrival", "before_markdown", "before_exit")
SCOPES = ("transferred_receiver", "transferred_donor", "transferred", "all")
ABSOLUTE = ("broken_sizes", "broken_pairs", "stocked_pairs", "missing_units")
SOLVER_FIELDS = ("status", "gap", "source")
CONSERVATION_CONDITIONS = ("before_identical", "rpt_identical", "price_identical", "orders_identical",
                           "plan_not_cut")
# The shipment and order types the measurement reads (glossary values.tsv)
MANUAL_TRANSFER, OUTLET_TRANSFER, REPLENISHMENT = "manual_transfer", "outlet_transfer", "replenishment"
_CONTINUOUS = "continuous"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ts(d: date) -> pd.Timestamp:
    return pd.Timestamp(d)


def _iso(d: date | None) -> str | None:
    return None if d is None else d.isoformat()


def _number(x):
    """A JSON-ready number: integer types int, the others float; NaN/None → None."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    return None if not np.isfinite(x) else x


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, str) or x is None:
        return x
    return _number(x)


def _difference(a, b):
    """arm − lumoda in nested dicts (None if either is None)."""
    if isinstance(a, dict):
        return {k: _difference(a[k], b[k]) for k in a}
    return None if a is None or b is None else a - b


def _monday_on_or_before(d: date) -> date:
    """d or the last Monday before it."""
    return d - timedelta(days=d.weekday())


def _monday_on_or_after(d: date) -> date:
    """d or the first Monday after it."""
    return d + timedelta(days=(7 - d.weekday()) % 7)


def _last_day(r) -> date:
    """The last day in the run's published tables: min(WARMUP_START + n_days − 1, WINDOW_END)."""
    n = r.meta.get("n_days")
    if n is None:
        return _v4_constants.BITIS
    return min(_v4_constants.BITIS, _v4_constants.ISINMA_BASLANGIC + timedelta(days=int(n) - 1))


def _text(df: pd.DataFrame) -> pd.DataFrame:
    """Categorical columns to `string` (the two runs registered in DuckDB get the same types; missing values NULL)."""
    cat = [c for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)]
    return df.astype({c: "string" for c in cat}) if cat else df


class _Sql:
    """The two runs' tables as DuckDB views: `t("arm", "sales")` gives the view's name (built on first use; a
    Parquet file for a lazy record, a DataFrame for a run in memory). Small frames through `register`."""

    def __init__(self, **runs):
        self.con = duckdb.connect(":memory:")
        self.runs = runs
        self._have: set[str] = set()

    def t(self, name: str, table: str) -> str:
        v = f"{name}_{table}"
        if v not in self._have:
            r = self.runs[name]
            if isinstance(r, engine.RunRecord):
                path = str(r._path(table)).replace("'", "''")
                self.con.execute(f"create view {v} as select * from read_parquet('{path}')")
            else:
                self.con.register(v, _text(r.truth if table == engine.TRUTH else r.tables[table]))
            self._have.add(v)
        return v

    def register(self, name: str, df: pd.DataFrame) -> None:
        self.con.register(name, df)

    def df(self, sql: str, *prm) -> pd.DataFrame:
        return self.con.execute(sql, list(prm)).df()

    def value(self, sql: str, *prm):
        return self.con.execute(sql, list(prm)).fetchall()[0][0]

    def close(self) -> None:
        self.con.close()


@contextlib.contextmanager
def _sql(**runs):
    s = _Sql(**runs)
    try:
        yield s
    finally:
        s.close()


def _same_order(s: _Sql, table: str, op: str | None, t: pd.Timestamp | None) -> bool:
    """The fast path: are the two lazy records' Parquet files (filtered by `date op t`) identical in the same
    order, with the same schema (Arrow `Table.equals`)? Only True is final; False falls through to the multiset
    comparison (`_identical`)."""
    arm, lum = s.runs["arm"], s.runs["lum"]
    if not (isinstance(arm, engine.RunRecord) and isinstance(lum, engine.RunRecord)):
        return False
    flt = None
    if op is not None:
        bound = pa.scalar(t, pa.timestamp("ns"))
        flt = pc.field("date") < bound if op == "<" else pc.field("date") <= bound
    a = pads.dataset(str(arm._path(table))).to_table(filter=flt)
    b = pads.dataset(str(lum._path(table))).to_table(filter=flt)
    return a.num_rows == b.num_rows and a.equals(b)


def _identical(s: _Sql, table: str, op: str | None = None, t: pd.Timestamp | None = None) -> bool:
    """Is `table` row for row the same in the two runs (arm, lum) (only the `date op t` rows if `op` is given):
    multiset equality (equal counts and arm − lum empty, `except all`). For lazy records the same-order
    equality is tried first."""
    if op not in (None, "<", "<="):
        raise ValueError(f"op must be '<' or '<=': {op!r}")
    if _same_order(s, table, op, t):
        return True
    a, b = s.t("arm", table), s.t("lum", table)
    w, prm = (f"where date {op} ?", [t]) if op else ("", [])
    na = s.value(f"select count(*) from {a} {w}", *prm)
    nb = s.value(f"select count(*) from {b} {w}", *prm)
    if na != nb:
        return False
    diff = s.value(f"select count(*) from (select * from {a} {w} except all select * from {b} {w})", *prm, *prm)
    return diff == 0


def _log_equal(a: pd.DataFrame | None, b: pd.DataFrame | None) -> bool:
    if a is None or b is None:
        return False
    return list(a.columns) == list(b.columns) and a.reset_index(drop=True).equals(b.reset_index(drop=True))


# ---------------------------------------------------------------------------
# Validation and scope
# ---------------------------------------------------------------------------


def _is_lumoda(r) -> bool:
    return r.meta.get("types") == {}


def _validate(arm, lumoda, plan: Plan, season: str) -> None:
    if season not in constants.TEST_SEASONS:
        raise ValueError(f"not a test season: {season!r} (valid: {constants.TEST_SEASONS})")
    if plan.season != season:
        raise ValueError(f"the plan's season is {plan.season!r}, the measured season {season!r}")
    if not _is_lumoda(lumoda):
        raise ValueError(f"the baseline must be a Lumoda run (no injected hook): "
                         f"{sorted(lumoda.meta.get('types') or {})}")
    for field in ("scale", "n_days"):
        if arm.meta.get(field) != lumoda.meta.get(field):
            raise ValueError(f"the runs' {field} differ: {arm.meta.get(field)!r} ↔ {lumoda.meta.get(field)!r}")
    path = [int((r.meta.get("parameters") or {}).get("path", 0)) for r in (arm, lumoda)]
    if path[0] != path[1]:
        raise ValueError(f"the runs are from different paths: arm {path[0]}, lumoda {path[1]}")
    if _is_lumoda(arm):
        if len(plan.moves):
            raise ValueError("the arm is a Lumoda run: the plan must be empty (plan.empty)")
        return
    par = arm.meta.get("parameters") or {}
    if par.get("season") != season:
        raise ValueError(f"the arm run's season is {par.get('season')!r}, the measured season {season!r}")
    identity = (((arm.meta.get("policies") or {}).get(MANUAL_TRANSFER) or {})
                .get("parameters") or {}).get("plan")
    if identity != plan.identity:
        raise ValueError(f"the arm run's plan identity is {str(identity)[:12]}…, the given plan's "
                         f"{plan.identity[:12]}…")


class _Scope:
    """The season scope, the dates and the dimensions (from the run's own `product`, `store`, `season` tables)."""

    def __init__(self, r, season: str):
        product = r.table("product", ["product_id", "option_id", "line", "season_code", "size_set", "size_order",
                                      "list_price", "cost_price"])
        product = product.astype({"product_id": str, "option_id": str, "line": str, "season_code": str,
                                  "size_set": str})
        self.product = product.set_index("product_id")
        k = product[(product["season_code"] == season) & (product["line"] == constants.LINE)
                    & (product["size_set"] != constants.STANDARD_SIZE_SET)]
        self.sku = pd.DataFrame({"product_id": k["product_id"].to_numpy(dtype=object),
                                 "option_id": k["option_id"].to_numpy(dtype=object),
                                 "size_order": k["size_order"].to_numpy(dtype=np.int64),
                                 "list_price": k["list_price"].to_numpy(dtype=float),
                                 "cost_price": k["cost_price"].to_numpy(dtype=float)})
        st = r.table("store", ["store_id", "type"]).astype({"store_id": str, "type": str})
        self.stores = pd.DataFrame({"store_id": st["store_id"].to_numpy(dtype=object),
                                    "type": st["type"].to_numpy(dtype=object)})
        self.physical = set(st.loc[st["type"].isin(constants.PHYSICAL_TYPES), "store_id"])
        con = duckdb.connect(":memory:")
        try:
            con.register("season", r.table("season"))
            self.markdown, self.exit = source.season_dates(con, season)
        finally:
            con.close()
        self.season = season
        self.decision = constants.DECISION[season]
        self.outlet_end = self.exit + timedelta(days=OUTLET_DAYS)
        self.last = _last_day(r)
        dead = self.exit + timedelta(days=DEAD_STOCK_DAYS)
        self.dead_day = dead if self.covers_day(dead) else None           # one day in both runs (module note "Stock")
        self.snapshot = {"decision": self.decision,
                         "after_arrival": _monday_on_or_after(self.decision + timedelta(days=7)),
                         "before_markdown": _monday_on_or_before(self.markdown - timedelta(days=1)),
                         "before_exit": _monday_on_or_before(self.exit - timedelta(days=EXIT_SNAPSHOT_DAYS))}
        self.window = {"full_price": (self.decision, self.markdown), "markdown": (self.markdown, self.exit),
                       "outlet": (self.exit, self.outlet_end)}

    def covers_day(self, d: date) -> bool:
        """Is day `d` in the run (a snapshot)?"""
        return d <= self.last

    def covers(self, end: date) -> bool:
        """Is the window [·, end) whole in the run?"""
        return end - timedelta(days=1) <= self.last

    def dates(self) -> dict:
        return {"decision": _iso(self.decision), "markdown": _iso(self.markdown), "exit": _iso(self.exit),
                "outlet_end": _iso(self.outlet_end), "last_day": _iso(self.last)}


def _windowed(values: dict, k: _Scope) -> dict:
    """{window: value} + total; a window not covered None."""
    d = {p: (values.get(p, 0) if k.covers(k.window[p][1]) else None) for p in WINDOWS}
    d[TOTAL] = None if any(v is None for v in d.values()) else sum(d.values())
    return d


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def _decision_day_manual(s: _Sql, name: str, decision: date) -> pd.DataFrame:
    """The decision day's `manual_transfer` shipment rows [source, destination, product_id, units, arrival_date]."""
    return s.df(f"""
        select cast(source as varchar) as source, cast(destination as varchar) as destination,
               cast(product_id as varchar) as product_id, cast(units as bigint) as units, arrival_date
        from {s.t(name, "shipment")} where date = ? and cast(type as varchar) = '{MANUAL_TRANSFER}'""",
                _ts(decision))


def _rows(df: pd.DataFrame, src="source", dst="destination") -> Counter:
    return Counter(zip(df[src].astype(str), df[dst].astype(str), df["product_id"].astype(str),
                       df["units"].astype(np.int64).tolist(), strict=True))


def _plan_not_cut(arm_rows: pd.DataFrame, lum_rows: pd.DataFrame, plan: Plan) -> bool:
    """Module note (`plan_not_cut`): plan ⊆ arm and (arm − plan) does not exceed Lumoda at any (source,
    destination, product_id)."""
    A, L = _rows(arm_rows), _rows(lum_rows)
    P = _rows(plan.moves, src="donor", dst="receiver")
    if any(A[x] < n for x, n in P.items()):
        return False
    rest, lum = Counter(), Counter()
    for (a, b, u, n_units), n in (A - P).items():
        rest[(a, b, u)] += n_units * n
    for (a, b, u, n_units), n in L.items():
        lum[(a, b, u)] += n_units * n
    return all(n <= lum[x] for x, n in rest.items())


def _orders(s: _Sql, name: str) -> str:
    """The rows of the initial and RPT orders, without `order_id` (an SQL subquery)."""
    return (f"(select * exclude (order_id) from {s.t(name, 'purchase_order')} "
            f"where cast(type as varchar) <> '{_CONTINUOUS}')")


def _quality(s: _Sql, name: str) -> str:
    """The quality-control rows of the initial and RPT orders, with their order's order-level fields (without
    `order_id`, `product_id` and `units`; an SQL subquery)."""
    return f"""(select * exclude (order_id) from {s.t(name, 'quality_control')}
                join (select distinct * exclude (product_id, units) from {s.t(name, 'purchase_order')}
                      where cast(type as varchar) <> '{_CONTINUOUS}') using (order_id))"""


def _multiset_equal(s: _Sql, a: str, b: str) -> bool:
    if s.value(f"select count(*) from {a}") != s.value(f"select count(*) from {b}"):
        return False
    return s.value(f"select count(*) from (select * from {a} except all select * from {b})") == 0


def _supply_identical(s: _Sql) -> bool:
    """`orders_identical` (module note "Conservation"): the initial and RPT orders and their quality controls the
    same by content."""
    return (_multiset_equal(s, _orders(s, "arm"), _orders(s, "lum"))
            and _multiset_equal(s, _quality(s, "arm"), _quality(s, "lum")))


def conservation(arm, lumoda, plan: Plan, decision: date) -> dict[str, bool]:
    """The run's validity conditions (module note "Conservation"); `decision` must be the plan's season's
    decision day."""
    if decision != constants.DECISION.get(plan.season):
        raise ValueError(f"{decision} is not the decision day of the plan's season ({plan.season})")
    _validate(arm, lumoda, plan, plan.season)
    t = _ts(decision)
    with _sql(arm=arm, lum=lumoda) as s:
        before = (_identical(s, "sales", "<", t) and _identical(s, "stock", "<=", t)
                  and _identical(s, "dc_stock", "<=", t) and _identical(s, "shipment", "<", t)
                  and _identical(s, engine.TRUTH, "<", t))
        price = _log_equal(arm.logs.get("markdown"), lumoda.logs.get("markdown")) and _identical(s, "price")
        orders = _supply_identical(s)
        not_cut = _plan_not_cut(_decision_day_manual(s, "arm", decision),
                                _decision_day_manual(s, "lum", decision), plan)
    rpt = _log_equal(arm.logs.get("rpt"), lumoda.logs.get("rpt"))
    return dict(zip(CONSERVATION_CONDITIONS, map(bool, (before, rpt, price, orders, not_cut)), strict=True))


# ---------------------------------------------------------------------------
# Measurement parts (totals per run)
# ---------------------------------------------------------------------------


def _option_sales(s: _Sql, name: str, k: _Scope) -> pd.DataFrame:
    """The season scope's sales [decision, exit + 84): option × window × store type → units, revenue, cost × units."""
    return s.df(f"""
        select s.option_id,
               case when t.date < ? then 'full_price' when t.date < ? then 'markdown' else 'outlet' end as "window",
               coalesce(m.type, '?') as type,
               sum(t.units)::bigint as units, sum(t.revenue) as revenue, sum(t.units * s.cost_price) as cost_value
        from {s.t(name, "sales")} t
        join sku s on cast(t.product_id as varchar) = s.product_id
        left join st m on cast(t.store_id as varchar) = m.store_id
        where t.date >= ? and t.date < ?
        group by 1, 2, 3""", _ts(k.markdown), _ts(k.exit), _ts(k.decision), _ts(k.outlet_end))


def _total_revenue(s: _Sql, name: str, k: _Scope) -> float:
    """The revenue of every SKU [decision, exit + 84)."""
    return float(s.value(f"select coalesce(sum(revenue), 0) from {s.t(name, 'sales')} where date >= ? and date < ?",
                         _ts(k.decision), _ts(k.outlet_end)))


def _cell_sales(s: _Sql, name: str, k: _Scope, cells: pd.DataFrame) -> pd.DataFrame:
    """For the `cells` [store_id, product_id, arrival] rows: `net` the net units [decision, exit);
    `pos_to_markdown`, `pos_to_exit` the gross positive units from the arrival to [markdown | exit). A cell
    without sales 0."""
    s.register("cell", cells)
    t = s.df(f"""
        select h.store_id, h.product_id,
               sum(case when t.date < ? then t.units else 0 end)::bigint as net,
               sum(case when t.units > 0 and h.arrival is not null and t.date >= h.arrival and t.date < ?
                        then t.units else 0 end)::bigint as pos_to_markdown,
               sum(case when t.units > 0 and h.arrival is not null and t.date >= h.arrival and t.date < ?
                        then t.units else 0 end)::bigint as pos_to_exit
        from cell h join {s.t(name, "sales")} t
          on cast(t.store_id as varchar) = h.store_id and cast(t.product_id as varchar) = h.product_id
        where t.date >= ? and t.date < ?
        group by 1, 2""", _ts(k.exit), _ts(k.markdown), _ts(k.exit), _ts(k.decision), _ts(k.exit))
    out = cells[["store_id", "product_id"]].merge(t, on=["store_id", "product_id"], how="left")
    return out.fillna({"net": 0, "pos_to_markdown": 0, "pos_to_exit": 0}).astype(
        {"net": np.int64, "pos_to_markdown": np.int64, "pos_to_exit": np.int64})


def _snapshots(s: _Sql, name: str, days: list[date]) -> pd.DataFrame:
    """The season scope's `stock` rows on the given Mondays [date, store_id, product_id, units]."""
    if not days:
        return pd.DataFrame({"date": [], "store_id": [], "product_id": [], "units": []})
    marks = ", ".join("?" for _ in days)
    df = s.df(f"""
        select t.date, cast(t.store_id as varchar) as store_id, cast(t.product_id as varchar) as product_id,
               cast(t.units as bigint) as units
        from {s.t(name, "stock")} t join sku s on cast(t.product_id as varchar) = s.product_id
        where t.date in ({marks})""", *[_ts(d) for d in days])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def _dc(s: _Sql, name: str, days: list[date]) -> pd.DataFrame:
    """The season scope's `dc_stock` rows on the given days [date, product_id, units]."""
    if not days:
        return pd.DataFrame({"date": [], "product_id": [], "units": []})
    marks = ", ".join("?" for _ in days)
    df = s.df(f"""
        select t.date, cast(t.product_id as varchar) as product_id, cast(t.units as bigint) as units
        from {s.t(name, "dc_stock")} t join sku s on cast(t.product_id as varchar) = s.product_id
        where t.date in ({marks})""", *[_ts(d) for d in days])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def _shipments_by_type(s: _Sql, name: str, k: _Scope) -> pd.DataFrame:
    """Shipments [decision, exit + 84): type × in_scope (a season-scope SKU?) × option → units, list and cost
    value."""
    return s.df(f"""
        select cast(t.type as varchar) as type, s.product_id is not null as in_scope, s.option_id,
               sum(t.units)::bigint as units, sum(t.units * coalesce(s.list_price, 0)) as list_value,
               sum(t.units * coalesce(s.cost_price, 0)) as cost_value
        from {s.t(name, "shipment")} t left join sku s on cast(t.product_id as varchar) = s.product_id
        where t.date >= ? and t.date < ?
        group by 1, 2, 3""", _ts(k.decision), _ts(k.outlet_end))


def _continuous_units(s: _Sql, name: str, k: _Scope) -> int:
    """The units of the Basic/NOS continuous supply orders, order date [decision, exit + 84)."""
    return int(s.value(f"""
        select coalesce(sum(units), 0)::bigint from {s.t(name, "purchase_order")}
        where cast(type as varchar) = '{_CONTINUOUS}' and order_date >= ? and order_date < ?""",
                       _ts(k.decision), _ts(k.outlet_end)))


def _unmet_demand(s: _Sql, name: str, k: _Scope) -> int:
    """The hidden truth's unmet demand: season scope × physical stores, [decision, exit + 84)."""
    return int(s.value(f"""
        select coalesce(sum(g.unmet_demand), 0)::bigint
        from {s.t(name, engine.TRUTH)} g
        join sku s on cast(g.product_id as varchar) = s.product_id
        join st m on cast(g.store_id as varchar) = m.store_id
        where m.physical and g.date >= ? and g.date < ?""", _ts(k.decision), _ts(k.outlet_end)))


class _Totals:
    """A run's measurement totals (the same queries for the arm and Lumoda)."""

    def __init__(self, s: _Sql, name: str, k: _Scope, cells: pd.DataFrame):
        self.sales = _option_sales(s, name, k)
        self.total_revenue = _total_revenue(s, name, k) if k.covers(k.outlet_end) else None
        self.cells = _cell_sales(s, name, k, cells)
        days = [d for d in (*k.snapshot.values(),) if k.covers_day(d)]
        self.snap = _snapshots(s, name, sorted(set(days)))
        self.dc = _dc(s, name, sorted({d for d in (k.snapshot["before_exit"], k.dead_day) if d is not None
                                      and k.covers_day(d)}))
        self.shipments = _shipments_by_type(s, name, k)
        self.unmet_demand = _unmet_demand(s, name, k)
        self.continuous = _continuous_units(s, name, k)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _pairs(h: pd.DataFrame, role: str) -> set[tuple[str, str]]:
    return set(zip(h[role].astype(str), h["option_id"].astype(str), strict=True))


def _snapshot_pairs(k: _Scope, snap: pd.DataFrame, day: date) -> pd.DataFrame:
    """The stocked pairs of the `day` snapshot in the physical stores (`measures.pair_table`)."""
    f = snap[(snap["date"] == day) & snap["store_id"].isin(k.physical)]
    f = f.merge(k.sku[["product_id", "option_id", "size_order"]], on="product_id")
    return measures.pair_table(pd.DataFrame({"store_id": f["store_id"], "option_id": f["option_id"],
                                             "size_order": f["size_order"].astype(np.int64),
                                             "stock": f["units"].astype(np.int64)}))


def broken_size_decomposition(arm_pair: pd.DataFrame, lum_pair: pd.DataFrame) -> dict:
    """The three-way split of the broken-size difference (arm − Lumoda) (module note "Broken sizes"); the
    inputs are `measures.pair_table` outputs over the same scope. `ValueError` if the three do not add up to
    the difference."""
    a = ["store_id", "option_id", "broken_sizes"]
    m = lum_pair[a].merge(arm_pair[a], on=a[:2], how="outer", suffixes=("_lum", "_arm"), indicator=True)
    both, only_lum, only_arm = (m[m["_merge"] == x] for x in ("both", "left_only", "right_only"))
    out = {"common": int((both["broken_sizes_arm"] - both["broken_sizes_lum"]).sum()),
           "sold_out_in_arm": -int(only_lum["broken_sizes_lum"].sum()),
           "sold_out_in_lumoda": int(only_arm["broken_sizes_arm"].sum()),
           "sold_out_in_arm_pairs": len(only_lum), "sold_out_in_lumoda_pairs": len(only_arm)}
    diff = int(arm_pair["broken_sizes"].sum()) - int(lum_pair["broken_sizes"].sum())
    if out["common"] + out["sold_out_in_arm"] + out["sold_out_in_lumoda"] != diff:
        raise ValueError(f"the broken-size decomposition does not add up to the difference: {out}, "
                         f"difference {diff}")
    return out


def _broken_sizes(k: _Scope, at: _Totals, lt: _Totals, h: pd.DataFrame) -> dict:
    receiver, donor = _pairs(h, "receiver"), _pairs(h, "donor")
    scope_pairs = {"transferred_receiver": receiver, "transferred_donor": donor,
                   "transferred": receiver | donor, "all": None}

    def scope_tables(snap: pd.DataFrame, day: date) -> dict:
        pair = _snapshot_pairs(k, snap, day)
        key = pd.Series(list(zip(pair["store_id"].astype(str), pair["option_id"].astype(str), strict=True)),
                        dtype=object)
        return {name: pair if pairs is None else pair[key.isin(pairs).to_numpy()]
                for name, pairs in scope_pairs.items()}

    section = {}
    for name, day in k.snapshot.items():
        if not k.covers_day(day):
            section[name] = {"date": _iso(day), "scopes": None}
            continue
        ta, tl = scope_tables(at.snap, day), scope_tables(lt.snap, day)
        sa = {a: measures.summary(c) for a, c in ta.items()}
        sl = {a: measures.summary(c) for a, c in tl.items()}
        section[name] = {"date": _iso(day), "scopes": {
            sc: {"arm": sa[sc], "lumoda": sl[sc], "difference": {m: sa[sc][m] - sl[sc][m] for m in ABSOLUTE},
                 "decomposition": broken_size_decomposition(ta[sc], tl[sc])}
            for sc in SCOPES}}
    return section


def _arrivals(h: pd.DataFrame, arm_manual: pd.DataFrame) -> pd.DataFrame:
    """Receiver cells [store_id, product_id, received, arrival]: the earliest arrival of the plan's rows among
    the arm's decision-day manual-transfer rows (module note)."""
    e = arm_manual.rename(columns={"source": "donor", "destination": "receiver"})[
        ["donor", "receiver", "product_id", "arrival_date"]]
    m = h[["donor", "receiver", "product_id", "units"]].astype(
        {"donor": str, "receiver": str, "product_id": str}).merge(
        e.groupby(["donor", "receiver", "product_id"], as_index=False)["arrival_date"].min(),
        on=["donor", "receiver", "product_id"], how="left")
    g = m.groupby(["receiver", "product_id"], as_index=False).agg(received=("units", "sum"),
                                                                 arrival=("arrival_date", "min"))
    return pd.DataFrame({"store_id": g["receiver"].astype(object), "product_id": g["product_id"].astype(object),
                         "received": g["received"].astype(np.int64), "arrival": pd.to_datetime(g["arrival"])})


def _cell_net(t: pd.DataFrame, cells: pd.DataFrame) -> int:
    m = t.merge(cells[["store_id", "product_id"]].drop_duplicates(), on=["store_id", "product_id"])
    return int(m["net"].sum())


def _sell_through(k: _Scope, at: _Totals, lt: _Totals, h: pd.DataFrame, receiver_h: pd.DataFrame,
                  donor_h: pd.DataFrame) -> dict:
    moved = int(h["units"].sum())
    r = receiver_h.merge(at.cells, on=["store_id", "product_id"], how="left")
    received = int(r["received"].sum())
    to_md = int(np.minimum(r["pos_to_markdown"], r["received"]).sum())
    to_exit = int(np.minimum(r["pos_to_exit"], r["received"]).sum())
    opt = set(h["option_id"].astype(str))

    def effect(physical: bool) -> dict:
        def total(t):
            x = t.sales[t.sales["option_id"].isin(opt)]
            if physical:
                x = x[x["type"].isin(constants.PHYSICAL_TYPES)]
            return {p: int(x.loc[x["window"] == p, "units"].sum()) for p in WINDOWS}
        a, b = total(at), total(lt)
        return _windowed({p: a[p] - b[p] for p in WINDOWS}, k)

    e = effect(False)
    in_season = k.covers(k.exit)
    return {
        "received_units": received, "sold_to_markdown": to_md if k.covers(k.markdown) else None,
        "sold_to_exit": to_exit if k.covers(k.exit) else None,
        "field_to_markdown": to_md / received if received and k.covers(k.markdown) else None,
        "field_to_exit": to_exit / received if received and k.covers(k.exit) else None,
        "effect_units": e, "effect_units_physical": effect(True),
        "effect_rate": e[TOTAL] / moved if moved and e[TOTAL] is not None else None,
        "donor_loss_units": (_cell_net(at.cells, donor_h) - _cell_net(lt.cells, donor_h)) if in_season else None,
        "receiver_gain_units": ((_cell_net(at.cells, receiver_h) - _cell_net(lt.cells, receiver_h))
                                if in_season else None),
    }


def _revenue(t: _Totals, opt: set | None) -> tuple[dict, float]:
    x = t.sales if opt is None else t.sales[t.sales["option_id"].isin(opt)]
    return ({p: float(x.loc[x["window"] == p, "revenue"].sum()) for p in WINDOWS},
            float(x["revenue"].sum() - x["cost_value"].sum()))


def _money(k: _Scope, at: _Totals, lt: _Totals, h: pd.DataFrame) -> dict:
    scopes = {"transferred": set(h["option_id"].astype(str)), "season": None}
    revenue, gross = {}, {}
    for name, opt in scopes.items():
        (ra, ga), (rl, gl) = _revenue(at, opt), _revenue(lt, opt)
        a, b = _windowed(ra, k), _windowed(rl, k)
        revenue[name] = {"arm": a, "lumoda": b, "difference": _difference(a, b)}
        gross[name] = ga - gl if k.covers(k.outlet_end) else None
    units = h["units"].to_numpy(dtype=np.int64)
    cost_value = (float((k.product.loc[h["product_id"].astype(str), "cost_price"].to_numpy(dtype=float)
                         * units).sum()) if len(h) else 0.0)
    n_routes = len(routes(h))
    cost, net = {}, {}
    diff = revenue["season"]["difference"][TOTAL]
    for name, p in constants.COST_PACKAGES.items():
        c = {"picking": p.picking_unit_try * int(units.sum()), "carriage": p.carriage_route_try * n_routes,
             "wear": p.wear_rate * cost_value}
        c["total"] = c["picking"] + c["carriage"] + c["wear"]
        cost[name] = c
        net[name] = None if diff is None else diff - c["total"]
    return {"revenue": revenue, "gross_profit_difference": gross, "moved_cost_value": cost_value, "cost": cost,
            "net": net}


def _stock(k: _Scope, at: _Totals, lt: _Totals, h: pd.DataFrame) -> dict:
    price = k.sku.set_index("product_id")[["option_id", "list_price", "cost_price"]]
    scopes = {"transferred": set(h["option_id"].astype(str)), "season": None}
    snap_day = k.snapshot["before_exit"]

    def valued(df: pd.DataFrame, opt) -> pd.DataFrame:
        x = df.join(price, on="product_id")
        return x if opt is None else x[x["option_id"].isin(opt)]

    def left_at_exit(t: _Totals, opt) -> dict | None:
        if not k.covers_day(snap_day):
            return None
        m = valued(t.snap[t.snap["date"] == snap_day], opt)
        d = valued(t.dc[t.dc["date"] == snap_day], opt)
        mu, du = int(m["units"].sum()), int(d["units"].sum())
        return {"store_units": mu, "dc_units": du, "units": mu + du,
                "list_value": float((m["units"] * m["list_price"]).sum() + (d["units"] * d["list_price"]).sum()),
                "cost_value": float((m["units"] * m["cost_price"]).sum() + (d["units"] * d["cost_price"]).sum())}

    def to_outlet(t: _Totals, opt) -> dict | None:
        if not k.covers(k.outlet_end):
            return None
        x = t.shipments[(t.shipments["type"] == OUTLET_TRANSFER) & t.shipments["in_scope"]]
        x = x if opt is None else x[x["option_id"].isin(opt)]
        return {"units": int(x["units"].sum()), "list_value": float(x["list_value"].sum()),
                "cost_value": float(x["cost_value"].sum())}

    def dead(t: _Totals, opt) -> dict | None:
        if k.dead_day is None:
            return None
        d = valued(t.dc[t.dc["date"] == k.dead_day], opt)
        return {"units": int(d["units"].sum()), "cost_value": float((d["units"] * d["cost_price"]).sum())}

    def three(f, opt):
        a, b = f(at, opt), f(lt, opt)
        if a is None or b is None:
            return None
        return {"arm": a, "lumoda": b, "difference": _difference(a, b)}

    section = {name: {"left_at_exit": three(left_at_exit, opt), "to_outlet": three(to_outlet, opt),
                      "dead_stock": three(dead, opt)}
               for name, opt in scopes.items()}
    section["dates"] = {"exit_snapshot": _iso(snap_day) if k.covers_day(snap_day) else None,
                        "dead_stock": _iso(k.dead_day)}
    return section


def _plan_units_shipped(h: pd.DataFrame, arm_manual: pd.DataFrame) -> int:
    """The plan's units actually shipped on the decision day: per (donor, receiver, product_id) min(plan units,
    the arm's decision-day `manual_transfer` units) (module note "Side effects")."""
    key = ["source", "destination", "product_id"]
    p = (h.rename(columns={"donor": "source", "receiver": "destination"})[key + ["units"]]
         .groupby(key, as_index=False)["units"].sum())
    e = arm_manual[key + ["units"]].groupby(key, as_index=False)["units"].sum().rename(columns={"units": "shipped"})
    m = p.merge(e, on=key, how="left").fillna({"shipped": 0})
    return int(np.minimum(m["units"].to_numpy(dtype=np.int64), m["shipped"].to_numpy(dtype=np.int64)).sum())


def _side_effects(k: _Scope, at: _Totals, lt: _Totals, h: pd.DataFrame, arm_manual: pd.DataFrame) -> dict:
    whole = k.covers(k.outlet_end)
    plan_units = _plan_units_shipped(h, arm_manual)

    def shipped(t: _Totals, type_: str, in_scope: bool) -> int:
        x = t.shipments[t.shipments["type"] == type_]
        return int((x[x["in_scope"]] if in_scope else x)["units"].sum())

    def both(type_: str, plan_less: int) -> dict:
        if not whole:
            return {"season": None, "all": None}
        return {"season": shipped(at, type_, True) - plan_less - shipped(lt, type_, True),
                "all": shipped(at, type_, False) - plan_less - shipped(lt, type_, False)}

    season_rev = float(at.sales["revenue"].sum()), float(lt.sales["revenue"].sum())
    off_test = None if not whole else ((at.total_revenue - season_rev[0]), (lt.total_revenue - season_rev[1]))
    return {
        "replenishment_units_difference": both(REPLENISHMENT, 0),
        "manual_transfer_units_difference": both(MANUAL_TRANSFER, plan_units),
        "unmet_demand_difference": at.unmet_demand - lt.unmet_demand if whole else None,
        "unmet_demand_lumoda": lt.unmet_demand if whole else None,
        "off_test_revenue_difference": None if off_test is None else off_test[0] - off_test[1],
        "off_test_revenue_lumoda": None if off_test is None else off_test[1],
        "continuous_order_units_difference": at.continuous - lt.continuous if whole else None,
    }


def plan_source(h: pd.DataFrame, decision_pair: pd.DataFrame, decision_stock: pd.DataFrame) -> dict:
    """Where the goods come from (module note "Plan"). `h` the plan's moves; `decision_pair` the decision
    morning's stocked pairs (`measures.pair_table`); `decision_stock` the decision morning's cell stock
    [store_id, product_id, units]. A donor pair not in the table does not count as a full set."""
    full = set(zip(decision_pair.loc[~decision_pair["broken"], "store_id"].astype(str),
                   decision_pair.loc[~decision_pair["broken"], "option_id"].astype(str), strict=True))
    v = h.groupby(["donor", "option_id", "product_id"], as_index=False)["units"].sum()
    v["full"] = [(m, o) in full for m, o in zip(v["donor"], v["option_id"], strict=True)]
    st = decision_stock[["store_id", "product_id", "units"]].rename(columns={"store_id": "donor", "units": "stock"})
    v = v.merge(st.groupby(["donor", "product_id"], as_index=False)["stock"].sum(), on=["donor", "product_id"],
                how="left").fillna({"stock": 0})
    zero = (v["stock"] - v["units"] <= 0).to_numpy(dtype=bool)
    is_full = v["full"].to_numpy(dtype=bool)
    units, full_units = int(v["units"].sum()), int(v.loc[is_full, "units"].sum())
    r = routes(h)
    return {"from_full_set_units": full_units, "from_full_set_share": full_units / units if units else None,
            "full_set_donor_pairs": int(v.loc[is_full, ["donor", "option_id"]].drop_duplicates().shape[0]),
            "donor_cells": len(v), "emptied_cells": int(zero.sum()), "full_set_donor_cells": int(is_full.sum()),
            "full_set_emptied_cells": int((zero & is_full).sum()),
            "single_unit_routes": int((r["units"] == 1).sum())}


def _plan_summary(k: _Scope, at: _Totals, plan: Plan) -> dict:
    h = plan.moves.astype({"option_id": str, "product_id": str, "donor": str, "receiver": str})
    r = routes(h)
    receivers = h.groupby(["receiver", "option_id"])["donor"].nunique()
    # completed set: the decision morning's stock + the units received, every size of the ratio ≥ 1
    snap = at.snap[at.snap["date"] == k.decision]
    pairs = receivers.index.to_frame(index=False).rename(columns={"receiver": "store_id"})
    skus = pairs.merge(k.sku[["product_id", "option_id", "size_order"]], on="option_id")
    st = skus.merge(snap[["store_id", "product_id", "units"]], on=["store_id", "product_id"], how="left")
    rec = h.groupby(["receiver", "product_id"], as_index=False)["units"].sum().rename(
        columns={"receiver": "store_id", "units": "received"})
    st = st.merge(rec, on=["store_id", "product_id"], how="left").fillna({"units": 0, "received": 0})
    st["after"] = st["units"] + st["received"]
    full = st.groupby(["store_id", "option_id"]).agg(
        sizes=("size_order", "nunique"), filled=("after", lambda x: int((x >= 1).sum())))
    n_sizes = len(constants.SIZE_RATIO)
    completed = int(((full["filled"] == n_sizes) & (full["sizes"] == n_sizes)).sum())
    return {
        "moves": len(h), "units": int(h["units"].sum()), "routes": len(r),
        "options": int(h["option_id"].nunique()),
        "receiver_pairs": len(receivers), "receiver_stores": int(h["receiver"].nunique()),
        "donor_pairs": int(h[["donor", "option_id"]].drop_duplicates().shape[0]),
        "donor_stores": int(h["donor"].nunique()),
        "completed_sets": completed,
        "donors_per_receiver_median": float(np.median(receivers.to_numpy())) if len(receivers) else None,
        "units_per_route_median": float(np.median(r["units"].to_numpy())) if len(r) else None,
        "solver": {a: plan.info[a] for a in SOLVER_FIELDS if a in plan.info},
        **plan_source(h, _snapshot_pairs(k, at.snap, k.decision), snap),
    }


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def measure(arm, lumoda, plan: Plan, season: str) -> dict:
    """The arm's `season` measurement against the path's Lumoda run (module note). Sections: `season`,
    `dates`, `broken_sizes`, `sell_through`, `money`, `stock`, `side_effects`, `plan`. Values are JSON-ready; a
    field not covered is `None`."""
    _validate(arm, lumoda, plan, season)
    k = _Scope(arm, season)
    h = plan.moves.astype({"option_id": str, "product_id": str, "donor": str, "receiver": str})
    with _sql(arm=arm, lum=lumoda) as s:
        s.register("sku", k.sku)
        s.register("st", k.stores.assign(physical=k.stores["type"].isin(constants.PHYSICAL_TYPES)))
        arm_manual = _decision_day_manual(s, "arm", k.decision)
        receiver_h = _arrivals(h, arm_manual)
        donor_h = pd.DataFrame({"store_id": h["donor"].astype(object),
                                "product_id": h["product_id"].astype(object)}).drop_duplicates().reset_index(drop=True)
        cells = pd.concat([receiver_h[["store_id", "product_id", "arrival"]],
                           donor_h.assign(arrival=pd.NaT)], ignore_index=True)
        cells = cells.groupby(["store_id", "product_id"], as_index=False)["arrival"].min()
        cells["arrival"] = pd.to_datetime(cells["arrival"])
        at = _Totals(s, "arm", k, cells)
        lt = _Totals(s, "lum", k, cells)
    out = {
        "season": season,
        "dates": k.dates(),
        "broken_sizes": _broken_sizes(k, at, lt, h),
        "sell_through": _sell_through(k, at, lt, h, receiver_h, donor_h),
        "money": _money(k, at, lt, h),
        "stock": _stock(k, at, lt, h),
        "side_effects": _side_effects(k, at, lt, h, arm_manual),
        "plan": _plan_summary(k, at, plan),
    }
    return _jsonable(out)
