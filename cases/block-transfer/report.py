"""EVERY number the Block Transfer series publishes is printed here (spec §6).

    cd cases\\block-transfer
    ..\\..\\.venv\\Scripts\\python report.py [--story OPTION:RECEIVER:DONOR] > output\\report.txt

Standing rule: a new number enters an article only after it is added here; the shared
number check (`python -m retail_analytics.number_check`) checks that every number in
the articles appears in this output. Numbers are printed in English (thousands `,`,
decimal `.`, `12.3%`, `−3.2%`). Made-up numbers are forbidden; numbers set by hand
for the narrative are only in NARRATIVE ASSUMPTIONS and are labelled "assumption".

Sections (with these headings, in this order):

    === DATA ===                  universe, options, cells, broken pairs, combinatorial
                                  upper bound, past store-to-store transfers, season and
                                  markdown calendar
    === DECISION DATE ===         decision date, measurement window, season, weeks to markdown
    === STORY ===                 the owner's scene (`story`), `--story` overrides it
    === REFERENCE SCENARIO ===    candidates, variables, constraints; `--- greedy ---`, `--- mip ---`
    === GREEDY STEP TABLE ===
    === THE TWO PLANS COMPARED ===  shared blocks, different receiver, same goods?, an example route
    === LP RELAXATION ===         relaxed, integer, gap, fractional x/y, CBC's last bound
    === PROFIT ===                STR, implied and realised ratios, gross profit, margin,
                                  margin-weighted plan, cost packages, net profit at the
                                  measured point, the grid
    === DEMO DIALS ===            the spec's six rows, both methods (from the cache; ruling R3)
    === NARRATIVE ASSUMPTIONS ===
    === CONSERVATION ===          summary ↔ move table, recovered ≤ denominator, p ∈ [0, 1],
                                  referee and Simple denominators on the same universe,
                                  LP ≥ CBC bound ≥ MIP

The report is written to a buffer first; if conservation fails no line goes to stdout,
the message goes to stderr and the exit code is 1 (`buffered`). Every printed
difference and ratio is computed from the printed operands (`rnd`, `diff`, `ratio`):
an "A → B (+C)" line agrees with the sum done by hand.

Inputs: the v4 DuckDB, the `prep` outputs (`output/`), the plan cache (`output/plans`;
without it the solver runs, a MIP cell takes minutes) and the referee cache
(`cases/shared/output/referee/`). If the referee or the preparation is missing, the
command to run is written to stderr and the exit code is 1.

The estimate is the input, the referee the yardstick: the referee
(`retail_analytics.referee`) is imported here only; the `block_transfer` package never
sees it (`tests/test_leak.py`). The referee table is narrowed to the measurement window
as soon as it is read and handed to `measure` as an argument; the referee capture's
denominator is the same cell universe as Simple's (universe stores × assortment cells);
the unmet demand outside the assortment is printed separately.

Order: every sorted list of ids prints in canonical order (`block_transfer.ordering`),
the Turkish edition's order, so the report lists what the Turkish report lists, in the
same order.
"""

import argparse
import contextlib
import io
import math
import sys
import time
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

import profit
import scenarios
from block_transfer import evaluation, measure, ordering, prep, story
from block_transfer.core import candidates as candidates_mod
from block_transfer.core import data, metrics, weighting
from block_transfer.core.parameters import Parameters
from block_transfer.solvers import mip
from retail_analytics import order, referee, source

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
CACHE = OUTPUT / "plans"
REFEREE_COMMAND = "cd cases/shared && ..\\..\\.venv\\Scripts\\python -m retail_analytics.referee"
REFEREE_FILES = (referee.UNMET_FILE, referee.SUBSTITUTE_FILE, "meta.json")
UNMET = referee.UNMET_FILE.removesuffix(".parquet")     # the referee's unmet-demand table and column

REFERENCE = Parameters()          # donor cover ≥ 6, receiver cap off, minimum rate 1
METHODS = ("greedy", "mip")
# Spec §6 DEMO DIALS: (donor cover floor, receiver cover cap); 0 = cap off.
DEMO_ROWS = [(6, 0), (6, 3), (6, 6), (14, 6), (18, 14), (26, 6)]
CONSERVATION_TOLERANCE_TRY = scenarios.CONSERVATION_TOLERANCE_TRY

# The story's numbers set by hand (articles 1 and 2): they do not come from the data;
# they are the fiction's assumptions. If a value changes it is recorded in the decision
# log; the derived numbers (total hours, pairs left) are printed from here.
NARRATIVE_ASSUMPTIONS = {"minutes_per_pair": 10, "weekly_working_hours": 90,
                         "pairs_solved_in_evening": 40}


# ---------------------------------------------------------------------------
# Format
# ---------------------------------------------------------------------------

def _none(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and np.isnan(x))


def s(x, decimals: int = 0) -> str:
    """An English number: 1,234,567 · 0.55 · −3.2."""
    if _none(x):
        return "—"
    return f"{float(x):,.{decimals}f}".replace("-", "−")


def pct(x, decimals: int = 1) -> str:
    """A percentage (x a ratio): 0.123 → 12.3%; negative → −3.2%."""
    if _none(x):
        return "—"
    return ("−" if x < 0 else "") + s(abs(100 * x), decimals) + "%"


def tr_(x, decimals: int = 0) -> str:
    """A TRY amount: 4,978,979 TRY (with decimals if asked: 5,006,978.84 TRY)."""
    return "—" if _none(x) else f"{s(x, decimals)} TRY"


def mn(x, decimals: int = 2) -> str:
    """Millions: 4,978,979 → 4.98 million."""
    return "—" if _none(x) else f"{s(x / 1e6, decimals)} million"


def _share(part, whole) -> float | None:
    return part / whole if whole else None


# Every printed difference and ratio is computed from the operands' PRINTED (rounded)
# values: an "A → B (+C)" or "A / B = C" line agrees to the kuruş with the reader's
# own sum.

def rnd(x, decimals: int = 0) -> float:
    """The value `s(x, decimals)` prints (the same rounding: formatting)."""
    return float(f"{float(x):.{decimals}f}")


def diff(a, b, decimals: int = 0) -> float:
    """b − a, both as printed with `decimals` places."""
    return rnd(rnd(b, decimals) - rnd(a, decimals), decimals)


def ratio(a, b, decimals_a: int = 0, decimals_b: int = 0) -> float | None:
    """a / b, both as printed."""
    whole = rnd(b, decimals_b)
    return rnd(a, decimals_a) / whole if whole else None


def buffered(body) -> tuple[int, str]:
    """Runs `body()` with stdout buffered: (0, text), or (1, "") if conservation fails,
    with the message on stderr. The report writes no line to stdout before conservation."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            body()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    return 0, buffer.getvalue()


# ---------------------------------------------------------------------------
# Input gates
# ---------------------------------------------------------------------------

def referee_missing(directory: Path) -> list[str]:
    """Files missing from the referee cache and the command that builds them (empty: all there)."""
    missing = [d for d in REFEREE_FILES if not (Path(directory) / d).exists()]
    if not missing:
        return []
    return [f"{', '.join(missing)} not in {directory}. Run first: {REFEREE_COMMAND}"]


def _parse(argv: list[str] | None) -> argparse.Namespace:
    a = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    a.add_argument("--story", metavar="OPTION:RECEIVER:DONOR", default=None,
                   help="overrides the scene (default story.USER_CHOICE)")
    a.add_argument("--referee", type=Path, default=referee.REFEREE_DIR,
                   help=f"the referee cache (default {referee.REFEREE_DIR})")
    a.add_argument("--db", type=Path, default=None, help="v4 DuckDB (default: the shared path)")
    return a.parse_args(argv)


# ---------------------------------------------------------------------------
# The measurement ground: the loss tables are built once
# ---------------------------------------------------------------------------

class Ground:
    """The universe, the two loss tables (Simple, referee) and the donors' window sales.

    The referee table is narrowed to the assortment cells (ruling, task 7): Simple
    never estimates outside the assortment, so the two denominators sit on the same
    cell universe."""

    def __init__(self, con, decision: date, loss: pd.DataFrame, unmet: pd.DataFrame, weeks: int):
        self.con, self.decision, self.weeks = con, decision, weeks
        self.universe = set(con.execute("select store_id from bt_store").df()["store_id"].astype(str))
        assortment = source.assortment_cells(con)
        self.cells = con.execute(
            f"select c.store_id, c.product_id from {assortment} c "
            "join bt_store m on m.store_id::varchar = c.store_id").df()
        self.simple = measure.loss_table(loss, decision, weeks, self.universe, "lost_sales")
        self.referee = measure.loss_table(unmet, decision, weeks, self.universe, UNMET,
                                          cells=self.cells)
        self.referee_universe = measure.loss_table(unmet, decision, weeks, self.universe, UNMET)
        everything = {str(m) for m in unmet["store_id"].astype(str).unique()}
        self.referee_all = measure.loss_table(unmet, decision, weeks, everything, UNMET)
        self.referee_onl = measure.loss_table(unmet, decision, weeks, {"ONL"}, UNMET)
        self.sales = measure.donor_sales(con, decision, weeks)
        # check of the "same cell universe" claim: are the cells Simple writes a loss
        # for inside the assortment?
        h = self.cells.astype(str).drop_duplicates().assign(_assortment=True)
        b = self.simple.astype({"store_id": str, "product_id": str}).merge(
            h, on=["store_id", "product_id"], how="left")
        outside = b[b["_assortment"].isna()]
        self.simple_outside_assortment = (len(outside), float(outside["lost_sales"].sum()))

    def measure(self, moves: pd.DataFrame) -> tuple[measure.Measurement, measure.Measurement]:
        """(Simple, referee) measurement; `p_donor` is the same in both (observed sales)."""
        data.views(self.con, self.decision)
        moved = measure.moved(self.con, moves, self.decision)
        return (measure.measure(moved, self.simple, self.sales),
                measure.measure(moved, self.referee, self.sales))


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def route_spread(h: pd.DataFrame) -> dict[int, int]:
    """The spread of the number of options moved per route: {1: 147, 2: 42, ...}."""
    if not len(h):
        return {}
    counts = h.groupby(["donor", "receiver"], observed=True).size().value_counts()
    return {int(k): int(counts[k]) for k in sorted(counts.index)}


def _blocks(h: pd.DataFrame) -> dict[tuple[str, str], tuple[str, int]]:
    """(donor, option) → (receiver, units)."""
    return {(str(v), str(o)): (str(a), int(n))
            for v, a, o, n in zip(h.donor, h.receiver, h.option_id, h.units)}


def plan_difference(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """The difference of two plans' (donor, option) block sets."""
    ba, bb = _blocks(a), _blocks(b)
    shared = set(ba) & set(bb)
    return {
        "shared": len(shared),
        "shared_other_receiver": sum(1 for k in shared if ba[k][0] != bb[k][0]),
        "shared_same_move": sum(1 for k in shared if ba[k][0] == bb[k][0]),
        "only_a": len(set(ba) - set(bb)),
        "only_b": len(set(bb) - set(ba)),
        "shared_units": sum(ba[k][1] for k in shared),
        "only_a_units": sum(ba[k][1] for k in set(ba) - set(bb)),
        "only_b_units": sum(bb[k][1] for k in set(bb) - set(ba)),
        "same_goods": set(ba) == set(bb),
    }


def example_route(greedy_h: pd.DataFrame, mip_h: pd.DataFrame) -> dict | None:
    """Among the MIP's routes whose blocks go to at least two different receivers in the
    greedy plan, the one moving the most options (on ties the units, then the route id
    in canonical order). Options whose block greedy does not move at all count but do
    not add to the receiver variety."""
    gb = _blocks(greedy_h)
    candidates = []
    for (v, a), group in ordering.groups(mip_h, ["donor", "receiver"]):
        rows = [(str(o), int(n), gb.get((str(v), str(o)), (None, 0))[0])
                for o, n in zip(group.option_id, group.units)]
        receivers = {g for _, _, g in rows if g is not None}
        if len(receivers) >= 2:
            candidates.append(((-len(rows), -sum(n for _, n, _ in rows),
                                *ordering.row_key(["donor", "receiver"], (str(v), str(a)))),
                               str(v), str(a), rows))
    if not candidates:
        return None
    _, v, a, rows = min(candidates, key=lambda c: c[0])
    rows = sorted(rows, key=lambda r: (ordering.key("option_id", r[0]), r[1],
                                       ordering.key("store_id", r[2]) if r[2] else ()))
    return {"donor": v, "receiver": a, "option": len(rows),
            "units": sum(n for _, n, _ in rows), "rows": rows}


def implied_ratios(moves: pd.DataFrame, candidates: pd.DataFrame, H: int) -> pd.DataFrame:
    """The model's implied sell ratios per move: min(units, rate × H) / units (receiver, donor)."""
    m = moves[["donor", "receiver", "option_id", "units"]].astype(
        {"donor": str, "receiver": str, "option_id": str}).merge(
        candidates[["donor", "receiver", "option_id", "donor_rate", "receiver_rate"]].astype(
            {"donor": str, "receiver": str, "option_id": str}),
        on=["donor", "receiver", "option_id"], how="left")
    return pd.DataFrame({
        "p_receiver": (m.receiver_rate * H / m.units).clip(upper=1.0),
        "p_donor": (m.donor_rate * H / m.units).clip(upper=1.0),
    })


def p_receiver_per_move(moved: pd.DataFrame, loss_t: pd.DataFrame) -> pd.Series:
    """The realised receiver ratio per move Σ_s min(moved, loss) / units. If two donors
    send to the same receiver SKU the loss counts for both (for the spread only; the
    overall ratio comes from `measure.measure`, where a loss is recovered once)."""
    t = moved.astype({"receiver": str, "product_id": str}).merge(
        loss_t.astype({"store_id": str, "product_id": str}).rename(columns={"store_id": "receiver"}),
        on=["receiver", "product_id"], how="left")
    t["recovered"] = np.minimum(t.units, t.lost_sales.fillna(0))
    g = t.groupby(["donor", "receiver", "option_id"], observed=True)[["units", "recovered"]].sum()
    return g.recovered / g.units


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------

def conservation(plans: dict[str, tuple[pd.DataFrame, dict]], measurements: dict[str, measure.Measurement],
                 universe: set[str], loss_tables: dict[str, pd.DataFrame], p: Parameters,
                 extra: list[tuple[str, bool]] = ()) -> int:
    """The report's internal consistency. Returns how many checks held; if one fails,
    `AssertionError` (all in one message).

    plans         name → (move table, summary): the summary numbers are recomputed from the table
    measurements  name → Measurement: 0 ≤ recovered ≤ denominator, recovered ≤ moved, ratios ∈ [0, 1]
    loss_tables   name → loss table: no cell outside `universe` (the referee and Simple
                  denominators on the same universe)
    extra         (description, condition) pairs: the report's own checks"""
    errors: list[str] = []
    count = 0

    def check(condition: bool, message: str) -> None:
        nonlocal count
        count += 1
        if not condition:
            errors.append(message)

    for name, (h, su) in plans.items():
        routes = len(h.groupby(["donor", "receiver"], observed=True)) if len(h) else 0
        units = int(h.units.sum()) if len(h) else 0
        net = (float(h.w.sum()) if len(h) else 0.0) - routes * p.route_fixed_cost_try
        check(su["option_count"] == len(h), f"{name}: option_count {su['option_count']} ≠ {len(h)}")
        check(su["units_moved"] == units, f"{name}: units_moved {su['units_moved']} ≠ {units}")
        check(su["route_count"] == routes, f"{name}: route_count {su['route_count']} ≠ {routes}")
        check(su["stores_emptied"] == (h.donor.nunique() if len(h) else 0),
              f"{name}: stores_emptied does not hold")
        check(abs(su["net_gain_try"] - net) <= 0.01,
              f"{name}: net_gain_try {su['net_gain_try']} ≠ Σw − R·routes {net:.2f}")
        check(not (len(h) and h.duplicated(["donor", "option_id"]).any()),
              f"{name}: the same (donor, option) block is moved twice")
    for name, o in measurements.items():
        check(0 <= o.recovered <= o.denominator + 1e-9,
              f"{name}: recovered {o.recovered} exceeds the denominator {o.denominator}")
        check(o.recovered <= o.units_moved + 1e-9,
              f"{name}: recovered {o.recovered} > moved {o.units_moved}")
        for field in ("capture", "p_receiver", "p_donor"):
            value = getattr(o, field)
            check(0 <= value <= 1, f"{name}: {field} = {value} ∉ [0, 1]")
    universe_s = {str(m) for m in universe}
    for name, t in loss_tables.items():
        outside = set(t["store_id"].astype(str)) - universe_s
        check(not outside, f"the {name} denominator spills outside the universe: "
                           f"{ordering.sorted_ids('store_id', outside)[:5]}")
    for message, condition in extra:
        check(bool(condition), message)
    if errors:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(errors))
    return count


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _store_names(con) -> dict[str, str]:
    return {str(m): a for m, a in con.execute("select store_id, name from store").fetchall()}


def data_section(con, decision: date, p: Parameters) -> dict:
    print("=== DATA ===")
    day = decision.isoformat()
    total, physical = con.execute(
        "select count(*), count(*) filter (where store_id <> 'ONL') from store").fetchone()
    universe_n = con.execute("select count(*) from bt_store").fetchone()[0]
    closed, not_open = con.execute(
        "select count(*) filter (where closing_date is not null and closing_date <= ?::timestamp), "
        "count(*) filter (where opening_date > ?::timestamp) from store where store_id <> 'ONL'",
        [day, day]).fetchone()
    refurbishing = physical - universe_n - closed - not_open
    print(f"store table {s(total)} rows (online included) · physical stores {s(physical)}")
    print(f"universe (open at the decision date, not being refurbished, physical): {s(universe_n)} stores · "
          f"physical stores left out {s(physical - universe_n)} (closed {closed}, not yet open "
          f"{not_open}, being refurbished {refurbishing})")
    types = con.execute("select m.type, count(*) from store m join bt_store b using (store_id) "
                        f"group by 1 order by {order.sql('store_type', 'm.type')}").fetchall()
    print("universe store types: " + " · ".join(f"{t} {n}" for t, n in types))
    city = con.execute("select count(*) filter (where m.city = 'Istanbul'), count(distinct m.city) "
                       "from store m join bt_store b using (store_id)").fetchone()
    print(f"Istanbul stores in the universe {city[0]} · cities {city[1]}")

    option_n, sku_n = con.execute("select count(distinct option_id), count(*) from product").fetchone()
    single_size = con.execute("select count(*) from (select option_id from product group by 1 "
                              "having count(*) = 1)").fetchone()[0]
    stock = metrics.stock_snapshot(con, decision)
    broken = metrics.broken(con, decision)
    print(f"options {s(option_n)} · SKUs {s(sku_n)} · single-size options {s(single_size)}")
    print(f"options in stock at the decision date {s(stock.option_id.nunique())} · stocked (store, option) "
          f"cells {s(len(stock))} · units in stock {s(stock.units.sum())}")
    cells = universe_n * option_n
    stocked_o = stock.option_id.nunique()
    print(f"store × option cells: {s(universe_n)} × {s(option_n)} = {s(cells)} · over the options "
          f"in stock at the decision date {s(universe_n)} × {s(stocked_o)} = {s(universe_n * stocked_o)}")
    print(f"broken (store, option) pairs: {s(len(broken))}")
    print(f"broken × source (donor) candidates: {s(len(broken))} × {s(universe_n - 1)} = "
          f"{s(len(broken) * (universe_n - 1))} possible moves")
    upper = universe_n * (universe_n - 1) * option_n
    print(f"combinatorial upper bound M × (M − 1) × O: {s(universe_n)} × {s(universe_n - 1)} × "
          f"{s(option_n)} = {s(upper)} · over the options in stock {s(universe_n)} × {s(universe_n - 1)} × "
          f"{s(stocked_o)} = {s(universe_n * (universe_n - 1) * stocked_o)}")

    # Why the nominal capacity is not used (spec §3.3): fill on the decision day
    fill = con.execute(
        "select m.store_id, m.capacity, sum(st.units) as stock from bt_stock st "
        "join store m using (store_id) where st.date = ?::timestamp group by 1, 2", [day]).df()
    share = fill.stock / fill.capacity
    print(f"nominal capacity fill (stock / capacity, decision day): median {s(share.median(), 2)} · "
          f"lowest {s(share.min(), 2)} · highest {s(share.max(), 2)} · "
          f"stores over capacity {int((share > 1).sum())}/{len(share)}")
    gap = candidates_mod.capacity_gap(con, decision, peak_weeks=p.peak_weeks)
    zero = sum(1 for b in gap.values() if b == 0)
    print(f"peak-stock capacity gap ({p.peak_weeks} weeks): total {s(sum(gap.values()))} units · "
          f"stores with a gap of 0 {zero}/{len(gap)}")

    print("\npast store-to-store shipments (source and destination a store, dispatch date < decision):")
    past = con.execute(
        "select type::varchar as type, count(*) as rows, sum(units) as units, min(date) as first, "
        "max(date) as last from shipment where source::varchar not in ('DC', 'ONL') "
        "and destination::varchar not in ('DC', 'ONL') and date < ?::timestamp group by 1 order by 2 desc",
        [day]).df()
    for r in past.itertuples():
        print(f"  {r.type:18} {s(r.rows):>7} rows · {s(r.units):>9} units · "
              f"{r.first.date()} – {r.last.date()}")
    print(f"  total {s(past.rows.sum())} rows · {s(past.units.sum())} units")
    threshold = decision - timedelta(weeks=p.cooling_weeks)
    cool = con.execute(
        "select sv.type::varchar as type, count(distinct (sv.store_id, u.option_id)) as cells "
        "from bt_shipment sv join product u using (product_id) "
        "where sv.date > ?::timestamp and sv.date <= ?::timestamp group by 1 order by 2 desc",
        [threshold.isoformat(), day]).df()
    cool_total = con.execute(
        "select count(distinct (sv.store_id, u.option_id)) from bt_shipment sv join product u "
        "using (product_id) where sv.date > ?::timestamp and sv.date <= ?::timestamp",
        [threshold.isoformat(), day]).fetchone()[0]
    print(f"(store, option) cells cooling (arrival in the last {p.cooling_weeks} weeks): {s(cool_total)} · "
          + " · ".join(f"{r.type} {s(r.cells)}" for r in cool.itertuples()))

    print("\nseason calendar (season table, AW25):")
    for r in con.execute("select wave, launch_date, markdown_start, exit_date from season "
                         "where season_code = 'AW25' order by wave").fetchall():
        print(f"  wave {r[0]}: launch {r[1].date()} · markdown start {r[2].date()} · "
              f"exit {r[3].date()}")
    seasons = con.execute("select count(distinct season_code) from season").fetchone()[0]
    print(f"season codes in the data: {seasons} seasons · product.season_code and calendar.season_code filled")
    last_stock, last_sale = con.execute(
        "select (select max(date) from stock), (select max(date) from sales)").fetchone()
    print(f"the data does not end at the decision date: last stock snapshot {last_stock.date()} "
          f"({(last_stock.date() - decision).days // 7} weeks after the decision) · last sale {last_sale.date()}")
    return {"broken": broken, "universe_n": universe_n, "option_n": option_n, "upper_bound": upper,
            "gap": gap}


def decision_section(con, decision: date, p: Parameters) -> None:
    print("\n=== DECISION DATE ===")
    start, end = measure.window(decision, p.measure_weeks)
    season = con.execute("select season_code from calendar where date = ?::timestamp",
                         [decision.isoformat()]).fetchone()[0]
    markdown = con.execute("select min(markdown_start) from season where season_code = ?",
                           [season]).fetchone()[0].date()
    print(f"decision date: {decision.isoformat()} (Monday stock snapshot) · season {season}")
    print(f"measurement window: {start.isoformat()} – {(end - timedelta(days=1)).isoformat()} "
          f"({p.measure_weeks} weeks, the second end {end.isoformat()} not included)")
    days = (markdown - decision).days
    print(f"from the decision to the markdown start ({markdown.isoformat()}): {days} days = "
          f"{s(days / 7, 1)} weeks · from the window's end to markdown {(markdown - end).days} days")


def story_section(con, decision, p, loss, ground: Ground, greedy, mip_plan, force, names) -> dict:
    print("\n=== STORY ===")
    inputs = story._inputs(con, decision, p, loss)
    if force is None:
        force = story.default_choice(greedy.moves, mip_plan.moves)
        print(f"scene: the owner's choice (story.USER_CHOICE {force})")
    else:
        print(f"scene: --story {':'.join(force)}")
    h = story.pick_from_tables(greedy=greedy.moves, mip=mip_plan.moves, force=force,
                               cover_floor=p.donor_cover_floor, **inputs)
    o = story.summary(con, decision, h, loss, greedy=greedy, mip=mip_plan, p=p, inputs=inputs)
    op = o["option"]
    print(f"option {op['option_id']} · {op['model_name']} · {op['subcategory']} · {op['line']} · "
          f"{op['season_code']} · {op['colour']} · list price {tr_(op['list_price'], 2)}")
    print(f"sizes: {', '.join(op['sizes'])}")
    print(f"relaxed criteria: {', '.join(o['relaxed']) or 'none'}")
    print(f"other receivers for the same block (w > 0): {o['rival_receiver_count']}")

    rk = ground.referee.astype({"store_id": str, "product_id": str})
    product = con.execute("select product_id, size from product where option_id = ? order by size_order",
                          [h.option_id]).df().astype(str)
    shipped_sold = con.execute(
        "with sv as (select sv.store_id, sum(sv.units) a from bt_shipment sv join product u using (product_id) "
        "where u.option_id = ? and sv.date <= ?::timestamp group by 1), "
        "st as (select s.store_id, sum(s.units) a from bt_sales s join product u using (product_id) "
        "where u.option_id = ? and s.date < ?::timestamp group by 1) "   # as in metrics.sell_through
        "select sv.store_id, sv.a, coalesce(st.a, 0) from sv left join st using (store_id)",
        [h.option_id, decision.isoformat(), h.option_id, decision.isoformat()]).fetchall()
    shipped_sold = {str(m): (int(a), int(b)) for m, a, b in shipped_sold}

    for role in ("receiver", "donor", "second_receiver", "counter_donor"):
        r = o[role]
        print(f"\n{role}: " + ("none" if r is None else
              f"{r['name']} ({r['store_id']}, {r['city']}, {r['type']}) · option {r['option_id']}"))
        if r is None:
            continue
        print("  stock: " + " · ".join(f"{b} {n}" for b, n in r["sizes"].items())
              + f" · total {r['total']}")
        rate = r["rate_8w"]
        cover = "—" if r["cover"] >= p.large_cover else s(r["cover"], 1)
        print(f"  rate (mean of the in-stock weeks in the last 8 weeks) {s(rate, 2)}/week · in 8 weeks "
              f"{s(rnd(rate or 0, 2) * 8, 2)} units · cover {cover} weeks · STR {pct(r['sell_through'])}")
        if r["option_id"] == h.option_id and r["store_id"] in shipped_sold:
            a, b = shipped_sold[r["store_id"]]
            print(f"  STR source: shipments arrived up to the decision {a} units, net sales {b} units")
        kb = r["loss_by_size"]
        print(f"  window loss (Simple) {s(r['window_loss'])} · size by size: "
              + (" · ".join(f"{b} {s(kb[b])}" for b in r["sizes"] if b in kb) or "—"))
        if r["option_id"] == h.option_id:
            k = product.merge(rk[rk.store_id == r["store_id"]], on="product_id")
            print(f"  window unmet demand (referee) {s(k.lost_sales.sum())} · size by size: "
                  + (" · ".join(f"{b} {s(x)}" for b, x in zip(k["size"], k.lost_sales)) or "—"))

    moves = o.get("block_moves", {})
    for name in ("greedy", "mip"):
        hr = moves.get(name)
        print(f"\n{name}: the block (donor → receiver) " + (
            f"moved · {hr['units']} units · w {tr_(hr['w'], 2)}" if hr else "not moved"))
    for name, plan in (("greedy", greedy), ("mip", mip_plan)):
        r = plan.moves
        r = r[(r.donor.astype(str) == h.donor) & (r.option_id.astype(str) == h.option_id)]
        target = ", ".join(f"{names[str(a)]} ({a})" for a in r.receiver.astype(str)) or "not moved"
        print(f"{name}: receiver of the {names[h.donor]} block: {target}")
    print("the block's candidate receivers (w, high to low): " + " · ".join(
        f"{names[str(a['receiver'])]} {tr_(a['w'], 2)}" for a in o.get("block_receiver_candidates", [])))

    # what the scene's block really recovered (measurement window)
    block = greedy.moves
    block = block[(block.donor.astype(str) == h.donor) & (block.receiver.astype(str) == h.receiver)
                  & (block.option_id.astype(str) == h.option_id)]
    if len(block):
        ob, oh = ground.measure(block)
        print(f"the scene's block in the window: moved {ob.units_moved} · recovered Simple "
              f"{s(ob.recovered)} / referee {s(oh.recovered)} · would also have sold at the donor "
              f"{s(ob.p_donor * ob.units_moved)} units")
    return o


def capacity_block(h: pd.DataFrame, df: pd.DataFrame, capacity: dict) -> tuple[int, int, int]:
    """Among the positive-score candidates of the blocks the plan leaves free, those that
    do not fit their receiver's remaining gap: (blocked free blocks, their receiving
    stores, candidate receivers with a gap of 0). If capacity binds the plan, the first
    number is > 0."""
    used = h.groupby(h.receiver.astype(str), observed=True).units.sum().to_dict() if len(h) else {}
    moved = {(str(v), str(o)) for v, o in zip(h.donor, h.option_id)}
    d = df[df.w > 0].astype({"donor": str, "receiver": str, "option_id": str})
    d = d[[(v, o) not in moved for v, o in zip(d.donor, d.option_id)]]
    left = d.receiver.map(lambda a: capacity.get(a, 0) - used.get(a, 0))
    blocked = d[d.units > left]
    zero = sum(1 for a in set(df.receiver.astype(str)) if capacity.get(a, 0) == 0)
    return (len(blocked.groupby(["donor", "option_id"])) if len(blocked) else 0,
            blocked.receiver.nunique(), zero)


def plan_section(name: str, plan, su: dict, ob, oh, broken_set: set, capacity: dict, p,
                 df: pd.DataFrame) -> dict:
    h = plan.moves
    print(f"\n--- {name} ---")
    routes = su["route_count"]
    sw = float(h.w.sum())
    print(f"  moves (options) {s(su['option_count'])} · units {s(su['units_moved'])} · "
          f"routes (shipments) {s(routes)} · donors emptied {s(su['stores_emptied'])} · "
          f"receiving stores {s(h.receiver.nunique())}")
    print(f"  net gain {tr_(su['net_gain_try'])} ({mn(su['net_gain_try'])}) = Σw "
          f"{tr_(sw)} − {s(routes)} routes × {s(p.route_fixed_cost_try)} TRY ({tr_(routes * p.route_fixed_cost_try)})")
    seconds = (f"{s(plan.seconds * 1000, 1)} ms" if plan.bound is None and plan.seconds < 1
               else f"{s(plan.seconds, 1)} s")
    print(f"  solve time {seconds} · status {su['status']}"
          + (f" · gap {s(su['gap_pct'], 2)}% · last bound {tr_(plan.bound)}"
             if su.get("gap_pct") is not None else ""))
    print(f"  lost sales captured — Lumoda (Simple) {pct(ob.capture)} ({s(ob.recovered)} / "
          f"{s(ob.denominator)}) · referee {pct(oh.capture)} ({s(oh.recovered)} / {s(oh.denominator)})")
    print(f"  realised p_receiver — Simple {pct(ob.p_receiver)} · referee {pct(oh.p_receiver)} · "
          f"p_donor {pct(ob.p_donor)}")
    spread = route_spread(h)
    print("  options per route: "
          + " · ".join(f"{k} option {s(spread[k])} routes" for k in sorted(spread)))
    reached = len({(str(a), str(o)) for a, o in zip(h.receiver, h.option_id)} & broken_set)
    broken_d = len({(str(v), str(o)) for v, o in zip(h.donor, h.option_id)} & broken_set)
    print(f"  broken pairs addressed: {s(reached)} / {s(len(broken_set))} ({pct(reached / len(broken_set))})")
    print(f"  pairs whose broken set is made a donor: {broken_d}")
    used = h.groupby(h.receiver.astype(str), observed=True).units.sum()
    full = [a for a, n in used.items() if n >= capacity.get(a, 0)]
    total_gap = sum(capacity.get(a, 0) for a in used.index)
    print(f"  capacity: receivers whose gap filled completely {len(full)}/{len(used)} · "
          f"{pct(_share(used.sum(), total_gap))} of the receivers' gap used")
    bb, br, zero = capacity_block(h, df, capacity)
    print(f"  did capacity bind?: of the positive-score blocks the plan does not move, {s(bb)} do not fit "
          f"their receiver's remaining gap ({s(br)} receivers) · candidate receivers with a gap of 0 {zero}")
    net_holds = rnd(su["net_gain_try"]) == rnd(sw) - routes * p.route_fixed_cost_try
    return {"reached": reached, "broken_donor": broken_d, "capacity_full": len(full), "sw": sw,
            "net_holds": net_holds}


def step_section(candidate_n: int, plan) -> None:
    c = plan.counters
    print("\n=== GREEDY STEP TABLE ===")
    print(f"  candidates the SQL found: {s(candidate_n)}")
    print(f"  with a positive score: {s(c['positive'])} (where the loop stopped because the score is ≤ 0: "
          f"{s(candidate_n - c['positive'])})")
    print(f"  skipped as 'this block is already given': {s(c['block'])}")
    print(f"  skipped for capacity: {s(c['capacity'])}")
    print(f"  moves selected: {s(c['selected'])}")
    print(f"  cut by the minimum shipment filter: {s(c['min_route_cut'])}")
    h = plan.moves
    routes = len(h.groupby(["donor", "receiver"], observed=True))
    print(f"  plan left: {s(len(h))} moves · {s(h.units.sum())} units · {s(routes)} routes")


def difference_section(greedy, mip_plan, su_g, su_m, extra_g, extra_m, names, p) -> dict:
    print("\n=== THE TWO PLANS COMPARED ===")
    f = plan_difference(greedy.moves, mip_plan.moves)
    print(f"  greedy {s(su_g['option_count'])} blocks · MIP {s(su_m['option_count'])} blocks")
    print(f"  shared (donor, option) blocks: {s(f['shared'])} ({s(f['shared_units'])} units) · "
          f"of these with a different receiver: {s(f['shared_other_receiver'])} · the same move: "
          f"{s(f['shared_same_move'])}")
    print(f"  blocks only greedy moves: {s(f['only_a'])} ({s(f['only_a_units'])} units) · "
          f"only the MIP: {s(f['only_b'])} ({s(f['only_b_units'])} units)")
    print(f"  do they move the same goods: {'yes' if f['same_goods'] else 'no'}")
    dnet = diff(su_g["net_gain_try"], su_m["net_gain_try"])
    droutes = su_g["route_count"] - su_m["route_count"]
    print(f"  net gain difference (MIP − greedy): {tr_(su_m['net_gain_try'])} − {tr_(su_g['net_gain_try'])} = "
          f"{tr_(dnet)} = Σw difference {tr_(diff(extra_g['sw'], extra_m['sw']))} + route difference "
          f"{s(droutes)} × {s(p.route_fixed_cost_try)} TRY ({tr_(droutes * p.route_fixed_cost_try)})")
    print(f"  greedy finds {pct(ratio(su_g['net_gain_try'], su_m['net_gain_try']))} of the MIP's net gain · "
          f"the gap {pct(ratio(dnet, su_m['net_gain_try']))}")
    ms = greedy.seconds * 1000
    # from the two printed values: MIP s (one decimal) × 1000 / greedy ms (one decimal)
    times = rnd(mip_plan.seconds, 1) * 1000 / rnd(ms, 1) if rnd(ms, 1) else None
    print(f"  solve time: MIP {s(mip_plan.seconds, 1)} s / greedy {s(ms, 1)} ms = {s(times)} times")

    o = example_route(greedy.moves, mip_plan.moves)
    print("\n  example route (the MIP's fullest route whose blocks go to at least two receivers in greedy):")
    if o is None:
        print("    none")
    else:
        print(f"    {names[o['donor']]} ({o['donor']}) → {names[o['receiver']]} ({o['receiver']}) · "
              f"{o['option']} options · {s(o['units'])} units")
        for opt, n, g in o["rows"]:
            target = f"{names[g]} ({g})" if g else "not moved"
            print(f"    {opt:14} {n:>4} units · in the greedy plan: {names[o['donor']]} → {target}")
        different = len({g for _, _, g in o["rows"] if g})
        same = sum(1 for _, _, g in o["rows"] if g == o["receiver"])
        other = sum(1 for _, _, g in o["rows"] if g and g != o["receiver"])
        print(f"    greedy sends these blocks to {different} different receivers · to the MIP's receiver "
              f"({names[o['receiver']]}) {same}, to another receiver {other}, not moved "
              f"{o['option'] - same - other}")
    return f


def lp_section(df: pd.DataFrame, capacity: dict, mip_plan, su_m: dict, p) -> float:
    print("\n=== LP RELAXATION ===")
    # No time is printed: report.txt must be reproducible byte for byte from the cache
    # (a measured time moves).
    model, x, yv = mip.build(df, capacity, p)
    for d in list(x.values()) + list(yv.values()):
        d.cat = pulp.LpContinuous
        d.lowBound, d.upBound = 0, 1
    model.solve(pulp.PULP_CBC_CMD(msg=0))

    def fractional(variables) -> int:
        return sum(1 for d in variables if d.value() is not None and 1e-6 < d.value() < 1 - 1e-6)

    relaxed = pulp.value(model.objective)
    integer = mip_plan.objective
    print(f"  LP relaxation (upper bound) {tr_(relaxed, 2)} · LP status {pulp.LpStatus[model.status]}")
    print(f"  integer solution (the MIP plan) {tr_(integer, 2)}")
    print(f"  gap {tr_(diff(integer, relaxed, 2), 2)} ({pct(ratio(diff(integer, relaxed, 2), integer, 2, 2), 2)})")
    print(f"  fractional in the relaxed solution: {s(fractional(x.values()))}/{s(len(x))} x · "
          f"{s(fractional(yv.values()))}/{s(len(yv))} y")
    if mip_plan.bound is not None:
        print(f"  CBC's last bound {tr_(mip_plan.bound, 2)} · MIP gap {s(su_m['gap_pct'], 2)}% "
              f"(relative tolerance {s(p.mip_gap_rel * 100, 1)}%) · what CBC closed from the LP "
              f"{tr_(diff(mip_plan.bound, relaxed, 2), 2)}")
    return relaxed


def demo_section(con, decision, ground: Ground, plans: dict, measurements: dict, extra: list) -> None:
    print("\n=== DEMO DIALS ===")
    print("  (the spec's six rows; plans from the cache; capture Lumoda (Simple) / referee)")
    result = {}
    for vv, aa in DEMO_ROWS:
        p = replace(REFERENCE, donor_cover_floor=float(vv), receiver_cover_cap=float(aa))
        label = "off" if aa == 0 else str(aa)
        parts = []
        su_m = {}
        for method in METHODS:
            plan, su = evaluation.pipeline(con, decision, p, method, cache=CACHE)
            ob, oh = ground.measure(plan.moves)
            name = f"demo {vv}|{aa}|{method}"
            plans[name] = (plan.moves, su)
            measurements[f"{name} simple"], measurements[f"{name} referee"] = ob, oh
            su_m[method] = su
            result[(vv, aa, method)] = (su, ob, oh)
            gap = f" {s(su['gap_pct'], 2)}%" if su.get("gap_pct") is not None else ""
            parts.append(f"{method} {s(su['option_count'])} moves / {s(su['route_count'])} routes / "
                         f"{tr_(su['net_gain_try'])} / {pct(ob.capture)} · {pct(oh.capture)} / "
                         f"{su['status']}{gap}")
        m, g = su_m["mip"], su_m["greedy"]
        if m["status"] in ("optimal", "limit"):
            extra.append((f"demo {vv}|{aa}: the MIP's net gain more than {CONSERVATION_TOLERANCE_TRY} TRY "
                          "below greedy's", m["net_gain_try"] >= g["net_gain_try"] - CONSERVATION_TOLERANCE_TRY))
        print(f"  donor≥{vv:<3} receiver≤{label:<6} | " + "  ·  ".join(parts))

    def compare(a, b):
        for method in METHODS:
            oa, ba, ha = result[(*a, method)]
            ob_, bb, hb = result[(*b, method)]
            dn = diff(oa["net_gain_try"], ob_["net_gain_try"])
            print(f"  {method}: {a[0]}|{a[1]} → {b[0]}|{b[1]}: moves {s(oa['option_count'])} → "
                  f"{s(ob_['option_count'])} ({'+' if ob_['option_count'] >= oa['option_count'] else ''}"
                  f"{s(ob_['option_count'] - oa['option_count'])}) · "
                  f"units {s(oa['units_moved'])} → {s(ob_['units_moved'])} · net {tr_(oa['net_gain_try'])} → "
                  f"{tr_(ob_['net_gain_try'])} "
                  f"({'+' if dn >= 0 else ''}{tr_(dn)}, {'+' if dn >= 0 else ''}"
                  f"{pct(ratio(dn, oa['net_gain_try']))}) · capture Simple {pct(ba.capture, 2)} → "
                  f"{pct(bb.capture, 2)} · referee {pct(ha.capture, 2)} → {pct(hb.capture, 2)}")

    print("\n  (capture with two decimals in the comparisons: for differences that look equal at one decimal)")
    print("  the threshold lesson (opening the receiver cap):")
    compare((6, 0), (6, 6))
    print("  18/14 against 14/6:")
    compare((14, 6), (18, 14))


def profit_section(con, decision, p, greedy, mip_plan, candidates, ground: Ground, m_g, m_m,
                   plans: dict, extra: list) -> None:
    print("\n=== PROFIT ===")
    g = greedy.moves
    H = p.horizon_weeks

    strs = metrics.sell_through(con, decision)
    str_h = {(str(m), str(o)): v for m, o, v in zip(strs.store_id, strs.option_id, strs.sell_through)}
    sv = [str_h[(str(v), str(o))] for v, o in zip(g.donor, g.option_id) if (str(v), str(o)) in str_h]
    sa = [str_h[(str(a), str(o))] for a, o in zip(g.receiver, g.option_id) if (str(a), str(o)) in str_h]
    str_d, str_r = float(np.mean(sv)), float(np.mean(sa))
    str_gap = diff(str_d * 100, str_r * 100, 1)
    print(f"  STR (greedy reference plan, up to the decision): donor mean {pct(str_d)} ({len(sv)} moves) · "
          f"receiver mean {pct(str_r)} ({len(sa)} moves) · gap {s(str_gap, 1)} points")

    print("\n  what the model assumed — what the data said (greedy reference plan):")
    imp = implied_ratios(g, candidates, H)
    print(f"    the receiver sell ratio the model assumed: mean {pct(imp.p_receiver.mean())} · median "
          f"{pct(imp.p_receiver.median())} · at 100% {s((imp.p_receiver >= 1).sum())}/{s(len(imp))} moves")
    print(f"    the 'would have sold at the donor' ratio the model assumed: mean {pct(imp.p_donor.mean())} · "
          f"median {pct(imp.p_donor.median())} · at 0% {s((imp.p_donor <= 0).sum())}/{s(len(imp))} moves")
    ob, oh = m_g
    print(f"    realised p_receiver (moved goods that met a loss in the window): Lumoda (Simple) "
          f"{pct(ob.p_receiver)} · referee {pct(oh.p_receiver)}")
    print(f"    realised p_donor (share of the moved goods sold at the donor in the window, an upper bound): "
          f"{pct(ob.p_donor)}")
    mb, mh = m_m
    print(f"    MIP plan: p_receiver Simple {pct(mb.p_receiver)} · referee {pct(mh.p_receiver)} · "
          f"p_donor {pct(mb.p_donor)}")
    moved = measure.moved(con, g, decision)
    for name, kt in (("Simple", ground.simple), ("referee", ground.referee)):
        hb = p_receiver_per_move(moved, kt)
        print(f"    realised p_receiver per move ({name}): median {pct(hb.median())} · "
              f"70% and over {s((hb >= 0.7).sum())}/{s(len(hb))} moves ({pct((hb >= 0.7).mean())}) · "
              f"at 100% {s((hb >= 1).sum())} · at 0% {s((hb <= 0).sum())}")

    moves = profit.moves_with_prices(con, decision)
    units = int(moves.units.sum())
    routes = len(moves.groupby(["donor", "receiver"], observed=True))
    gross = float((moves.units * (moves.list_price - moves.cost_price)).sum())
    cost_value = float((moves.units * moves.cost_price).sum())
    list_value = float((moves.units * moves.list_price).sum())
    extra.append(("the profit moves equal the greedy reference plan (block set and units)",
                  plan_difference(moves, g)["same_goods"] and units == int(g.units.sum())))
    print(f"\n  gross profit (list − cost) {tr_(gross, 2)} · cost value (cost price) {tr_(cost_value, 2)}")
    print(f"  units moved {s(units)} · shipments {s(routes)} · list value {tr_(list_value, 2)} · "
          f"gross margin (gross profit / list) {pct(gross / list_value)}")
    option_n, r_min, r_max = con.execute(
        "select count(distinct option_id), min(cost_price / list_price), "
        "max(cost_price / list_price) from product").fetchone()
    ho = moves.cost_price / moves.list_price
    print(f"  cost/list ratio: {s(option_n, 0)} options {s(r_min, 3)} – {s(r_max, 3)} "
          f"(gross margin {pct(1 - r_max)} – {pct(1 - r_min)}) · in the moved goods {s(ho.min(), 3)} – "
          f"{s(ho.max(), 3)} (gross margin {pct(1 - ho.max())} – {pct(1 - ho.min())}) → the margin varies by product")

    print("\n  margin-weighted plan (w in gross profit: list − cost per unit):")
    df_margin = weighting.weigh(candidates, p, value="margin")
    wk = {(str(v), str(a), str(o)): w for v, a, o, w in
          zip(df_margin.donor, df_margin.receiver, df_margin.option_id, df_margin.w)}
    for method, revenue_plan in (("greedy", greedy), ("mip", mip_plan)):
        plan_k, su_k = evaluation.pipeline(con, decision, p, method, cache=CACHE, value="margin")
        plans[f"margin {method}"] = (plan_k.moves, su_k)
        hc, hk = revenue_plan.moves, plan_k.moves
        kc_rows = [(str(v), str(a), str(o)) for v, a, o in zip(hc.donor, hc.receiver, hc.option_id)]
        kc, kk = set(kc_rows), {(str(v), str(a), str(o))
                                for v, a, o in zip(hk.donor, hk.receiver, hk.option_id)}
        rc = len(hc.groupby(["donor", "receiver"], observed=True))
        # summed in the plan's row order (the Turkish edition sums over a set, whose order
        # varies from run to run; the printed value is rounded to the lira either way)
        revenue_margin = sum(wk[k] for k in kc_rows) - rc * p.route_fixed_cost_try
        dk = diff(revenue_margin, su_k["net_gain_try"])
        gap = f" · gap {s(su_k['gap_pct'], 2)}%" if su_k.get("gap_pct") is not None else ""
        print(f"    {method}: {s(len(hk))} moves · moves that differ from the revenue plan: only in the margin plan "
              f"{s(len(kk - kc))}, only in the revenue plan {s(len(kc - kk))} (shared {s(len(kk & kc))}) · "
              f"status {su_k['status']}{gap}")
        print(f"      net gain in margin terms: margin plan {tr_(su_k['net_gain_try'])} · the revenue plan "
              f"valued at margin {tr_(revenue_margin)} · difference {tr_(dk)} "
              f"({pct(ratio(dk, revenue_margin), 2)})")

    pr, pd_ = ob.p_receiver * 100, ob.p_donor * 100
    pr_ref = oh.p_receiver * 100
    nr, nd = profit.measured_point(pr), profit.measured_point(pd_)
    measured_gap = diff(pd_, pr, 1)
    print(f"\n  measured point: p_receiver {s(pr, 1)} · p_donor {s(pd_, 1)} · gap {s(measured_gap, 1)} points "
          f"(on the dial {nr} / {nd}) · with the referee p_receiver {s(pr_ref, 1)}, gap {s(diff(pd_, pr_ref, 1), 1)} points")
    print("  cost packages (profit.py; picking and carriage assumed, wear a field calibration):")
    for name in ("low", "medium", "high"):
        pk = profit.COST_PACKAGES[name]
        picking, carriage = pk.picking_unit_try * units, pk.carriage_route_try * routes
        wear = pk.wear_rate * cost_value
        at_measured = profit.compute(moves, pk, pr, pd_)
        at_dial = profit.compute(moves, pk, float(nr), float(nd))
        at_referee = profit.compute(moves, pk, pr_ref, pd_)
        print(f"    {name:7} picking {s(units)} units × {s(pk.picking_unit_try)} TRY = {tr_(picking)} · "
              f"carriage {s(routes)} shipments × {s(pk.carriage_route_try)} TRY = {tr_(carriage)} · wear "
              f"{s(pk.wear_rate * 100)}% × cost value = {tr_(wear)} · total "
              f"{tr_(rnd(picking) + rnd(carriage) + rnd(wear))}")
        print(f"            wear per unit {tr_(wear / units, 2)} (over five moves {tr_(5 * rnd(wear / units, 2), 2)}) · "
              f"break-even gap {s(at_measured['breakeven_gap_pts'], 1)} points · break-even receiver probability "
              f"(donor at {s(pd_, 1)}) {s(rnd(pd_, 1) + rnd(at_measured['breakeven_gap_pts'], 1), 1)}%")
        print(f"            net profit at the measured point {tr_(at_measured['net_profit_try'])} · on the dial ({nr}/{nd}) "
              f"{tr_(at_dial['net_profit_try'])} · with the referee's p_receiver {tr_(at_referee['net_profit_try'])} · "
              f"revenue effect (measured) {tr_(at_measured['revenue_effect_try'])}")
        print(f"            STR gap {s(str_gap, 1)} points vs break-even "
              f"{s(at_measured['breakeven_gap_pts'], 1)} · measured gap {s(measured_gap, 1)} points "
              f"{'≥' if measured_gap >= rnd(at_measured['breakeven_gap_pts'], 1) else '<'} break-even")

    content = profit.build(con, decision, ob)
    results = content["results"]
    nets = {k: v["summary"]["net_profit_try"] for k, v in results.items()}
    worst, best = min(nets, key=nets.get), max(nets, key=nets.get)
    profitable = sum(1 for v in nets.values() if v > 0)
    dials = [k["values"] for k in content["parameters"]]
    print(f"\n  profit grid: receiver {dials[0]} × donor {dials[1]} × package {len(dials[2])} = {len(nets)} cells · "
          f"profitable {profitable} · loss-making {len(nets) - profitable}")
    print(f"    worst cell {worst}: {tr_(nets[worst])} · best cell {best}: {tr_(nets[best])}")
    for package in ("low", "medium", "high"):
        kz = sum(1 for k, v in nets.items() if k.endswith(package) and v > 0)
        print(f"    {package}: profitable {kz}/{len(nets) // 3}")


def narrative_section(broken: int) -> None:
    """NARRATIVE ASSUMPTIONS: the hand-set numbers of articles 1 and 2 and what derives from them."""
    v = NARRATIVE_ASSUMPTIONS
    print("\n=== NARRATIVE ASSUMPTIONS ===")
    print("(the fiction's assumption, not from the data; recorded in the decision log if it changes)")
    for key, value in v.items():
        print(f"  {key}: {s(value)} (assumption)")
    hours = broken * v["minutes_per_pair"] / 60
    print(f"  total hours = broken {s(broken)} × {v['minutes_per_pair']} minutes / 60 = {s(hours, 1)} hours "
          f"(≈ {s(round(hours))} hours) · {s(ratio(hours, v['weekly_working_hours'], 1), 1)} times the weekly working hours")
    print(f"  pairs left = broken {s(broken)} − solved in the evening {v['pairs_solved_in_evening']} = "
          f"{s(broken - v['pairs_solved_in_evening'])}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    a = _parse(argv)
    missing = referee_missing(Path(a.referee))
    if missing:
        for m in missing:
            print(m, file=sys.stderr)
        return 1
    try:
        force = story.parse_story(a.story) if a.story else None
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    try:
        con = data.connect(a.db)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    p = REFERENCE
    decision = data.decision_date(con)
    data.views(con, decision)
    try:
        loss = prep.read_loss(OUTPUT, con, decision, p.measure_weeks)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1

    start_time = time.perf_counter()
    # the referee table is large: narrowed to the measurement window as soon as it is read
    unmet = referee.read(Path(a.referee))[UNMET]
    ws, we = measure.window(decision, p.measure_weeks)
    unmet = unmet.loc[(unmet["date"] >= pd.Timestamp(ws)) & (unmet["date"] < pd.Timestamp(we)),
                      ["date", "store_id", "product_id", UNMET]].reset_index(drop=True)

    # The whole report is written to a buffer; if conservation fails no line goes to stdout (buffered).
    code, text = buffered(lambda: _body(con, decision, p, loss, unmet, force))
    if code:
        return code
    sys.stdout.write(text)
    print(f"report time {time.perf_counter() - start_time:.0f} s", file=sys.stderr)
    return 0


def _denominators(ground: Ground) -> None:
    """The capture denominators: are Simple and the referee on the same cell universe,
    what is left outside."""
    print("\nmeasurement denominator (measurement window, units):")
    print(f"  Simple loss (inside the universe) {s(ground.simple.lost_sales.sum())} · Simple cells outside the "
          f"assortment {s(ground.simple_outside_assortment[0])} ({s(ground.simple_outside_assortment[1])} units)")
    print(f"  referee unmet demand: total {s(ground.referee_all.lost_sales.sum())} · online "
          f"{s(ground.referee_onl.lost_sales.sum())} · inside the universe {s(ground.referee_universe.lost_sales.sum())} · "
          f"inside the universe and the assortment (the referee denominator) {s(ground.referee.lost_sales.sum())} · "
          f"inside the universe, outside the assortment (not in the denominator) "
          f"{s(ground.referee_universe.lost_sales.sum() - ground.referee.lost_sales.sum())}")
    print(f"  referee / Simple denominator {s(ratio(ground.referee.lost_sales.sum(), ground.simple.lost_sales.sum()), 2)}")


def _body(con, decision: date, p: Parameters, loss: pd.DataFrame, unmet: pd.DataFrame,
          force) -> None:
    """Every section of the report, in order; conservation last (AssertionError if it fails)."""
    names = _store_names(con)
    v = data_section(con, decision, p)
    decision_section(con, decision, p)
    ground = Ground(con, decision, loss, unmet, p.measure_weeks)

    greedy, su_g = evaluation.pipeline(con, decision, p, "greedy", cache=CACHE)
    mip_plan, su_m = evaluation.pipeline(con, decision, p, "mip", cache=CACHE)
    data.views(con, decision)

    story_section(con, decision, p, loss, ground, greedy, mip_plan, force, names)

    # --- reference scenario
    data.views(con, decision)
    candidates = candidates_mod.generate(con, decision, p)
    df = weighting.weigh(candidates, p)
    capacity = candidates_mod.capacity_gap(con, decision, peak_weeks=p.peak_weeks)
    routes = set(zip(df.donor, df.receiver))
    block_k = len(df.groupby(["donor", "option_id"], observed=True))
    cap_k = df.receiver.nunique()
    n_var = len(df) + len(routes)
    print("\n=== REFERENCE SCENARIO (donor ≥ 6 · receiver cap off · minimum rate 1) ===")
    print(f"candidates: {s(len(df))} (positive score {s((df.w > 0).sum())}) · candidate donor stores "
          f"{s(df.donor.nunique())} · candidate receiving stores {s(df.receiver.nunique())} · candidate options "
          f"{s(df.option_id.nunique())}")
    print(f"triples the set leaves out: {s(v['upper_bound'])} − {s(len(df))} = {s(v['upper_bound'] - len(df))}")
    print(f"x variables {s(len(df))} + y variables {s(len(routes))} = {s(n_var)} binary variables")
    print(f"possible assignments 2^{s(n_var)} ≈ 10^{s(math.floor(n_var * math.log10(2)))}")
    print(f"constraints: block {s(block_k)} + capacity {s(cap_k)} + route link {s(len(df))} + shipment "
          f"{s(len(routes))} = {s(block_k + cap_k + len(df) + len(routes))}")
    _denominators(ground)

    broken_set = {(str(m), str(o)) for m, o in zip(v["broken"].store_id, v["broken"].option_id)}
    m_g, m_m = ground.measure(greedy.moves), ground.measure(mip_plan.moves)
    extra_g = plan_section("greedy", greedy, su_g, *m_g, broken_set, capacity, p, df)
    extra_m = plan_section("mip", mip_plan, su_m, *m_m, broken_set, capacity, p, df)

    step_section(len(df), greedy)
    difference_section(greedy, mip_plan, su_g, su_m, extra_g, extra_m, names, p)
    relaxed = lp_section(df, capacity, mip_plan, su_m, p)

    plans = {"greedy": (greedy.moves, su_g), "mip": (mip_plan.moves, su_m)}
    measurements = {"greedy simple": m_g[0], "greedy referee": m_g[1],
                    "mip simple": m_m[0], "mip referee": m_m[1]}
    c = greedy.counters
    tolerance = 1.0 + 1e-6 * abs(relaxed)        # TRY: the CBC log bound and the LP solution are rounded
    extra = [
        ("greedy counters: positive = block + capacity + selected",
         c["positive"] == c["block"] + c["capacity"] + c["selected"]),
        ("greedy counters: selected − minimum shipment = plan",
         c["selected"] - c["min_route_cut"] == len(greedy.moves)),
        ("reference: the MIP's net gain is not below greedy's",
         mip_plan.status not in ("optimal", "limit")
         or su_m["net_gain_try"] >= su_g["net_gain_try"] - CONSERVATION_TOLERANCE_TRY),
        ("the measurement's moved units = the summary's moved units (greedy)",
         m_g[0].units_moved == su_g["units_moved"]),
        ("the measurement's moved units = the summary's moved units (mip)",
         m_m[0].units_moved == su_m["units_moved"]),
        ("the referee and Simple denominators filtered with the same universe",
         m_g[0].denominator == float(ground.simple.lost_sales.sum())
         and m_g[1].denominator == float(ground.referee.lost_sales.sum())),
        ("printed net gain = printed Σw − routes × R (greedy)", extra_g["net_holds"]),
        ("printed net gain = printed Σw − routes × R (mip)", extra_m["net_holds"]),
        (f"LP relaxation ({relaxed:.2f}) ≥ CBC bound ({mip_plan.bound}) ≥ MIP objective ({mip_plan.objective:.2f})",
         mip_plan.bound is not None and relaxed + tolerance >= mip_plan.bound
         and mip_plan.bound + tolerance >= mip_plan.objective),
    ]

    profit_section(con, decision, p, greedy, mip_plan, candidates, ground, m_g, m_m, plans, extra)
    demo_section(con, decision, ground, plans, measurements, extra)
    narrative_section(len(v["broken"]))

    n = conservation(plans, measurements, ground.universe,
                     {"Simple": ground.simple, "referee": ground.referee}, p, extra)
    print("\n=== CONSERVATION ===")
    print(f"  {n} checks held (summary ↔ move table, recovered ≤ denominator, p ∈ [0, 1], "
          "denominators on the same universe, MIP ≥ greedy, LP ≥ CBC bound ≥ MIP)")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
