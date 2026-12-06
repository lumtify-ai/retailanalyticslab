"""The story (spec §6, §0/3): two navy jumpsuits, the Lumberjack Shirt, every arm's price path and result,
the one-option ε calculation (`output/story.json`).

    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python -m markdown_calendar.story [--scale SMALL]

This module is on the measurement side (`simulation.RUN_EXCLUDED`; `tests/test_leak.py` `MEASURE_MODULES`).
It runs no simulation: path 0's Lumoda run and the arms' runs must be in the cache and their measurements
in `game.json` (else `Missing`). It does not touch the world's hidden fields; the one-option calculation's
true ε comes from the `referee`.

**Scene** (`SCENE`, approved by the owner): SS25, `many` MDL0606-NVY (wave 1, all the goods from the
start), `few` MDL0605-NVY (wave 3, sells out early), `shirt` MDL0563-GRN (article 3's example). The SMALL
world has none of these options; `choose_scene` picks the same roles by rule (development only; the report
always prints SMALL as a draft): `many` the wave-1 option with the most dead stock, `few` the wave-3
option with the highest markdown-start STR, `shirt` the one with the most RPT after markdown − 28.

**From the published data** (the FULL published DuckDB, SMALL the published form of path 0's Lumoda;
`game.GamePath`): the profile (wave, list and cost price, supply: initial / RPT, the RPT orders), Monday
weeks from the launch week to exit + 84's (`weekly_series`: positive sales, the mainline and outlet lane
rate, physical store stock, outlet store stock, DC; weeks relative to the markdown week and the launch),
the stock on the decision day (the first Monday of the free window) and on the markdown day (the Monday of
the markdown week): physical stores (outlet excluded) / DC, Istanbul (city "Istanbul") / Anatolia and the
largest stores by stock (name, city), the markdown-start STR, the stock left 7 days before the exit
(store / DC), the dead stock in the DC at exit + 120, Lumoda's deepest rate and first week with a rate.
Shirt: Lumoda's STR (physical store gross sales ÷ what went from the DC to the stores, before the markdown
day; `LumodaMarkdown`'s definition) and the STR by supply, the RPT units and their delivery day relative to
the markdown day, the dead stock.

**From the arms** (path 0, SS25; `game.json` and the run cache): every arm's (Lumoda included) weekly
mainline rate on the three options (from the launch week to the exit week), the first week with a rate,
the deepest rate and the result (from the option table: sales to the exit, left at the exit, dead stock,
total revenue, markdown TRY, contribution); the arm's log row on the decision day. The lesson (`lesson`):
does `opt` mark `many` down before the day Lumoda's rule could start (markdown − 28); does it mark `few`
down before the exit. The Monday list (`monday_list`): the `opt` log, the decision day and the markdown
day. The distribution of the first markdown week (`markdown_weeks`): in every path 0 arm, both test
seasons, from the option table.

**The one-option ε calculation** (`elasticity_calculation`; article 4). `many`'s decision day, path 0. The
decision moment (`decision_moment`) is built from path 0 Lumoda run's tables into the `View` of the
engine's step 9 (until then SS25 is the same in every arm: no arm changes the rate before the decision
window, the RPT is the schedule): store stock = the Monday snapshot + what arrives that day − what leaves
that day before step 9; in transit = sent up to that day, arriving later (that day's replenishment and
manual transfer excluded); DC = the DC snapshot + that day's delivery (defectives deducted, with the
engine's largest-remainder split) + what arrives − the initial allocation; the sales history the positive
sales of the last 28 days; in-stock days in a physical cell from the `in_stock_days` count of the weekly
snapshots (days with sales are in stock, the rest of the count goes to the other days of the week), at
ONL from the day's DC snapshot. The `Forecaster` (every SS25 test option, ε̂ promotion, the arm's empty rate
history) gives the base demand and the sellable stock; `D` = the full-price demand to the exit. For four ε
(plain, markdown, promotion: learnt; true: the cell ε, `referee.oracle_input`) the clearance markdown
`1 − r = (D ÷ X0)^(1/ε)` (0 if D ≥ X0; on the ladder the step above) and the path `model.solve` proposes
with the same `d` and the same stock. Check: the same day's `opt_SS25` and `opt_trap_SS25` logs (sellable
stock in every option; rate, forecast sales, expected leftover in the scene option) must equal the result
of the rebuilt decision moment (the report's conservation).

**Order.** The largest stores break unit ties by store id; the fallback scene and the Monday list break
ties by option id; in canonical (Turkish) order (`ordering`).

`code`: this file, the case's simulation code digest and the measure code digest; the report rejects an
old record.
"""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from initial_allocation import engine
from retail_lab_data import glossary as _glossary

from markdown_calendar import constants, game, model, ordering, policy, referee, simulation, source
from markdown_calendar.forecast import SHARE_DAYS, Forecaster

_G = _glossary.load()
SCENE = {"many": "MDL0606-NVY", "few": "MDL0605-NVY", "shirt": "MDL0563-GRN"}
SEASON = "SS25"
RECORD_VERSION = 1
LARGEST_STORES = 5
LIST_ROWS = 10
OUTLET_DAYS = 84
DEAD_STOCK_DAYS = 120
EXIT_SNAPSHOT_DAYS = 7
LUMODA_BEFORE_DAYS = 28
ISTANBUL = _G.lookup("city", "İstanbul")
DC = _G.codes["location"][("word", "DEPO")]
INITIAL, REPEAT = (_G.value("siparis", "tip", v) for v in ("ilk", "rpt"))           # initial, repeat
MAINLINE, OUTLET = (_G.value("fiyat", "hat", v) for v in ("normal", "outlet"))
_DAY0 = pd.Timestamp(constants.DAY_ZERO)
_K = np.asarray(constants.STEPS, dtype=float)


def _shipment(*types: str) -> tuple[str, ...]:
    return tuple(_G.value("sevkiyat", "tip", t) for t in types)


# shipment types leaving before the engine's step 9 (markdown) (dongu.py steps 3–6)
_LEAVE_STORE_BEFORE = _shipment("geri_yonlendirme", "acilis_transferi", "kapanis_transferi", "outlet_akisi",
                                "stok_devri")
_LEAVE_DC_BEFORE = _shipment("ilk_dagitim", "acilis_transferi", "outlet_akisi")
_LEAVE_AFTER = _shipment("replenishment", "elle_transfer", "iade_depoya")
_RETURN_TO_DC = _G.value("sevkiyat", "tip", "iade_depoya")


class Missing(RuntimeError):
    """A run or measurement the story relies on is missing: the story starts no simulation (stderr, exit 1)."""


def code_digest() -> str:
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    h.update(simulation.case_code_digest().encode() + b"\0" + game.measure_code().encode())
    return h.hexdigest()


def _t(x) -> pd.Timestamp:
    return pd.Timestamp(x).normalize()


def _monday(t) -> pd.Timestamp:
    t = _t(t)
    return t - pd.Timedelta(np.timedelta64(t.weekday(), "D"))


def _day(t) -> int:
    return int((_t(t) - _DAY0).days)


def _iso(t) -> str | None:
    return None if t is None or pd.isna(t) else _t(t).date().isoformat()


def _f(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def largest_remainder(total: int, shares: np.ndarray) -> np.ndarray:
    """Splits `total` units into integers by the shares (largest remainder; on a tie the earlier index
    wins). A copy of v4 `plan.en_buyuk_kalan`, locked by a test (the story does not import the
    generator)."""
    shares = np.asarray(shares, dtype=float)
    if total <= 0 or shares.sum() <= 0:
        return np.zeros(len(shares), dtype=np.int64)
    target = total * shares / shares.sum()
    whole = np.floor(target).astype(np.int64)
    left = int(total - whole.sum())
    if left > 0:
        order = np.lexsort((np.arange(len(shares)), -(target - whole)))
        whole[order[:left]] += 1
    return whole


# ---------------------------------------------------------------------------
# From the published tables (a DuckDB connection)
# ---------------------------------------------------------------------------


def _query(con, sql: str, prm=()) -> pd.DataFrame:
    return con.execute(sql, list(prm)).df()


def profile(con, oid: str) -> dict:
    """The option's profile and supply (the days of the `season` table; delivered initial / RPT)."""
    u = _query(con, """
        select any_value(u.model_name::varchar) as model_name, any_value(u.colour::varchar) as colour,
               any_value(u.wave) as wave, any_value(u.list_price) as list_price, any_value(u.cost_price) as cost_price,
               any_value(u.category::varchar) as category, any_value(u.subcategory::varchar) as subcategory,
               any_value(u.season_code::varchar) as season, any_value(z.launch_date) as L,
               any_value(z.markdown_start) as I, any_value(z.exit_date) as C, count(*) as sku
        from product u join season z on z.season_code::varchar = u.season_code::varchar and z.wave = u.wave
        where u.option_id::varchar = ?""", [oid])
    if not len(u) or u["sku"].iloc[0] == 0:
        raise KeyError(f"no option: {oid}")
    r = u.iloc[0]
    po = _query(con, f"""
        select type::varchar as type, order_id::varchar as order_id, min(order_date) as ordered,
               min(actual_delivery) as delivered, sum(units) as units
        from purchase_order where option_id::varchar = ? and type::varchar in ('{INITIAL}', '{REPEAT}')
          and actual_delivery is not null group by 1, 2 order by 3, 2""", [oid])
    I = _t(r["I"])
    rpt = [{"ordered": _iso(x.ordered), "delivered": _iso(x.delivered), "units": int(x.units),
            "delivered_to_markdown_days": int((_t(x.delivered) - I).days),
            "ordered_to_markdown_days": int((_t(x.ordered) - I).days)}
           for x in po[po["type"] == REPEAT].itertuples()]
    L, C = _t(r["L"]), _t(r["C"])
    decision = max(I - pd.Timedelta(np.timedelta64(constants.EARLY_DAYS, "D")),
                   L + pd.Timedelta(np.timedelta64(constants.RPT_LAST_DAY, "D")))
    decision = decision + pd.Timedelta(np.timedelta64((7 - decision.weekday()) % 7, "D"))      # the first Monday
    return {"option_id": oid, "model_name": r["model_name"], "colour": r["colour"], "wave": int(r["wave"]),
            "list_price": float(r["list_price"]), "cost_price": float(r["cost_price"]), "category": r["category"],
            "subcategory": r["subcategory"], "season": r["season"], "launch": _iso(L), "markdown": _iso(I),
            "exit": _iso(C), "decision_day": _iso(decision), "markdown_monday": _iso(_monday(I)),
            "supply_initial": int(po.loc[po["type"] == INITIAL, "units"].sum()),
            "supply_rpt": int(po.loc[po["type"] == REPEAT, "units"].sum()), "rpt": rpt}


def weekly_series(con, oid: str, k: dict) -> list[dict]:
    """Monday weeks from the launch week to the week of exit + 84 (module note)."""
    L, I, C = _t(k["launch"]), _t(k["markdown"]), _t(k["exit"])
    start, last = _monday(L), _monday(C + pd.Timedelta(np.timedelta64(OUTLET_DAYS, "D")))
    weeks = pd.date_range(start, last, freq="7D")
    sal = _query(con, """
        select date_trunc('week', s.date::date) as h, sum(s.units) as units
        from sales s join product u on u.product_id::varchar = s.product_id::varchar
        where u.option_id::varchar = ? and s.units > 0 group by 1""", [oid])
    pri = _query(con, """
        select week_start::date as h, price_lane::varchar as lane, max(markdown_rate) as rate
        from price where option_id::varchar = ? group by 1, 2""", [oid])
    stk = _query(con, """
        select k.date::date as h, (m.type::varchar = 'Outlet') as outlet, sum(k.units) as units
        from stock k join product u on u.product_id::varchar = k.product_id::varchar
        join store m on m.store_id::varchar = k.store_id::varchar
        where u.option_id::varchar = ? and m.type::varchar <> 'Online' group by 1, 2""", [oid])
    dcs = _query(con, """
        select k.date::date as h, sum(k.units) as units from dc_stock k
        join product u on u.product_id::varchar = k.product_id::varchar where u.option_id::varchar = ? group by 1""",
                 [oid])

    def by_week(df, mask=None):
        df = df if mask is None else df[mask]
        return {_t(a): float(b) for a, b in zip(df["h"], df["units" if "units" in df else "rate"])}

    s, d = by_week(sal), by_week(dcs)
    st, ou = by_week(stk, ~stk["outlet"].astype(bool)), by_week(stk, stk["outlet"].astype(bool))
    fm, fo = by_week(pri, pri["lane"] == MAINLINE), by_week(pri, pri["lane"] == OUTLET)
    i0, l0 = _monday(I), _monday(L)
    return [{"week_start": _iso(h), "week": int((h - i0).days // 7), "launch_week": int((h - l0).days // 7),
             "sales": s.get(h, 0.0), "rate": fm.get(h), "outlet_rate": fo.get(h), "store_stock": st.get(h, 0.0),
             "outlet_stock": ou.get(h, 0.0), "dc": d.get(h, 0.0)} for h in weeks]


def stock_spread(con, oid: str, day, n: int = LARGEST_STORES) -> dict:
    """The physical store (outlet excluded) stock on the `day` Monday: Istanbul / Anatolia and the `n`
    largest stores; the DC. Unit ties break by store id in canonical order."""
    g = _t(day).date().isoformat()
    m = _query(con, f"""
        select k.store_id::varchar as store_id, any_value(m.name::varchar) as name, any_value(m.city::varchar) as city,
               sum(k.units) as units
        from stock k join product u on u.product_id::varchar = k.product_id::varchar
        join store m on m.store_id::varchar = k.store_id::varchar
        where u.option_id::varchar = ? and k.date::date = date '{g}' and m.type::varchar not in ('Outlet', 'Online')
        group by 1 order by 4 desc, {ordering.sql("store_id", "k.store_id::varchar")}""", [oid])
    d = _query(con, f"""
        select coalesce(sum(k.units), 0) as units from dc_stock k join product u on u.product_id::varchar = k.product_id::varchar
        where u.option_id::varchar = ? and k.date::date = date '{g}'""", [oid])
    ist = m["city"] == ISTANBUL
    return {"day": g, "store": float(m["units"].sum()), "dc": float(d["units"].iloc[0]),
            "istanbul": float(m.loc[ist, "units"].sum()), "anatolia": float(m.loc[~ist, "units"].sum()),
            "store_count": int((m["units"] > 0).sum()),
            "largest": [{"store_id": r.store_id, "name": r.name, "city": r.city, "units": float(r.units),
                         "istanbul": r.city == ISTANBUL} for r in m.head(n).itertuples()]}


def _dc_on(con, oid: str, day) -> float:
    g = _t(day).date().isoformat()
    return float(_query(con, f"""select coalesce(sum(k.units), 0) as a from dc_stock k join product u
        on u.product_id::varchar = k.product_id::varchar where u.option_id::varchar = ? and k.date::date = date '{g}'""",
                        [oid])["a"].iloc[0])


def _store_on(con, oid: str, day) -> float:
    g = _t(day).date().isoformat()
    return float(_query(con, f"""select coalesce(sum(k.units), 0) as a from stock k join product u
        on u.product_id::varchar = k.product_id::varchar where u.option_id::varchar = ? and k.date::date = date '{g}'""",
                        [oid])["a"].iloc[0])


def _last_day(con) -> pd.Timestamp:
    return _t(con.execute("select max(date) from dc_stock").fetchone()[0])


def sales_before(con, oid: str, day, physical: bool = False) -> float:
    g = _t(day).date().isoformat()
    extra = "and m.type::varchar <> 'Online'" if physical else ""
    return float(_query(con, f"""select coalesce(sum(s.units), 0) as a from sales s
        join product u on u.product_id::varchar = s.product_id::varchar join store m on m.store_id::varchar = s.store_id::varchar
        where u.option_id::varchar = ? and s.units > 0 and s.date::date < date '{g}' {extra}""", [oid])["a"].iloc[0])


def sent_to_stores(con, oid: str, day) -> float:
    """The units sent from the DC to the physical stores before `day` (the denominator of Lumoda's STR)."""
    g = _t(day).date().isoformat()
    return float(_query(con, f"""select coalesce(sum(v.units), 0) as a from shipment v
        join product u on u.product_id::varchar = v.product_id::varchar
        where u.option_id::varchar = ? and v.source::varchar = '{DC}' and v.destination::varchar not in ('{DC}', 'ONL')
          and v.date::date < date '{g}'""", [oid])["a"].iloc[0])


def _lumoda_rate(series: list[dict], k: dict) -> dict:
    in_season = [r for r in series if r["week_start"] < k["exit"] and r["rate"] is not None]
    with_rate = [r for r in in_season if r["rate"] > 0]
    return {"deepest": max((r["rate"] for r in in_season), default=0.0),
            "first_markdown_week": with_rate[0]["week"] if with_rate else None}


def jumpsuit(con, oid: str) -> dict:
    """A jumpsuit's story (module note)."""
    k = profile(con, oid)
    series = weekly_series(con, oid, k)
    I, C = _t(k["markdown"]), _t(k["exit"])
    supply = k["supply_initial"] + k["supply_rpt"]
    snap = C - pd.Timedelta(np.timedelta64(EXIT_SNAPSHOT_DAYS, "D"))
    dead = min(C + pd.Timedelta(np.timedelta64(DEAD_STOCK_DAYS, "D")), _last_day(con))
    sb = sales_before(con, oid, I)
    return {**k, "supply": supply, "weekly": series, "sales_before": sb, "str_markdown": 100.0 * sb / supply if supply else 0.0,
            "decision_stock": stock_spread(con, oid, k["decision_day"]),
            "markdown_stock": stock_spread(con, oid, k["markdown_monday"]),
            "exit_left": {"store": _store_on(con, oid, snap), "dc": _dc_on(con, oid, snap)},
            "dead_stock": _dc_on(con, oid, dead), "lumoda": _lumoda_rate(series, k)}


def shirt(con, oid: str) -> dict:
    """The Lumberjack Shirt: Lumoda's blind spot (module note)."""
    k = profile(con, oid)
    I, C = _t(k["markdown"]), _t(k["exit"])
    supply = k["supply_initial"] + k["supply_rpt"]
    phys, sent, every = sales_before(con, oid, I, physical=True), sent_to_stores(con, oid, I), sales_before(con, oid, I)
    series = weekly_series(con, oid, k)
    dead = min(C + pd.Timedelta(np.timedelta64(DEAD_STOCK_DAYS, "D")), _last_day(con))
    return {**k, "supply": supply, "sales_before_physical": phys, "sent_to_stores": sent, "sales_before": every,
            "str_lumoda": phys / sent if sent else 0.0, "str_supply": every / supply if supply else 0.0,
            "dead_stock": _dc_on(con, oid, dead), "weekly": series, "lumoda": _lumoda_rate(series, k)}


def choose_scene(con, season: str = SEASON) -> dict:
    """The scene's options: `SCENE` if in the world; else (SMALL) fallbacks by rule (module note)."""
    present = set(_query(con, "select distinct option_id::varchar as o from product")["o"])
    if all(o in present for o in SCENE.values()):
        return dict(SCENE)
    s = season.replace("'", "")
    t = _query(con, f"""
        with u as (select u.product_id::varchar as product_id, u.option_id::varchar as option_id, u.wave,
                          cast(z.markdown_start as date) as I, cast(z.exit_date as date) as C
                   from product u join season z on z.season_code::varchar = u.season_code::varchar and z.wave = u.wave
                   where u.line::varchar = '{constants.LINE}' and u.season_code::varchar = '{s}'),
        su as (select u.option_id, sum(s.units) as supply,
                      sum(case when s.type::varchar = '{REPEAT}' and cast(s.actual_delivery as date) >= u.I - interval 28 day
                               then s.units else 0 end) as late
               from purchase_order s join u on s.product_id::varchar = u.product_id
               where s.type::varchar in ('{INITIAL}', '{REPEAT}') and s.actual_delivery is not null group by 1),
        sa as (select u.option_id, sum(case when s.units > 0 and s.date::date < u.I then s.units else 0 end) as before
               from sales s join u on s.product_id::varchar = u.product_id group by 1),
        de as (select u.option_id, sum(k.units) as dead from dc_stock k join u on k.product_id::varchar = u.product_id
               where k.date::date = least(u.C + interval 120 day, (select max(date)::date from dc_stock)) group by 1)
        select o.option_id, o.wave, coalesce(su.supply, 0) as supply, coalesce(su.late, 0) as late,
               coalesce(sa.before, 0) as before, coalesce(de.dead, 0) as dead
        from (select option_id, any_value(wave) as wave from u group by 1) o
        left join su using (option_id) left join sa using (option_id) left join de using (option_id)
        order by {ordering.sql("option_id", "option_id")}""")
    t["str"] = np.where(t["supply"] > 0, t["before"] / t["supply"].where(t["supply"] > 0, 1), 0.0)
    d1, d3 = t[t["wave"] == 1], t[t["wave"] == 3]
    many = ordering.sort_frame(d1, ["dead", ("option_id", "option_id")], ascending=[False, True])["option_id"].iloc[0]
    few = ordering.sort_frame(d3[d3["option_id"] != many], ["str", ("option_id", "option_id")],
                              ascending=[False, True])["option_id"].iloc[0]
    rest = t[~t["option_id"].isin([many, few])]
    sh = ordering.sort_frame(rest, ["late", ("option_id", "option_id")], ascending=[False, True])["option_id"].iloc[0]
    return {"many": many, "few": few, "shirt": sh}


# ---------------------------------------------------------------------------
# The decision moment (from path 0 Lumoda run's tables)
# ---------------------------------------------------------------------------


class _Window:
    """A view of a `[day, C]` history array keeping only the days `[start, start + W)`: `x[a:b, cells]`."""

    def __init__(self, start: int, array: np.ndarray):
        self.start, self.array = int(start), array

    def __getitem__(self, key):
        row, column = key
        if not isinstance(row, slice) or row.step not in (None, 1):
            raise TypeError("only a contiguous day slice")
        a, b = int(row.start), int(row.stop)
        if a < self.start or b > self.start + len(self.array):
            raise IndexError(f"outside the history window [{self.start}, {self.start + len(self.array)}): [{a}, {b})")
        return self.array[a - self.start:b - self.start][:, column]


def find_cell(w, store_id, product_id) -> np.ndarray:
    """(store_id, product_id) → world cell index (−1 if none)."""
    S = len(w.products)
    m = pd.Index(w.stores["store_id"].astype(str)).get_indexer(pd.Series(store_id).astype(str))
    s = pd.Index(w.products["product_id"].astype(str)).get_indexer(pd.Series(product_id).astype(str))
    key = np.asarray(w.cell_store, dtype=np.int64) * S + np.asarray(w.cell_sku, dtype=np.int64)
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    k = np.where((m >= 0) & (s >= 0), m.astype(np.int64) * S + s, -1)
    i = np.minimum(np.searchsorted(ordered, k), len(ordered) - 1)
    return np.where((k >= 0) & (ordered[i] == k), order[i], -1)


def _days(column) -> np.ndarray:
    t = pd.to_datetime(pd.Series(column)).to_numpy().astype("datetime64[D]")
    g = (t - np.datetime64(constants.DAY_ZERO, "D")).astype(np.int64)
    return np.where(np.isnat(t), np.iinfo(np.int64).min, g)


def decision_moment(run, w, day: int, test_idx) -> SimpleNamespace:
    """The engine's step-9 (markdown) `View` on the `day` Monday, on the test options' cells (module note).
    The result carries the fields the `Forecaster` reads; the history arrays keep only the last 28 days."""
    day = int(day)
    if (day + _DAY0.weekday()) % 7:
        raise ValueError(f"the decision moment must be a Monday: day {day}")
    test_idx = np.asarray(test_idx, dtype=np.int64)
    S, C, O = len(w.products), len(w.cell_store), len(w.options)
    so = np.asarray(w.sku_option, dtype=np.int64)
    sku_test = np.isin(so, test_idx)
    product_id = w.products["product_id"].astype(str).to_numpy()
    skus = product_id[sku_test]
    sku_ix = pd.Index(product_id)
    online = np.asarray(w.cell_online, dtype=bool)
    cs = np.asarray(w.cell_sku, dtype=np.int64)
    start = day - SHARE_DAYS

    # The sales history (positive sales = gross; substitution included)
    s = run.table("sales", ["date", "store_id", "product_id", "units"], products=skus)
    g = _days(s["date"])
    a = s["units"].to_numpy(dtype=np.int64)
    m = (a > 0) & (g >= start) & (g < day)
    c = find_cell(w, s["store_id"][m], s["product_id"][m])
    if (c < 0).any():
        raise ValueError("decision moment: a sales row with no cell")
    sales = np.zeros((SHARE_DAYS, C), dtype=np.int64)
    np.add.at(sales, (g[m] - start, c), a[m])
    del s

    # In-stock days: in a physical cell the weekly snapshot's in_stock_days count, at ONL the day's DC snapshot
    in_stock = np.zeros((SHARE_DAYS, C), dtype=bool)
    st = run.table("stock", ["date", "store_id", "product_id", "units", "in_stock_days"], products=skus)
    sg = _days(st["date"])
    for p in range(start + 7, day + 1, 7):
        r = st[sg == p]
        hc = find_cell(w, r["store_id"], r["product_id"])
        count = np.zeros(C, dtype=np.int64)
        np.add.at(count, hc[hc >= 0], r["in_stock_days"].to_numpy(dtype=np.int64)[hc >= 0])
        block = slice(p - 7 - start, p - start)
        sold = sales[block] > 0
        in_stock[block] |= sold
        left = count - sold.sum(0)
        phys = ~online
        if (left[phys] < 0).any():
            raise ValueError(f"decision moment: in the {p} snapshot the in-stock days are fewer than the days with sales")
        for i in range(6, -1, -1):                   # the remaining in-stock days from the week's last days
            extra = phys & (left > 0) & ~in_stock[block][i]
            in_stock[p - 7 - start + i, extra] = True
            left = left - extra
    dp = run.table("dc_stock", ["date", "product_id", "units"], products=skus)
    dg = _days(dp["date"])
    on_c = np.flatnonzero(online & np.isin(cs, np.flatnonzero(sku_test)))
    for i in range(SHARE_DAYS):
        r = dp[dg == start + i]
        full = np.zeros(S, dtype=bool)
        full[sku_ix.get_indexer(r["product_id"].astype(str))[r["units"].to_numpy() > 0]] = True
        in_stock[i, on_c] |= full[cs[on_c]]
        in_stock[i, on_c] |= sales[i, on_c] > 0

    # Store stock, in transit, DC (step 9)
    store = np.zeros(C, dtype=np.int64)
    r = st[sg == day]
    hc = find_cell(w, r["store_id"], r["product_id"])
    np.add.at(store, hc[hc >= 0], r["units"].to_numpy(dtype=np.int64)[hc >= 0])
    sv = run.table("shipment", ["date", "arrival_date", "source", "destination", "product_id", "units", "type"],
                   products=skus)
    t0, t1 = _days(sv["date"]), _days(sv["arrival_date"])
    src, dst, kind = (sv[x].astype(str).to_numpy() for x in ("source", "destination", "type"))
    units = sv["units"].to_numpy(dtype=np.int64)
    arrives = t1 > np.iinfo(np.int64).min
    come = arrives & (t1 == day) & (dst != DC)
    hc = find_cell(w, dst[come], sv["product_id"][come])
    np.add.at(store, hc[hc >= 0], units[come][hc >= 0])
    leave = (t0 == day) & (src != DC) & np.isin(kind, _LEAVE_STORE_BEFORE)
    hc = find_cell(w, src[leave], sv["product_id"][leave])
    np.subtract.at(store, hc[hc >= 0], units[leave][hc >= 0])
    in_transit = np.zeros(C, dtype=np.int64)
    road = arrives & (dst != DC) & (t1 > day) & ((t0 < day) | ((t0 == day) & ~np.isin(kind, _LEAVE_AFTER)))
    hc = find_cell(w, dst[road], sv["product_id"][road])
    np.add.at(in_transit, hc[hc >= 0], units[road][hc >= 0])

    dc = np.zeros(S, dtype=np.int64)
    r = dp[dg == day]
    np.add.at(dc, sku_ix.get_indexer(r["product_id"].astype(str)), r["units"].to_numpy(dtype=np.int64))
    po = run.table("purchase_order", ["order_id", "product_id", "actual_delivery", "units"], products=skus)
    po = po[_days(po["actual_delivery"]) == day]
    if len(po):
        qc = run.table("quality_control", ["order_id", "defective"])
        defective = dict(zip(qc["order_id"].astype(str), qc["defective"].astype(int)))
        for oid, group in po.groupby(po["order_id"].astype(str)):
            ix = sku_ix.get_indexer(group["product_id"].astype(str))
            order = np.argsort(ix, kind="stable")
            ix, un = ix[order], group["units"].to_numpy(dtype=np.int64)[order]
            dc[ix] += un - largest_remainder(int(defective.get(oid, 0)), un)
    into = arrives & (t1 == day) & (dst == DC) & ~((t0 == day) & (kind == _RETURN_TO_DC))
    np.add.at(dc, sku_ix.get_indexer(sv["product_id"][into].astype(str)), units[into])
    dleave = (t0 == day) & (src == DC) & np.isin(kind, _LEAVE_DC_BEFORE)
    np.subtract.at(dc, sku_ix.get_indexer(sv["product_id"][dleave].astype(str)), units[dleave])

    # Open orders (the open copy of the View; the Forecaster counts them in the sellable stock, R28): placed
    # before today (today's RPT is step 7, after the View), not delivered today or before
    op = run.table("purchase_order", ["order_id", "option_id", "product_id", "order_date", "planned_delivery",
                                      "actual_delivery", "units"], products=skus)
    t_ord, t_act = _days(op["order_date"]), _days(op["actual_delivery"])
    op = op[(t_ord < day) & ((t_act > day) | (t_act == np.iinfo(np.int64).min))]
    opt_ix = pd.Index(w.options["option_id"].astype(str))
    open_orders = tuple(
        {"option": int(opt_ix.get_loc(str(group["option_id"].iloc[0]))),
         "planned_day": int(_days(group["planned_delivery"].iloc[:1])[0]),
         "skus": sku_ix.get_indexer(group["product_id"].astype(str)),
         "units": group["units"].to_numpy(dtype=np.int64)}
        for _oid, group in op.groupby(op["order_id"].astype(str), sort=True))

    return SimpleNamespace(world=w, day=day, date=_DAY0 + pd.Timedelta(np.timedelta64(day, "D")),
                           store_stock=store, dc_stock=dc, in_transit=in_transit,
                           sales_history=_Window(start, sales), in_stock_history=_Window(start, in_stock),
                           before_sales_history=None, price_history=None, price_rate=np.zeros((O, 3)),
                           open_orders=open_orders)


def clearance_markdown(demand: float, stock: float, eps: float) -> float:
    """`1 − r = (demand ÷ stock)^(1/ε)`: if demand at full price does not clear the stock, the markdown that
    clears it; 0 if demand ≥ stock (undefined for ε ≤ 0: NaN)."""
    if stock <= 0 or demand >= stock:
        return 0.0
    if eps <= 0:
        return float("nan")
    return float(1.0 - (demand / stock) ** (1.0 / eps))


def _empty_history(o):
    return np.zeros(0, dtype=np.int64), np.zeros(0)


def _decide(t: Forecaster, view, o: int, list_price: float, markdown: int, exit_: int, eps, salvage: float) -> dict:
    """The steps of `Optimisation._decide` for one option (the free mode, k0 = 0): forecast + DP."""
    horizon = np.arange(int(view.day), int(exit_))
    cell, d = t.base_demand(view, o, horizon)
    X0, share = t.sellable(view, o, cell, d)
    multiplier, effective = t.multiplier(view, o, horizon, eps)
    z = model.solve(d, share, X0, list_price, multiplier, effective, 0, policy.allowed(horizon, markdown, 0.0),
                    t.return_share(view, o, cell, d), salvage)
    return {"cell": cell, "d": d, "X0": float(X0), "share": share, "demand": float(np.asarray(d).sum()),
            "steps": [float(_K[k]) for k in z.steps], "rate": float(_K[z.steps[0]]),
            "forecast_sales": float(z.expected_sales.sum()), "expected_left": float(z.expected_left),
            "expected_revenue": float(z.expected_revenue)}


def _log_row(run, day: int, o: int) -> dict | None:
    k = (run.logs or {}).get("markdown")
    if k is None or list(k.columns) != list(policy.LOG_COLUMNS):
        return None
    r = k[(k["day"] == day) & (k["option"] == o)]
    return None if not len(r) else {c: float(r[c].iloc[0]) for c in policy.LOG_COLUMNS[2:]}


def elasticity_calculation(P: game.GamePath, lumoda, runs: dict, oid: str) -> dict:
    """The one-option ε calculation and the check of the decision moment (module note). `runs`: arm → lazy
    run record."""
    w = P.w
    opt = w.options
    o = int(np.flatnonzero(opt["option_id"].astype(str).to_numpy() == oid)[0])
    idx = P.test_idx(SEASON)
    day = int(source.decision_window(opt, np.array([o]), "free")[0])
    list_price = float(opt["list_price"].iloc[o])
    markdown, exit_ = int(opt["markdown_day"].iloc[o]), int(opt["exit_day"].iloc[o])
    lt = P.learnt(SEASON)
    g = decision_moment(lumoda, w, day, idx)
    category = str(opt["category"].iloc[o])
    t = Forecaster(lt, idx, eps=lt.eps_promotion, rate_history=_empty_history)
    main = _decide(t, g, o, list_price, markdown, exit_, t.option_eps(g, o), lt.salvage)
    true_input = referee.oracle_input(w, [o], horizon=np.array([day]))
    eps_true = true_input.eps
    if not np.array_equal(true_input.cell, main["cell"]):
        raise ValueError("the true ε cells do not match the forecaster's cells")
    Dc = np.asarray(main["d"]).sum(0)
    eps_mean = float((Dc * eps_true).sum() / Dc.sum()) if Dc.sum() > 0 else float(eps_true.mean())
    sources = [("plain", lt.eps_plain, lt.eps_plain), ("markdown", lt.eps(category, "markdown"), lt.eps(category, "markdown")),
               ("promotion", lt.eps(category), lt.eps(category)), ("true", eps_mean, eps_true)]
    rows = []
    for name, value, dp_eps in sources:
        if name == "promotion":
            z = main
        else:
            multiplier, effective = t.multiplier(g, o, np.arange(day, exit_), dp_eps)
            zz = model.solve(main["d"], main["share"], main["X0"], list_price, multiplier, effective, 0,
                             policy.allowed(np.arange(day, exit_), markdown, 0.0),
                             t.return_share(g, o, main["cell"], main["d"]), lt.salvage)
            z = {"steps": [float(_K[k]) for k in zz.steps], "rate": float(_K[zz.steps[0]]),
                 "forecast_sales": float(zz.expected_sales.sum()), "expected_left": float(zz.expected_left),
                 "expected_revenue": float(zz.expected_revenue)}
        raw = clearance_markdown(main["demand"], main["X0"], float(value))
        rows.append({"name": name, "eps": float(value), "clearance_raw": _f(raw),
                     "clearance_step": None if math.isnan(raw) else float(policy.to_ladder(raw)),
                     "dp_rate": z["rate"], "dp_path": z["steps"], "dp_left": z["expected_left"],
                     "dp_sales": z["forecast_sales"], "dp_revenue": z["expected_revenue"]})

    # The check: the same day's arm logs
    checks = {}
    for arm, table in (("opt", lt.eps_promotion), ("opt_trap", lt.eps_markdown)):
        k = runs.get(arm)
        if k is None:
            continue
        tt = t if arm == "opt" else Forecaster(lt, idx, eps=table, rate_history=_empty_history)
        z = main if arm == "opt" else _decide(tt, g, o, list_price, markdown, exit_, tt.option_eps(g, o), lt.salvage)
        log = k.logs["markdown"]
        today = log[log["day"] == day]
        x_equal = []
        for oo, sel in zip(today["option"].to_numpy(dtype=np.int64), today["sellable"].to_numpy(dtype=float)):
            h, dd = tt.base_demand(g, int(oo), np.arange(day, int(opt["exit_day"].iloc[int(oo)])))
            x_equal.append(bool(np.isclose(tt.sellable(g, int(oo), h, dd)[0], sel, rtol=1e-9, atol=1e-6)))
        r = _log_row(k, day, o) or {}
        checks[arm] = {"log": r, "computed": {"rate": z["rate"], "sellable": z["X0"], "forecast_sales": z["forecast_sales"],
                                             "expected_left": z["expected_left"]},
                       "sellable_options": len(x_equal), "sellable_equal": int(sum(x_equal)),
                       "equal": bool(r) and all(np.isclose(r[c], v, rtol=1e-9, atol=1e-6) for c, v in
                                                (("rate", z["rate"]), ("sellable", z["X0"]),
                                                 ("forecast_sales", z["forecast_sales"]),
                                                 ("expected_left", z["expected_left"]))) and all(x_equal)}
    decisions = {arm: (_log_row(k, day, o) or {}).get("rate") for arm, k in runs.items()}
    return {"option_id": oid, "day": _iso(_DAY0 + pd.Timedelta(np.timedelta64(day, "D"))),
            "weeks_to_markdown": (day - (markdown - (markdown + _DAY0.weekday()) % 7)) // 7,
            "sellable": main["X0"], "demand": main["demand"], "list_price": list_price, "salvage": float(lt.salvage),
            "category": category, "eps_rows": rows, "checks": checks, "arm_decisions": decisions,
            "learnt": lt.identity()}


# ---------------------------------------------------------------------------
# The arms
# ---------------------------------------------------------------------------


def _run_record(setup: game.Setup, e: dict):
    folder = engine._folder(setup.cache, e["name"], e["key"])
    return engine._read_lazy(folder, e["key"]) if (folder / "meta.json").is_file() else None


def _price_path(run, w, oid: str, k: dict) -> list[dict]:
    f = run.table("price", ["week_start", "option_id", "price_lane", "markdown_rate"])
    f = f[(f["option_id"].astype(str) == oid) & (f["price_lane"].astype(str) == MAINLINE)]
    h = pd.to_datetime(f["week_start"]).dt.normalize()
    rate = dict(zip(h, f["markdown_rate"].astype(float)))
    i0, L, C = _monday(k["markdown"]), _monday(k["launch"]), _t(k["exit"])
    return [{"week": int((x - i0).days // 7), "rate": float(rate.get(x, 0.0))}
            for x in pd.date_range(L, C - pd.Timedelta(np.timedelta64(1, "D")), freq="7D")]


RESULT_COLUMNS = ("supply_units", "sales_to_exit", "sales_to_markdown", "exit_left_store_units", "exit_left_dc_units",
                  "dead_stock_units", "season_revenue", "outlet_revenue", "markdown_try", "supply_cost")


def arm_paths(setup: game.Setup, record: dict, scene: dict, profiles: dict) -> tuple[dict, dict, list]:
    """(arm → option → {price path, result, decision-day log}, arm → lazy run, missing arms)."""
    runs = record.get("runs", {})
    w = engine.world(setup.scale)
    opt_ids = w.options["option_id"].astype(str).to_numpy()
    result, records, missing = {}, {}, []
    for arm in (game.LUMODA, *game.PATH0_ARMS):
        name = game.run_name(0, arm) if arm == game.LUMODA else game.run_name(0, arm, SEASON)
        e = runs.get(name)
        k = _run_record(setup, e) if e else None
        if e is None or k is None or e.get("measure_code") != game.measure_code():
            missing.append(name)
            continue
        tab = e["option_table"][SEASON] if arm == game.LUMODA else e["option_table"]
        t = pd.read_parquet(Path(setup.output) / tab).set_index("option_id")
        arm_s = {}
        for role, oid in scene.items():
            kn = profiles[role]
            path = _price_path(k, w, oid, kn)
            with_rate = [r for r in path if r["rate"] > 0]
            r = t.loc[oid]
            o = int(np.flatnonzero(opt_ids == oid)[0])
            arm_s[role] = {"price_path": path, "first_markdown_week": with_rate[0]["week"] if with_rate else None,
                           "deepest": max((x["rate"] for x in path), default=0.0),
                           "result": {c: float(r[c]) for c in RESULT_COLUMNS},
                           "decision_day_log": None if arm == game.LUMODA else _log_row(k, _day(kn["decision_day"]), o)}
            s = arm_s[role]["result"]
            s["total_revenue"] = s["season_revenue"] + s["outlet_revenue"]
            s["contribution"] = s["total_revenue"] - s["supply_cost"]
            s["exit_left_units"] = s["exit_left_store_units"] + s["exit_left_dc_units"]
        result[arm] = {"run": name, "key": e["key"], "options": arm_s}
        records[arm] = k
    return result, records, missing


def markdown_weeks(setup: game.Setup, record: dict) -> dict:
    """arm → test season → the distribution of the first week with a rate (from the option table; the week
    relative to the markdown week): `{"week": {"−8": n, ...}, "none": n, "options": n}`. An (arm, season)
    with a missing record or measurement is left out."""
    runs = record.get("runs", {})
    out: dict = {}
    for arm in (game.LUMODA, *game.PATH0_ARMS):
        for z in constants.TEST_SEASONS:
            name = game.run_name(0, arm) if arm == game.LUMODA else game.run_name(0, arm, z)
            e = runs.get(name)
            if e is None or e.get("measure_code") != game.measure_code():
                continue
            tab = e["option_table"][z] if arm == game.LUMODA else e["option_table"]
            path = Path(setup.output) / tab
            if not path.is_file():
                continue
            t = pd.read_parquet(path, columns=["first_markdown_day", "markdown_week_day"])
            known = t["first_markdown_day"].notna()
            h = ((t.loc[known, "first_markdown_day"] - t.loc[known, "markdown_week_day"]) // 7).astype(int)
            out.setdefault(arm, {})[z] = {"week": {str(int(k)): int(v) for k, v in h.value_counts().sort_index().items()},
                                          "none": int((~known).sum()), "options": int(len(t))}
    return out


def monday_list(run, w, day: int, n: int = LIST_ROWS) -> dict:
    """The arm's `day` log: the number of options deciding, those with a rate > 0 and the `n` rows with the
    largest sellable stock (ties by option id in canonical order)."""
    k = run.logs["markdown"]
    r = k[k["day"] == day].copy()
    ids = w.options["option_id"].astype(str).to_numpy()
    r["option_id"] = ids[r["option"].to_numpy(dtype=np.int64)]
    r = ordering.sort_frame(r, ["sellable", ("option_id", "option_id")], ascending=[False, True])
    return {"day": _iso(_DAY0 + pd.Timedelta(np.timedelta64(int(day), "D"))), "options": int(len(r)),
            "marked_down": int((r["rate"] > 0).sum()),
            "rates": {f"{x:.2f}": int(m) for x, m in r["rate"].round(4).value_counts().sort_index().items()},
            "rows": [{"option_id": x.option_id, "rate": float(x.rate), "forecast_sales": float(x.forecast_sales),
                      "sellable": float(x.sellable), "expected_left": float(x.expected_left)}
                     for x in r.head(n).itertuples()]}


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build(setup: game.Setup) -> dict:
    if not setup.game_path.is_file():
        raise Missing(f"no {setup.game_path}: first python -m markdown_calendar.game grid --block path0")
    record = json.loads(setup.game_path.read_text(encoding="utf-8"))
    h = simulation.prepare(simulation.lumoda_name(0), None, 0, setup.scale, parameters={}, rpt_schedule=None,
                           n_days=setup.n_days)
    if not simulation.in_cache(h, setup.cache):
        raise Missing(f"path 0's Lumoda run ({h.name}_{h.key[:20]}) is not in the cache: the story starts no simulation")
    P = game.GamePath(0, setup)
    lumoda = P.lumoda
    with tempfile.TemporaryDirectory(prefix="markdown_story_") as folder:
        con, _ = P._connection(Path(folder))
        try:
            scene = choose_scene(con)
            jumpsuits = {role: jumpsuit(con, scene[role]) for role in ("many", "few")}
            sh = shirt(con, scene["shirt"])
        finally:
            con.close()
    profiles = {**jumpsuits, "shirt": sh}
    arms, runs, missing = arm_paths(setup, record, scene, profiles)
    if runs.get("opt") is None:
        raise Missing("the opt_SS25 run is not in the cache or not in game.json with today's measure code")
    w = P.w
    many = jumpsuits["many"]
    I_day = _day(many["markdown"])
    elasticity = elasticity_calculation(P, lumoda, {k: v for k, v in runs.items() if k != game.LUMODA}, scene["many"])
    lumoda_start = I_day - LUMODA_BEFORE_DAYS
    i0 = I_day - (I_day + _DAY0.weekday()) % 7
    opt_paths = arms["opt"]["options"]
    first_many = opt_paths["many"]["first_markdown_week"]
    lesson = {"many_opt_first_markdown_week": first_many, "lumoda_start_week": (lumoda_start - i0) // 7,
              "many_before_lumoda": first_many is not None and i0 + 7 * first_many < lumoda_start,
              "many_before_markdown": first_many is not None and first_many < 0,
              "few_opt_marked_down": opt_paths["few"]["first_markdown_week"] is not None,
              "few_opt_first_markdown_week": opt_paths["few"]["first_markdown_week"]}
    mlist = {"decision_day": monday_list(runs["opt"], w, _day(many["decision_day"])),
             "markdown_day": monday_list(runs["opt"], w, _day(many["markdown_monday"]))}
    window = int(source.decision_window(w.options, np.flatnonzero(
        w.options["option_id"].astype(str).to_numpy() == scene["many"]), "free")[0])
    return {"version": RECORD_VERSION, "code": code_digest(), "scale": setup.scale, "season": SEASON, "scene": scene,
            "scene_fallback": scene != SCENE, "lumoda_key": lumoda.meta["key"],
            "measure_code": game.measure_code(), "jumpsuits": jumpsuits, "shirt": sh, "arms": arms,
            "missing_arms": missing, "elasticity": elasticity, "lesson": lesson, "monday_list": mlist,
            "markdown_weeks": markdown_weeks(setup, record),
            "decision_day_consistent": _iso(_DAY0 + pd.Timedelta(np.timedelta64(window, "D"))) == many["decision_day"]}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else float(x)
    return x


def target(setup: game.Setup) -> Path:
    return Path(setup.output) / "story.json"


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="python -m markdown_calendar.story", description=__doc__.splitlines()[0])
    p.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    a = p.parse_args(argv)
    s = game._setup(a.scale)
    setup = game.Setup(scale=s.scale, output=s.output, progress=False)
    try:
        h = build(setup)
    except Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    path = target(setup)
    path.write_text(json.dumps(_jsonable(h), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    e = h["elasticity"]
    print(f"story: scene {h['scene']}, missing arms {h['missing_arms'] or 'none'}, decision moment check "
          f"{ {k: v['equal'] for k, v in e['checks'].items()} }, lesson {h['lesson']} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
