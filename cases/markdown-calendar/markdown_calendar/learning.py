"""Learning: once, from the published rows before the test season's earliest decision day (spec
§3.1–3.2, §0/9–10). A decision module: it imports neither `perakende_veri` nor the measurement side and
touches no hidden table (AST lock).

    learn(con, test_season, end, cache=None, source_identity=None) -> Learnt

`con` is a DuckDB connection showing the published v4 tables (by table name): on path 0
`source.connect()`, on the other paths that path's published form registered in `:memory:` (Ruling
R10). Only SQL over the table names is used; nothing specific to a file.

**The end cut.** Every row used is before `end`. The shared library's daily table
(`prepare.write_daily`) is written on a `:memory:` connection built from tables cut before the end
(`source.published_tables(..., end)`): the stock snapshot and the DC stock of the end morning are not
seen either (with the whole-week rule the last incomplete week drops; ONL's last day by forward
fill). Every other query filters `< end` explicitly; the features (`features.add`) are read from the
open tables (product, store, calendar, promotion, season) and from the price weeks of the daily
table's days.

**What is learnt** (`Learnt`):

    eps_promotion, eps_markdown, weekday, special_day, size_share
        the shared `multipliers.learn` (`prepare.write_multipliers`): every in-stock cell-day before
        the end (the `"*"` pool). The promotion ε̂ is a difference-in-differences (the decision), the
        markdown ε̂ is endogenous (the trap, the report).
    eps_plain
        the published-data part of the generator's `tests/v4/test_ogrenilebilirlik.py::esneklik_saf`:
        gross sales (units > 0, raw `sales`), before the exit, outlet stores excluded; weekly option ×
        store × lane units, only the weeks whose lane rate is > 0; log(units) = a + b · log(1 − rate),
        ε̂ = −b.
    life_cycle
        the Collection of the closed seasons of the same type (below), subcategory × wave × week from
        launch. Sales on the in-stock cell-days (the shared table's `day_state = in_stock`, outlet
        stores excluded, before the exit) are divided by the `day_profile` (weekday × special day ×
        (1 − max(md, promotion))^(−ε̂_promotion[category]); life cycle excluded). The curve is built
        with a **matched cell chain**: the link w → w+1, over the cells with in-stock days in both
        weeks, is `Σ m·r(w+1) ÷ Σ m·r(w)` (r = the cell's adjusted daily rate that week, m = the
        smaller of the two weeks' in-stock day counts). So a fast seller running out early (the mix
        of in-stock cells shifting) does not pull the curve down. If the link has fewer matched
        in-stock cell-days than `LIFE_THRESHOLD`, the category × wave link is used, failing that the
        line × wave link, failing that 1 (the `source` column). I(0) = 1, I(w+1) = I(w) · link(w);
        the curve gives ratios (the forecast uses I(next week) ÷ I(this week)). Beyond the last learnt
        week the last value. Table: `season_type, level, group, wave, week, multiplier, source`
        (`level` subcategory / category / line; `source` the level of the link entering that week).
    salvage
        the Collection of the same-type seasons: the net revenue of the outlet-type stores in the
        outlet window ([exit, exit + 84)) (return rows included) ÷ the list value of the store
        (`stock`) + DC (`dc_stock`) stock 7 days before the exit; the seasons together (Σ ÷ Σ). The
        mainline stores' rows after the exit are only returns of sales before the exit; they are not
        outlet revenue.
    returns
        per channel (`store` physical, `online` ONL): in the Collection sales of the same-type seasons
        −Σ negative units ÷ Σ positive units (outlet stores excluded; a duplicate row once).
    transaction_discount
        the expected transaction discount: on the gross sales rows without a promotion (`promotion_id`
        empty) whose lane rate is 0, before the exit, Σ discount_amount ÷ Σ (revenue + discount_amount)
        (outlet stores and free rows excluded). The engine applies a random transaction discount at
        full price; the expected revenue puts it into the `effective rate` (spec §0/9).

**Closed seasons of the same type:** the seasons of the `season` table whose code starts with the test
season's prefix (SS / AW), that are not the test season, whose first launch is after the data's first
sales day and whose last exit + 84 days (the end of the outlet window) is before the end (SS25 ← SS23,
SS24; AW24 ← AW23). If none, `ValueError`.

**Cache.** With `cache` the daily table (`daily.parquet`) and the shared multipliers (`multipliers.pkl`)
are kept in `cache/<key>_<test season>/`; the key is the source's identity (path 0: the DuckDB file's
name, size and modification time; or the caller's `source_identity`), the test season, the end and the
code digest of every module the shared `prepare` imports transitively (daily table, cause tree, lost
sales, demand, multipliers, features, stock, source, order), of `markdown_calendar.source`,
`markdown_calendar.constants`, `markdown_calendar.ordering` and of this module itself (`_code_files`,
`identity.json`; Ruling R14: the cache is reused across runs, an input built with old code is not read
silently). On an in-memory connection `source_identity` is required. `CACHE_VERSION` is raised when the
cut / window rule in this module changes. `Learnt.identity()` is a content digest of the learnt values
(not the pickle bytes).

**Order.** The life-cycle records number their cells by the canonical (Turkish) order of the store and
product ids, and the plain regression reads its rows in canonical (week, option, store, lane) order: the
float sums and the fit run in the Turkish edition's order (`ordering`).
"""

import dataclasses
import gc
import hashlib
import json
import pickle
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from retail_analytics import cause_tree, demand, features, lost_sales, prepare, stock
from retail_analytics import multipliers as shared_multipliers
from retail_analytics import order as shared_order
from retail_analytics import source as shared_source

from markdown_calendar import constants, ordering, source

CACHE_VERSION = 1
OUTLET_WINDOW_DAYS = 84      # Lumoda's outlet window (after the exit)
SALVAGE_BEFORE_DAYS = 7      # the salvage denominator: the stock this many days before the exit
LIFE_THRESHOLD = 200         # the minimum matched in-stock cell-days for a life-cycle link
LIFE_LEVELS = ("subcategory", "category", "line")
SEASON_TYPES = ("SS", "AW")

# The tables copied, cut, into the connection the daily table is built on (stock.daily_* and features)
_DAILY_TABLES = ("sales", "stock", "shipment", "dc_stock", "purchase_order", "store_event", "price",
                 "store", "product", "season", "calendar", "promotion")
# the features `day_profile` reads for the life-cycle adjustment
_LIFE_FEATURES = ["weekday", "holiday", "black_friday", "markdown_start_week", "discount_rate", "age_days",
                  "line", "category", "subcategory", "channel"]
# the modules whose code digest enters the cache key (this module itself is in `_code_files`): `prepare`
# and its transitive imports (checked by a test), the case's `source`, `constants` and `ordering`
_CODE_MODULES = (prepare, cause_tree, shared_multipliers, lost_sales, features, stock, demand, shared_source,
                 shared_order, source, constants, ordering)


# ---------------------------------------------------------------------------
# Learnt
# ---------------------------------------------------------------------------


def _canonical(x):
    """A canonical form that goes to JSON for the content digest (floats exactly through `repr`)."""
    if isinstance(x, pd.DataFrame):
        return {"columns": [str(c) for c in x.columns],
                "types": [str(t) for t in x.dtypes],
                "csv": x.to_csv(index=False, lineterminator="\n")}
    if isinstance(x, dict):
        return [[_canonical(k), _canonical(v)] for k, v in sorted(x.items(), key=lambda kv: repr(kv[0]))]
    if isinstance(x, (list, tuple)):
        return [_canonical(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, date):
        return x.isoformat()
    return x


@dataclass(frozen=True)
class Learnt:
    """What is learnt for one (path, test season) (the module docstring). Taken as immutable."""

    test_season: str
    end: date
    seasons: tuple             # the closed seasons of the same type (life cycle, salvage, returns)
    eps_promotion: dict        # category -> ε̂ ("*" pool)
    eps_markdown: dict         # category -> ε̂ ("*" pool); biased (the trap)
    eps_plain: float           # the plain-regression ε̂ (the report only)
    life_cycle: pd.DataFrame   # season_type, level, group, wave, week, multiplier, source
    weekday: dict              # (channel, 0..6) -> multiplier
    special_day: dict          # kind -> multiplier
    size_share: pd.DataFrame   # store_id, option_id, product_id, share ("*" chain)
    salvage: float             # the value of a unit left at the exit ÷ the list price
    returns: dict              # "store" / "online" -> returns share
    transaction_discount: float  # the expected transaction-discount rate at full price

    def identity(self) -> str:
        """A content digest of the learnt values (sha256, the first 16 hex digits)."""
        content = {f.name: _canonical(getattr(self, f.name)) for f in dataclasses.fields(self)}
        text = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def eps(self, category: str, table: str = "promotion") -> float:
        """The category's ε̂ (`table` "promotion" or "markdown"); else the pool `"*"`, else 0."""
        t = self.eps_promotion if table == "promotion" else self.eps_markdown
        return float(t.get(str(category), t.get("*", 0.0)))

    def life_cycle_curve(self, subcategory: str, category: str, wave: int) -> np.ndarray:
        """The life-cycle multiplier per week (I(0) = 1): the subcategory × wave curve; failing that
        category × wave, failing that line × wave; if none, a flat `[1]`."""
        y = self.life_cycle
        for level, group in (("subcategory", subcategory), ("category", category),
                             ("line", constants.LINE)):
            s = y[(y["level"] == level) & (y["group"] == str(group)) & (y["wave"] == int(wave))]
            if len(s):
                return s.sort_values("week")["multiplier"].to_numpy(dtype=float)
        return np.ones(1)


def life_cycle_rate(curve: np.ndarray, week: np.ndarray) -> np.ndarray:
    """The curve's values at `week`: a negative week to 0, beyond the last learnt week the last value."""
    return np.asarray(curve, float)[np.clip(np.asarray(week, np.int64), 0, len(curve) - 1)]


# ---------------------------------------------------------------------------
# Seasons
# ---------------------------------------------------------------------------


def _data_start(con) -> date:
    return pd.Timestamp(con.execute("select min(date) from sales").fetchone()[0]).date()


def same_type_seasons(con, test_season: str, end: date) -> tuple[str, ...]:
    """The closed seasons of the same type, in launch order (the module docstring)."""
    kind = test_season[:2]
    if kind not in SEASON_TYPES:
        raise ValueError(f"the season code must start with one of {SEASON_TYPES}: {test_season!r}")
    s = con.execute("""
        select season_code::varchar as s, min(launch_date)::date as launch,
               max(exit_date)::date as exit
        from season group by 1 order by 2, 1""").df()
    start = _data_start(con)
    last = pd.Timestamp(end) - pd.Timedelta(days=OUTLET_WINDOW_DAYS)
    fit = s[s["s"].str.startswith(kind) & (s["s"] != test_season)
            & (pd.to_datetime(s["launch"]) >= pd.Timestamp(start))
            & (pd.to_datetime(s["exit"]) <= last)]
    if fit.empty:
        raise ValueError(f"no closed season of the same type for {test_season} on {end} "
                         f"(exit + {OUTLET_WINDOW_DAYS} days must be before the end)")
    return tuple(fit["s"])


def _sql_list(values) -> str:
    """An SQL `in (...)` list (only safe strings such as season codes)."""
    for v in values:
        if not str(v).replace("_", "").isalnum():
            raise ValueError(f"invalid value: {v!r}")
    return ", ".join(f"'{v}'" for v in values)


# ---------------------------------------------------------------------------
# The daily table and the shared multipliers (cached)
# ---------------------------------------------------------------------------


def _code_files() -> tuple[Path, ...]:
    """The files whose code enters the cache key: this module and `_CODE_MODULES`."""
    return (Path(__file__),) + tuple(Path(m.__file__) for m in _CODE_MODULES)


def _code_digest(files=None) -> str:
    """The digest of `CACHE_VERSION` and the files' contents (line ends to LF); default `_code_files()`."""
    h = hashlib.sha256(str(CACHE_VERSION).encode())
    for path in (_code_files() if files is None else files):
        h.update(Path(path).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


def find_source_identity(con) -> str | None:
    """The identity of the connection's DuckDB file (name, size, modification time); None in memory."""
    rows = con.execute("select path from duckdb_databases() "
                       "where not internal and path is not null").fetchall()
    paths = [Path(p) for (p,) in rows if p and p != ":memory:"]
    if not paths:
        return None
    d = paths[0].stat()
    return f"{paths[0].name}:{d.st_size}:{d.st_mtime_ns}"


def _cut_connection(con, end: date) -> tuple[duckdb.DuckDBPyConnection, dict]:
    """A `:memory:` connection with the tables cut before the end (the registered DataFrames must
    live while the connection is open; the caller closes it)."""
    t = source.published_tables(con, _DAILY_TABLES, end=pd.Timestamp(end))
    new = duckdb.connect(":memory:")
    for name, df in t.items():
        new.register(name, df)
    return new, t


def _prepare(con, end: date, cache: Path | None, key: dict,
             temp: Path) -> tuple[Path, shared_multipliers.Multipliers]:
    """(the daily table's path, the shared multipliers); a valid cached record is not rebuilt."""
    if cache is None:
        folder = temp
    else:
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
        folder = Path(cache) / f"{digest}_{key['test_season']}"
    daily, mult, identity = folder / "daily.parquet", folder / "multipliers.pkl", folder / "identity.json"
    if cache is not None and identity.exists() and daily.exists() and mult.exists():
        if json.loads(identity.read_text(encoding="utf-8")) == key:
            with open(mult, "rb") as f:
                return daily, pickle.load(f)
    folder.mkdir(parents=True, exist_ok=True)
    identity.unlink(missing_ok=True)
    last = end - timedelta(days=1)
    cut, keep = _cut_connection(con, end)
    try:
        prepare.write_daily(cut, daily, (_data_start(cut), last))
        prepare.write_multipliers(cut, daily, mult, last)
    finally:
        cut.close()
        del keep
        gc.collect()
    with open(mult, "rb") as f:
        c = pickle.load(f)
    if cache is not None:
        identity.write_text(json.dumps(key, ensure_ascii=False, sort_keys=True, indent=1),
                            encoding="utf-8")
    return daily, c


# ---------------------------------------------------------------------------
# Life cycle
# ---------------------------------------------------------------------------


def _products(con, seasons) -> pd.DataFrame:
    return con.execute(f"""
        select product_id::varchar as product_id, option_id::varchar as option_id,
               season_code::varchar as season, wave::int as wave,
               category::varchar as category, subcategory::varchar as subcategory,
               exit_date as exit
        from product where line::varchar = '{constants.LINE}' and season_code::varchar in ({_sql_list(seasons)})
        order by {ordering.sql("product_id", "product_id::varchar")}""").df()


def life_cycle_records(con, daily: Path, c: shared_multipliers.Multipliers, seasons) -> pd.DataFrame:
    """Adjusted sales and in-stock days per cell × week from launch: `cell, week, A, N, wave,
    subcategory, category` (read season by season; bounded memory). Cells are numbered over the
    canonical order of the store and product ids (module note)."""
    product = _products(con, seasons)                    # in product_id order; row = product code
    stores = con.execute("select store_id::varchar as m, type::varchar = 'Outlet' as outlet "
                         f"from store order by {ordering.sql('store_id', 'store_id::varchar')}").df()
    nu = len(product)
    u_exit = product["exit"].to_numpy(dtype="datetime64[ns]")
    flat = dataclasses.replace(c, life_cycle=shared_multipliers._empty_life_cycle())   # life-cycle multiplier 1
    parts = []
    for season in seasons:
        u = product[product["season"] == season]
        if u.empty:
            continue
        df = pd.read_parquet(daily, columns=["date", "store_id", "product_id", "option_id",
                                             "gross_sales", "day_state"],
                             filters=[("day_state", "in", ["in_stock"]),
                                      ("option_id", "in", sorted(u["option_id"].unique()))])
        # ids from category codes to fixed codes (no string per row)
        uk = pd.Index(product["product_id"]).get_indexer(df["product_id"].cat.categories.astype(str))[
            df["product_id"].cat.codes.to_numpy()]
        mk = pd.Index(stores["m"]).get_indexer(df["store_id"].cat.categories.astype(str))[
            df["store_id"].cat.codes.to_numpy()]
        keep = (uk >= 0) & (mk >= 0)
        keep[keep] &= (df["date"].to_numpy()[keep] < u_exit[uk[keep]]) \
            & ~stores["outlet"].to_numpy(bool)[mk[keep]]
        df, uk, mk = df[keep].reset_index(drop=True), uk[keep], mk[keep]
        if df.empty:
            continue
        df = features.add(con, df, _LIFE_FEATURES)
        k = shared_multipliers.day_profile(df, flat).to_numpy()
        g = pd.DataFrame({"cell": mk.astype(np.int64) * nu + uk,
                          "week": df["age_days"].to_numpy().astype(np.int64) // 7,
                          "A": df["gross_sales"].to_numpy(np.float64) / k, "N": 1.0})
        del df, k
        g = g[g["week"] >= 0].groupby(["cell", "week"], sort=True)[["A", "N"]].sum().reset_index()
        ui = (g["cell"].to_numpy() % nu).astype(np.int64)
        for s in ("wave", "subcategory", "category"):
            g[s] = product[s].to_numpy()[ui]
        parts.append(g)
        gc.collect()
    if not parts:
        return pd.DataFrame(columns=["cell", "week", "A", "N", "wave", "subcategory", "category"])
    return pd.concat(parts, ignore_index=True)


def life_cycle_curves(records: pd.DataFrame, season_type: str, threshold: int = LIFE_THRESHOLD) -> pd.DataFrame:
    """Life-cycle curves with the matched cell chain (the module docstring, `life_cycle`). The groups
    come in the canonical (Turkish) order of their labels."""
    columns = ["season_type", "level", "group", "wave", "week", "multiplier", "source"]
    if records.empty:
        return pd.DataFrame(columns=columns)
    k = records.sort_values(["cell", "week"]).reset_index(drop=True)
    same = (k["cell"].to_numpy()[1:] == k["cell"].to_numpy()[:-1]) \
        & (k["week"].to_numpy()[1:] == k["week"].to_numpy()[:-1] + 1)
    i = np.flatnonzero(same)
    m = np.minimum(k["N"].to_numpy()[i], k["N"].to_numpy()[i + 1])
    link = pd.DataFrame({
        "week": k["week"].to_numpy()[i], "wave": k["wave"].to_numpy()[i],
        "subcategory": k["subcategory"].to_numpy()[i], "category": k["category"].to_numpy()[i],
        "line": constants.LINE, "M": m,
        "num": m * k["A"].to_numpy()[i + 1] / k["N"].to_numpy()[i + 1],
        "den": m * k["A"].to_numpy()[i] / k["N"].to_numpy()[i],
    })
    links = {}
    for level in LIFE_LEVELS:
        t = link.groupby([level, "wave", "week"])[["M", "num", "den"]].sum()
        ok = (t["M"] >= threshold) & (t["num"] > 0) & (t["den"] > 0)
        links[level] = (t["num"] / t["den"])[ok].to_dict()

    # subcategory -> category (the most frequent); curve length per group: the last week of the wave's line links + 1
    category_of = (records.groupby("subcategory")["category"].agg(lambda s: s.value_counts().index[0])
                   .to_dict())
    length = {}
    for (_g, wv, w) in links["line"]:
        length[wv] = max(length.get(wv, 0), int(w) + 1)

    rows = []
    groups = {level: sorted(records[[level, "wave"]].drop_duplicates().itertuples(index=False, name=None),
                            key=lambda t, kind=level: (ordering.key(kind, t[0]), t[1]))
              for level in ("subcategory", "category")}
    groups["line"] = sorted({(constants.LINE, int(wv)) for wv in records["wave"].unique()})
    for level in LIFE_LEVELS:
        for group, wv in groups[level]:
            wv = int(wv)
            chain = [(level, group)]
            if level == "subcategory":
                chain += [("category", category_of.get(group)), ("line", constants.LINE)]
            elif level == "category":
                chain += [("line", constants.LINE)]
            value, I = 1.0, [(0, 1.0, level)]
            for w in range(length.get(wv, 0)):
                link_w, source_w = 1.0, "none"
                for c_level, c_group in chain:
                    v = links[c_level].get((c_group, wv, w))
                    if v is not None:
                        link_w, source_w = float(v), c_level
                        break
                value *= link_w
                I.append((w + 1, value, source_w))
            rows += [(season_type, level, str(group), wv, h, v, src) for h, v, src in I]
    y = pd.DataFrame(rows, columns=columns)
    y["wave"] = y["wave"].astype(np.int64)
    y["week"] = y["week"].astype(np.int64)
    return y


# ---------------------------------------------------------------------------
# Salvage, returns, transaction discount, plain ε
# ---------------------------------------------------------------------------


def salvage(con, seasons, end: date) -> float:
    """The net revenue of the outlet window ÷ the list value of the store + DC stock 7 days before the exit."""
    r = con.execute(f"""
        with u as (select product_id::varchar as u, list_price as l, exit_date::date as c
                   from product where line::varchar = '{constants.LINE}'
                     and season_code::varchar in ({_sql_list(seasons)})),
        o as (select store_id::varchar as m from store where type::varchar = 'Outlet'),
        revenue as (select sum(round(x.revenue * 100)::hugeint) as t
                 from (select distinct * from sales where date < $e) x
                 join u on u.u = x.product_id::varchar
                 where x.store_id::varchar in (select m from o)
                   and x.date::date >= u.c and x.date::date < u.c + {OUTLET_WINDOW_DAYS}),
        ms as (select sum(k.units::hugeint * round(u.l * 100)::hugeint) as v
               from stock k join u on u.u = k.product_id::varchar
               where k.date < $e and k.date::date = u.c - {SALVAGE_BEFORE_DAYS}
                 and k.store_id::varchar <> 'ONL'),
        ds as (select sum(d.units::hugeint * round(u.l * 100)::hugeint) as v
               from dc_stock d join u on u.u = d.product_id::varchar
               where d.date < $e and d.date::date = u.c - {SALVAGE_BEFORE_DAYS})
        select (select t from revenue), (select v from ms), (select v from ds)""",
                    {"e": pd.Timestamp(end)}).fetchone()
    revenue, store_value, dc_value = (int(x or 0) for x in r)   # kuruş; integer sums (order-free)
    denominator = store_value + dc_value
    if denominator <= 0:
        raise ValueError(f"salvage: no stock before the exit for {seasons}")
    return revenue / denominator


def returns(con, seasons, end: date) -> dict[str, float]:
    """The returns share per channel (−Σ negative units ÷ Σ positive units)."""
    rows = con.execute(f"""
        with u as (select product_id::varchar as u from product where line::varchar = '{constants.LINE}'
                     and season_code::varchar in ({_sql_list(seasons)}))
        select case when x.store_id::varchar = 'ONL' then 'online' else 'store' end as k,
               -coalesce(sum(x.units) filter (where x.units < 0), 0) as returned,
               coalesce(sum(x.units) filter (where x.units > 0), 0) as sold
        from (select distinct * from sales where date < $e) x
        join u on u.u = x.product_id::varchar
        join store m on m.store_id::varchar = x.store_id::varchar
        where m.type::varchar <> 'Outlet'
        group by 1 order by 1""", {"e": pd.Timestamp(end)}).fetchall()
    result = {k: (float(i) / float(s) if s > 0 else 0.0) for k, i, s in rows}
    return {k: result.get(k, 0.0) for k in ("store", "online")}


def transaction_discount(con, end: date) -> float:
    """The discount share on the rows at full price (no promotion, price rate 0)."""
    r = con.execute("""
        select sum(round(x.discount_amount * 100)::hugeint),
               sum(round(x.revenue * 100)::hugeint + round(x.discount_amount * 100)::hugeint)
        from (select distinct * from sales where date < $e) x
        join product u on u.product_id::varchar = x.product_id::varchar
        join store m on m.store_id::varchar = x.store_id::varchar
        left join (select * from price where week_start < $e) f
          on f.option_id::varchar = u.option_id::varchar
         and f.week_start = date_trunc('week', x.date)
         and f.price_lane::varchar = case when x.store_id::varchar = 'ONL' then 'online' else 'mainline' end
        where x.units > 0 and x.revenue > 0 and x.promotion_id is null and m.type::varchar <> 'Outlet'
          and (u.exit_date is null or x.date < u.exit_date)
          and coalesce(f.markdown_rate, 0) = 0""", {"e": pd.Timestamp(end)}).fetchone()
    discount, gross = (int(x or 0) for x in r)            # kuruş
    return discount / gross if gross > 0 else 0.0


def eps_plain(con, end: date) -> float:
    """The plain-regression ε̂ (the data test's `esneklik_saf` definition, published data). The rows in
    canonical (week, option, store, lane) order (module note)."""
    h = con.execute(f"""
        with s as (
            select date_trunc('week', x.date) as week, u.option_id::varchar as o,
                   x.store_id::varchar as m,
                   case when x.store_id::varchar = 'ONL' then 'online' else 'mainline' end as lane,
                   sum(x.units) as units
            from sales x
            join product u on u.product_id::varchar = x.product_id::varchar
            join store mg on mg.store_id::varchar = x.store_id::varchar
            where x.units > 0 and x.date < $e and u.exit_date is not null
              and x.date < u.exit_date and mg.type::varchar <> 'Outlet'
            group by 1, 2, 3, 4)
        select s.units, f.markdown_rate as rate
        from s join price f
          on f.week_start = s.week and f.option_id::varchar = s.o and f.price_lane::varchar = s.lane
        where f.markdown_rate > 0 and f.week_start < $e
        order by s.week, {ordering.sql("option_id", "s.o")}, {ordering.sql("store_id", "s.m")},
                 {ordering.sql("price_lane", "s.lane")}""", {"e": pd.Timestamp(end)}).df()
    if len(h) < 2:
        return float("nan")
    return float(-np.polyfit(np.log(1.0 - h["rate"].to_numpy(float)),
                             np.log(h["units"].to_numpy(float)), 1)[0])


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------


def _canonical_eps(table) -> dict:
    """A category → ε̂ table in the Turkish edition's order: the categories in canonical order, then the
    other keys (the `"*"` pool) as they came. The shared multipliers group the categories by their English
    labels; the values do not depend on the order, the learnt object's content and the game record do."""
    d = dict(table)
    categories = ordering.sort_values([k for k in d if k != "*"], "category")
    return {**{k: d[k] for k in categories}, **{k: v for k, v in d.items() if k not in categories}}


def learn(con, test_season: str, end: date | str, cache: Path | None = None,
          source_identity: str | None = None) -> Learnt:
    """What is learnt for the test season; only the rows before `end` (the module docstring)."""
    end = pd.Timestamp(end).date()
    seasons = same_type_seasons(con, test_season, end)
    key = None
    if cache is not None:
        identity = source_identity if source_identity is not None else find_source_identity(con)
        if identity is None:
            raise ValueError("on an in-memory connection the cache needs source_identity")
        key = {"source": str(identity), "test_season": test_season, "end": end.isoformat(),
               "code": _code_digest()}
    with tempfile.TemporaryDirectory(prefix="markdown_learning_") as temp:
        daily, c = _prepare(con, end, cache, key or {"test_season": test_season}, Path(temp))
        records = life_cycle_records(con, daily, c, seasons)
    life_cycle = life_cycle_curves(records, test_season[:2])
    del records
    gc.collect()
    return Learnt(
        test_season=test_season, end=end, seasons=tuple(seasons),
        eps_promotion=_canonical_eps(c.promotion_elasticity), eps_markdown=_canonical_eps(c.markdown_elasticity),
        eps_plain=eps_plain(con, end), life_cycle=life_cycle,
        weekday=dict(c.weekday), special_day=dict(c.special_day),
        size_share=c.size_share.reset_index(drop=True),
        salvage=salvage(con, seasons, end), returns=returns(con, seasons, end),
        transaction_discount=transaction_discount(con, end),
    )
