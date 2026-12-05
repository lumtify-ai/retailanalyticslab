"""The records gate: the common learning records of the four curve arms for one (path, season) (spec §3,
K8).

One learning pass: `markdown_calendar.learning.learn` caches the daily table (`daily.parquet`) and the
shared multipliers (`multipliers.pkl`) under `setup.learning`; `Records.records` and `Records.raw` are read
from that **same** daily table, so E0–E3 learn from the same data and stay comparable.

    get_records(path, season, setup=None) -> Records

This module is plumbing, not a decision module: like Markdown calendar's `game.GamePath` it may reach the
engine (it opens the path's Lumoda run). But `Records` carries only the published fields below; nothing of
the hidden truth can pass this gate to the curve arms (`curve`, `exposure`)
(`test_records_fields_are_published`).

Cache: a second call does not rebuild the daily table. If the cache entry's key does not match (the code
or the source changed) or its files cannot be read the entry is rebuilt and learnt again silently; the
result is the same.

Only path 0 (the published v4 DuckDB) was tested in this task; paths 1–4 learn from the published form of
the path's Lumoda run (`game.GamePath._connection`); they are tested once those runs exist.

Cells are numbered over the stores in canonical (Turkish) order, as Markdown calendar's
`life_cycle_records` numbers them (`ordering`).
"""

import gc
import hashlib
import json
import pickle
import shutil
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
from markdown_calendar import constants as markdown_constants
from markdown_calendar import game, learning
from retail_analytics import features

from life_cycle_curve import constants, ordering
from life_cycle_curve import environment as environment_module
from life_cycle_curve.datatypes import Records  # noqa: F401  (its canonical home is datatypes.py; re-exported)

# Errors that make an unreadable cache file trigger a new learning (a broken or half-written file)
_UNREADABLE = (pickle.UnpicklingError, EOFError, OSError, json.JSONDecodeError, pyarrow.ArrowException)

RAW_COLUMNS = ["cell", "store_id", "product_id", "week", "A", "N", "wave", "subcategory", "category"]


def _check_season(season: str) -> None:
    if season not in constants.TEST_SEASONS:
        raise ValueError(f"season {season!r} is not one of the measured test seasons: {constants.TEST_SEASONS}")


def _key_folder(cache: Path, season: str, end: date, source_identity: str) -> Path:
    """The cache folder `learning.learn` uses for this input (the same key, the same digest)."""
    key = {"source": str(source_identity), "test_season": season, "end": end.isoformat(),
           "code": learning._code_digest()}
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return Path(cache) / f"{digest}_{season}"


def _learn(con, season: str, end: date, cache: Path, identity: str) -> learning.Learnt:
    """`learn`; if the cache cannot be read the entry is deleted and it is tried once more."""
    try:
        return learning.learn(con, season, end, cache=cache, source_identity=identity)
    except _UNREADABLE:
        shutil.rmtree(_key_folder(cache, season, end, identity), ignore_errors=True)
        return learning.learn(con, season, end, cache=cache, source_identity=identity)


def _cell_maps(con, seasons) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The resolution of `life_cycle_records`' `cell` key: (products, stores), in the same order."""
    products = learning._products(con, seasons)
    stores = con.execute("select store_id::varchar as m, type::varchar = 'Outlet' as outlet "
                         f"from store order by {ordering.sql('store_id', 'store_id::varchar')}").df()
    return products, stores


def _id_columns(t: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Opens the key `cell = store rank × product count + product rank` into `store_id`, `product_id`."""
    nu = len(products)
    h = t["cell"].to_numpy(np.int64)
    t = t.copy()
    t.insert(1, "store_id", stores["m"].to_numpy()[h // nu])
    t.insert(2, "product_id", products["product_id"].to_numpy()[h % nu])
    return t


def _raw_table(con, daily: Path, seasons, products: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """E0's raw table: the same cells, weeks, outlet and exit rule as `life_cycle_records`, but no day-state
    filter and no character division (out-of-stock days count too)."""
    nu = len(products)
    u_exit = products["exit"].to_numpy(dtype="datetime64[ns]")
    parts = []
    for season in seasons:
        u = products[products["season"] == season]
        if u.empty:
            continue
        df = pd.read_parquet(daily, columns=["date", "store_id", "product_id", "option_id", "gross_sales"],
                             filters=[("option_id", "in", sorted(u["option_id"].unique()))])
        uk = pd.Index(products["product_id"]).get_indexer(df["product_id"].cat.categories.astype(str))[
            df["product_id"].cat.codes.to_numpy()]
        mk = pd.Index(stores["m"]).get_indexer(df["store_id"].cat.categories.astype(str))[
            df["store_id"].cat.codes.to_numpy()]
        keep = (uk >= 0) & (mk >= 0)
        keep[keep] &= (df["date"].to_numpy()[keep] < u_exit[uk[keep]]) \
            & ~stores["outlet"].to_numpy(bool)[mk[keep]]
        df, uk, mk = df[keep].reset_index(drop=True), uk[keep], mk[keep]
        if df.empty:
            continue
        df = features.add(con, df, ["age_days"])
        g = pd.DataFrame({"cell": mk.astype(np.int64) * nu + uk,
                          "week": df["age_days"].to_numpy().astype(np.int64) // 7,
                          "A": df["gross_sales"].to_numpy(np.float64), "N": 1.0})
        del df
        g = g[g["week"] >= 0].groupby(["cell", "week"], sort=True)[["A", "N"]].sum().reset_index()
        ui = (g["cell"].to_numpy() % nu).astype(np.int64)
        for s in ("wave", "subcategory", "category"):
            g[s] = products[s].to_numpy()[ui]
        parts.append(g)
        gc.collect()
    if not parts:
        return pd.DataFrame(columns=RAW_COLUMNS)
    return _id_columns(pd.concat(parts, ignore_index=True), products, stores)[RAW_COLUMNS]


def build_records(con, path: int, season: str, cache: Path, source_identity: str) -> Records:
    """`con` shows the published v4 tables (the same contract as `learning.learn`); `cache` is
    `setup.learning`. The daily table is built once in the cache; `learn` and the record tables read it."""
    _check_season(season)
    end = pd.Timestamp(markdown_constants.LEARNING_END[season]).date()
    cache = Path(cache)
    lt = _learn(con, season, end, cache, source_identity)
    folder = _key_folder(cache, season, end, source_identity)
    daily, mult = folder / "daily.parquet", folder / "multipliers.pkl"
    if not (daily.exists() and mult.exists()):
        raise RuntimeError(f"the learning cache is not where it should be: {folder}")
    with open(mult, "rb") as f:
        c = pickle.load(f)
    products, stores = _cell_maps(con, lt.seasons)
    records = _id_columns(learning.life_cycle_records(con, daily, c, lt.seasons), products, stores)
    raw = _raw_table(con, daily, lt.seasons, products, stores)
    return Records(path=int(path), season=season, end=lt.end, seasons=tuple(lt.seasons), learnt=lt,
                   records=records, raw=raw)


def get_records(path: int, season: str, setup: game.Setup | None = None) -> Records:
    """The path's (path 0: the published v4; others: the path's Lumoda run) record table for `season`."""
    _check_season(season)                    # before opening a connection
    setup = setup or environment_module.setup()
    with tempfile.TemporaryDirectory(prefix="life_cycle_curve_records_") as temp:
        con, identity = game.GamePath(path, setup)._connection(Path(temp))
        try:
            if identity is None:
                identity = learning.find_source_identity(con)
            return build_records(con, path, season, setup.learning, identity)
        finally:
            con.close()
            gc.collect()
