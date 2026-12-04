"""Preparation steps: the daily table, the multipliers and a lost-sales table per estimator.

The cases (lost sales, block transfer) call these steps from their own flows, with
their own window and cache rules; the flow (CLI, cache, measurement) stays in the
case, the step itself lives here.

    write_daily        `stock.daily_store` + `stock.daily_online`, every eligible row
                       in `window` (in-stock included). Built year by year and
                       appended to the parquet file as row groups: the whole window is
                       never in memory at once.
    write_multipliers  `multipliers.learn`, with in-stock days up to `learn_end` only
    multipliers_closed
                       decision-date multipliers: `multipliers.learn` with the
                       in-stock days of the seasons closed at the decision date only
                       (for `demand.Simple(decision_date=t)`; writes no file, returns
                       `Multipliers`)
    estimator          "naive" / "simple" / "ml"
    write_lost_sales   an estimator's lost-sales table: `fit` with the in-stock days
                       of the whole window, `predict` and `lost_sales.write_losses` on
                       the `out_of_stock` and `sold_out` rows only (R5); then
                       `cause_tree.assign_causes`

`write_lost_sales` takes two optional limits. `target_range=(start, end)` writes the
estimate and the loss only for the `out_of_stock`/`sold_out` rows in `[start, end)`;
the training pool does not change, so the estimator learns from the same
observations as without the range. `with_causes=False` skips
`cause_tree.assign_causes` (no `cause` and `opportunity` columns).

Writes are atomic: first `<file>.writing`, then `replace`; if a write is interrupted
the target file stays as it was and the temporary file is deleted. Memory: each step
reads from parquet only the columns and rows it needs; `features.add` computes only
the columns the estimator reads; everything is released between estimators
(`gc.collect`). The hidden truth (`referee`) is not touched.
"""

import gc
import pickle
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from retail_analytics import cause_tree, demand, features, lost_sales, multipliers, stock

DAILY_COLUMNS = ["date", "store_id", "product_id", "option_id", "stock_before_sales",
                 "gross_sales", "net_sales", "day_state"]
# daily columns read from the observation pool (stock_before_sales and net_sales are
# read by no estimator; day_state for in_stock_only and ML's pool membership)
_OBSERVATION_COLUMNS = ["date", "store_id", "product_id", "option_id", "gross_sales",
                        "day_state"]

# feature columns `multipliers.learn` and `multipliers.day_profile` read
MULTIPLIER_FEATURES = ["weekday", "holiday", "black_friday", "markdown_start_week",
                       "markdown_rate", "promotion_rate", "promotion_id", "discount_rate",
                       "age_days", "line", "category", "subcategory", "channel"]
# estimator -> feature columns its fit / predict read
ESTIMATOR_FEATURES = {
    "naive": ["line", "subcategory"],
    "simple": ["weekday", "holiday", "black_friday", "markdown_start_week", "discount_rate",
               "age_days", "line", "category", "subcategory", "channel"],
    "ml": sorted(set(demand.ML_NUMERIC) | set(demand.ML_CATEGORICAL) | {"line", "subcategory"}),
}


# --------------------------------------------------------------- helpers

def _read(path: Path, columns: list[str], states: tuple[str, ...],
          until: pd.Timestamp | None = None,
          span: tuple[date, date] | None = None) -> pd.DataFrame:
    """The requested columns of daily.parquet, only rows in `states`; up to `until`
    (included) if given, inside `[start, end)` if `span=(start, end)` is given.
    Categories come back as written (the whole universe)."""
    filters = [("day_state", "in", list(states))]
    if until is not None:
        filters.append(("date", "<=", until))
    if span is not None:
        filters.append(("date", ">=", pd.Timestamp(span[0])))
        filters.append(("date", "<", pd.Timestamp(span[1])))
    return pd.read_parquet(path, columns=columns, filters=filters).reset_index(drop=True)


def _atomic(path: Path, suffix: str, write: Callable[[Path], None]) -> None:
    """Writes the temporary file with `write(temp)` and moves it over `path` if that
    succeeds; on an error the temporary file is deleted and `path` stays untouched."""
    temp = path.with_suffix(suffix)
    try:
        write(temp)
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


# --------------------------------------------------------------- steps

def write_daily(con, path: Path, window: tuple[date, date]) -> int:
    """The store and online daily table over `window` (both ends included), year by
    year; returns the row count."""
    counter = [0]

    def write(temp: Path) -> None:
        writer = None
        try:
            for year in range(window[0].year, window[1].year + 1):
                start, end = max(date(year, 1, 1), window[0]), min(date(year, 12, 31), window[1])
                for part in (stock.daily_store, stock.daily_online):
                    df = part(con, start, end)
                    table = pa.Table.from_pandas(df[DAILY_COLUMNS], preserve_index=False)
                    del df
                    if writer is None:
                        writer = pq.ParquetWriter(temp, table.schema)
                    writer.write_table(table)
                    counter[0] += table.num_rows
                    del table
                    gc.collect()
        finally:
            if writer is not None:
                writer.close()

    _atomic(path, ".parquet.writing", write)
    return counter[0]


def write_multipliers(con, daily: Path, path: Path, learn_end: date) -> int:
    """Multipliers from the in-stock days up to `learn_end` (included); returns the
    number of rows learnt from."""
    df = _read(daily, _OBSERVATION_COLUMNS, ("in_stock",), pd.Timestamp(learn_end))
    df = features.add(con, df, MULTIPLIER_FEATURES)
    c = multipliers.learn(df)
    n = len(df)
    del df
    gc.collect()

    def write(temp: Path) -> None:
        with open(temp, "wb") as f:
            pickle.dump(c, f)

    _atomic(path, ".pkl.writing", write)
    return n


def _first_date(daily: Path) -> pd.Timestamp:
    """The first day of daily.parquet (from the row-group statistics; else the column)."""
    meta = pq.ParquetFile(daily).metadata
    i = meta.schema.to_arrow_schema().get_field_index("date")
    mins = []
    for g in range(meta.num_row_groups):
        st = meta.row_group(g).column(i).statistics
        if st is None or not st.has_min_max:
            mins = None
            break
        mins.append(pd.Timestamp(st.min))
    if mins:
        return min(mins)
    return pd.Timestamp(pd.read_parquet(daily, columns=["date"])["date"].min())


def closed_seasons(con, daily: Path, decision_date: date) -> pd.DataFrame:
    """Seasons closed at `decision_date` and wholly inside the daily window:
    `season_code, launch, exit` (the waves' earliest launch, latest exit);
    `exit < decision_date` and `launch >=` the first day of the daily table (the
    season cut in half at the start of the window, AW22 in v4, is not used). A season
    whose exit is exactly `decision_date` is, to be safe, not counted as closed."""
    s = con.execute("""
        select season_code::varchar as season_code, min(launch_date) as launch,
               max(exit_date) as exit
        from season group by 1 order by 2
    """).fetchdf()
    t = pd.Timestamp(decision_date)
    return s[(s["exit"] < t) & (s["launch"] >= _first_date(daily))].reset_index(drop=True)


def multipliers_closed(con, daily: Path, decision_date: date) -> multipliers.Multipliers:
    """The multipliers known at the decision date: `multipliers.learn` with the in-stock
    days of the seasons closed at `decision_date` (`closed_seasons`) only.

    Rows: `day_state = in_stock`, the day inside the closed seasons' span `[first
    launch, last exit)` (last exit < decision_date) and the product's season closed or
    the product a continuity one (`CONTINUITY`). The span applies to every row: in v4
    in-stock store rows run ~11 weeks after a season's exit, and continuity products
    never end; neither grows week by week up to the decision date. So the multipliers
    change only with the set of closed seasons (the caller can cache per season; a
    cache built at a later `t` does not leak into an earlier `t`). The feature columns
    are `write_multipliers`' (`MULTIPLIER_FEATURES`). No closed season: ValueError."""
    seasons = closed_seasons(con, daily, decision_date)
    if seasons.empty:
        raise ValueError(f"multipliers_closed: no season closed on {decision_date}")
    first, last = seasons["launch"].min(), seasons["exit"].max()     # last < decision_date
    df = _read(daily, _OBSERVATION_COLUMNS, ("in_stock",), span=(first, last))
    product = con.execute("select product_id::varchar as product_id, "
                          "season_code::varchar as season from product").fetchdf()
    closed = set(seasons["season_code"])
    # per product category: 1 closed season, 2 continuity, 0 other (no Python per row)
    kind = product.set_index("product_id")["season"].map(
        lambda z: 1 if z in closed else (2 if z == "CONTINUITY" else 0))
    cat = df["product_id"].astype("category")
    code = kind.reindex(cat.cat.categories.astype(str)).fillna(0).to_numpy(np.int8)
    codes_ = cat.cat.codes.to_numpy()
    row = np.where(codes_ >= 0, code[np.maximum(codes_, 0)], 0)
    df = df[row > 0].reset_index(drop=True)
    df = features.add(con, df, MULTIPLIER_FEATURES)
    c = multipliers.learn(df)
    del df
    gc.collect()
    return c


def estimator(name: str, multipliers_path: Path):
    """The `name` estimator ("naive", "simple", "ml"); Simple reads the multipliers
    pickle."""
    if name == "naive":
        return demand.Naive()
    if name == "simple":
        with open(multipliers_path, "rb") as f:
            return demand.Simple(multipliers=pickle.load(f))
    if name == "ml":
        return demand.ML()
    raise ValueError(f"unknown estimator: {name}")


def write_lost_sales(con, name: str, daily: Path, multipliers_path: Path, path: Path,
                     target_range: tuple[date, date] | None = None,
                     with_causes: bool = True) -> dict:
    """An estimator's lost-sales table (out_of_stock + sold_out rows).

    With `target_range=(start, end)` the estimate and the loss are written only to
    the rows in `[start, end)`; the training pool (the in-stock days of the whole
    window) does not change. `with_causes=False` skips the cause tree (no `cause`,
    `opportunity`). Returns: pool_rows, target_rows, tail_rows, total_lost_sales."""
    needed = ESTIMATOR_FEATURES[name]
    k = estimator(name, multipliers_path)

    observations = _read(daily, _OBSERVATION_COLUMNS, ("in_stock",))
    pool = len(observations)
    observations = features.add(con, observations, needed)
    k.fit(observations)
    del observations
    gc.collect()

    target = _read(daily, DAILY_COLUMNS, ("out_of_stock", "sold_out"), span=target_range)
    estimate = k.predict(features.add(con, target, needed))
    del k
    gc.collect()
    ld = lost_sales.write_losses(target, estimate)
    tail = int(ld.attrs.get("tail_rows", 0))
    del estimate, target
    if with_causes:
        ld = cause_tree.assign_causes(ld, con)

    _atomic(path, ".parquet.writing", lambda temp: ld.to_parquet(temp, index=False))
    summary = {"pool_rows": pool, "target_rows": len(ld),
               "tail_rows": tail,
               "total_lost_sales": float(ld["lost_sales"].sum())}
    del ld
    gc.collect()
    return summary
