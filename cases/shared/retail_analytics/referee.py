"""Referee: the only door to the hidden truth (unmet demand).

`perakende_veri` (the v4 generator, installed pinned from the Turkish repository) and
`retail_lab_data` (the glossary that relabels its output) are imported in this module
alone, and no module of the package imports this one (`tests/test_leak.py` locks it):
the case's report reads the cache through `read()` and hands the table to
`evaluate` as an argument. The estimators do not read the files the referee writes
either.

The full v4 run is regenerated once (`python -m retail_analytics.referee`, the
default policies, the published data's seed; the Turkish repository's
`tests/v4/test_esdegerlik.py` proves the default run is the published data), the raw
daily demand is recorded and the following split is taken per cell-day (spec §4.7):

    own_sales       = the positive row of raw `sales` − substitute sales received
                      (same day, cell)
    unmet_demand    = demand − own_sales
    permanent_loss  = the generator's hidden loss (after substitution, in the source cell)
    substituted     = unmet_demand − permanent_loss

Only cell-days with `demand > 0` and `unmet_demand > 0`, only the window
(2023-01-01 – 2025-12-31). The generator speaks Turkish: its ids are relabelled
through the glossary (`glossary/codes.tsv`, `values.tsv`) and its hidden-truth names
come from `glossary/hidden.tsv`, so what the referee writes is English. The
regenerated published tables are compared with the English DuckDB (`verify`; counts
and sums, which relabelling never changes); if one disagrees no file is written.

No leak: `own_sales`, `unmet_demand`, `substituted` become metrics in `evaluate`,
never estimator inputs.

Memory: `demand` [day, cell] int16 (~0.3 GB); no second dense matrix of the same size
is built, own sales are kept sparse and the difference is taken only on `demand > 0`
cell-days. The full run needs ~5 GB; run it alone.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from perakende_veri.v4 import tablolar as v4_tables
from perakende_veri.v4.dunya import dunya_kur
from perakende_veri.v4.magaza import Olcek
from perakende_veri.v4.motor import simule_et
from perakende_veri.v4.uret import yayimla
from retail_lab_data import glossary

from retail_analytics import order, source

REFEREE_DIR = Path(__file__).resolve().parents[1] / "output" / "referee"
COMMAND = "python -m retail_analytics.referee"

_G = glossary.load()
_HIDDEN = {r["name_tr"]: r["name_en"] for r in _G.rows("hidden.tsv")}

# The generator's names for its raw outputs (Turkish, as the generator speaks).
_RAW_DEMAND, _RAW_SALES, _RAW_SUBSTITUTE, _RAW_HIDDEN_LOSS = (
    "talep", "satis", "ikame_satis", "gizli_kayip")
_TR_COLUMNS = ["talep", "kendi_satis", "karsilanmayan", "ikameye_giden", "kalici_kayip"]
REFEREE_COLUMNS = [_HIDDEN[c] for c in _TR_COLUMNS]
UNMET_FILE = f"{_HIDDEN['karsilanmayan']}.parquet"
SUBSTITUTE_FILE = f"{_HIDDEN['ikame_alinan']}.parquet"
_ID_COLUMNS = ["store_id", "product_id"]


def _keyed(df: pd.DataFrame, C: int, positive: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(day, cell, units) → (increasing unique key `day*C + cell`, total units).

    `positive` drops returns (negative units). The engine writes one row per cell-day,
    so the key is already increasing (fast path); otherwise it is deduplicated by
    summing."""
    day = df["gun"].to_numpy(dtype=np.int64)
    cell = df["hucre"].to_numpy(dtype=np.int64)
    units = df["adet"].to_numpy(dtype=np.int64)
    if positive:
        m = units > 0
        day, cell, units = day[m], cell[m], units[m]
    key = day * C + cell
    if len(key) > 1 and not np.all(key[1:] > key[:-1]):
        unique, inverse = np.unique(key, return_inverse=True)
        units = np.bincount(inverse, weights=units, minlength=len(unique)).astype(np.int64)
        key = unique
    return key, units


def _cell_order(world) -> np.ndarray:
    """Cell → its rank in (store_id, product_id) order of the published tables (the
    Turkish ids sorted as text, which is the canonical order of the English ids)."""
    m = world.magazalar["magaza_id"].to_numpy().astype(str)[np.asarray(world.hucre_magaza)]
    u = world.urunler["urun_id"].to_numpy().astype(str)[np.asarray(world.hucre_sku)]
    order_ = np.lexsort((u, m))
    rank = np.empty(len(order_), dtype=np.int64)
    rank[order_] = np.arange(len(order_))
    return rank


def _relabel_ids(df: pd.DataFrame) -> pd.DataFrame:
    """The generator's cell table (tarih, magaza_id, urun_id, ...) in English: column
    names from the glossary, ids through `glossary.id`, ids as categoricals in
    canonical order. Rows keep their order."""
    out = pd.DataFrame(index=df.index)
    out["date"] = df["tarih"].astype("datetime64[ns]")
    for tr, en, kind in (("magaza_id", "store_id", "store_id"),
                         ("urun_id", "product_id", "product_id")):
        cat = pd.Categorical(df[tr])
        english = [_G.id(kind, str(v)) for v in cat.categories]
        values = pd.Categorical.from_codes(cat.codes, categories=english)
        out[en] = pd.Categorical(values, categories=order.categories(kind, english))
    for c in df.columns.drop(["tarih", "magaza_id", "urun_id"]):
        out[_HIDDEN.get(c) or _G.column("satis", c)] = df[c].to_numpy()
    return out


def unmet_demand_table(world, raw: dict) -> pd.DataFrame:
    """The referee table: `date, store_id, product_id, demand, own_sales, unmet_demand,
    substituted, permanent_loss` (int32; only `unmet_demand > 0`, inside the window,
    sorted by (date, store_id, product_id) in canonical order).

    `raw`: the output of `simule_et(..., kayit_talep=True)` (`talep`, `satis`,
    `ikame_satis`, `gizli_kayip`). If the split's identities do not hold
    (`own_sales > demand`, `permanent_loss > unmet_demand`) a `RuntimeError` with the
    numbers."""
    demand = np.asarray(raw[_RAW_DEMAND])
    D, C = demand.shape
    first, last = v4_tables.pencere()
    demand_flat = demand.reshape(-1)           # [D*C] view, no copy

    # own sales (sparse): positive sales − substitute sales received
    s_key, own = _keyed(raw[_RAW_SALES], C, positive=True)
    i_key, substitute = _keyed(raw[_RAW_SUBSTITUTE], C)
    if len(i_key):
        pos = np.minimum(np.searchsorted(s_key, i_key), max(len(s_key) - 1, 0))
        if not len(s_key) or not np.array_equal(s_key[pos], i_key):
            raise RuntimeError("referee: substitute sales received on a cell-day without sales")
        own[pos] -= substitute
    over = (own > demand_flat[s_key]) | (own < 0)
    if over.any():
        raise RuntimeError(
            f"referee: own_sales exceeds demand or is negative: {int(over.sum())} cell-days "
            f"(sales rows {len(s_key)})")

    # demand > 0 cell-days (window) and their difference from own sales
    window_flat = demand_flat[first * C:(last + 1) * C]
    key = np.flatnonzero(window_flat > 0)
    t = window_flat[key].astype(np.int32)
    key += first * C
    pos = np.minimum(np.searchsorted(s_key, key), max(len(s_key) - 1, 0))
    if len(s_key):
        found = s_key[pos] == key
        k = np.where(found, own[pos], 0).astype(np.int32)
        del found
    else:
        k = np.zeros(len(key), dtype=np.int32)
    del pos
    unmet = t - k
    keep = unmet > 0
    key, t, k, unmet = key[keep], t[keep], k[keep], unmet[keep]
    del keep

    # permanent loss (hidden loss) inside the window; it must be on an unmet cell-day
    g_key, g_units = _keyed(raw[_RAW_HIDDEN_LOSS], C)
    inside = (g_key >= first * C) & (g_key < (last + 1) * C)
    g_key, g_units = g_key[inside], g_units[inside]
    permanent = np.zeros(len(key), dtype=np.int32)
    if len(g_key):
        pos = np.minimum(np.searchsorted(key, g_key), max(len(key) - 1, 0))
        matched = (key[pos] == g_key) if len(key) else np.zeros(len(g_key), bool)
        missing = int((~matched).sum())
        if len(key):
            permanent[pos[matched]] = g_units[matched]
        if missing:
            raise RuntimeError(
                f"referee: permanent_loss on a cell-day without unmet demand: {missing} cell-days")
    over = permanent > unmet
    if over.any():
        raise RuntimeError(
            f"referee: permanent_loss exceeds unmet_demand: {int(over.sum())} / {len(unmet)} "
            "cell-days")

    day, cell = key // C, key % C
    rank = _cell_order(world)
    sort_key = day * C + rank[cell]
    if len(sort_key) > 1 and not np.all(sort_key[1:] > sort_key[:-1]):
        p = np.argsort(sort_key, kind="stable")
        day, cell, t, k, unmet, permanent = day[p], cell[p], t[p], k[p], unmet[p], permanent[p]
    raw_df = pd.DataFrame({
        "gun": day, "hucre": cell, "talep": t, "kendi_satis": k,
        "karsilanmayan": unmet, "ikameye_giden": unmet - permanent, "kalici_kayip": permanent,
    })
    return _relabel_ids(v4_tables.hucre_tablosu(world, raw_df))


def substitute_sales_table(world, raw: dict) -> pd.DataFrame:
    """Substitute sales in the receiving cell: `date, store_id, product_id, units`
    (int32; inside the window; these units are already in `sales`)."""
    df = v4_tables.hucre_tablosu(world, raw[_RAW_SUBSTITUTE])
    df["adet"] = df["adet"].astype(np.int32)
    df = df.sort_values(["tarih", "magaza_id", "urun_id"], kind="stable").reset_index(drop=True)
    return _relabel_ids(df)


def _english(table_tr: str, df: pd.DataFrame) -> pd.DataFrame:
    """A regenerated published table under its English column names (values untouched)."""
    return df.rename(columns={c: _G.column(table_tr, c) for c in df.columns})


def verify(tables: dict, con) -> dict[str, bool]:
    """Compares the regenerated published tables with the English DuckDB.

    Keys: `sales_rows`, `sales_units` (Σ units), `stock_rows`, `shipment_rows`,
    `daily_sales` (the units sold each day). `tables`: `sales`, `stock`, `shipment`
    (dirty, as published, with English column names)."""
    rows, units = con.execute("select count(*), coalesce(sum(units), 0) from sales").fetchone()
    result = {
        "sales_rows": len(tables["sales"]) == int(rows),
        "sales_units": int(tables["sales"]["units"].sum()) == int(units),
        "stock_rows": len(tables["stock"])
        == int(con.execute("select count(*) from stock").fetchone()[0]),
        "shipment_rows": len(tables["shipment"])
        == int(con.execute("select count(*) from shipment").fetchone()[0]),
    }
    db = con.execute("select date, sum(units) as units from sales group by date").df()
    db = pd.Series(db["units"].to_numpy(dtype=np.int64), index=pd.to_datetime(db["date"])
                   ).sort_index()
    new = tables["sales"].groupby("date", observed=True)["units"].sum()
    new = pd.Series(new.to_numpy(dtype=np.int64), index=pd.to_datetime(new.index)).sort_index()
    result["daily_sales"] = bool(db.index.equals(new.index)
                                 and np.array_equal(db.to_numpy(), new.to_numpy()))
    return result


def _run() -> tuple[pd.DataFrame, pd.DataFrame, dict, int]:
    """The full v4 run: (unmet demand, substitute sales, published tables to verify,
    world seed). Heavy: ~2–5 min, a few GB."""
    world = dunya_kur(Olcek.TAM)
    raw = simule_et(world, kayit_talep=True)
    unmet = unmet_demand_table(world, raw)
    substitute = substitute_sales_table(world, raw)
    del raw[_RAW_DEMAND]
    tables = yayimla(world, raw)
    del raw
    published = {_G.table(t): _english(t, tables[t]) for t in ("satis", "stok", "sevkiyat")}
    return unmet, substitute, published, int(world.tohum)


def build(path: Path = REFEREE_DIR) -> None:
    """Builds the referee cache: `unmet_demand.parquet`, `substitute_sales.parquet`,
    `meta.json`. If verification fails, `RuntimeError` and no file is written."""
    path = Path(path)
    t0 = time.perf_counter()
    unmet, substitute, tables, seed = _run()
    con = source.connect()
    try:
        checks = verify(tables, con)
    finally:
        con.close()
    del tables
    failed = [a for a, d in checks.items() if not d]
    if failed:
        raise RuntimeError(
            f"referee: the regenerated published data differs from the DuckDB: {failed}; "
            "no file written")
    path.mkdir(parents=True, exist_ok=True)
    unmet.to_parquet(path / UNMET_FILE, index=False, compression="zstd")
    substitute.to_parquet(path / SUBSTITUTE_FILE, index=False, compression="zstd")
    meta = {
        "seed": seed,
        "seconds": round(time.perf_counter() - t0, 1),
        "checks": checks,
        "row_counts": {UNMET_FILE.removesuffix(".parquet"): len(unmet),
                       SUBSTITUTE_FILE.removesuffix(".parquet"): len(substitute)},
        "totals": {s: int(unmet[s].to_numpy().sum(dtype=np.int64)) for s in REFEREE_COLUMNS},
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                    encoding="utf-8")


def _types(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = df["date"].astype("datetime64[ns]")
    for s in _ID_COLUMNS:
        df[s] = order.categorical(s, df[s])
    for s in df.columns.drop(["date", *_ID_COLUMNS]):
        df[s] = df[s].astype("int32")
    return df


def read(path: Path = REFEREE_DIR) -> dict:
    """`unmet_demand`, `substitute_sales` (DataFrames) and `meta` (dict). Without the
    cache, `FileNotFoundError` (naming the command that builds it)."""
    path = Path(path)
    files = [path / a for a in (UNMET_FILE, SUBSTITUTE_FILE, "meta.json")]
    missing = [d.name for d in files if not d.exists()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not in {path}. Build it first: {COMMAND}")
    return {
        UNMET_FILE.removesuffix(".parquet"): _types(pd.read_parquet(files[0])),
        SUBSTITUTE_FILE.removesuffix(".parquet"): _types(pd.read_parquet(files[1])),
        "meta": json.loads(files[2].read_text(encoding="utf-8")),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    build()
    m = read()["meta"]
    print(json.dumps(m, indent=2, ensure_ascii=False))
    print(f"Output: {REFEREE_DIR}")


if __name__ == "__main__":
    main()
