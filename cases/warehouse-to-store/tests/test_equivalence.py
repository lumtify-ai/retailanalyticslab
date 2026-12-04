"""Lock: the Lumoda run through the case's door is the published v4 itself.

Marked `data`: one FULL run (~4–7 min, peak ~10 GB). The run is written to `output/runs/`
under the name `lumoda_unconstrained` (later calls read it from there). This run also
records Lumoda's replenishment requests (Ruling R4): the story selection reads the
proportional cut from here; the initial allocation and outlet transfer recorders
(`record=True`, the default) are the shadow ledger's gross flows.
"""

import numpy as np
import pandas as pd
import pytest

from warehouse_to_store import engine, source


def _parquet_round_trip(df):
    """A Parquet round trip in memory (publishing is `to_parquet(index=False)`; the run
    tables also come back from Parquet: metadata such as a category's name drops)."""
    import io

    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)
    return pd.read_parquet(buffer)


@pytest.mark.data
def test_lumoda_unconstrained_equals_the_published_v4():
    """Lumoda + recorders (initial allocation, outlet transfer and replenishment) + the
    default seeds + buy ratio 1.0 through `engine.run` is the published v4: the run's clean
    tables with `published_form` equal each of the 18 published tables in values, types
    and order (against the English Parquet export; DuckDB row counts, Σ units). The logs
    are full and consistent: the replenishment shipped per cell-day is not more than
    requested. The `unmet_demand > 0` subset of the hidden truth equals the referee's
    cache (if the cache is there)."""
    from retail_analytics import referee

    parquet = source.DATABASE.parent / "retail"
    if not source.DATABASE.exists() or not parquet.exists():
        pytest.skip("no published English v4")
    k = engine.run(engine.Recorder(engine.lumoda("replenishment")), name="lumoda_unconstrained",
                   parameters={}, cache=engine.RUN_DIR)
    print(f"\nrun: {'from the cache' if k.from_cache else 'new'}; "
          f"engine {k.meta.get('engine_seconds')} s, total {k.meta.get('total_seconds')} s; "
          f"peak memory {k.meta.get('peak_memory_gb')} GB; "
          f"log rows { {a: len(d) for a, d in k.logs.items()} }")
    assert k.meta["initial_buy_ratio"] == 1.0 and k.meta["record"] is True
    assert k.meta["demand_seed"] is None and k.meta["operations_seed"] == engine.SEED

    tables = engine.published_form(k.tables, "full")
    published = sorted(p.stem for p in parquet.glob("*.parquet"))
    assert len(published) == 18
    assert sorted(tables) == published
    for name in published:
        pd.testing.assert_frame_equal(
            _parquet_round_trip(tables[name]), pd.read_parquet(parquet / f"{name}.parquet"), obj=name)

    con = source.connect()
    try:
        for name in published:
            n = con.execute(f"select count(*) from {name}").fetchone()[0]
            assert len(tables[name]) == int(n), name
        units = con.execute("select sum(units) from sales").fetchone()[0]
    finally:
        con.close()
    assert int(tables["sales"]["units"].sum()) == int(units)
    del tables

    # Logs: the three recorders are full; the replenishment shipped does not exceed the request
    assert sorted(k.logs) == ["initial_allocation", "outlet_transfer", "replenishment"]
    for name, d in k.logs.items():
        assert len(d) > 0, name
    request = k.logs["replenishment"]
    assert list(request.columns) == ["day", "index", "value"] and (request["value"] > 0).all()
    w = engine.world()
    key = source.cell_key(w)
    s = k.tables["shipment"]
    s = s[s["type"].astype(str) == "replenishment"]
    day0 = pd.Timestamp(w.calendar["date"].iloc[0])
    day = ((pd.to_datetime(s["date"]) - day0).dt.days.to_numpy(dtype=np.int64))
    cell = key.get_indexer(s["destination"].astype(str) + "|" + s["product_id"].astype(str))
    assert (cell >= 0).all()
    shipped = pd.Series(s["units"].to_numpy(dtype=np.int64)).groupby([day, cell]).sum()
    requested = request.set_index(["day", "index"])["value"]
    common = requested.reindex(shipped.index)
    assert common.notna().all(), "replenishment went to a cell-day without a request"
    assert (shipped.to_numpy() <= common.to_numpy()).all()
    print(f"replenishment: requested {int(requested.sum()):,}, shipped (in the window) {int(shipped.sum()):,}")

    g = k.truth
    assert ((g["own_sales"] + g["unmet_demand"]) == g["demand"]).all()
    assert ((g["substituted"] + g["permanent_loss"]) == g["unmet_demand"]).all()
    try:
        r = referee.read()
    except FileNotFoundError:
        return
    ref = r["unmet_demand"]
    sub = g[g["unmet_demand"] > 0].reset_index(drop=True)
    assert len(sub) == len(ref)
    np.testing.assert_array_equal(sub["date"].to_numpy(), ref["date"].to_numpy())
    for c in ("store_id", "product_id"):
        np.testing.assert_array_equal(sub[c].astype(str).to_numpy(), ref[c].astype(str).to_numpy())
    for c in engine.TRUTH_COLUMNS:
        np.testing.assert_array_equal(sub[c].to_numpy(), ref[c].to_numpy(), err_msg=c)
