"""Lock: the Lumoda run through the case's door is the published v4 itself.

Marked `data`: one FULL run (~4 min, peak ~8 GB). The run is written to `output/runs/`
under the name `lumoda` (later calls read it from there). The comparison is against the
published English Parquet export (`data/output/en/retail/`; elsewhere `LUMODA_V4_PARQUET`);
row counts and Σ units come from the DuckDB.

The run records Lumoda's initial allocation, RPT and markdown decisions (Ruling R2): the
fixed schedule (`engine.schedule`) and the clip table (`engine.clip_table`) are built from
here.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from initial_allocation import constants, engine, source


def _parquet_round_trip(df):
    """A Parquet round trip in memory (publishing is `to_parquet(index=False)`; the run
    tables also come back from Parquet: metadata such as a category's name drops)."""
    import io

    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)
    return pd.read_parquet(buffer)


def _parquet_folder() -> Path:
    return Path(os.environ.get("LUMODA_V4_PARQUET") or source.DATABASE.parent / "retail")


def _same_as_published(clean_tables: dict) -> None:
    parquet = _parquet_folder()
    tables = engine.published_form(clean_tables, "full")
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


def _skip_without_data():
    if not source.DATABASE.exists() or not _parquet_folder().exists():
        pytest.skip("no published English v4 (DuckDB or the Parquet export)")


def _lumoda():
    return engine.run(name="lumoda", parameters={}, cache=engine.RUN_DIR, lazy=True)


@pytest.mark.data
def test_lumoda_equals_the_published_v4():
    """Lumoda + recorders (initial allocation, RPT, markdown) + the default seeds (path 0)
    through `engine.run` is the published v4: the run's clean tables with `published_form`
    equal each of the 18 published tables in values, types and order (against the Parquet
    export; DuckDB row counts, Σ units). The logs are full; the engine only clips Lumoda's
    packs (shipped < requested); the clipped options, packs and units in the game season's
    Collection are printed."""
    _skip_without_data()
    k = _lumoda()
    print(f"\nrun: {'from the cache' if k.from_cache else 'new'}; "
          f"engine {k.meta.get('engine_seconds')} s, total {k.meta.get('total_seconds')} s; "
          f"peak memory {k.meta.get('peak_memory_gb')} GB; "
          f"log rows { {a: len(d) for a, d in k.logs.items()} }")
    assert k.meta["demand_seed"] is None and k.meta["operations_seed"] == engine.SEED
    assert k.meta["types"] == {} and k.meta["scale"] == "full"
    _same_as_published(k.tables)

    assert sorted(k.logs) == ["initial_allocation", "markdown", "rpt"]
    for name, d in k.logs.items():
        assert len(d) > 0, name

    w = engine.world()
    t = engine.clip_table(k)
    assert (t["shipped_packs"] < t["requested_packs"]).all()
    opt = w.options.set_index("option_id")
    game = opt[(opt["season_code"] == constants.GAME_SEASON) & (opt["line"] == constants.LINE)]
    t = t[t["option_id"].isin(game.index)]
    pack = k.tables["pack"].groupby("size_set")["units"].sum()
    content = game.loc[t["option_id"], "size_set"].map(pack).to_numpy()
    clipped = (t["requested_packs"] - t["shipped_packs"]).to_numpy()
    print(f"clipping ({constants.GAME_SEASON} {constants.LINE}): {t['option_id'].nunique()}/{len(game)} "
          f"options, {len(t)} (option, store), {int(clipped.sum()):,} packs, "
          f"{int((clipped * content).sum()):,} units")
    assert t["option_id"].nunique() > 0

    s = engine.schedule(k)
    assert len(s.rpt) > 0 and len(s.markdown) > 0
    print(f"schedule: {len(s.rpt)} RPT days, {len(s.markdown)} markdown days, identity {s.identity[:12]}")


@pytest.mark.data
def test_schedule_replay_is_equivalent():
    """A run that replays the `lumoda` run's schedule on the game season's Collection
    options with `rpt=` and `markdown=` (`ScheduledRPT` / `ScheduledMarkdown`; the other
    options take Lumoda's reactive decision, as the fixed-schedule arms are built) produces
    the same 18 tables and the same hidden truth."""
    from initial_allocation.policy import ScheduledMarkdown, ScheduledRPT

    _skip_without_data()
    s = engine.schedule(_lumoda()).freeze()
    game = source.game_options(engine.world(), constants.GAME_SEASON)
    assert len(game) == 210
    assert any(o in d for d in s.rpt.values() for o in game)
    k = engine.run(rpt=ScheduledRPT(engine.lumoda("rpt"), s, game),
                   markdown=ScheduledMarkdown(engine.lumoda("markdown"), s, game), name="lumoda_scheduled",
                   parameters={}, cache=engine.RUN_DIR, lazy=True)
    print(f"\nrun: {'from the cache' if k.from_cache else 'new'}; engine {k.meta.get('engine_seconds')} s, "
          f"total {k.meta.get('total_seconds')} s; peak memory {k.meta.get('peak_memory_gb')} GB")
    assert k.meta["types"] == {"rpt": "initial_allocation.policy.ScheduledRPT",
                               "markdown": "initial_allocation.policy.ScheduledMarkdown"}
    _same_as_published(k.tables)
    truth = _lumoda().table("truth", columns=list(engine.TRUTH_COLUMNS))
    new = k.table("truth", columns=list(engine.TRUTH_COLUMNS))
    for c in engine.TRUTH_COLUMNS:
        np.testing.assert_array_equal(new[c].to_numpy(), truth[c].to_numpy(), err_msg=c)
