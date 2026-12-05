"""The case's measurement side: Lumoda's shipped packs, the ns conversion, conservation, pack-aware
metrics, Initial allocation's cache (read-only), the validation command (spec §0/5–7, §0/11, §0/16,
§4.2).

    ns = lumoda_shipped(run_validation(0))                  # Lumoda's shipped packs (option, store)
    k = run("p2", patterns, assignment, ns)                 # simulation (`simulation.run`)
    measure(k)                                              # Initial allocation's metrics + pack metrics

    ..\\..\\.venv\\Scripts\\python -m size_and_pack.runner validation [--path P] [--scale full|small]

This module is on the measurement side (allowed in `tests/test_leak.py`): it imports Initial
allocation's engine and metrics (and the generator's rules through `simulation`). The decision
modules (`policy` included) do not import it.

**The simulation is apart** (Ruling R14). The run, the world copy, the policies and the cache key
are in `size_and_pack.simulation` (`run`, `prepare`, `run_validation` can be taken from here too
under the same names, for convenience). This module does not enter the simulation key: a change in
the measurement leaves the cached runs valid, and the measurement is done again from the cached
tables (`game`, the measurement code digest).

**Measurement** (`measure`). Initial allocation's `metrics.compute` (with the published world's public
fields; the packed copy differs only in `packs`) and the pack-aware log metrics (`pack_metrics`):
Initial allocation's `clipped_units` assumes the standard pack (`pack_units`); in this case

    clipped_units    Σ (requested − shipped packs) × the units of the chosen pack (`engine.clip_table`,
                     game options; the chosen pack from `logs["pack_choice"]`, without a log the set's
                     standard pack). With 7-unit packs the same number as Initial allocation's
    clipped_cells    clipped (option, store) pairs
    clipped_options  game options with at least one clipped pair
    requested_units  Σ requested packs × the units of the chosen pack; the same scope as the clipping:
                     the game options whose shipments are wholly in the run's window
                     (`compared_options`, the rule of `clip_table`). In the full window that is every
                     game option, and requested − shipped = clipped
    pack_types       the number of distinct size patterns shipped to five-size sets in the game
                     options' initial allocation (not pack ids: the same pattern is added to every set
                     under its own `pack_id`; the accessory's one-size pack is no pattern and is not
                     counted). Lumoda 1, P1 1, P2 2

and the first-4-weeks size metrics (`first4_size_metrics`, Ruling R19; the headline metrics are the
first weeks, spec §0/12): Initial allocation's `broken_pair_share_pct`, `size_loss_share` and
`in_stock_pair_days` by the same method (`metrics._size`, the daily table `metrics._daily` over the
same range), with the window of `availability_first4`: from the option's first arrival `FIRST4_DAYS`
(28) days, cut at the exit, [b_o, min(b_o + 28, c_o)). Their names end in `_first4`.

In the validation arm (`ns=None`, the standard pack) every Initial allocation metric equals Initial
allocation's `lumoda` run's metrics exactly (`test_validation_small`; on FULL `python -m
size_and_pack.runner validation`). In the pack arms the same goods: per game (option, store) the
shipped units equal Lumoda's shipped units, clipping 0 (`conservation`).

**Lumoda's shipped packs** (`lumoda_shipped`): the `initial_allocation` rows of a run's `shipment`;
packs = the size's units ÷ the pack's (`pack_id`, the run's `pack` table) content in that size. For
the 12-unit arms `convert_ns` (units ÷ 12, the option total to the stores by largest remainder) and
`conversion_summary` (the unit difference, the pairs that fall to zero).

**Paths.** `lumoda_ns(p)`: the path's Lumoda `ns`; from Initial allocation's cached `lumoda` /
`p<p>_lumoda` run if it opens read-only, else from this case's validation arm on that path. The grid
(`game`) always takes the path's ns from the case's own validation arm.

**The validation command** (`validate`). Runs the validation arm or reads it from the cache; compares
its shipped packs with Initial allocation's cached Lumoda run and its metrics with Initial allocation's
recorded metrics (`game.json` / `paths.json`). If either is missing (the cache or the record) the
comparison does not count as made: exit 1.

**Order.** The tables this module builds are sorted through the canonical keys
(`size_and_pack.ordering`): the initial allocation table by option, store and pack id (`_pack_key`: a
designed pack sorts before the standard ones, by pattern then by set, as the Turkish `PKD<d>-PKT<s>`
ids do), the (option, store) dictionaries in canonical order, and `convert_ns` takes the options and,
within an option, the stores in canonical order (the largest-remainder tie-break follows the store
order). A list of metric names (the metrics that differ from Initial allocation's) sorts by the
metrics' Turkish names (`metric_key`, from `glossary/library.tsv`).
"""

import argparse
import copy
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game
from initial_allocation import metrics as ia_metrics
from initial_allocation import source as ia_source
from retail_lab_data import glossary

from size_and_pack import ordering, policy, simulation
from size_and_pack.simulation import (GAME_SEASON, RUN_DIR, PackRecorder, Preparation,  # noqa: F401 (convenience)
                                      game_options, prepare, run, run_validation, validation_name,
                                      world_copy)

INITIAL_ALLOCATION = "initial_allocation"      # the shipment type and the log of the initial allocation


# ---------------------------------------------------------------------------
# Order
# ---------------------------------------------------------------------------


def _pack_key(pack_id) -> tuple:
    """The Turkish order of pack ids: the designed packs (`PKD<d>-PKT<s>`) before the published ones
    (`PKT<s>`), a designed one by pattern then by set; `<standard>_<d>` here (module note)."""
    v = str(pack_id)
    standard, sep, d = v.rpartition(policy.DESIGNED_SEPARATOR)
    if sep and d.isdigit():
        return (0, d, standard)
    return (1, "", v)


@functools.cache
def _turkish_metric_names() -> dict[str, str]:
    g = glossary.load()
    names = {}
    for r in g.rows("library.tsv"):
        if r["kind"] in ("ia_key", "sp_key"):
            names.setdefault(r["name_en"], r["name_tr"])
    return names


def metric_key(name: str) -> tuple:
    """Sort key of a metric name: its Turkish name (`glossary/library.tsv` kinds ia_key, sp_key; a
    `_<n>` suffix and `_first4` kept as `_<n>` and `_ilk4`); a name without one sorts by its text."""
    names = _turkish_metric_names()
    v = str(name)
    if v in names:
        return (names[v],)
    stem, _, tail = v.rpartition("_")
    if tail == "first4" and stem in names:
        return (names[stem] + "_ilk4",)
    if tail.isdigit() and stem in names:
        return (f"{names[stem]}_{tail}",)
    return (v,)


def _as_dict(t: pd.DataFrame, column: str) -> dict[tuple[str, str], int]:
    g = t.groupby(["option_id", "store_id"])[column].sum()
    g = ordering.sort_index(g, {"option_id": "option_id", "store_id": "store_id"})
    return {(str(o), str(m)): int(v) for (o, m), v in g.items() if v > 0}


# ---------------------------------------------------------------------------
# Shipped packs, ns conversion, conservation
# ---------------------------------------------------------------------------


def _table(k, name: str, columns) -> pd.DataFrame:
    if hasattr(k, "table"):
        return k.table(name, columns=list(columns))
    return k[name][list(columns)].reset_index(drop=True)


INITIAL_ALLOCATION_COLUMNS = ["option_id", "store_id", "pack_id", "packs", "units"]


def initial_allocation_table(run_tables) -> pd.DataFrame:
    """The initial allocation shipments: packs and units per (option, store, pack_id). Packs = the
    size's units ÷ the pack's content in that size (the run's `pack` table); a `RuntimeError` if the
    units are not a multiple of the content or a shipment's sizes give different pack counts.
    `run_tables`: a `Run`, a `RunRecord` or a dict of the `shipment`, `product` and `pack` tables.
    Rows in canonical (option, store, pack) order."""
    s = _table(run_tables, "shipment", ["date", "destination", "product_id", "units", "type", "pack_id"])
    s = s[(s["type"].astype(str) == INITIAL_ALLOCATION).to_numpy()]
    if not len(s):
        return pd.DataFrame({c: pd.Series([], dtype=object if c.endswith("_id") else np.int64)
                             for c in INITIAL_ALLOCATION_COLUMNS})
    u = _table(run_tables, "product", ["product_id", "option_id", "size_order"])
    u = u.set_index(u["product_id"].astype(str))
    p = _table(run_tables, "pack", ["pack_id", "size_order", "units"])
    product = s["product_id"].astype(str)
    t = pd.DataFrame({
        "date": s["date"].to_numpy(),
        "option_id": product.map(u["option_id"].astype(str)).to_numpy(),
        "store_id": s["destination"].astype(str).to_numpy(),
        "pack_id": s["pack_id"].astype(str).to_numpy(),
        "size_order": product.map(u["size_order"]).to_numpy(dtype=np.int64),
        "units": s["units"].to_numpy(dtype=np.int64),
    })
    p = pd.DataFrame({"pack_id": p["pack_id"].astype(str).to_numpy(),
                      "size_order": p["size_order"].to_numpy(dtype=np.int64),
                      "content": p["units"].to_numpy(dtype=np.int64)})
    t = t.merge(p, on=["pack_id", "size_order"], how="left")
    c = t["content"].fillna(0).to_numpy(dtype=np.int64)
    if (c <= 0).any() or (t["units"].to_numpy() % np.maximum(c, 1) != 0).any():
        raise RuntimeError("an initial allocation shipment is not a multiple of the pack content "
                           "(pack and shipment do not match)")
    t["packs"] = t["units"].to_numpy() // c
    key = ["option_id", "store_id", "pack_id"]
    # integer sums: the group order changes no number (the result is sorted canonically at the end)
    ship = t.groupby(key + ["date"])["packs"].agg(["min", "max"])
    if (ship["min"] != ship["max"]).any():
        raise RuntimeError("the sizes of an initial allocation shipment give different pack counts: "
                           f"{int((ship['min'] != ship['max']).sum())} shipments")
    packs = ship["min"].groupby(level=key).sum().rename("packs")
    units = t.groupby(key)["units"].sum()
    out = pd.concat([packs, units], axis=1).reset_index()[INITIAL_ALLOCATION_COLUMNS].astype(
        {"packs": np.int64, "units": np.int64})
    o_rank = ordering.rank("option_id", out["option_id"])
    m_rank = ordering.rank("store_id", out["store_id"])
    packs_sorted = {p: i for i, p in enumerate(sorted(set(out["pack_id"]), key=_pack_key))}
    p_rank = out["pack_id"].map(packs_sorted).to_numpy(dtype=np.int64)
    order = np.lexsort((p_rank, m_rank, o_rank))
    return out.iloc[order].reset_index(drop=True)


def lumoda_shipped(run_tables) -> dict[tuple[str, str], int]:
    """The packs a run's (Lumoda's) initial allocation shipped per (option_id, store_id)
    (`initial_allocation_table`; positive only)."""
    return _as_dict(initial_allocation_table(run_tables), "packs")


def shipped_units(run_tables) -> dict[tuple[str, str], int]:
    """The units the initial allocation shipped per (option_id, store_id) (positive only)."""
    return _as_dict(initial_allocation_table(run_tables), "units")


def convert_ns(shipped: dict, pack_units: int, rounding: str = "nearest") -> dict[tuple[str, str], int]:
    """From units to packs of `pack_units` (the 12-unit arms, R10): per option a total of
    ⌊Σ units ÷ pack_units + ½⌋ packs (`rounding` "nearest"; "down": ⌊Σ units ÷ pack_units⌋, so that the
    arm asks for no more units than Lumoda, R22), to the stores by their unit share with the largest
    remainder (v4 `en_buyuk_kalan`; on a tie the store_id order). A store whose share falls to 0 gets
    0 packs (absent from the dict; `conversion_summary` counts it)."""
    a = int(pack_units)
    if a <= 0:
        raise ValueError(f"the pack units must be positive: {pack_units}")
    if rounding not in ("nearest", "down"):
        raise ValueError(f"the rounding must be 'nearest' or 'down': {rounding!r}")
    option: dict[str, dict[str, int]] = {}
    for (o, m), v in shipped.items():
        if int(v) < 0:
            raise ValueError(f"units cannot be negative: {(o, m)} → {v}")
        option.setdefault(str(o), {})[str(m)] = int(v)
    ns = {}
    for o in ordering.sort_values(option, "option_id"):
        d = option[o]
        stores = ordering.sort_values(d, "store_id")
        units = np.array([d[m] for m in stores], dtype=np.int64)
        total = (int((2 * int(units.sum()) + a) // (2 * a)) if rounding == "nearest"   # ⌊Σ/a + ½⌋, in integers
                 else int(units.sum()) // a)
        for m, n in zip(stores, simulation.largest_remainder(total, units)):
            if n > 0:
                ns[(o, m)] = int(n)
    return ns


def conversion_summary(shipped: dict, ns: dict, pack_units: int, rounding: str = "nearest") -> dict[str, int]:
    """The cost of `convert_ns`: Lumoda's and the arm's total units, the difference (arm − Lumoda), the
    pairs with units and those whose packs fall to 0; per option the largest |pack_units × Σ packs −
    Σ units| and its limit (`rounding` "nearest": ⌊pack_units ÷ 2⌋, the option total to the nearest
    whole pack; "down": pack_units − 1)."""
    a = int(pack_units)
    lumoda = {(str(o), str(m)): int(v) for (o, m), v in shipped.items() if int(v) > 0}
    arm = int(sum(int(v) for v in ns.values())) * a
    opt_lumoda: dict[str, int] = {}
    opt_arm: dict[str, int] = {}
    for (o, _), v in lumoda.items():
        opt_lumoda[o] = opt_lumoda.get(o, 0) + v
    for (o, _), v in ns.items():
        opt_arm[str(o)] = opt_arm.get(str(o), 0) + int(v) * a
    largest = max((abs(opt_arm.get(o, 0) - v) for o, v in opt_lumoda.items()), default=0)
    return {"lumoda_units": int(sum(lumoda.values())), "arm_units": arm, "diff_units": arm - int(sum(lumoda.values())),
            "cells": len(lumoda), "zero_cells": int(sum(1 for k in lumoda if int(ns.get(k, 0)) == 0)),
            "options": len(opt_lumoda), "option_max_diff": int(largest),
            "option_diff_limit": a // 2 if rounding == "nearest" else a - 1}


def conservation(run_, reference_units: dict) -> dict[str, int]:
    """The same goods: between the run's initial allocation units and `reference_units` ((option,
    store) → units; e.g. Lumoda's `shipped_units`), in the reference's options: pairs, differing pairs,
    Σ|difference| and Σ(arm − reference)."""
    ref = {(str(o), str(m)): int(v) for (o, m), v in reference_units.items()}
    selected = {o for o, _ in ref}
    arm = {a: v for a, v in shipped_units(run_).items() if a[0] in selected}
    keys = set(ref) | set(arm)
    diff = [arm.get(a, 0) - ref.get(a, 0) for a in keys]
    return {"cells": len(keys), "diff_cells": int(sum(f != 0 for f in diff)),
            "diff_units": int(sum(abs(f) for f in diff)), "net_diff_units": int(sum(diff))}


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _pack_sizes(run_) -> tuple[np.ndarray, dict[str, int], np.ndarray, pd.DataFrame]:
    """From the run's `pack` table: (pack_ids, set → standard index, [P] pack units, content table
    pack_id × size_order)."""
    p = run_.table("pack", columns=["pack_id", "size_set", "size_order", "units"])
    ids, standard = policy.pack_indexes(p)
    size = p.groupby("pack_id", sort=False)["units"].sum().reindex(ids).to_numpy(dtype=np.int64)
    # looked up by pack id only (`.loc`): the row order of the pivot changes nothing
    content = p.pivot_table(index=p["pack_id"].astype(str), columns="size_order", values="units",
                            aggfunc="sum", fill_value=0)
    return ids, standard, size, content


def compared_options(run_, w) -> np.ndarray:
    """The option indexes whose shipments are wholly in the run's window (`engine.clip_table`'s rule of
    comparison, as it is): the first decision day in the initial allocation log at or after the window
    start, and max(launch, last decision day) on or before the window's and the run's last day."""
    log = run_.logs["initial_allocation"]
    if not len(log):
        return np.zeros(0, dtype=np.int64)
    date = pd.DatetimeIndex(pd.to_datetime(w.calendar["date"]))
    D = min(int(run_.meta.get("n_days") or w.n_days), len(date))
    first, last = simulation.WINDOW_START, min(simulation.WINDOW_END, date[D - 1])
    decision = log.groupby("arg0")["day"].agg(["min", "max"])
    o = decision.index.to_numpy(dtype=np.int64)
    launch = pd.DatetimeIndex(pd.to_datetime(w.options["launch_date"]))[o]
    whole = (date[decision["min"].to_numpy()] >= first) & (np.maximum(launch, date[decision["max"].to_numpy()]) <= last)
    return o[np.asarray(whole)]


def pack_metrics(run_, w) -> dict[str, float]:
    """The pack-aware log metrics (module note), in the game options."""
    game = game_options(w)
    game_ids = set(simulation.option_ids(w, game))
    O, M = len(w.options), len(w.stores)
    ids, standard, size, content = _pack_sizes(run_)
    size_set = w.options["size_set"].astype(str).to_numpy()
    choice = np.full((O, M), -1, dtype=np.int64)
    for o in game:
        choice[o, :] = standard[size_set[o]]
    ps = run_.logs.get("pack_choice")
    if ps is not None and len(ps):
        last = ps.sort_values("day", kind="stable").drop_duplicates(["arg0", "index"], keep="last")
        choice[last["arg0"].to_numpy(), last["index"].to_numpy()] = last["value"].to_numpy()
    units = np.where(choice >= 0, size[np.maximum(choice, 0)], 0)

    compared = np.intersect1d(game, compared_options(run_, w))
    log = run_.logs["initial_allocation"]
    k = log[np.isin(log["arg0"].to_numpy(), compared) & (log["index"].to_numpy() >= 0)]
    requested = np.maximum(k["value"].to_numpy(dtype=np.int64), 0)
    requested_units = int((requested * units[k["arg0"].to_numpy(), k["index"].to_numpy()]).sum())

    clip = engine.clip_table(run_, w)
    clip = clip[clip["option_id"].isin(game_ids)]
    o_idx = pd.Index(w.options["option_id"].astype(str)).get_indexer(clip["option_id"])
    m_idx = pd.Index(w.stores["store_id"].astype(str)).get_indexer(clip["store_id"])
    clipped = int(((clip["requested_packs"] - clip["shipped_packs"]).to_numpy() * units[o_idx, m_idx]).sum())
    t = initial_allocation_table(run_)
    shipped = t.loc[t["option_id"].isin(game_ids), "pack_id"].astype(str).unique()
    # a set of pattern contents: the order of the pack ids changes no count
    five = content.loc[[i for i in shipped if (content.loc[i] > 0).sum() > 1]]
    types = len({tuple(int(x) for x in r) for r in five.to_numpy()})
    return {"clipped_units": float(clipped), "clipped_cells": float(len(clip)),
            "clipped_options": float(clip["option_id"].nunique()),
            "requested_units": float(requested_units), "pack_types": float(types)}


FIRST4_DAYS = ia_metrics.FIRST4_DAYS


def first4_size_metrics(run_, w, cmap=None, days: int = FIRST4_DAYS) -> dict[str, float]:
    """The broken-set share, the size loss share and the in-stock pair-days of the first `days` days
    (module note): Initial allocation's `_size`, with the scope's exit days min(exit, first arrival +
    days) (as `_customer_mask`'s `horizon`). The daily table over the same range as `compute`'s."""
    cmap = ia_source.build_map(w) if cmap is None else cmap
    k = ia_metrics.Scope(w, cmap, ia_source.game_options(w, GAME_SEASON))
    names = ("broken_pair_share_pct", "size_loss_share", "in_stock_pair_days")
    if not len(k.opt):
        return {f"{a}_first4": 0.0 for a in names}
    ship = run_.table("shipment", ia_metrics.SHIPMENT_COLUMNS, products=k.skus)
    start = ia_metrics.starts(ship, k)
    truth = run_.table(ia_metrics.TRUTH, ia_metrics.TRUTH_COLUMNS_USED, products=k.skus)
    initial = ia_metrics._initial_units(ship, k)
    day_start = pd.Timestamp(start[k.opt].min()).date()
    day_last = (pd.Timestamp(k.exit[k.opt].max()) - pd.Timedelta(days=1)).date()
    daily = ia_metrics._daily(run_, k, day_start, day_last)
    k4 = copy.copy(k)
    k4.exit = np.minimum(k.exit, start + np.timedelta64(int(days), "D"))
    r = ia_metrics._size(daily, truth, initial, k4, start)
    return {f"{a}_first4": float(r[a]) for a in names}


def measure(run_, w=None) -> dict[str, float]:
    """The run's metrics: Initial allocation's `metrics.compute` (the game season), `clipped_units`
    replaced by the pack-aware one, and `pack_metrics` and `first4_size_metrics` (module note).
    `w`: the published world (by default at the run's scale)."""
    w = engine.world(run_.meta["scale"]) if w is None else w
    cmap = ia_source.build_map(w)
    result = ia_metrics.compute(run_, w, cmap, GAME_SEASON)
    return result | pack_metrics(run_, w) | first4_size_metrics(run_, w, cmap)


# ---------------------------------------------------------------------------
# Initial allocation's cache (read-only) and paths
# ---------------------------------------------------------------------------


def allocation_key(path: int = 0, scale: str = "full") -> str:
    """The cache key of Initial allocation's path-`path` Lumoda run (`lumoda` / `p<p>_lumoda`)."""
    return engine.cache_key(name=ia_game.lumoda_name(path), parameters={},
                            demand_seed=ia_game.demand_seed(path), operations_seed=engine.SEED,
                            scale=str(scale).lower(), n_days=None, types={}, policies={})


def allocation_lumoda(path: int = 0, scale: str = "full") -> engine.RunRecord | None:
    """Initial allocation's cached Lumoda run, read-only and lazy (`engine.RunRecord`); None without a
    whole record with the key. Writes and deletes no file (unlike `engine._read_lazy`)."""
    key = allocation_key(path, scale)
    return read_only_record(engine._folder(engine.RUN_DIR, ia_game.lumoda_name(path), key), key)


def read_only_record(folder: Path, key: str) -> engine.RunRecord | None:
    """The run record in `folder`, read-only and lazy; None without a whole record with the key. Writes
    and deletes no file: safe while another process writes to the same cache (`engine._read_lazy` and
    `simulation.run` delete half-written records)."""
    folder = Path(folder)
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("key") != key:
        return None
    files = ([folder / f"table_{a}.parquet" for a in meta["tables"]]
             + [folder / f"log_{a}.parquet" for a in meta["logs"]] + [folder / "truth.parquet"])
    if not all(f.is_file() for f in files):
        return None
    logs = {a: pd.read_parquet(folder / f"log_{a}.parquet") for a in meta["logs"]}
    return engine.RunRecord(folder=folder, meta=meta, logs=logs, from_cache=True)


def lumoda_ns(path: int = 0, *, scale: str = "full", cache: Path | None = RUN_DIR
              ) -> tuple[dict[tuple[str, str], int], str]:
    """(The path's Lumoda `ns`, source): from Initial allocation's cached `lumoda` / `p<p>_lumoda` run
    if it opens read-only ("initial_allocation:<folder>"), else from the case's validation arm on that
    path ("case:<name>_<key[:20]>"; run if not in the cache)."""
    k = allocation_lumoda(path, scale)
    if k is not None:
        return lumoda_shipped(k), f"initial_allocation:{k.folder.name}"
    k = run_validation(path, scale, cache=cache)
    return lumoda_shipped(k), f"case:{validation_name(path)}_{k.meta['key'][:20]}"


# ---------------------------------------------------------------------------
# Command line: FULL validation
# ---------------------------------------------------------------------------


def _reference(path: int) -> dict | None:
    """Initial allocation's recorded Lumoda metrics (read-only): path 0 `game.json`, path p `paths.json`."""
    output = engine.RUN_DIR.parent
    try:
        if int(path) == 0:
            return json.loads((output / "game.json").read_text(encoding="utf-8"))["runs"]["lumoda"]["metrics"]
        p = json.loads((output / "paths.json").read_text(encoding="utf-8"))["paths"][str(int(path))]
        return p["runs"]["lumoda"]["metrics"]
    except (FileNotFoundError, KeyError):
        return None


def validate(path: int = 0, scale: str = "full") -> int:
    """Runs the validation arm (or reads it from the cache), compares its shipped packs and its metrics
    with Initial allocation's Lumoda; 0 if both comparisons were made and are exact (1 without Initial
    allocation's cache or recorded metrics)."""
    t0 = time.perf_counter()
    k = run_validation(path, scale)
    print(f"run {validation_name(path)}: {'from the cache' if k.from_cache else 'run'}, "
          f"{time.perf_counter() - t0:.0f} s, engine {k.meta.get('engine_seconds')} s, "
          f"peak {k.meta.get('peak_memory_gb')} GB", flush=True)
    o = measure(k)
    print(f"measurement: {time.perf_counter() - t0:.0f} s; availability {o['availability']:.4f}, "
          f"clipped_units {o['clipped_units']:.0f}", flush=True)
    al = allocation_lumoda(path, scale)
    if al is None:
        print(f"no cached Lumoda run of Initial allocation ({allocation_key(path, scale)[:20]}): "
              "the shipped packs could not be compared", flush=True)
        result = 1
    else:
        same = lumoda_shipped(k) == lumoda_shipped(al)
        print(f"shipped packs (option, store) {'equal to' if same else 'DIFFERENT from'} Initial allocation's "
              f"{al.folder.name}")
        result = int(not same)
    ref = _reference(path) if str(scale).lower() == "full" else None
    if ref is None:
        print("no recorded Initial allocation metrics (FULL only): no comparison made")
        return 1
    diff = {a: (o.get(a), v) for a, v in ref.items() if o.get(a) != v}
    for a in sorted(diff, key=metric_key):
        b, v = diff[a]
        print(f"  DIFFERENT {a}: case {b!r} ≠ Initial allocation {v!r}")
    print(f"metrics: {len(ref) - len(diff)}/{len(ref)} exact")
    return int(bool(diff) or result)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m size_and_pack.runner")
    sub = ap.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validation", help="validation arm ↔ Initial allocation's Lumoda (exact metrics)")
    v.add_argument("--path", type=int, default=0)
    v.add_argument("--scale", default="full")
    a = ap.parse_args(argv)
    ia_game.keep_awake()
    return validate(a.path, a.scale)


if __name__ == "__main__":
    sys.exit(main())
