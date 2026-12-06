"""Analysis without runs: the expensive measurements of the report's DISCOVERY, ORACLES and TRANSFER sections
(`output/analysis.json`).

    cd cases\\sku-rationalisation
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py                   # FULL → output/analysis.json
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py --scale SMALL     # output/small/analysis.json
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py --target FILE     # writes elsewhere

The measurement side (outside the package, at the case root; like `report.py`). No number is put in by hand.
**It starts no simulation and writes nothing to the cache**: the runs are read directly with
`initial_allocation.engine._read_lazy` (`simulation.run` deletes half-written runs in the cache, a running
grid's write too); a missing run is `Missing` (stderr, exit 1). The input is `output/game.json`
(`python -m sku_rationalisation.game measure`): it takes from there which runs to measure and their keys.

**DISCOVERY** (`discovery[season]`; at FULL the published v4 DuckDB, `retail_analytics.source.connect()`; at
SMALL the published form of path 0's Lumoda run in `output/small/published/`, if there):

    candidates, plan_total, plan_min, plan_max    `source.candidates` (the season's Collection options, plan units)
    decision_day, first_launch, decision_launch_days   `source.decision_day` and the season's earliest launch;
                                                  the report prints only the days between (no date)
    history_*                                     `source.history(con, t)`: rows (options), closed, closed with a
                                                  known plan (the rows of the model's ratio distribution), per
                                                  season; the chain's mean min(R, 1) and mean R (R = sales ÷
                                                  plan; `model`)
    moq_options, capacity_clipped,                Lumoda world's initial buy (`perakende_veri.v4.plan.ilk_alim`,
    full_suppliers, suppliers, full_options       `teshis=True`; it must equal the world's: `initial_buy_same`):
                                                  the options the MOQ binds (the forecast rounded up to 10 <
                                                  MOQ), the options the capacity clipped, the suppliers with a
                                                  use ≥ 99% (the season's whole seasonal initial buy ÷ the
                                                  season capacity) and their Collection options (spec §6,
                                                  Ruling R1)

**ORACLES** (`oracles[path][season]`; Ruling R14, R20). Per option the true window demand `D` =
`referee.true_demand(the path's Lumoda run, season)`, the plan `q` = `referee.initial_buy(the same run, season)`:

    n, d_above_q, d_below_q, total_d, total_q     the options with D > q and D < q, ΣD, Σq
    oracle_demand: cut, net_negative, net_min, net_min_option, cut_d_below_q
                                                  from the saved decision's `_value.parquet`; whether D < q for
                                                  every cut option (R14: S = min(D, q); if D ≥ q, net =
                                                  m·q·(1 − p) > 0)

**TRANSFER** (`transfer[season]`, path 0). From the cached transfer inputs (`output/inputs/`, the Parquets
`game.GamePath.share` writes; otherwise `Missing`): `event_count` and `chain`
(`demand_transfer.estimate(demand_transfer.event_table(...))`: the pooled share of every event, the share the
subcategories with few events get), `placebo` (`demand_transfer.placebo_rate`, `placebo_windows`). The
weighted means of the true share (`referee.true_share`) and of the model's share (`game.json`
`paths["0"].transfer_error`): the weight is the subcategory's unmet demand (`truth` `unmet_demand`), every
line, the `source.HISTORY_DAYS` days before the decision day (the event window), from path 0's Lumoda run.

`code`: the digest of the code that fixes the analysis (this file and the package modules it reads);
`lumoda_key[path]`, `decision_key[name]`: the keys of the runs measured. The report rejects an old analysis.

**Order.** The file is written with sorted keys (as the Turkish edition's); subcategories in the weights in the
order of the model's share rows (`ordering`, canonical).
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from initial_allocation import engine
from retail_analytics import source as shared_source

from sku_rationalisation import constants, demand_transfer, game, ordering, referee, simulation, source

ROOT = Path(__file__).resolve().parent
VERSION = 1
FULL_THRESHOLD = 0.99
LUMODA = game.LUMODA
CODE_MODULES = ("source", "demand_transfer", "referee", "constants", "game")


class Missing(RuntimeError):
    """A run or an input the analysis rests on is not in the cache: the analysis starts no simulation (stderr,
    exit 1)."""


def output_dir(scale: str = "full") -> Path:
    return game.OUTPUT if scale == "full" else game.OUTPUT / "small"


def target(scale: str = "full") -> Path:
    return output_dir(scale) / "analysis.json"


def code_digest() -> str:
    """The digest of the code that fixes the analysis (LF): this file and `CODE_MODULES`."""
    h = hashlib.sha256()
    for p in (Path(__file__).resolve(), *(simulation.PACKAGE_ROOT / f"{m}.py" for m in CODE_MODULES)):
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    h.update(str(VERSION).encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure calculations (the tests call them with fake tables)
# ---------------------------------------------------------------------------


def discovery_season(candidates: pd.DataFrame, history: pd.DataFrame, decision_day, first_launch) -> dict:
    """The DISCOVERY numbers from the candidates and the decision-day history (module note)."""
    q = candidates["plan_units"].astype(np.int64)
    t, l0 = pd.Timestamp(decision_day), pd.Timestamp(first_launch)
    closed = history["closed"].astype(bool)
    planned = closed & history["plan_units"].notna()
    k = history[planned]
    k = k[k["plan_units"].astype("float64") > 0]
    r = (k["sales_units_t"].astype("float64").clip(lower=0) / k["plan_units"].astype("float64")).to_numpy()
    seasons = history.groupby(history["season_code"].astype(str)).agg(
        options=("option_id", "size"), closed=("closed", "sum"))
    return {
        "candidates": int(len(candidates)), "plan_total": int(q.sum()), "plan_min": int(q.min()),
        "plan_max": int(q.max()),
        "decision_day": t.date().isoformat(), "first_launch": l0.date().isoformat(),
        "decision_launch_days": int((l0 - t).days),
        "history_options": int(len(history)), "history_closed": int(closed.sum()),
        "history_open": int((~closed).sum()), "history_planned_closed": int(len(k)),
        "history_seasons": {z: {"options": int(row["options"]), "closed": int(row["closed"])}
                            for z, row in seasons.sort_index().iterrows()},
        "ratio_sales": float(np.minimum(r, 1.0).mean()) if len(r) else None,
        "ratio_demand": float(r.mean()) if len(r) else None,
    }


def capacity_diagnosis(diagnosis: pd.DataFrame, options: pd.DataFrame, supplier_idx, capacity,
                       world_initial_buy, season: str, moq) -> dict:
    """The MOQ and capacity diagnosis of Lumoda's initial buy, one season (module note). `diagnosis`: the
    generator's `plan.ilk_alim(..., teshis=True)` table (its own column names: `talep_tahmini` the forecast,
    `ilk_alim` the units, `kapasite_kirpildi` clipped by the capacity); `options`: the world's options in
    English (`season_code`, `line`); `capacity`: per supplier the season capacity in units; `moq`: per option
    the MOQ (from the origin)."""
    from perakende_veri.v4.plan import moq_yuvarla as round_to_moq

    opt = options.reset_index(drop=True)
    sup = np.asarray(supplier_idx)
    in_season = (opt["season_code"].astype(str) == season).to_numpy()
    coll = in_season & (opt["line"].astype(str) == referee.LINE).to_numpy()
    forecast = diagnosis["talep_tahmini"].to_numpy(dtype=float)
    units = diagnosis["ilk_alim"].to_numpy(dtype=np.int64)
    moq_bound = round_to_moq(forecast, 0) < np.asarray(moq)
    capacity = np.asarray(capacity, dtype=np.int64)
    use = pd.Series(units[in_season]).groupby(sup[in_season]).sum()
    fill = use / pd.Series(capacity[use.index.to_numpy()], index=use.index)
    full = set(fill.index[fill >= FULL_THRESHOLD].tolist())
    return {
        "initial_buy_same": bool(np.array_equal(units, np.asarray(world_initial_buy, dtype=np.int64))),
        "moq_options": int((moq_bound & coll).sum()),
        "capacity_clipped": int((diagnosis["kapasite_kirpildi"].to_numpy(dtype=bool) & coll).sum()),
        "suppliers": int(len(set(sup[coll].tolist()))),
        "full_suppliers": int(len(full & set(sup[coll].tolist()))),
        "full_options": int(np.isin(sup[coll], sorted(full)).sum()),
        "fullest": float(fill.loc[sorted(set(sup[coll].tolist()))].max()),
    }


def oracle_mechanism(D: pd.Series, q: pd.Series, value: pd.DataFrame | None) -> dict:
    """True demand D ↔ plan q and the oracle's saved valuation (module note)."""
    D = D.astype(np.int64)
    q = q.astype(np.int64).reindex(D.index)
    if q.isna().any() or len(D) == 0:
        raise ValueError("D and q must carry the same options")
    o = {"n": int(len(D)), "d_above_q": int((D > q).sum()), "d_below_q": int((D < q).sum()),
         "total_d": int(D.sum()), "total_q": int(q.sum())}
    if value is not None:
        d = value.assign(option_id=value["option_id"].astype(str)).set_index("option_id")
        if set(d.index) != set(D.index.astype(str)):
            raise ValueError("the valuation table does not carry D's options")
        net = d["net"].astype(float)
        cut = d.index[d["cut"].astype(bool).to_numpy()]
        below = set(D.index[(D < q).to_numpy()].astype(str))
        o["oracle_demand"] = {"cut": int(len(cut)), "net_negative": int((net < 0).sum()), "net_min": float(net.min()),
                              "net_min_option": str(net.idxmin()),
                              "net_min_d_below_q": float(net[ordering.sort_values(below, "option_id")].min())
                              if below else None,
                              "cut_d_below_q": bool(set(cut) <= below)}
    return o


def weighted_share(error: list[dict], weight: pd.Series) -> dict:
    """The `transfer_error` rows' (subcategory, estimate, truth) mean weighted by `weight`."""
    h = pd.DataFrame(error).set_index("subcategory")
    w = weight.reindex(h.index).fillna(0.0).astype(float)
    if w.sum() <= 0:
        raise ValueError("no weight")
    return {"truth": float((h["truth"] * w).sum() / w.sum()), "estimate": float((h["estimate"] * w).sum() / w.sum()),
            "weight": {str(a): float(x) for a, x in w.items()}}


# ---------------------------------------------------------------------------
# Reading (from the cache; runs nothing)
# ---------------------------------------------------------------------------


def lumoda_name(path: int) -> str:
    return game.RunSpec(int(path), None, LUMODA).name


def read_run(cache: Path, name: str, key: str):
    """The lazy record of a cached run; `Missing` if absent. Does not call `simulation.run` (module note)."""
    k = engine._read_lazy(engine._folder(Path(cache), name, key), key)
    if k is None:
        raise Missing(f"not in the cache: {name}_{key[:20]} (first python -m sku_rationalisation.game grid)")
    return k


def loss_weight(lum, decision_day, days: int = source.HISTORY_DAYS) -> pd.Series:
    """subcategory → Σ unmet demand in the `days` days before the decision day (every line; `truth`)."""
    u = lum.table("product", ["product_id", "subcategory"])
    t = pd.Timestamp(decision_day)
    con = duckdb.connect(":memory:")
    try:
        con.register("u", u.astype(str))
        path = str(lum._path(engine.TRUTH)).replace("'", "''") if isinstance(lum, engine.RunRecord) else None
        if path is None:
            con.register("g", lum.truth[["date", "product_id", "unmet_demand"]])
            src = "g"
        else:
            src = f"read_parquet('{path}')"
        df = con.execute(
            f"select u.subcategory, sum(g.unmet_demand)::double as u from {src} g "
            "join u on u.product_id = cast(g.product_id as varchar) where g.date >= ? and g.date < ? group by 1",
            [t - pd.Timedelta(days=days), t]).df()
    finally:
        con.close()
    s = df.set_index("subcategory")["u"]
    return s.loc[ordering.sort_values(s.index, "subcategory")]


def _decision_record(decisions: Path, name: str) -> dict:
    p = Path(decisions) / f"{name}.json"
    if not p.is_file():
        raise Missing(f"no decision record: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _connection(setup: game.Setup, lum0_key: str):
    if setup.learns_from_published_v4(0):
        return shared_source.connect()
    p = setup.published / f"{lumoda_name(0)}_{lum0_key[:20]}_published.duckdb"
    if not p.is_file():
        raise Missing(f"no published form of path 0's Lumoda: {p} (first the grid)")
    return duckdb.connect(str(p), read_only=True)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _discovery(setup: game.Setup, lum0_key: str) -> dict:
    from perakende_veri.v4 import plan as v4_plan
    from perakende_veri.v4 import sabitler as v4_constants

    result = {}
    con = _connection(setup, lum0_key)
    try:
        for s in constants.GAME_SEASONS:
            t = source.decision_day(con, s)
            l0 = con.execute("select min(launch_date)::date from product where line = 'Collection' "
                             "and season_code = ?", [s]).fetchone()[0]
            result[s] = discovery_season(source.candidates(con, s), source.history(con, t), t, l0)
    finally:
        con.close()
    w = engine.world(setup.scale)
    n = w.native
    units, diag = v4_plan.ilk_alim(n.plan_ozeti, n.optionlar, n.tedarikci_idx, n.gizli_tedarikci, teshis=True)
    origin = n.gizli_tedarikci["mense"].to_numpy()[np.asarray(n.tedarikci_idx)]
    moq = np.array([v4_constants.MENSE_V4[m]["moq"] for m in origin], dtype=np.int64)
    capacity = n.gizli_tedarikci["kapasite_sezon_adet"].to_numpy(dtype=np.int64)
    for s in constants.GAME_SEASONS:
        result[s].update(capacity_diagnosis(diag, w.options, n.tedarikci_idx, capacity, w.initial_buy, s, moq))
    del w, n
    simulation.world.cache_clear()
    return result


def measure(setup: game.Setup, *, discovery: bool = True, transfer: bool = True) -> dict:
    """The content of analysis.json (module note). Needs `game.json`; a missing run or input is `Missing`."""
    o = json.loads(setup.game_path.read_text(encoding="utf-8")) if setup.game_path.is_file() else None
    if o is None:
        raise Missing(f"no {setup.game_path} (first python -m sku_rationalisation.game measure)")
    runs = o.get("runs", {})
    lum0 = runs.get(lumoda_name(0))
    if lum0 is None:
        raise Missing("no path 0 Lumoda record in game.json")
    t0 = time.perf_counter()
    result = {"code": code_digest(), "scale": setup.scale,
              "source": "published" if setup.learns_from_published_v4(0) else f"run:{lum0['key']}",
              "lumoda_key": {}, "decision_key": {}, "oracles": {}, "transfer": {}}
    if discovery:
        result["discovery"] = _discovery(setup, lum0["key"])
    for p in constants.PATHS:
        r = runs.get(lumoda_name(p))
        if r is None:
            continue
        lum = read_run(setup.cache, lumoda_name(p), r["key"])
        result["lumoda_key"][str(p)] = r["key"]
        result["oracles"][str(p)] = {}
        for s in constants.GAME_SEASONS:
            name = game.RunSpec(p, s, "oracle_demand").name
            d = None
            if name in runs:
                k = _decision_record(setup.decisions, name)
                if k.get("key") != runs[name].get("key"):
                    raise Missing(f"{name}: the decision record's key is not game.json's (first measure)")
                d = pd.read_parquet(setup.output / k["value_table"])
                result["decision_key"][name] = k["key"]
            result["oracles"][str(p)][s] = oracle_mechanism(referee.true_demand(lum, s), referee.initial_buy(lum, s), d)
        if p == 0 and transfer:
            result["transfer"] = _transfer(setup, o, lum, result.get("discovery"))
        del lum
    result["seconds"] = round(time.perf_counter() - t0, 1)
    return result


def _transfer(setup: game.Setup, o: dict, lum, discovery: dict | None) -> dict:
    result = {}
    identity = o["runs"][lumoda_name(0)]["source_identity"]
    if setup.learns_from_published_v4(0) and identity != "v4:" + json.dumps(engine.data_fingerprint(),
                                                                            ensure_ascii=False):
        raise Missing("path 0's source identity is not today's v4 file (first the grid and measure)")
    for s in constants.GAME_SEASONS:
        reading = game._sha([identity, s, game.read_code()])
        paths = [setup.inputs / f"{lumoda_name(0)}_{s}_{kind}_{reading[:16]}.parquet" for kind in ("events", "sales")]
        if not all(p.is_file() for p in paths):
            raise Missing(f"the transfer inputs are not in the cache ({paths[0].name}; first the grid)")
        events, sales = (pd.read_parquet(p) for p in paths)
        e = demand_transfer.event_table(events, sales)
        pl = demand_transfer.placebo_table(events, sales)
        error = o.get("paths", {}).get("0", {}).get("transfer_error", {}).get(s)
        if not error:
            raise Missing(f"no game.json paths[0].transfer_error[{s}]")
        t = discovery[s]["decision_day"] if discovery else None
        if t is None:
            with _connection(setup, o["runs"][lumoda_name(0)]["key"]) as con:
                t = source.decision_day(con, s).isoformat()
        result[s] = {"event_count": int(len(e)), "chain": float(demand_transfer.estimate(e)),
                     "placebo": float(demand_transfer.placebo_rate(pl)), "placebo_windows": int(len(pl)),
                     **weighted_share(error, loss_weight(lum, t))}
        del events, sales, e, pl
    return result


def write(result: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    temp.replace(path)
    return path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="analysis.py", description=__doc__.split("\n")[0])
    ap.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    ap.add_argument("--target", type=Path, default=None, help="the file to write analysis.json to (default output/)")
    a = ap.parse_args(argv)
    scale = a.scale.lower()
    setup = game.Setup(scale=scale, output=output_dir(scale))
    try:
        result = measure(setup)
    except Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    path = write(result, target(scale) if a.target is None else a.target)
    print(f"{path} written ({result['seconds']} s); ORACLE paths: {', '.join(sorted(result['oracles']))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
