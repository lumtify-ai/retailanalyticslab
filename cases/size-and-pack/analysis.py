"""Analysis without runs: the report's curve, pack, design, K-curve, oracle and DC inputs (`output/analysis.json`).

    cd cases\\size-and-pack
    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python analysis.py                   # FULL path 0 → output/analysis.json
    ..\\..\\.venv\\Scripts\\python analysis.py --scale SMALL     # output/small/analysis.json

The measurement side (outside the package, at the case root, like `report.py`): it reads the referee (the
true size share and the effective shift; measurement only) and runs no simulation. Path 0's decisions are
built from the game's own inputs (`game.PathInputs(0)`: curve, ns, weight, DC, designs), so the design in the
report is the design of the runs in game.json (the report checks it). The path's Lumoda run (the validation
arm) must be in the cache (`python -m size_and_pack.runner validation`); otherwise `Missing` (exit 1): the
analysis starts no simulation.

Blocks (`analysis.json`):

    data      the scope, the game options, the ns summary
    pack      Lumoda's pack, the chain, the buy / DC / initial allocation / replenishment units by size, the
              distance of Lumoda's pack from the chain, from the store curves (without the referee) and from
              the true share (with the referee)
    curve     κ and its table, the sample, the weight, the profiles, the fallback rule, the censoring
              diagnosis; L1 to the truth (raw, corrected, shrunk, profile, chain); the size of the
              censoring; the split by line (pool, Collection, Basic+NOS: with and without the referee,
              Ruling R5); stability (SS24 ↔ SS25 decision time, without the referee); the profile's ARI
              against the shift and its crosstab; the unreadable / small-sample stores
    design    every designed arm of path 0: patterns, assignment, profile × pattern, mismatch, same arm;
              the weighted L1 of the size share shipped to the stores from the true share (with the
              referee) and from the curve (without)
    k_curve   `game.k_curve` (7 and 12 units, K = 1..4 and store-specific; Lumoda)
    oracle    `game.oracle_check` (P2) and the weight share of the stores that differ (Ruling R15)
    dc        the two DC definitions (Ruling R16): first-order units ↔ net of defects; the DC shares and
              whether the designs agree under both
    initial_allocation  whether the keys of the Initial allocation case's Lumoda runs are unchanged (FULL)

`code`: the digest of the code that fixes the analysis (every module of the package except `story*` and
this file); the report rejects an old analysis.

ORDER. The counts by label (size sets, profiles) and the profile × shift crosstab are printed by the report
in the order they are written here; they are written in the Turkish edition's order (`ordering.counts`,
`ordering.sort_index` with the kinds `size_set` and `profile`). The five-size sets are sorted with the
`size_set` key; the pattern contents (`1-2-2-1-1`) sort as text, the same in both editions.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game

from size_and_pack import constants, curve_metrics, game, ordering, pack_design, referee, runner, simulation, source
from size_and_pack import curve as curve_module

ROOT = Path(__file__).resolve().parent
VERSION = 1
COLUMNS = list(pack_design.COLUMNS)
LINES = {"pool": curve_module.LINES, "Collection": ("Collection",), "Basic+NOS": ("Basic", "NOS")}
DESIGN_ARMS = ("p1", "p2", "p1_12", "p3_12", "pm_12", "p2_12", "p1_14", "p2_raw")


class Missing(RuntimeError):
    """The run the analysis rests on is not in the cache: the analysis starts no simulation (stderr, exit 1)."""


def target(scale: str = "full") -> Path:
    return (constants.OUTPUT if scale == "full" else constants.OUTPUT / "small") / "analysis.json"


def code_digest() -> str:
    """The digest of the code that fixes the analysis: the package's modules (except `story*`) and this file (LF)."""
    package = ROOT / "size_and_pack"
    files = sorted(p for p in package.glob("*.py") if not p.stem.startswith("story")) + [Path(__file__).resolve()]
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def _f(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def _row(a) -> list[float]:
    return [float(x) for x in np.asarray(a, dtype="float64")]


def _l1(A: pd.DataFrame, B: pd.DataFrame, ids) -> pd.Series:
    return curve_metrics._l1(A, B, list(ids))


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def data_block(G: game.PathInputs) -> dict:
    k = G._decisions["scope"]
    columns = ["store_id", "name", "city", "region", "istanbul", "type", "history_weeks", "new"]
    scope = [{c: (bool(r[c]) if c in ("istanbul", "new") else int(r[c]) if c == "history_weeks" else str(r[c]))
              for c in columns} for _, r in k.iterrows()]
    o = G.w.options.set_index(G.w.options["option_id"].astype(str))
    sets = ordering.counts(o.loc[G.game_ids, "size_set"].astype(str), "size_set")
    return {"decision_day": constants.DECISION_DAY.date().isoformat(), "scope": scope,
            "game_options": len(G.game_ids), "five_size_options": len(G.five_size_options),
            "size_sets": {a: int(n) for a, n in sets.items()}, "ns": G.info()["ns"],
            "source": G.source_name}


def _replenishment_sizes(G: game.PathInputs) -> list[int]:
    """In Lumoda's run (the validation arm), the replenishment to the five-size game options, units per size
    order."""
    u = G.w.products
    u = u[u["option_id"].astype(str).isin(set(G.five_size_options))]
    order = dict(zip(u["product_id"].astype(str), u["size_order"].astype(int)))
    sv = G.lumoda.table("shipment", columns=["product_id", "units", "type"], products=list(order))
    sv = sv[sv["type"].astype(str) == "replenishment"]
    b = sv["product_id"].astype(str).map(order)
    t = sv.groupby(b)["units"].sum().reindex(range(1, 6), fill_value=0)
    return [int(x) for x in t]


def pack_table(packs: pd.DataFrame) -> dict:
    """The published `pack` table (measured again): the number of five-size sets (size order 1..5), the pack
    types per set and the contents seen (in size order); the one-size sets apart."""
    p = packs.assign(pack_id=packs["pack_id"].astype(str), size_set=packs["size_set"].astype(str))
    order = p.groupby("size_set")["size_order"].agg(lambda x: set(int(v) for v in x))
    five = ordering.sort_values([a for a, v in order.items() if v == set(range(1, constants.SIZE_COUNT + 1))],
                                "size_set")
    q = p[p["size_set"].isin(five)]
    content = {pid: "-".join(str(int(x)) for x in g.sort_values("size_order")["units"])
               for pid, g in q.groupby("pack_id")}
    types = q.groupby("size_set")["pack_id"].nunique()
    one = p[~p["size_set"].isin(five)]
    return {"five_size_sets": len(five), "pack_types_per_set": sorted({int(x) for x in types}),
            # pattern names (`1-2-2-1-1`) sort as text, the same in both editions
            "patterns": sorted(set(content.values())), "one_size_sets": int(one["size_set"].nunique()),
            "one_size_units": sorted({int(x) for x in one.groupby("pack_id")["units"].sum()})}


def pack_block(G: game.PathInputs, truth: pd.DataFrame, ok: list[str]) -> dict:
    e = G.curve
    L = np.asarray(constants.LUMODA_PACK, dtype="float64")
    p = L / L.sum()
    Lp = pd.DataFrame([p] * len(e.store), index=e.store.index, columns=COLUMNS)
    unrefereed = _l1(Lp, e.store, ok)
    refereed = _l1(Lp, truth, list(e.store.index))
    d = G.info()["dc"]
    return {"lumoda": [int(x) for x in constants.LUMODA_PACK], "units": int(L.sum()),
            "pack_table": pack_table(G.w.packs),
            "chain": _row(e.chain), "chain_l1": float(np.abs(p - e.chain).sum()),
            "store_l1": {"mean": float(unrefereed.mean()), "min": float(unrefereed.min()),
                         "max": float(unrefereed.max()), "max_store": str(unrefereed.idxmax()),
                         "stores": len(ok)},
            "true_l1": {"mean": float(refereed.mean()), "max": float(refereed.max()), "stores": len(refereed)},
            "initial_order": d["initial_order"], "dc": d["dc"], "initial_allocation_sizes": d["lumoda_shipped"],
            "replenishment": _replenishment_sizes(G),
            "candidates_7": int(len(pack_design.candidates(7))), "candidates_12": int(len(pack_design.candidates(12)))}


def _line_row(ct, scope, ok, truth, lines) -> dict:
    corr = curve_module.corrected(ct, scope, constants.DECISION_DAY, lines=lines)
    raw = curve_module.raw(ct, scope, constants.DECISION_DAY, lines=lines)
    ids = [m for m in ok if not corr.loc[m].isna().any() and not raw.loc[m].isna().any()]
    gap = (corr.loc[ids, COLUMNS] - raw.loc[ids, COLUMNS]).abs().to_numpy()
    kappa, table = curve_module.choose_kappa(ct, constants.DECISION_DAY, lines=lines)
    k0 = table.loc[table["kappa"] == 0, "l1"]
    return {"refereed_raw": float(_l1(raw, truth, ids).mean()),
            "refereed_corrected": float(_l1(corr, truth, ids).mean()),
            "stores": len(ids), "censoring_max": float(gap.max()), "censoring_mean": float(gap.mean()),
            "unrefereed_corrected": float(k0.iloc[0]) if len(k0) else None,
            "unrefereed_chosen": float(table.loc[table["kappa"] == kappa, "l1"].iloc[0]), "kappa": float(kappa),
            "unrefereed_stores": int(table["stores"].iloc[0])}


def curve_block(G: game.PathInputs, ct: dict, truth: pd.DataFrame, shift: pd.Series) -> dict:
    e = G.curve
    scope = G._decisions["scope"]
    ids = list(e.store.index)
    ok = [m for m in ids if e.source[m] == "store"]
    unreadable = [m for m in ids if e.source[m] != "store"]
    raw = curve_module.raw(ct, scope, constants.DECISION_DAY)
    P = pd.DataFrame([e.profile_curve.loc[e.profile[m]].to_numpy() for m in ids], index=e.store.index,
                     columns=COLUMNS)
    Z = pd.DataFrame([e.chain] * len(ids), index=e.store.index, columns=COLUMNS)
    l1 = {name: float(_l1(E, truth, ok).mean())
          for name, E in (("raw", raw), ("corrected", e.corrected), ("shrunk", e.store), ("profile", P),
                          ("chain", Z))}
    gap = (e.corrected.loc[ok, COLUMNS] - raw.loc[ok, COLUMNS]).abs().to_numpy()
    scope_cal = source.scope(ct, constants.CALIBRATION_DECISION_DAY)
    corr_cal = curve_module.corrected(ct, scope_cal, constants.CALIBRATION_DECISION_DAY)
    n_cal = curve_module.sample(ct, scope_cal, constants.CALIBRATION_DECISION_DAY)
    ok_cal = curve_module.readable(corr_cal, n_cal)
    common = [m for m in ok if m in ok_cal.index and ok_cal[m]]
    stab = curve_metrics.stability(corr_cal.loc[common], e.corrected.loc[common])
    # pd.crosstab sorts the profile labels as text: put them in the Turkish order
    cross = ordering.sort_index(pd.crosstab(e.profile.loc[ok], shift.reindex(ok)), {0: "profile"})
    w = e.weight.loc[ok]
    small = [m for m in ok if w[m] < 0.9]
    new = {}
    for m in unreadable:
        a = e.new_assignment.get(m)
        new[m] = {"source": e.source[m], "n": float(e.n.get(m, 0.0)), "static_profile": a, "profile": e.profile[m],
                  "shift": int(shift[m]), "l1_final": float(_l1(e.store, truth, [m]).iloc[0]),
                  "l1_chain": float(_l1(Z, truth, [m]).iloc[0]),
                  "l1_static_profile": None if a is None else float(np.abs(e.profile_curve.loc[a].to_numpy()
                                                                           - truth.loc[m, COLUMNS].to_numpy()).sum())}
    return {
        "kappa": e.kappa, "kappa_grid": [float(x) for x in curve_module.KAPPA_GRID],
        "kappa_table": None if e.kappa_table is None else [{"kappa": float(r["kappa"]), "l1": float(r["l1"]),
                                                            "stores": int(r["stores"])}
                                                           for _, r in e.kappa_table.iterrows()],
        "stores": len(ids), "readable": len(ok), "unreadable": unreadable, "min_units": constants.CURVE_MIN_UNITS,
        "n_median": float(e.n.loc[ok].median()), "n_min": float(e.n.loc[ok].min()),
        "weight_median": float(w.median()), "weight_min": float(w.min()),
        "small_sample": {m: {"n": float(e.n[m]), "w": float(w[m]), "l1": float(_l1(e.store, truth, [m]).iloc[0]),
                             "shift": int(shift[m])} for m in small},
        "profile": {p: int(n) for p, n in ordering.counts(e.profile, "profile").items()},
        "profile_store": {str(m): str(p) for m, p in e.profile.items()},
        "profile_readable": {p: int(n) for p, n in ordering.counts(e.profile.loc[ok], "profile").items()},
        "profile_curve": {p: _row(r) for p, r in e.profile_curve.iterrows()}, "chain": _row(e.chain),
        "new_choice": {a: (_f(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v)
                       for a, v in e.new_choice.items()},
        "new": new, "censoring_diagnosis": {a: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                                            for a, v in e.censoring.items()},
        "l1": l1, "l1_stores": len(ok), "censoring_max": float(gap.max()), "censoring_mean": float(gap.mean()),
        "line": {name: _line_row(ct, scope, ok, truth, lines) for name, lines in LINES.items()},
        "stability": {"l1": float(stab.mean()), "stores": len(stab),
                      "calibration_day": constants.CALIBRATION_DECISION_DAY.date().isoformat()},
        "ari": curve_metrics.ari(e.profile.loc[ok], shift), "ari_stores": len(ok),
        "raw_shift_2": int((referee.shift(G.w, clip=False).reindex(ids) == 2).sum()),
        "profile_shift": {"rows": [str(x) for x in cross.index], "columns": [int(x) for x in cross.columns],
                          "values": cross.to_numpy().astype(int).tolist()},
        "raw_corrected_l1": {"mean": float(_l1(raw, e.corrected, ok).mean()),
                             "max": float(_l1(raw, e.corrected, ok).max())},
    }


def _shipped_distance(patterns, assignment: pd.Series, E: pd.DataFrame, w: pd.Series) -> float:
    """The L1 of the size share shipped to the store (pattern / units) from `E`, weighted mean (five-size game)."""
    D = np.asarray(patterns, dtype="float64")
    ids = list(assignment.index)
    idx = assignment.loc[ids].astype(int).to_numpy()
    share = D[idx] / D.sum(axis=1)[idx, None]
    l1 = np.abs(share - E.loc[ids, COLUMNS].to_numpy(dtype="float64")).sum(axis=1)
    ww = w.reindex(ids).fillna(0.0).to_numpy()
    return float((l1 * ww).sum() / ww.sum())


def design_block(G: game.PathInputs, truth: pd.DataFrame) -> dict:
    e = G.curve
    out = {}
    L = np.asarray([constants.LUMODA_PACK])
    single = pd.Series(0, index=e.store.index)
    out["lumoda"] = {"pack_units": constants.PACK_UNITS, "patterns": [pack_design.pattern_name(L[0])],
                     "shipped_true_l1": _shipped_distance(L, single, truth, G.weight(7)),
                     "shipped_curve_l1": _shipped_distance(L, single, e.store, G.weight(7))}
    for arm in DESIGN_ARMS:
        k = game.ARMS[arm]
        t = G.design(arm)
        w = G.weight(k.units)
        names = [pack_design.pattern_name(d) for d in t.patterns]
        cross = pack_design.pattern_profile_crosstab(t, e.profile)
        count = pd.Series([names[int(i)] for i in t.assignment.to_numpy()], index=t.assignment.index)
        out[arm] = {"pack_units": k.units, "K": k.K, "curve": k.curve, "patterns": names,
                    "assignment": {str(m): d for m, d in count.items()},
                    "pattern_stores": {d: int((count == d).sum()) for d in names},
                    "pattern_weight": {d: float(w.reindex(count.index[count == d]).sum() / w.sum()) for d in names},
                    "profile_pattern": {"rows": [str(x) for x in cross.index], "columns": [str(x) for x in cross.columns],
                                        "values": cross.to_numpy().astype(int).tolist()},
                    "total_mismatch": float(t.total_mismatch), "per_pack": float(t.total_mismatch / w.sum()),
                    "is_optimal": bool(t.is_optimal), "method": t.method, "dc_feasible": t.dc_feasible,
                    "same": game.same_arm(G, arm),
                    "shipped_true_l1": _shipped_distance(t.patterns, t.assignment, truth, w),
                    "shipped_curve_l1": _shipped_distance(t.patterns, t.assignment, G.curve_table(k.curve), w)}
    return out


def oracle_block(G: game.PathInputs, truth: pd.DataFrame) -> dict:
    k = G.oracle("p2")
    w = G.weight(7)
    t = G.design("p2")
    T = truth.loc[list(t.assignment.index), COLUMNS].to_numpy(dtype="float64")
    oracle = pd.Series(np.argmin(pack_design._shortfall(T, np.asarray(t.patterns)), axis=1), index=t.assignment.index)
    names = [pack_design.pattern_name(d) for d in t.patterns]
    return {**k, "differing_weight_share": float(w.reindex(k["differing_stores"]).fillna(0).sum() / w.sum()),
            "differing": {m: {"design": names[int(t.assignment[m])], "oracle": names[int(oracle[m])],
                              "source": G.curve.source[m], "packs": float(w.get(m, 0.0))} for m in k["differing_stores"]},
            "shipped_true_l1_oracle": _shipped_distance(t.patterns, oracle, truth, w)}


def dc_block(G: game.PathInputs) -> dict:
    dc, order = G._decisions["dc"].sum(axis=0), G._decisions["order"].sum(axis=0)
    out = {"initial_order": [int(x) for x in order], "net_of_defects": [int(x) for x in dc], "share": {},
           "design_same": {}}
    for a in (7, 12):
        w = float(G.weight(a).sum())
        out["share"][str(a)] = {"order": _row(order.to_numpy() / (a * w)), "net_of_defects": _row(dc.to_numpy() / (a * w)),
                                "game": _row(G.dc_share(a))}
    for arm in DESIGN_ARMS:
        out["design_same"][arm] = {"both_definitions": game.same_design(G.design(arm, "order"), G.design(arm, "dc"))}
    return out


def initial_allocation_block(scale: str) -> dict | None:
    """The keys of the Initial allocation case's cached Lumoda runs (FULL; read only)."""
    if scale != "full":
        return None
    paths_file = engine.RUN_DIR.parent / "paths.json"
    paths = json.loads(paths_file.read_text(encoding="utf-8"))["paths"] if paths_file.is_file() else {}
    rows = {}
    for p in range(constants.PATH_COUNT):
        expected = ia_game.EXISTING_KEYS.get("lumoda") if p == 0 else (
            paths.get(str(p), {}).get("runs", {}).get("lumoda", {}).get("key"))
        a = runner.allocation_key(p)
        rows[str(p)] = {"key_same": a == expected, "in_cache": runner.allocation_lumoda(p) is not None}
    return rows


def build(setup: game.Setup) -> dict:
    t0 = time.perf_counter()
    h = simulation.prepare_validation(0, setup.scale, n_days=setup.n_days)
    if not simulation.in_cache(h, setup.cache):
        raise Missing(f"the validation arm ({h.name}_{h.key[:20]}) is not in the cache {setup.cache}: the analysis "
                      "starts no simulation; first python -m size_and_pack.runner validation (or game grid)")
    G = game.PathInputs(0, setup)
    truth, shift = referee.true_share(G.w), referee.shift(G.w)
    con, keep = G._connection()
    try:
        ct = curve_module.curve_tables(con, constants.DECISION_DAY)
    finally:
        con.close()
        del keep
    e = G.curve
    ok = [m for m in e.store.index if e.source[m] == "store"]
    result = {"version": VERSION, "scale": setup.scale, "code": code_digest(), "game_measure_code": game.measure_code(),
              "lumoda": G.lumoda.folder.name, "lumoda_key": G.lumoda.meta["key"],
              "data": data_block(G), "pack": pack_block(G, truth, ok), "curve": curve_block(G, ct, truth, shift)}
    del ct
    result |= {"design": design_block(G, truth), "k_curve": G.k_curve(), "oracle": oracle_block(G, truth),
               "dc": dc_block(G), "initial_allocation": initial_allocation_block(setup.scale)}
    print(f"analysis: {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
    return result


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def write(result: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="analysis.py", description=__doc__.splitlines()[0])
    p.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    a = p.parse_args(argv)
    scale = a.scale.lower()
    setup = game.Setup(scale=scale, output=constants.OUTPUT if scale == "full" else constants.OUTPUT / "small",
                       progress=False)
    try:
        result = build(setup)
    except Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    print(f"written: {write(result, target(scale))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
