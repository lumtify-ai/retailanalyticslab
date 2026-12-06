"""The case's simulation door (spec §2, §5 "common random numbers", §6): the multiplied v4 world, the cut
wrapper, the run cache.

    lum = run("lumoda", path=p, multipliers=None, parameters={})                     # the path's Lumoda
    k   = run("rule_AW24", path=p, multipliers={"O123": 0.0, …}, parameters={"season": "AW24", …})
    db  = published(lum)                          # the path's learning input (a temporary DuckDB file)

This module is on the measurement side: it imports `perakende_veri` and Initial allocation's English
engine (`initial_allocation.engine`) and touches the hidden truth (the `truth` table). The decision modules
do not import it; the arms produce only a multiplier map (`option_id` → value ≥ 0), and this module builds
the run.

**The world** (`world`). The generator's `dunya_kur(SCALE, ilk_alim_carpani=multipliers)` wrapped in the
engine's English `World`: an option with multiplier 0 gets no initial buy (no order), one above 1 a larger
initial buy (Task 1; the supplier choice and the plan tables are Lumoda's). The generator keys the map by
its own (Turkish) option ids: the English ids are translated back through the glossary (`codes.tsv` and
`values.tsv`; each one is checked to translate forward to itself) and the map is passed sorted by the
Turkish id, as the Turkish edition passes it. The world without multipliers (None or empty) is Initial
allocation's `engine.world` (the published one). The in-process cache is keyed by the identity
(`ilk_alim_carpani_kimligi`, the generator's, over the Turkish map) and keeps one multiplied world because
of FULL's memory; `world.cache_clear()` frees both.

**The run** (`run`). The steps of Initial allocation's `engine.run`:

    w = world(scale, multipliers); cut = the indexes of the options with multiplier 0
    if cut is not empty each of CUT_HOOKS is wrapped in Cut(Lumoda, cut)
    initial_allocation, rpt, markdown are recorded with engine.Recorder (the wrapped decision is recorded)
    the engine: demand recorded, demand_seed = demand_seed(path), operations_seed = engine.SEED, no
    history record; truth = engine.truth_table(w, raw); the tables relabelled into English

Lumoda's RPT stays live (it can react to the cut), but no hook sends goods to a cut option. `markdown` is
wrapped too (Ruling R16): a cut option's rate is 0 on every lane, its price stays at the list price (an
option not carried is not marked down; the markdown would inflate its demand and the substitute sales that
move to the neighbours). `pack_choice` is not wrapped: it moves no goods (the pack count comes from
`initial_allocation`). A cut option has no DC stock at all, so it can have no online sale, return or
transfer from another store either; the wrapper still filters every hook that moves goods (test: no
shipment, stock or sale in any of its cells).

**Scope** (while running, once the world is built): the multiplier map carries the Collection options of a
single game season (`GAME_SEASONS`; one game season per run); that season if `parameters["season"]` is
given. Otherwise `ValueError`.

**Cache** under `cache` (default `output/runs/`) as `<name>_<key[:20]>`, with the engine's writer and
reader. A `cache` pointing at Initial allocation's or the Markdown calendar's output folders
(`cases/initial-allocation/output/`, `cases/markdown-calendar/output/`) is rejected.

**Key** (`prepare`, without building the world). `engine.key_content`: name, `parameters` (the caller's +
`path`), the type and identity of the wrapped hooks (the cut `option_id`s and the type of the wrapped Lumoda
policy), seeds, scale, the engine's code digest (v4 code included), the v4 fingerprint, library versions;
then `initial_buy_multiplier` (`perakende_veri.v4.dunya.ilk_alim_carpani_kimligi`: an order-free content
digest; None and the empty map None), `cut` (the sorted `option_id`s) and `case` = `case_code_digest()`
(this package's code that affects the simulation, `SIMULATION_MODULES`, and their shared-package closure;
line ends LF). The arms' decision code (`RUN_EXCLUDED`) does not enter the key: the decision's content is in
the multiplier identity. `meta["multipliers"]` is the multiplier map itself (it enters the key by its
digest).

**Paths.** The demand seed is Initial allocation's `game.demand_seed(path)` (path 0 the published world,
`None`); `path` one of `PATHS`.
"""

import gc
import hashlib
import json
import math
import re
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game
from perakende_veri.v4.dunya import dunya_kur as _v4_build_world
from perakende_veri.v4.dunya import ilk_alim_carpani_kimligi as _multiplier_identity
from retail_lab_data import glossary as _glossary

from sku_rationalisation import constants, ordering
from sku_rationalisation.wrapper import Cut

PACKAGE_ROOT = Path(__file__).resolve().parent
RUN_DIR = PACKAGE_ROOT.parent / "output" / "runs"
# The case code of the key: the modules that change the simulated tables (this module's in-package import
# closure; tested). Every module of the package is in exactly one of the two lists (tested).
SIMULATION_MODULES = ("__init__", "constants", "ordering", "wrapper", "simulation")
RUN_EXCLUDED = ("source", "demand_transfer", "rule", "model", "referee", "metrics", "game", "story")
# The hooks that move goods, and markdown (R16; `engine.HOOKS` names): wrapped in a cut
CUT_HOOKS = ("initial_allocation", "replenishment", "rpt", "opening", "closing", "manual_transfer",
             "outlet_transfer", "markdown")
CUT_TYPE = f"{Cut.__module__}.{Cut.__qualname__}"
# Output folders not written to (the other cases' caches)
FORBIDDEN = (engine.RUN_DIR.parent, engine.PACKAGE_ROOT.parents[1] / "markdown-calendar" / "output")
LINE = "Collection"

_G = _glossary.load()


# ---------------------------------------------------------------------------
# Code digest
# ---------------------------------------------------------------------------


def case_code_files(root: Path | None = None) -> dict[str, Path]:
    """`sku_rationalisation/<m>.py` (SIMULATION_MODULES) and the closure of the shared modules they import
    (`shared/<m>.py`; `engine.shared_closure`, no seed)."""
    root = PACKAGE_ROOT if root is None else Path(root)
    case = {f"sku_rationalisation/{m}.py": root / f"{m}.py" for m in sorted(SIMULATION_MODULES)}
    shared_root = Path(engine.CODE_ROOTS["shared"])
    shared = {f"shared/{m}.py": shared_root / f"{m}.py"
              for m in engine.shared_closure(list(case.values()), shared_root, seed=())}
    return dict(sorted({**case, **shared}.items()))


def case_code_digest(root: Path | None = None) -> str:
    """The relative path + content sha256 of `case_code_files` (line ends LF). `root`: the package folder
    (for tests)."""
    digest = hashlib.sha256()
    for name, path in case_code_files(root).items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# The world
# ---------------------------------------------------------------------------


_COLOUR_TR = {en: tr for tr, en in _G.domains["colour_code"].items()}
_MODEL_PREFIXES = [(tr, en) for (part, tr), en in _G.codes["model_code"].items() if part == "prefix"]


def turkish_option_id(option_id: str) -> str:
    """The generator's (Turkish) id of an English option id (module note, "The world"); `KeyError` if it does
    not translate back to itself."""
    model, _, colour = str(option_id).partition("-")
    for tr, en in _MODEL_PREFIXES:
        m = re.fullmatch(re.escape(en) + r"(\d[\d_]*)", model)
        if m and colour in _COLOUR_TR:
            candidate = f"{tr}{m[1]}-{_COLOUR_TR[colour]}"
            if _G.id("option_id", candidate) == option_id:
                return candidate
    raise KeyError(f"no Turkish option id for {option_id!r}")


def turkish_multipliers(multipliers: Mapping[str, float] | None) -> dict | None:
    """The multiplier map under the generator's option ids, sorted by them (None and empty → None)."""
    if not multipliers:
        return None
    return dict(sorted((turkish_option_id(k), float(v)) for k, v in multipliers.items()))


def multiplier_identity(multipliers: Mapping[str, float] | None) -> str | None:
    """The generator's identity of the map (`ilk_alim_carpani_kimligi`, over the Turkish map)."""
    return _multiplier_identity(turkish_multipliers(multipliers))


_MULTIPLIED: dict = {}   # (scale, identity) → World; at most one entry


def world(scale: str = "full", multipliers: Mapping[str, float] | None = None):
    """The multiplied v4 world in English (module note). Without multipliers: `engine.world(scale)`
    (the published one)."""
    if scale not in engine.SCALES:
        raise ValueError(f"the scale must be one of {sorted(engine.SCALES)}: {scale!r}")
    tr = turkish_multipliers(multipliers)
    identity = _multiplier_identity(tr)
    if identity is None:
        return engine.world(scale)
    key = (scale, identity)
    w = _MULTIPLIED.get(key)
    if w is None:
        _MULTIPLIED.clear()
        gc.collect()
        w = engine.World(_v4_build_world(engine.SCALES[scale], ilk_alim_carpani=tr))
        _MULTIPLIED[key] = w
    return w


def _cache_clear() -> None:
    _MULTIPLIED.clear()
    engine.world.cache_clear()


world.cache_clear = _cache_clear


# ---------------------------------------------------------------------------
# Preparation and key
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Prepared:
    """A run's fixed inputs and key (without running; `prepare`)."""

    name: str
    scale: str
    path: int
    demand_seed: int | None
    multipliers: dict | None   # option_id → multiplier (None: Lumoda's world)
    cut: tuple                 # the option_ids with multiplier 0 (sorted)
    content: dict
    key: str


def _multipliers(multipliers: Mapping[str, float] | None) -> dict | None:
    """A checked copy (`option_id` str → finite float ≥ 0), in canonical order; None and empty → None."""
    if not multipliers:
        return None
    result = {}
    for k, v in multipliers.items():
        if not isinstance(k, str):
            raise ValueError(f"a multiplier key must be an option_id (str): {k!r}")
        v = float(v)
        if not (math.isfinite(v) and v >= 0):
            raise ValueError(f"a multiplier must be finite and ≥ 0: {k}={v!r}")
        result[k] = v
    return ordering.sorted_dict(result, "option_id")


def prepare(name: str, *, path: int, multipliers: Mapping[str, float] | None, parameters: dict,
            scale: str = "full") -> Prepared:
    """The policies and the key content, without building the world or running (module note)."""
    if not engine._NAME_PATTERN.match(name):
        raise ValueError(f"the run name must fit a file name: {name!r}")
    scale = str(scale).lower()
    if scale not in engine.SCALES:
        raise ValueError(f"the scale must be one of {sorted(engine.SCALES)}: {scale!r}")
    path = int(path)
    if path not in constants.PATHS:
        raise ValueError(f"the path must be one of {constants.PATHS}: {path}")
    if "path" in parameters and int(parameters["path"]) != path:
        raise ValueError(f"parameters['path'] ({parameters['path']}) contradicts path={path}")
    c = _multipliers(multipliers)
    cut = tuple(k for k, v in (c or {}).items() if v == 0.0)
    types, identities = {}, {}
    if cut:
        for a in CUT_HOOKS:
            base = engine.lumoda(a)
            types[a] = CUT_TYPE
            identities[a] = {"parameters": {"cut": list(cut)},
                             "base_policy": {"class_name": engine._type_name(base), **engine.policy_identity(base)}}
    seed = ia_game.demand_seed(path)
    content = engine.key_content(name=name, parameters={**parameters, "path": path}, demand_seed=seed,
                                 operations_seed=engine.SEED, scale=scale, n_days=None,
                                 types=types, policies=identities)
    content["initial_buy_multiplier"] = multiplier_identity(c)
    content["cut"] = list(cut)
    content["case"] = case_code_digest()
    return Prepared(name=name, scale=scale, path=path, demand_seed=seed, multipliers=c, cut=cut,
                    content=content, key=engine._digest(content))


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def _writable(cache: Path) -> Path:
    cache = Path(cache)
    for forbidden in FORBIDDEN:
        if cache.resolve().is_relative_to(Path(forbidden).resolve()):
            raise ValueError(f"another case's cache is read-only: {cache}")
    return cache


def _cut_indexes(w, h: Prepared, parameters: dict) -> frozenset[int]:
    """The scope check (module note) and the world indexes of the cut options."""
    opt = w.options
    ids = pd.Index(opt["option_id"].astype(str))
    position = ids.get_indexer(list(h.multipliers))
    if (position < 0).any():
        raise ValueError(f"unknown option_id: {[k for k, i in zip(h.multipliers, position) if i < 0][:5]}")
    chosen = opt.iloc[position]
    seasons = sorted(set(chosen["season_code"].astype(str)))
    if not (chosen["line"].astype(str) == LINE).all():
        raise ValueError("the multiplier carries only Collection options (scope, spec §3)")
    if len(seasons) != 1 or seasons[0] not in constants.GAME_SEASONS:
        raise ValueError(f"the multiplier carries the options of a single game season "
                         f"({constants.GAME_SEASONS}): {seasons}")
    if "season" in parameters and parameters["season"] != seasons[0]:
        raise ValueError(f"parameters['season'] ({parameters['season']}) is not the multiplier's season "
                         f"({seasons[0]})")
    cut = set(h.cut)
    return frozenset(int(i) for k, i in zip(h.multipliers, position) if k in cut)


def policies(cut: frozenset[int]) -> dict:
    """Hook → policy: if `cut` is not empty, `CUT_HOOKS` are `Cut(Lumoda, cut)`; `initial_allocation`, `rpt`,
    `markdown` are recorded with `engine.Recorder` (the wrapped decision, if wrapped); a hook not given is
    Lumoda's (the generator's default)."""
    result = {a: Cut(engine.lumoda(a), cut) for a in CUT_HOOKS} if cut else {}
    for a in engine.RECORDED:
        result[a] = engine.Recorder(result.get(a, engine.lumoda(a)))
    return result


def run(name: str, *, path: int, multipliers: Mapping[str, float] | None, parameters: dict,
        cache: Path | None = RUN_DIR, scale: str = "full", lazy: bool = False):
    """A run (module note); read from the cache without running if it is there. Returns an
    `engine.RunRecord` (`lazy`) or an `engine.Run`. `multipliers` None (or empty): a Lumoda run.
    `cache=None` turns the cache off (it cannot be lazy)."""
    if cache is not None:
        cache = _writable(cache)
    if lazy and cache is None:
        raise ValueError("a lazy run record needs the cache (cache=None given)")
    h = prepare(name, path=path, multipliers=multipliers, parameters=parameters, scale=scale)
    if cache is not None:
        engine._delete_leftovers(cache)
        k = (engine._read_lazy if lazy else engine._read)(engine._folder(cache, name, h.key), h.key)
        if k is not None:
            return k

    t0 = time.perf_counter()
    w = world(h.scale, h.multipliers)
    if w.native.ilk_alim_carpani_kimligi != h.content["initial_buy_multiplier"]:
        raise RuntimeError("the world's multiplier identity is not the key's")
    cut = _cut_indexes(w, h, parameters) if h.multipliers else frozenset()
    if len(cut) != len(h.cut) or (cut and np.asarray(w.initial_buy)[sorted(cut)].any()):
        raise RuntimeError("a cut option's initial buy is not 0")
    pol = policies(cut)
    hooks = {engine.HOOKS[a]: engine._Hook(p, w) for a, p in pol.items()}
    raw = engine._v4_simulate(w.native, engine._V4Policies(**hooks), gun_sayisi=None,
                              operasyon_tohumu=engine.SEED, kayit_talep=True, talep_tohumu=h.demand_seed,
                              gecmis_kaydi=False)
    t1 = time.perf_counter()
    truth = engine.truth_table(w, raw)
    del raw[engine._RAW_DEMAND]
    tables = engine._english_tables(engine._v4_tables.hareket_tablolari(w.native, raw))
    del raw
    logs = {a: pd.DataFrame(pol[a].log_table()).reset_index(drop=True)
            for a in engine.HOOK_NAMES if callable(getattr(pol.get(a), "log_table", None))}
    meta = {
        "key": h.key,
        **h.content,
        "multipliers": h.multipliers,
        "engine_seconds": round(t1 - t0, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "peak_memory_gb": engine._peak_memory_gb(),
        "tables": sorted(tables),
        "logs": sorted(logs),
        "row_counts": {a: len(d) for a, d in sorted(tables.items())} | {engine.TRUTH: len(truth)},
        "truth_totals": {s: int(truth[s].to_numpy().sum(dtype=np.int64)) for s in engine.TRUTH_COLUMNS},
    }
    r = engine.Run(tables=tables, truth=truth, meta=meta, logs=logs)
    if cache is None:
        return engine._round_trip(r)
    folder = engine._folder(cache, name, h.key)
    engine._write(folder, r)
    del r, tables, truth
    if lazy:
        k = engine._read_lazy(folder, h.key)
        if k is None:
            raise RuntimeError(f"the run was written but cannot be read: {folder}")
        k.from_cache = False
        return k
    return engine._read_written(folder, h.key)


def in_cache(h: Prepared, cache: Path = RUN_DIR) -> bool:
    """Is the run complete in `cache` with a matching key (without reading or deleting)."""
    meta = engine._folder(Path(cache), h.name, h.key) / "meta.json"
    try:
        return json.loads(meta.read_text(encoding="utf-8")).get("key") == h.key
    except (FileNotFoundError, ValueError):
        return False


# ---------------------------------------------------------------------------
# The published form
# ---------------------------------------------------------------------------


def published(r, folder: Path | None = None) -> Path:
    """Writes the published form of a Lumoda run (no multiplier, not wrapped; `engine.published_form`: the
    clean tables + the dirty records of publishing; 18 tables) table by table into a DuckDB file and returns
    its path: on path p > 0 the learning input (the Markdown calendar's precedent; every table is freed from
    memory once written). If `folder` is None a new temporary folder is opened; the caller deletes the file
    and the folder. The published form of a cutting run is not asked for (`ValueError`): the learning input
    is the path's Lumoda world."""
    if r.meta.get("initial_buy_multiplier") is not None or r.meta.get("types") != {}:
        raise ValueError("the published form is built only from a Lumoda run (multipliers=None)")
    folder = Path(tempfile.mkdtemp(prefix="sku_rationalisation_published_")) if folder is None else Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{r.meta['name']}_{r.meta['key'][:20]}_published.duckdb"
    path.unlink(missing_ok=True)
    t = engine.published_form({a: r.table(a) for a in r.meta["tables"]}, r.meta["scale"])
    con = duckdb.connect(str(path))
    try:
        for name in sorted(t):
            con.register("_table", t.pop(name))
            con.execute(f"create table {name} as select * from _table")
            con.unregister("_table")
            gc.collect()
    finally:
        con.close()
    return path
