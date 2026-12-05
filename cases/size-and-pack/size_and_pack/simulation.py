"""The case's simulation core: the packed copy of the published world, the policies, the run cache
and its key (spec §0/7, Ruling R14). Measurement (`runner.measure`, conservation, shipped packs)
and the grid (`game`) are not here: when their code changes the simulation cache stays valid and
only the measurement is done again.

    k = run("p2", patterns, assignment, ns)                    # RunRecord (FULL, cached, lazy)
    run("validation", [LUMODA_PACK], None, None)               # the validation arm (Initial allocation's Lumoda)

This module is on the measurement side (allowed in `tests/test_leak.py`): it is the case's door to
the generator, built on the Initial allocation case's English engine (`initial_allocation.engine`),
and the only module of the package besides `referee` that reaches the generator (it re-exports
the generator's largest-remainder rule as `largest_remainder` and its publication window as
`WINDOW_START`, `WINDOW_END`). The decision modules (`policy` included) do not import it.

**Run** (`run`). Initial allocation's `engine.run` does not open the `pack_choice` hook and runs the
published world; the case takes the same steps with its own copy of the world, using the engine's
parts:

    copy    = world_copy(engine.world(scale), patterns)   the generator's world with `paketler`
              apart (`dataclasses.replace`), wrapped in the engine's English `World`
    hooks   pack_choice        = PackChoice(assignment)       the store's pattern in the game options
            initial_allocation = ShippedInitialAllocation(ns)  Lumoda's shipped packs in the game
                                 options; with ns None Lumoda's own rule (the validation arm)
            replenishment, RPT, markdown Lumoda's (as in Initial allocation, reactive)
    engine._v4_simulate(copy.native, policies, record_demand, demand seed, operations seed)
    truth = engine.truth_table(copy, raw); tables = the engine's relabelling of `hareket_tablolari`

The game options are Initial allocation's (SS25 Collection, `initial_allocation.source.game_options`);
the other options take Lumoda's standard pack and initial allocation. The initial allocation, RPT
and markdown are wrapped in `engine.Recorder` (it does not change the output; `logs` in Initial
allocation's form); the pack choice in a `PackRecorder` (in the game options the [M] index of every
call; `logs["pack_choice"]`). The logs are the decision itself; the engine's clipping is in
`engine.clip_table`.

**The copy's packs.** `policy.add_packs` appends one pack per pattern to every five-size set of the
English `pack` table, with ids `<standard pack_id>_<d>` (`PK01_00`). On the generator's side the same
rows go in with the generator's ids and labels (`PKT01_00`, the Turkish size set): the glossary's
pack-id rule (codes.tsv, PKT → PK followed by digits and underscores) relabels them back to the
English ids, so the engine's `World` and its table relabelling work unchanged (checked on every
copy: the copy's English `packs` must equal the `add_packs` table). The Turkish edition names the
designed packs `PKD<d>-<standard id>`; the id text enters no number (pack indexes follow the first
appearance, and the designed packs come after the standard ones).

**Cache.** Under `cache` (default `output/runs/`) `<name>_<key[:20]>`, with the engine's writer and
readers (the same file layout, `meta.json` last, a broken record deleted). Nothing is written to
Initial allocation's cache (`cases/initial-allocation/output/`): a `cache` pointing there is refused.
The cache holds only the run's tables, hidden truth and logs; no metrics (`game` keeps them in its
own `game.json` with the measurement code's digest).

**Key** (`prepare`; Ruling R14: only what changes the simulated tables). The engine's `key_content`
(name, parameters, the type and `parameters()` identity of the injected hooks, seeds, scale,
number of days, Initial allocation's `RUN_MODULES` + shared closure + v4 code digest + the
relabelling glossary, the v4 DuckDB fingerprint, library versions) and `case`: the code of this
package that affects the simulation (`SIMULATION_MODULES`: this module and the package's import
closure, `policy`, `constants`, `ordering`, `__init__`). Measurement, grid, curve and design code
(`SIMULATION_EXCLUDED`) does not enter the key: the result of the curve and the design enters
`parameters` and the policies' identity as patterns, assignment and `ns`. `parameters`: path,
season, patterns, a digest of the added pack rows; the pack choice's identity carries the
assignment and the map, the initial allocation's the content digest of ns.

**Paths.** `run(..., path=p)`: the demand seed is Initial allocation's `game.demand_seed(p)` (path 0
the published world). The validation arm on every path is `run_validation(p)` (`validation`,
`path<p>_validation`).

**Published form** (`published_form`). The engine's `published_form` adds the dirty records of
publishing to the clean tables through the generator's own names; a run of this case carries the
designed packs among the `shipment.pack_id` categories, which only the copy's world can invert. So
the three tables go back to the generator's names through the copy's `World`, and are dirtied with
the original world's generator (as the Turkish `motor.yayimlanan_bicim` does).
"""

import dataclasses
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import constants as ia_constants
from initial_allocation import engine
from initial_allocation import game as ia_game
from initial_allocation import source as ia_source
from perakende_veri.v4 import sabitler as _v4_constants
from perakende_veri.v4.plan import en_buyuk_kalan as _v4_largest_remainder

from size_and_pack import constants, policy

GAME_SEASON = ia_constants.GAME_SEASON
RUN_DIR = constants.OUTPUT / "runs"
PACKAGE_ROOT = Path(__file__).resolve().parent
# The key's case code (Ruling R14): the modules that change the simulated tables, i.e. this module
# and the package's import closure (test). Every module of the package is in one of the two lists (test).
SIMULATION_MODULES = ("__init__", "constants", "ordering", "policy", "simulation")
SIMULATION_EXCLUDED = ("source", "curve", "referee", "curve_metrics", "pack_design", "runner", "game",
                       "story", "story_run", "scenarios")
_FROM_PATH = "from_path"     # without a demand seed: the path's seed

# The generator's rules the measurement side needs (only this door and `referee` import the generator)
largest_remainder = _v4_largest_remainder
WINDOW_START = pd.Timestamp(_v4_constants.BASLANGIC)     # the first day of the published window
WINDOW_END = pd.Timestamp(_v4_constants.BITIS)           # the last day of the published window

# The hook names of this case's runs (the engine's `HOOKS` names)
PACK_CHOICE = "pack_choice"
INITIAL_ALLOCATION = "initial_allocation"


# ---------------------------------------------------------------------------
# Code digest, world copy
# ---------------------------------------------------------------------------


def case_code_files(root: Path | None = None) -> dict[str, Path]:
    root = PACKAGE_ROOT if root is None else Path(root)
    return {f"size_and_pack/{m}.py": root / f"{m}.py" for m in sorted(SIMULATION_MODULES)}


def case_code_digest(root: Path | None = None) -> str:
    """sha256 of `case_code_files`' relative path + content (line ends LF; as `engine.code_digest`).
    `root`: the package folder (for tests; by default this package)."""
    digest = hashlib.sha256()
    for name, path in case_code_files(root).items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _native_pack_id(pack_id: str) -> str:
    """An English pack id on the generator's side (the inverse of the glossary's pack-id codes)."""
    for (part, code_tr), code_en in engine._G.codes["pack_id"].items():
        if part == "prefix" and pack_id.startswith(code_en) and pack_id[len(code_en):][:1].isdigit():
            return code_tr + pack_id[len(code_en):]
    raise ValueError(f"no generator id for the pack id {pack_id!r}")


def _native_rows(new: pd.DataFrame, native: pd.DataFrame) -> pd.DataFrame:
    """The English pack rows `new` under the generator's names, ids and labels, in `native`'s types."""
    size_set = {en: tr for tr, en in engine._G.domains["size_set"].items()}
    table_tr = engine._TABLE_TR["pack"]
    name = {en: tr for (t, tr), en in engine._G.columns.items() if t == table_tr}   # glossary columns.tsv
    rows = pd.DataFrame({
        name["pack_id"]: [_native_pack_id(str(p)) for p in new["pack_id"]],
        name["size_set"]: [size_set[str(s)] for s in new["size_set"]],
        name["size_order"]: new["size_order"].to_numpy(),
        name["units"]: new["units"].to_numpy(),
    })
    if list(rows.columns) != list(native.columns):
        raise RuntimeError(f"the generator's pack columns changed: {list(native.columns)}")
    return rows


def world_copy(w, patterns):
    """(The copy's English `World`, pack_map): the published world does not change; the copy differs
    only in `packs` (the generator's other fields are the same objects, their caches rebuilt by
    `__post_init__`). `w`: the English `World` (`engine.world(scale)`)."""
    df, pack_map = policy.add_packs(w.packs, patterns)
    native = w.native.paketler
    new = _native_rows(df.iloc[len(w.packs):], native)
    table = pd.concat([native, new], ignore_index=True).astype(native.dtypes.to_dict())
    copy = engine.World(dataclasses.replace(w.native, paketler=table))
    if not copy.packs.astype(str).equals(df.astype(str)):
        raise RuntimeError("world_copy: the copy's relabelled packs differ from add_packs")
    return copy, pack_map


def game_options(w) -> np.ndarray:
    """The indexes of the game options (Initial allocation: the `GAME_SEASON` Collection options)."""
    return ia_source.game_options(w, GAME_SEASON)


def option_ids(w, idx) -> list[str]:
    return w.options["option_id"].astype(str).to_numpy()[np.asarray(idx, dtype=np.int64)].tolist()


# ---------------------------------------------------------------------------
# Preparation and key
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Preparation:
    """A run's fixed inputs and key (without running; `prepare`)."""

    name: str
    scale: str
    path: int
    demand_seed: int | None
    operations_seed: int
    n_days: int | None
    world: object                   # the packed copy (English `World`)
    pack_map: dict
    patterns: np.ndarray
    game: np.ndarray                # game option indexes
    policies: dict                  # hook → injected policy (unwrapped)
    content: dict
    key: str


def prepare(name: str, patterns, assignment, ns, *, path: int = 0, scale: str = "full",
            demand_seed=_FROM_PATH, operations_seed: int = engine.SEED, n_days: int | None = None) -> Preparation:
    """World copy, policies, key content (module note). `assignment` None or empty: everyone takes the
    standard pack. `ns` None: Lumoda's own initial allocation."""
    if not engine._NAME_PATTERN.match(name):
        raise ValueError(f"the run name must fit a file name: {name!r}")
    scale = str(scale).lower()
    if scale not in engine.SCALES:
        raise ValueError(f"the scale must be one of {sorted(engine.SCALES)}: {scale!r}")
    path = int(path)
    seed = ia_game.demand_seed(path) if demand_seed is _FROM_PATH else demand_seed
    w = engine.world(scale)
    D = policy.pattern_array(patterns)
    copy, pack_map = world_copy(w, D)
    game = game_options(w)
    ids = option_ids(w, game)
    stores = set(w.stores["store_id"].astype(str))
    unknown = sorted({str(m) for m in (dict(assignment) if assignment is not None else {})} - stores)
    if ns is not None:
        game_set = set(ids)
        unknown += sorted({str(m) for o, m in ns if str(o) in game_set} - stores)
    if unknown:
        raise ValueError(f"a store not in the world in the assignment or ns: {unknown[:5]}")
    given = {PACK_CHOICE: policy.PackChoice(assignment, pack_map, patterns=D, options=ids)}
    if ns is not None:
        given[INITIAL_ALLOCATION] = policy.ShippedInitialAllocation(ns, engine.lumoda("initial_allocation"), ids)
    types = {a: engine._type_name(p) for a, p in given.items()}
    identities = {a: k for a, p in given.items() if (k := engine.policy_identity(p))}
    new = copy.packs.iloc[len(w.packs):]
    parameters = {"path": path, "season": GAME_SEASON, "patterns": D.tolist(),
                  "pack_rows": policy._digest(new.astype(str).to_numpy().tolist())}
    content = engine.key_content(name=name, parameters=parameters, demand_seed=seed,
                                 operations_seed=operations_seed, scale=scale, n_days=n_days,
                                 types=types, policies=identities)
    content["case"] = case_code_digest()
    return Preparation(name=name, scale=scale, path=path, demand_seed=seed, operations_seed=int(operations_seed),
                       n_days=n_days, world=copy, pack_map=pack_map, patterns=D, game=game,
                       policies=given, content=content, key=engine._digest(content))


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


class PackRecorder:
    """Wraps `pack_choice`: calls it unchanged, returns the same object; in the game options it logs
    every call's [M] index (it does not change the output). `log_table()`: `day, arg0` (option),
    `index` (store), `value` (pack index), one row per store (index 0 included; `engine.Recorder`
    drops zeros)."""

    def __init__(self, base, game):
        self.base = base
        self._game = frozenset(int(o) for o in game)
        self.log: list[tuple[int, int, np.ndarray]] = []

    def __call__(self, view, o: int):
        c = self.base(view, o)
        if int(o) in self._game:
            self.log.append((int(view.day), int(o), np.array(c, dtype=np.int64)))
        return c

    def log_table(self) -> pd.DataFrame:
        if not self.log:
            return pd.DataFrame({c: np.zeros(0, dtype=np.int64) for c in ("day", "arg0", "index", "value")})
        return pd.DataFrame({
            "day": np.concatenate([np.full(len(c), d) for d, _, c in self.log]).astype(np.int64),
            "arg0": np.concatenate([np.full(len(c), o) for _, o, c in self.log]).astype(np.int64),
            "index": np.concatenate([np.arange(len(c)) for *_, c in self.log]).astype(np.int64),
            "value": np.concatenate([c for *_, c in self.log]).astype(np.int64)})


def _writable(cache: Path) -> Path:
    cache = Path(cache)
    forbidden = engine.RUN_DIR.resolve().parent                    # cases/initial-allocation/output
    if cache.resolve().is_relative_to(forbidden):
        raise ValueError(f"Initial allocation's cache is read-only: {cache}")
    return cache


def in_cache(h: Preparation, cache: Path = RUN_DIR) -> bool:
    """Is the run whole in `cache` with its key (without reading or deleting; the grid's budget)?"""
    meta = engine._folder(Path(cache), h.name, h.key) / "meta.json"
    try:
        return json.loads(meta.read_text(encoding="utf-8")).get("key") == h.key
    except (FileNotFoundError, ValueError):
        return False


def run(name: str, patterns, assignment, ns, path: int = 0, scale: str = "full", demand_seed=_FROM_PATH,
        operations_seed: int = engine.SEED, *, cache: Path | None = RUN_DIR, n_days: int | None = None,
        lazy: bool = True):
    """A run in the packed copy of the world (module note); read without running if it is in the cache.
    Returns an `engine.RunRecord` (`lazy`; tables read from disk on demand) or an `engine.Run`.
    `cache=None` turns the cache off (cannot be lazy). `scale` "full" | "small" (case-insensitive);
    `n_days` is for tests."""
    if lazy and cache is None:
        raise ValueError("a lazy run record needs the cache (cache=None given)")
    h = prepare(name, patterns, assignment, ns, path=path, scale=scale, demand_seed=demand_seed,
                operations_seed=operations_seed, n_days=n_days)
    if cache is not None:
        cache = _writable(cache)
        engine._delete_leftovers(cache)
        k = (engine._read_lazy if lazy else engine._read)(engine._folder(cache, name, h.key), h.key)
        if k is not None:
            return k

    t0 = time.perf_counter()
    recorders = {a: engine.Recorder(engine.lumoda(a)) for a in engine.RECORDED if a not in h.policies}
    if INITIAL_ALLOCATION in h.policies:
        recorders[INITIAL_ALLOCATION] = engine.Recorder(h.policies[INITIAL_ALLOCATION])
    pack = PackRecorder(h.policies[PACK_CHOICE], h.game)
    policies = {**recorders, PACK_CHOICE: pack}
    hooks = {engine.HOOKS[a]: engine._Hook(p, h.world) for a, p in policies.items()}
    raw = engine._v4_simulate(h.world.native, engine._V4Policies(**hooks), gun_sayisi=n_days,
                              operasyon_tohumu=h.operations_seed, kayit_talep=True,
                              talep_tohumu=h.demand_seed, gecmis_kaydi=False)
    t1 = time.perf_counter()
    truth = engine.truth_table(h.world, raw)
    del raw[engine._RAW_DEMAND]
    tables = engine._english_tables(engine._v4_tables.hareket_tablolari(h.world.native, raw))
    del raw
    logs = {a: pd.DataFrame(p.log_table()).reset_index(drop=True) for a, p in policies.items()}
    meta = {
        "key": h.key,
        **h.content,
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


def validation_name(path: int = 0) -> str:
    return "validation" if int(path) == 0 else f"path{int(path)}_validation"


def prepare_validation(path: int = 0, scale: str = "full", **extra) -> Preparation:
    return prepare(validation_name(path), [constants.LUMODA_PACK], None, None, path=path, scale=scale, **extra)


def run_validation(path: int = 0, scale: str = "full", **extra):
    """The validation arm: the standard pack (Lumoda's pattern is added, not assigned), Lumoda's
    initial allocation."""
    return run(validation_name(path), [constants.LUMODA_PACK], None, None, path=path, scale=scale, **extra)


# ---------------------------------------------------------------------------
# Published form
# ---------------------------------------------------------------------------


def published_form(tables: dict, scale: str, copy) -> dict:
    """The engine's `published_form` for a run of this case (module note): `copy` is the run's world
    copy (`world_copy`), whose packs invert the designed pack categories of `shipment.pack_id`; the
    dirtying runs with the original world's generator."""
    w = engine.world(str(scale).lower())
    tr = {engine._TABLE_TR[a]: engine._turkish_frame(a, tables[a], copy) for a in engine.DIRTIED}
    dirty = engine._v4_dirty(engine._v4_streams(w.native.tohum)["kirli"], tr, w.native)
    out = dict(tables)
    for a in engine.DIRTIED:
        out[a] = engine._english_frame(engine._TABLE_TR[a], dirty[engine._TABLE_TR[a]])
    return out
