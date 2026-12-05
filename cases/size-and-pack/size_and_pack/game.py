"""The game: builds the pack arms on the paths, runs and measures them (spec §4.2, Rulings R10–R14).

    ..\\..\\.venv\\Scripts\\python -m size_and_pack.game grid                    # every block: main, ablation, paths
    ..\\..\\.venv\\Scripts\\python -m size_and_pack.game grid --block main       # one block
    ..\\..\\.venv\\Scripts\\python -m size_and_pack.game grid --block paths --scale SMALL   # output/small/game.json

This module is on the measurement side (the allowed list of `tests/test_leak.py`;
`simulation.SIMULATION_EXCLUDED`): it simulates through `simulation.run`, measures, and reads the
hidden truth only in the oracle check (`oracle_check`; the arms and the designs never see the
referee, `test_referee_only_in_measurement`).

**Arms** (Ruling R10; `ARMS`, the names unique). Path 0 (the published world) nine arms, paths 1–4 four:

    validation  L0 Lumoda: the standard 1-2-2-1-1 and Lumoda's own initial allocation (the run of
                `runner validation`; it reproduces Initial allocation's `lumoda` exactly)
    p1          the best single 7-unit pattern (K = 1; the design expects 1-1-2-2-1)
    p2          two 7-unit patterns (K = 2)
    p1_12       a single 12-unit pattern (K = 1)
    p3_12       three 12-unit patterns (K = 3)
    pm_12       a store-specific 12-unit pattern
    p2_12       two 12-unit patterns (K = 2; Ruling R21: so that the demo's 2 | 12 combination is measured)
    p1_14       the decomposition check (Ruling R22; in place of R20's l0_12): P1's 1-1-2-2-1 doubled,
                2-2-4-4-2, to every store, no design search; the same size shares, a larger pack. The ns
                is the 14-unit conversion, rounded down (`NS_ROUNDING`): p1_14 − p1 = the effect of pack
                size (rounding, coarseness) with the same content
    p2_raw      ablation: P2 designed on the raw curve, without censoring correction

Blocks: `main` path 0's validation, p1, p2, p1_12, p3_12, pm_12, p2_12, p1_14; `ablation` path 0's
p2_raw; `paths` paths 1–4's validation, p1, p2, p3_12 (on path p the run name is `path<p>_<arm>`). 25
records; an arm whose design equals an earlier arm's on the same path (`same_arm`) is not run
separately, its record is linked to it with `same` (`run_all`). **Not run** (`NOT_RUN`, Ruling R10):
7-unit P3, P4 and PM give P2's patterns and assignment (`k_curve` computes it on every path, the
`same` field); the 7-unit oracle (P2's patterns assigned by the true share): `oracle_check` computes
the profile's ARI against the shift and the stores where the oracle's assignment leaves P2's (ARI 1
on the stores with a readable curve; a difference only at a store with a fallback curve).

**The path's inputs** (`PathInputs`, per path, lazy). The path's Lumoda run is the case's validation
arm on that path (`simulation.run_validation(p)`). Every decision is built only from the path's
published tables and the data up to the decision day (`DECISION_DAY`; Initial allocation's
`game.Inputs` pattern): on FULL path 0 the published DuckDB, on every other path (and in the SMALL
world) the published form of the validation run (`simulation.published_form`: sales, stock, shipment
dirtied; the other tables as they are) in an in-memory DuckDB. The curve is `curve.store_curve` (κ
chosen inside, `curve.choose_kappa` with the path's tables; there is no separate calibration
command), the scope `source.scope`.

    ns(7)       Lumoda's shipped packs (`runner.lumoda_shipped`, the validation run), every game option
    ns(12)      in the five-size game options, the shipped units converted to 12-unit packs
                (`runner.convert_ns`: the option total ⌊Σ units ÷ 12 + ½⌋, to the stores by largest
                remainder); the accessory ns(7)
    ns(14)      the same to 14-unit packs, the option total ⌊Σ units ÷ 14⌋ (down; `NS_ROUNDING`, R22):
                Σ units = 7 × Lumoda's packs, so the nearest rounding asks half a pack too much in an
                option with an odd pack count (103 of 193 on FULL path 0) and exceeds the DC by one
                pack in size 1; rounding down exceeds nothing
    weight(a)   the design's weight: the store's total ns(a) in the five-size game options (a scope
                store that takes no pack: 0)
    order_dc    five-size game option × size: the units of the first order (the published
                `purchase_order` of type `initial`; every order is placed before the decision day).
                This is the DC the design expects, known at the decision (spec §0/11, Ruling R16)
    dc          the same table net of the defects found in quality control (`quality_control`; the
                defective units to the SKUs by the engine's rule, largest remainder, in size order):
                the engine's own DC at the initial allocation (a new Collection option has no other
                goods in the DC; it reproduces Lumoda's shipped packs exactly,
                `test_dc_reproduces_lumoda`). The defects come at delivery, mostly after the decision
                day: used only in the pre-check and conservation
    dc_share(a)  Σ_option order_dc_b ÷ (a × Σ weight(a)), i.e. the expected DC / the arm's shipped
                units (with 7 Lumoda's shipped units). `pack_design.design`'s limit Σ_m w_m p_b ≤
                dc_share_b × a × Σw then becomes exactly Σ_option order_dc_b (in total; Ruling R11).
                `dc_share(a, "dc")` with the DC net of defects; with both definitions the designs and
                the links are the same (`dc_definitions_agree`; tested on FULL path 0 and SMALL)

**Design** (`design(arm)`): `pack_design.design(curve, weight(a), K, dc_share(a), units=a)`; in p2_raw
the curve is `raw_curve` (the raw sales share at a readable store, the main curve's fallback at an
unreadable one; no shrinkage: here w ≈ 1, Ruling R6). The design is checked **per option** before any
run (`pre_check`): in every five-size game option Σ_m ns × pattern_b ≤ dc_b? An option that exceeds
it is where the engine will clip the arm (R11: the total limit does not guarantee no clipping per
option). After the run the clipping is measured (`clipped_units`, `clipped_options`) and the record
says `same_goods`: clipping 0 and with 7 the units shipped per (option, store) equal to Lumoda's
(`runner.conservation`); with 12 and 14 `same_goods` is clipping 0 alone, the unit difference is in
`conversion` (the same goods approximately, R10): the report prints these arms "approximately (±N
units)" and checks the shipped unit difference against the conversion difference.

**Run and measurement** (`run_one`; Ruling R14). The simulation cache is `output/runs/`
(`simulation.run`, the key only what changes the simulation). The metrics are in `output/game.json`,
per record with `key` and `measure_code` (the measurement code's digest `MEASURE_DIGEST`:
`runner.py`, Initial allocation's `metrics.py`, this module's measurement functions
`MEASURE_FUNCTIONS`, `MEASURE_VERSION`; built once at import, so a record is named with the code of
the process that measured it even if a file changes meanwhile): with the same key and measurement code
it is not measured again; with a different measurement code the run is read from the cache and only
the measurement is done again. A fix that changes the measurement outside `MEASURE_FUNCTIONS` and
`runner.py` raises `MEASURE_VERSION` by one. Every finished run adds a JSON line to
`output/progress.jsonl` (Initial allocation's `game._progress`). `game.json`: `runs` (name → path, arm,
pack units, K, patterns, assignment, curve and ns source, design, pre-check, key, measurement code,
metrics, conservation), `paths` (path → a summary of the inputs).

**K curve** (`k_curve`; without runs, for the report): for K = 1..4 and "store", the mismatch of the
7- and 12-unit design (the real weight, the DC known before the decision), the mismatch of Lumoda's
pack, and on every row the smaller K giving the same patterns and assignment (`same`). **Oracle**
(`oracle_check`): would the assignment change if the design's patterns were assigned by the true size
share; the profile's ARI against the effective shift.

**Order.** The DC table's options are in canonical order (`ordering`; the purchase-order ids differ
only by their prefix, PO for SP, so they sort the same in both editions); the five-size options sort
canonically; the counts of curve sources and profiles in `info` follow the Turkish label order
(`ordering.counts`, kinds `curve_source` and `profile`); a list of differing metric names sorts by
their Turkish names (`runner.metric_key`).
"""

import argparse
import functools
import hashlib
import inspect
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game
from initial_allocation import metrics as ia_metrics

from size_and_pack import constants, curve_metrics, ordering, pack_design, policy, referee, runner, simulation, source
from size_and_pack import curve as curve_module

PROGRESS = constants.OUTPUT / "progress.jsonl"
GAME_JSON = constants.OUTPUT / "game.json"
# The measurement constants live here, not in `constants` (Ruling R18: `constants` is in the simulation key).
# MEASURE_VERSION: raised by one on every fix that changes the measurement outside MEASURE_FUNCTIONS and
# runner.py (2: the R16 round of fixes, the digest at import, its scope widened; 3: R19's first-4-weeks size
# metrics; 4: R22's p1_14, the 14-unit conversion).
MEASURE_VERSION = 4
MEASURE_FUNCTIONS = ("measure_record", "PathInputs._shipped", "PathInputs.shipped_units",
                     "PathInputs.five_size_options", "PathInputs.game_ids")
MEASURE_FIELDS = ("metrics", "conservation", "conversion", "same_goods", "initial_allocation", "measure_seconds")
COLUMNS = list(pack_design.COLUMNS)
VALIDATION = "validation"
PATHS = tuple(range(1, constants.PATH_COUNT))


@dataclass(frozen=True)
class Arm:
    name: str
    K: int | str | None                 # None: validation (Lumoda's standard pack); "fixed": `pattern`
    units: int = constants.PACK_UNITS
    curve: str = "corrected"            # "corrected" | "raw"
    description: str = ""
    pattern: tuple | None = None        # a fixed pattern (no design search; to every store)
    note: str = ""                      # the arm's role in the record


P1_14_PATTERN = (2, 2, 4, 4, 2)         # Ruling R22: P1's 1-1-2-2-1 doubled
# The rounding of the ns conversion by pack units (not given: "nearest"); 14 rounds down (module note, R22)
NS_ROUNDING = {14: "down"}
FIXED = "fixed"


ARMS = {a.name: a for a in (
    Arm(VALIDATION, None, description="L0 Lumoda 1-2-2-1-1, Lumoda's initial allocation (the validation arm)"),
    Arm("p1", 1, description="the best single 7-unit pattern"),
    Arm("p2", 2, description="two 7-unit patterns"),
    Arm("p1_12", 1, 12, description="a single 12-unit pattern"),
    Arm("p3_12", 3, 12, description="three 12-unit patterns"),
    Arm("pm_12", pack_design.STORE, 12, description="a store-specific 12-unit pattern"),
    Arm("p2_12", 2, 12, description="two 12-unit patterns (Ruling R21)"),
    Arm("p1_14", FIXED, 14, description="P1 doubled, 2-2-4-4-2, to every store", pattern=P1_14_PATTERN,
        note="the decomposition check (Ruling R22): p1_14 − p1 = the effect of pack size (rounding, "
             "coarseness) with the same size content; no design search; the 14-unit ns conversion rounds down"),
    Arm("p2_raw", 2, curve="raw", description="ablation: two 7-unit patterns, the curve without censoring correction"),
)}
PATH0_ARMS = (VALIDATION, "p1", "p2", "p1_12", "p3_12", "pm_12", "p2_12", "p1_14", "p2_raw")
PATH_ARMS = (VALIDATION, "p1", "p2", "p3_12")
BLOCKS = {
    "main": tuple((0, a) for a in PATH0_ARMS if a != "p2_raw"),
    "ablation": ((0, "p2_raw"),),
    "paths": tuple((p, a) for p in PATHS for a in PATH_ARMS),
}
BLOCK_ORDER = ("main", "ablation", "paths")
NOT_RUN = {
    "p3": "7-unit K = 3: the same patterns and assignment as P2 (k curve `same`; Ruling R10)",
    "p4": "7-unit K = 4: the same patterns and assignment as P2 (k curve `same`; Ruling R10)",
    "pm": "7-unit store-specific: the same patterns and assignment as P2 (k curve `same`; Ruling R10)",
    "po": "7-unit oracle: the profile's ARI against the shift is 1 (68 readable stores); the assignment "
          "leaves P2's only at S027, whose curve cannot be read (2.1% of the weight); the difference is "
          "printed without a run (oracle_check; Ruling R15)",
}


def run_name(path: int, arm: str) -> str:
    if arm not in ARMS:
        raise KeyError(f"unknown arm: {arm!r}")
    if arm == VALIDATION:
        return simulation.validation_name(path)
    return arm if int(path) == 0 else f"path{int(path)}_{arm}"


def grid_list(block: str = "all") -> list[tuple[int, str]]:
    """The (path, arm) order: one block or every block in `BLOCK_ORDER`."""
    blocks = BLOCK_ORDER if block == "all" else (block,)
    return [s for b in blocks for s in BLOCKS[b]]


# ---------------------------------------------------------------------------
# The path's inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    """Where and how the runs are made (FULL by default; the tests run in the SMALL world, in a
    temporary folder)."""

    scale: str = "full"
    cache: Path = simulation.RUN_DIR
    output: Path = constants.OUTPUT
    n_days: int | None = None
    progress: bool = True

    @property
    def progress_path(self) -> Path | None:
        return Path(self.output) / "progress.jsonl" if self.progress else None

    @property
    def game_path(self) -> Path:
        return Path(self.output) / "game.json"

    def published(self, path: int) -> bool:
        """Path 0 in the FULL world learns from the published DuckDB; every other path from the
        published form of the validation run."""
        return int(path) == 0 and self.scale == "full" and self.n_days is None


CURVE_TABLES = ("store", "store_event", "product", "sales", "stock")
DC_TABLES = ("purchase_order", "quality_control", "product")


def dc_table(orders: pd.DataFrame, quality: pd.DataFrame, products: pd.DataFrame, options) -> pd.DataFrame:
    """Option × size (s1..s5): the DC at the initial allocation, the first order's units − defective
    (module note). `options`: the five-size game option_ids. `ValueError` if an option has no first
    order."""
    u = pd.DataFrame({"product_id": products["product_id"].astype(str).to_numpy(),
                      "size_order": products["size_order"].to_numpy(dtype=np.int64)})
    s = orders[(orders["type"].astype(str) == "initial").to_numpy()
               & orders["option_id"].astype(str).isin(set(options)).to_numpy()]
    s = pd.DataFrame({"order_id": s["order_id"].astype(str).to_numpy(),
                      "option_id": s["option_id"].astype(str).to_numpy(),
                      "product_id": s["product_id"].astype(str).to_numpy(),
                      "units": s["units"].to_numpy(dtype=np.int64)}).merge(u, on="product_id", how="left")
    missing = ordering.sort_values(set(options) - set(s["option_id"]), "option_id")
    if missing:
        raise ValueError(f"a game option without a first order: {missing[:5]}")
    defective = quality.assign(order_id=quality["order_id"].astype(str)).groupby("order_id")["defective"].sum()
    # order ids differ from the Turkish ones only by their prefix (PO for SP): the same text order
    s = s.sort_values(["order_id", "size_order"], kind="stable").reset_index(drop=True)
    h = np.zeros(len(s), dtype=np.int64)
    for oid, idx in s.groupby("order_id", sort=False).indices.items():
        n = int(defective.get(oid, 0))
        if n > 0:
            h[idx] = simulation.largest_remainder(n, s["units"].to_numpy(dtype=float)[idx])
    s["dc"] = s["units"].to_numpy() - h
    t = s.pivot_table(index="option_id", columns="size_order", values="dc", aggfunc="sum", fill_value=0)
    t = t.reindex(columns=range(1, len(COLUMNS) + 1), fill_value=0)
    t.columns = COLUMNS
    return ordering.sort_index(t, {"option_id": "option_id"}).astype(np.int64)


def raw_curve(e: curve_module.Curve, raw: pd.DataFrame) -> pd.DataFrame:
    """The curve without censoring correction (p2_raw): the raw sales share at a readable store
    (`source` "store"), the main curve's fallback at an unreadable one (module note)."""
    E = e.store.copy()
    readable = [m for m, k in e.source.items() if k == "store"]
    E.loc[readable] = raw.loc[readable, COLUMNS].to_numpy()
    if E.isna().to_numpy().any() or not np.allclose(E.sum(axis=1), 1.0):
        raise ValueError("the raw curve is undefined or does not sum to one")
    return E


def pre_check(patterns, assignment: pd.Series, ns: dict, dc: pd.DataFrame) -> dict:
    """The per-option DC check without a run: in every five-size game option (the rows of `dc`)
    Σ_m ns × pattern_b ≤ dc_b? A store without an assignment takes the standard pack and stays out (only
    the stores with a pattern). Returns: the options that exceed, the (option, size) pairs that exceed
    and the units over."""
    D = np.asarray(patterns, dtype=np.int64)
    a = {str(m): int(d) for m, d in assignment.items()}
    load = {o: np.zeros(len(COLUMNS), dtype=np.int64) for o in dc.index}
    for (o, m), n in ns.items():
        if o in load and str(m) in a:
            load[o] += int(n) * D[a[str(m)]]
    Y = pd.DataFrame.from_dict(load, orient="index", columns=COLUMNS).loc[dc.index]
    excess = (Y - dc).clip(lower=0)
    return {"options": int((excess.sum(axis=1) > 0).sum()), "option_sizes": int((excess > 0).to_numpy().sum()),
            "excess_units": int(excess.to_numpy().sum()), "checked_options": int(len(dc))}


class PathInputs:
    """The inputs that build a path's decisions (module note), lazy."""

    def __init__(self, path: int, setup: Setup):
        self.path, self.setup = int(path), setup
        self._designs: dict = {}
        self._ns: dict = {}
        self._weight: dict = {}

    @functools.cached_property
    def w(self):
        return engine.world(self.setup.scale)

    @functools.cached_property
    def lumoda(self):
        """The path's Lumoda run: the case's validation arm on that path (from the cache or run)."""
        return simulation.run_validation(self.path, self.setup.scale, cache=self.setup.cache,
                                         n_days=self.setup.n_days)

    @property
    def source_name(self) -> str:
        """Where the decisions' tables come from: "published" or the validation run's folder name."""
        return "published" if self.setup.published(self.path) else f"case:{self.lumoda.folder.name}"

    def _connection(self) -> tuple[duckdb.DuckDBPyConnection, dict]:
        """A connection to the path's published tables (module note) and the registered DataFrames
        (they must live while the connection is open); the caller closes it."""
        if self.setup.published(self.path):
            return source.connect(), {}
        copy, _ = simulation.world_copy(self.w, [constants.LUMODA_PACK])
        t = simulation.published_form({a: self.lumoda.table(a) for a in engine.DIRTIED}, self.setup.scale, copy)
        t = {a: t[a] if a in t else self.lumoda.table(a) for a in sorted(set(CURVE_TABLES + DC_TABLES))}
        con = duckdb.connect(":memory:")
        for a, df in t.items():
            con.register(a, df)
        return con, t

    @functools.cached_property
    def _decisions(self) -> dict:
        """The curve, the raw curve, the scope and the DC (the tables are read once, then let go)."""
        t0 = time.perf_counter()
        con, keep = self._connection()
        try:
            ct = curve_module.curve_tables(con, constants.DECISION_DAY)
            dt = source.published_tables(con, DC_TABLES)
        finally:
            con.close()
            del keep
        scope = source.scope(ct, constants.DECISION_DAY)
        e = curve_module.store_curve(ct, scope, constants.DECISION_DAY)
        raw = curve_module.raw(ct, scope, constants.DECISION_DAY)
        del ct
        dc = dc_table(dt["purchase_order"], dt["quality_control"], dt["product"], self.five_size_options)
        order = dc_table(dt["purchase_order"], dt["quality_control"].iloc[:0], dt["product"],
                         self.five_size_options)                                                    # R16
        del dt
        seconds = time.perf_counter() - t0
        ia_game._progress(f"path{self.path}_inputs", seconds, False, self.setup.progress_path,
                          source=self.source_name, kappa=e.kappa, stores=int(len(e.store)))
        return {"curve": e, "raw_curve": raw_curve(e, raw), "scope": scope, "dc": dc, "order": order,
                "seconds": round(seconds, 1)}

    @property
    def curve(self) -> curve_module.Curve:
        return self._decisions["curve"]

    @property
    def dc(self) -> pd.DataFrame:
        """The DC net of defects (the engine's DC): only the pre-check and conservation (module note)."""
        return self._decisions["dc"]

    @property
    def order_dc(self) -> pd.DataFrame:
        """The first order's units (before the decision): the DC the design expects (R16)."""
        return self._decisions["order"]

    def curve_diagnosis(self) -> dict:
        """The curve's diagnosis (the report; no separate `calibration` command, Ruling R17): the chosen κ,
        the κ table (for every κ the mean L1 of the curve built at the SS24 decision against the realised
        share of SS24 Collection's first weeks; `curve.choose_kappa`), the chosen one's L1, whether it is at
        the grid's edge, the new-store rule, the censoring diagnosis."""
        e = self.curve
        t = e.kappa_table
        rows = [] if t is None else [{"kappa": float(r.kappa), "l1": float(r.l1), "stores": int(r.stores)}
                                     for r in t.itertuples(index=False)]
        chosen = next((r["l1"] for r in rows if r["kappa"] == e.kappa), None)
        return {"kappa": e.kappa, "kappa_table": rows, "ss24_l1": chosen,
                "at_grid_edge": bool(rows) and e.kappa == max(r["kappa"] for r in rows),
                "new_choice": e.new_choice, "censoring": e.censoring}

    def curve_table(self, kind: str = "corrected") -> pd.DataFrame:
        return self._decisions["raw_curve"] if kind == "raw" else self.curve.store

    @functools.cached_property
    def game_ids(self) -> list[str]:
        return simulation.option_ids(self.w, simulation.game_options(self.w))

    @functools.cached_property
    def five_size_options(self) -> list[str]:
        """The game options of the five-size sets (those that take a pattern; the accessory stays on the
        standard pack)."""
        _, pack_map = policy.add_packs(self.w.packs, [constants.LUMODA_PACK])
        sets = {s for s, d in pack_map if d != policy.STANDARD}
        size_set = self.w.options.set_index(self.w.options["option_id"].astype(str))["size_set"].astype(str)
        return ordering.sort_values((o for o in self.game_ids if size_set[o] in sets), "option_id")

    @functools.cached_property
    def _shipped(self) -> tuple[dict, dict]:
        game = set(self.game_ids)
        ns = {a: v for a, v in runner.lumoda_shipped(self.lumoda).items() if a[0] in game}
        units = {a: v for a, v in runner.shipped_units(self.lumoda).items() if a[0] in game}
        return ns, units

    @property
    def shipped_units(self) -> dict:
        """Lumoda's shipped units per game (option, store) (the reference of conservation)."""
        return self._shipped[1]

    def ns(self, units: int = constants.PACK_UNITS) -> dict:
        """(option_id, store_id) → packs, in the game options (module note)."""
        units = int(units)
        if units not in self._ns:
            ns7, units7 = self._shipped
            if units == constants.PACK_UNITS:
                self._ns[units] = dict(ns7)
            else:
                five = set(self.five_size_options)
                d = runner.convert_ns({a: v for a, v in units7.items() if a[0] in five}, units,
                                      NS_ROUNDING.get(units, "nearest"))
                self._ns[units] = d | {a: v for a, v in ns7.items() if a[0] not in five}
        return self._ns[units]

    def weight(self, units: int = constants.PACK_UNITS) -> pd.Series:
        """Store → the total ns(units) in the five-size game options, on the curve's stores."""
        units = int(units)
        if units not in self._weight:
            self._weight[units] = self._build_weight(units)
        return self._weight[units]

    def _build_weight(self, units: int) -> pd.Series:
        five = set(self.five_size_options)
        total: dict[str, int] = {}
        for (o, m), n in self.ns(units).items():
            if o in five:
                total[str(m)] = total.get(str(m), 0) + int(n)
        ids = list(self.curve.store.index)
        outside = ordering.sort_values(set(total) - set(ids), "store_id")
        if outside:
            raise ValueError(f"path {self.path}: a store takes five-size game packs but has no curve: "
                             f"{outside[:5]}")
        return pd.Series({m: float(total.get(m, 0)) for m in ids}, name="weight").rename_axis("store_id")

    def dc_share(self, units: int = constants.PACK_UNITS, definition: str = "order") -> np.ndarray:
        """The expected DC per size ÷ the arm's shipped units (a × Σ weight), module note. `definition`
        "order" (before the decision, the design's input; R16) or "dc" (net of defects; checks only)."""
        if definition not in ("order", "dc"):
            raise ValueError(f"the DC definition must be 'order' or 'dc': {definition!r}")
        d = self.order_dc if definition == "order" else self.dc
        return d.sum(axis=0).to_numpy(dtype="float64") / (int(units) * float(self.weight(units).sum()))

    def design(self, arm: str, dc: str = "order") -> pack_design.Design:
        a = ARMS[arm]
        if a.K is None:
            raise ValueError("the validation arm has no design (Lumoda's standard pack)")
        key = (a.K, a.units, a.curve, dc, a.pattern)
        if key not in self._designs:
            if a.pattern is not None:
                self._designs[key] = fixed_design(a.pattern, self.curve_table(a.curve), self.weight(a.units),
                                                  self.dc_share(a.units, dc))
            else:
                self._designs[key] = pack_design.design(
                    self.curve_table(a.curve), self.weight(a.units), a.K, self.dc_share(a.units, dc), units=a.units)
        return self._designs[key]

    @property
    def arms(self) -> tuple[str, ...]:
        """The path's arm set (path 0 `PATH0_ARMS`, the paths `PATH_ARMS`)."""
        return PATH0_ARMS if self.path == 0 else PATH_ARMS

    def run(self, arm: str):
        """The arm's simulation (from the cache or run)."""
        if arm == VALIDATION:
            return self.lumoda
        a, d = ARMS[arm], self.design(arm)
        return simulation.run(run_name(self.path, arm), d.patterns, d.assignment, self.ns(a.units), path=self.path,
                              scale=self.setup.scale, cache=self.setup.cache, n_days=self.setup.n_days, lazy=True)

    @functools.cached_property
    def _info(self) -> dict:
        return self._build_info()

    def info(self) -> dict:
        """game.json's `paths` record: where the decisions come from and their summary (once per path)."""
        return self._info

    def _build_info(self) -> dict:
        e = self.curve
        dc, order = self.dc.sum(axis=0), self._decisions["order"].sum(axis=0)
        ns7 = self.ns(7)
        five = set(self.five_size_options)
        shipped_sizes = np.zeros(len(COLUMNS), dtype=np.int64)
        t = runner.initial_allocation_table(self.lumoda)
        p = self.lumoda.table("pack", columns=["pack_id", "size_order", "units"])
        content = p.pivot_table(index=p["pack_id"].astype(str), columns="size_order", values="units", fill_value=0)
        # integer sums over packs: the group order changes no number
        for pid, n in t[t["option_id"].isin(five)].groupby("pack_id")["packs"].sum().items():
            shipped_sizes += int(n) * content.loc[str(pid)].reindex(range(1, 6), fill_value=0).to_numpy(dtype=np.int64)
        return {
            "path": self.path, "source": self.source_name, "lumoda": self.lumoda.folder.name,
            "lumoda_key": self.lumoda.meta["key"], "decision_day": constants.DECISION_DAY.date().isoformat(),
            "curve": {"kappa": e.kappa, "stores": int(len(e.store)),
                      "source": ordering.counts(list(e.source.values()), "curve_source").to_dict(),
                      "profile": ordering.counts(e.profile, "profile").to_dict(),
                      "chain": [round(float(x), 6) for x in e.chain], "new_choice": e.new_choice.get("choice"),
                      "seconds": self._decisions["seconds"]},
            "ns": {"cells": len(ns7), "packs": int(sum(ns7.values())),
                   "five_size_options": len(five), "game_options": len(self.game_ids),
                   "stores": int((self.weight(7) > 0).sum())},
            "dc": {"initial_order": [int(x) for x in order], "dc": [int(x) for x in dc],
                   "lumoda_shipped": [int(x) for x in shipped_sizes],
                   "dc_share_7": [round(float(x), 6) for x in self.dc_share(7)],
                   "dc_share_12": [round(float(x), 6) for x in self.dc_share(12)],
                   "dc_share_7_net_of_defects": [round(float(x), 6) for x in self.dc_share(7, "dc")],
                   "dc_share_12_net_of_defects": [round(float(x), 6) for x in self.dc_share(12, "dc")],
                   "definition": "the design from the first order's units (before the decision, R16); the DC "
                                 "net of defects in the pre-check",
                   "definitions_agree": dc_definitions_agree(self)},
            "curve_diagnosis": {a: v for a, v in self.curve_diagnosis().items() if a != "censoring"},
            "conversion_12": runner.conversion_summary({a: v for a, v in self.shipped_units.items() if a[0] in five},
                                                       {a: v for a, v in self.ns(12).items() if a[0] in five}, 12),
            "conversion_14": runner.conversion_summary({a: v for a, v in self.shipped_units.items() if a[0] in five},
                                                       {a: v for a, v in self.ns(14).items() if a[0] in five}, 14,
                                                       NS_ROUNDING.get(14, "nearest")),
        }

    # --- the report's inputs without runs ----------------------------------

    def k_curve(self) -> list[dict]:
        return k_curve(self.curve.store, {a: self.weight(a) for a in (7, 12)},
                       {a: self.dc_share(a) for a in (7, 12)})

    def oracle(self, arm: str = "p2") -> dict:
        """The oracle check (measurement only; the referee is read here)."""
        return oracle_check(self.design(arm), self.curve, referee.true_share(self.w), referee.shift(self.w),
                            self.weight(ARMS[arm].units))


# ---------------------------------------------------------------------------
# Checks without runs: the K curve and the oracle
# ---------------------------------------------------------------------------


def fixed_design(pattern, curve: pd.DataFrame, weight: pd.Series, dc_share) -> pack_design.Design:
    """A design without a search (p1_14): `pattern` to every store; the mismatch and the total DC
    excess by `design`'s definitions (`is_optimal` False, `method` "fixed")."""
    D = np.asarray([pattern], dtype=np.int64)
    w = weight.reindex(curve.index).fillna(0.0)
    u = sum(pack_design.mismatch(D[0], curve.loc[m, COLUMNS].to_numpy(), float(w[m])) for m in curve.index)
    excess = np.maximum(0.0, float(w.sum()) * D[0] - np.asarray(dc_share) * int(D[0].sum()) * float(w.sum()))
    excess = np.where(excess > 1e-6, excess, 0.0)
    assignment = pd.Series(0, index=curve.index.copy(), name="pattern")
    assignment.index.name = "store_id"
    return pack_design.Design(patterns=D, assignment=assignment, total_mismatch=float(u), is_optimal=False,
                              method=FIXED, dc_feasible=not excess.any(), dc_excess=excess)


def same_design(a: pack_design.Design, b: pack_design.Design) -> bool:
    return (np.array_equal(a.patterns, b.patterns)
            and ordering.sort_index(a.assignment, {0: "store_id"}).astype(int).equals(
                ordering.sort_index(b.assignment, {0: "store_id"}).astype(int)))


def k_curve(curve: pd.DataFrame, weight: dict, dc_share: dict, unit_sizes=(7, 12),
            k_list=(*constants.K_LIST, pack_design.STORE)) -> list[dict]:
    """For K = 1..4 and "store" the 7- and 12-unit design (the real weight `weight[a]`, the DC
    `dc_share[a]`), and with 7 Lumoda's pack. A row: units, K, patterns, total and per-pack mismatch
    (the expected units short), is_optimal, method, dc_feasible, `same` (the first smaller K giving the
    same patterns and assignment; None: that K would be a run of its own)."""
    rows = []
    for a in unit_sizes:
        w = weight[a]
        if a == constants.PACK_UNITS:
            L = np.asarray(constants.LUMODA_PACK, dtype=float)
            u = sum(pack_design.mismatch(L, curve.loc[m, COLUMNS].to_numpy(), float(w[m])) for m in curve.index)
            rows.append({"units": a, "K": "lumoda", "patterns": [pack_design.pattern_name(L)],
                         "total_mismatch": float(u), "per_pack": float(u / w.sum()),
                         "is_optimal": None, "method": None, "dc_feasible": None, "same": None})
        earlier: list[tuple] = []
        for K in k_list:
            t = pack_design.design(curve, w, K, dc_share[a], units=a)
            same = next((k for k, o in earlier if same_design(o, t)), None)
            rows.append({"units": a, "K": K, "patterns": [pack_design.pattern_name(d) for d in t.patterns],
                         "total_mismatch": t.total_mismatch,
                         "per_pack": t.total_mismatch / float(w.sum()), "is_optimal": t.is_optimal,
                         "method": t.method, "dc_feasible": t.dc_feasible, "same": same})
            earlier.append((K, t))
    return rows


def oracle_check(design: pack_design.Design, e: curve_module.Curve, truth: pd.DataFrame,
                 shift: pd.Series, weight: pd.Series) -> dict:
    """The oracle (measurement only): would the assignment differ from the design's if its patterns were
    assigned to every store by the true size share (the smallest expected shortfall; on a tie the first
    pattern). Also the profile's ARI against the effective (clipped) shift (on the stores with a readable
    curve) and the mismatch of the two assignments against the true share."""
    ids = list(design.assignment.index)
    G = truth.loc[ids, COLUMNS].to_numpy(dtype="float64")
    shortfall = pack_design._shortfall(G, np.asarray(design.patterns))
    oracle = pd.Series(np.argmin(shortfall, axis=1), index=design.assignment.index)
    w = weight.reindex(ids).fillna(0.0).to_numpy()
    des = design.assignment.astype(int).to_numpy()
    differing = [m for m, a, b in zip(ids, des, oracle.to_numpy()) if a != b]
    readable = [m for m, k in e.source.items() if k == "store"]
    return {"same_assignment": not differing, "differing_stores": differing, "stores": len(ids),
            "ari": curve_metrics.ari(e.profile.loc[readable], shift), "ari_stores": len(readable),
            "mismatch_true_design": float((w * shortfall[np.arange(len(ids)), des]).sum()),
            "mismatch_true_oracle": float((w * shortfall[np.arange(len(ids)), oracle.to_numpy()]).sum())}


# ---------------------------------------------------------------------------
# Run and measurement
# ---------------------------------------------------------------------------


def measure_record(k, G: PathInputs, arm: str) -> dict:
    """A run's measurement: `runner.measure`, conservation (against Lumoda's shipped units), with 12 the
    conversion, the same goods; in the validation arm on FULL a comparison with Initial allocation's
    recorded metrics."""
    o = runner.measure(k, G.w)
    rec = {"metrics": o, "conservation": runner.conservation(k, G.shipped_units)}
    if arm == VALIDATION:
        ref = runner._reference(G.path) if G.setup.scale == "full" and G.setup.n_days is None else None
        if ref is not None:
            differing = sorted((a for a, v in ref.items() if o.get(a) != v), key=runner.metric_key)
            rec["initial_allocation"] = {"matching": len(ref) - len(differing), "compared": len(ref),
                                         "differing": differing}
    a = ARMS[arm].units
    if a != constants.PACK_UNITS:
        five = set(G.five_size_options)
        rec["conversion"] = runner.conversion_summary({x: v for x, v in G.shipped_units.items() if x[0] in five},
                                                      {x: v for x, v in G.ns(a).items() if x[0] in five}, a,
                                                      NS_ROUNDING.get(a, "nearest"))
    rec["same_goods"] = None if arm == VALIDATION else bool(
        o["clipped_units"] == 0 and (a != constants.PACK_UNITS or rec["conservation"]["diff_units"] == 0))
    return rec


def measure_texts() -> dict[str, str]:
    """The inputs of the measurement digest: `runner.py`, Initial allocation's `metrics.py` (files) and
    this module's `MEASURE_FUNCTIONS` source (line ends LF)."""
    m = {Path(p).name: Path(p).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
         for p in (runner.__file__, ia_metrics.__file__)}
    for name in MEASURE_FUNCTIONS:
        obj = globals()[name.split(".")[0]]
        for part in name.split(".")[1:]:
            obj = vars(obj)[part]
        obj = getattr(obj, "func", None) or getattr(obj, "fget", None) or obj
        m[name] = inspect.getsource(obj)
    return m


def measure_digest(texts: dict[str, str], version: int) -> str:
    h = hashlib.sha256()
    for name in sorted(texts):
        h.update(name.encode("utf-8") + b"\0" + texts[name].encode("utf-8") + b"\0")
    h.update(f"version={int(version)}".encode())
    return h.hexdigest()


def measure_code() -> str:
    """The measurement code's digest (module note; `MEASURE_DIGEST`, built at import): if it changes, the
    record is measured again from the cached run."""
    return MEASURE_DIGEST


def design_record(G: PathInputs, arm: str) -> dict:
    a = ARMS[arm]
    if a.K is None:
        return {"pack_units": a.units, "K": None, "patterns": [pack_design.pattern_name(constants.LUMODA_PACK)],
                "assignment": None, "curve_source": None, "ns_source": "lumoda"}
    t = G.design(arm)
    names = [pack_design.pattern_name(d) for d in t.patterns]
    return {"pack_units": a.units, "K": a.K, "curve": a.curve, "patterns": names, **({"note": a.note} if a.note else {}),
            "assignment": {str(m): names[int(i)] for m, i in t.assignment.items()},
            "curve_source": G.source_name, "ns_source": f"case:{G.lumoda.folder.name}",
            "design": {"total_mismatch": t.total_mismatch, "is_optimal": t.is_optimal, "method": t.method,
                       "dc_feasible": t.dc_feasible,
                       "dc_excess": None if t.dc_excess is None else [float(x) for x in t.dc_excess]},
            "pre_check": pre_check(t.patterns, t.assignment, G.ns(a.units), G.dc)}


def run_one(path: int, arm: str, G: PathInputs, previous: dict | None = None) -> dict:
    """A run (from the cache or new) and its measurement; the record dict. `previous` (this run's old
    record) is not measured again if its key and measurement code match."""
    if int(path) != G.path:
        raise ValueError(f"{arm}: path {path}, inputs path {G.path}")
    t0 = time.perf_counter()
    name = run_name(path, arm)
    des = design_record(G, arm)
    k = G.run(arm)
    t1 = time.perf_counter()
    code = measure_code()
    if previous and previous.get("key") == k.meta["key"] and previous.get("measure_code") == code:
        measurement = {a: previous[a] for a in MEASURE_FIELDS if a in previous}
    else:
        measurement = measure_record(k, G, arm) | {"measure_seconds": round(time.perf_counter() - t1, 1)}
    record = {"name": name, "path": int(path), "arm": arm, "description": ARMS[arm].description, **des,
              "key": k.meta["key"], "measure_code": code, "demand_seed": k.meta.get("demand_seed"),
              "engine_seconds": k.meta.get("engine_seconds"), "run_seconds": k.meta.get("total_seconds"),
              "peak_memory_gb": k.meta.get("peak_memory_gb"), **measurement}
    o = record["metrics"]
    ia_game._progress(name, time.perf_counter() - t0, k.from_cache, G.setup.progress_path,
                      engine_seconds=k.meta.get("engine_seconds"), peak_gb=k.meta.get("peak_memory_gb"),
                      measure_seconds=record.get("measure_seconds"), process_peak_gb=engine._peak_memory_gb(),
                      availability=round(o["availability"], 3), clipped_units=o["clipped_units"],
                      pack_types=o["pack_types"], same_goods=record["same_goods"])
    return record


def same_arm(G: PathInputs, arm: str, dc: str = "order") -> str | None:
    """The arm of the same path's arm set (`G.arms`) that comes before `arm` and gives the same patterns
    and assignment with the same pack units: its simulation is the same except for the name (ns depends
    on the pack units), run once. None otherwise. `dc`: the design's DC definition (`PathInputs.dc_share`)."""
    a = ARMS[arm]
    if a.K is None:
        return None
    for name in G.arms:
        if name == arm:
            return None
        o = ARMS[name]
        if o.K is not None and o.units == a.units and same_design(G.design(name, dc), G.design(arm, dc)):
            return name
    return None


def dc_definitions_agree(G: PathInputs) -> dict:
    """The R16 check (without runs): in every arm of the path, are the design and the `same_arm` link the
    same with the DC before the decision (order) and the DC net of defects? If so the runs' simulation
    key does not depend on the definition."""
    differing = [arm for arm in G.arms if ARMS[arm].K is not None
                 and (not same_design(G.design(arm), G.design(arm, "dc"))
                      or same_arm(G, arm) != same_arm(G, arm, "dc"))]
    return {"same": not differing, "differing": differing}


def run_all(block: str = "all", setup: Setup | None = None, names=None) -> dict:
    """Runs the grid (`grid_list(block)`; with `names` only those arms) in order; `game.json` after every
    run. A restarted grid goes on from the cache (a record with the same key and measurement code is not
    measured again). **One run under two names** (Initial allocation's `signature` pattern): an arm whose
    design equals an earlier arm's (`same_arm`; e.g. on path 0 pm_12 = p3_12) is not run, its record carries
    that arm's measurement and links to it with the `same` field."""
    setup = Setup() if setup is None else setup
    record = ia_game.read_json(setup.game_path)
    if record.get("scale", setup.scale) != setup.scale:
        raise ValueError(f"{setup.game_path} is at the {record['scale']} scale; this grid is {setup.scale}")
    runs, paths = record.setdefault("runs", {}), record.setdefault("paths", {})
    record["not_run"] = NOT_RUN
    G, done = None, set()
    for path, arm in grid_list(block):
        if names is not None and arm not in names and run_name(path, arm) not in names:
            continue
        if G is None or G.path != path:
            G = PathInputs(path, setup)                    # the previous path's tables are let go
        name = run_name(path, arm)
        base = same_arm(G, arm)
        if base is None:
            runs[name] = run_one(path, arm, G, runs.get(name))
        else:
            bname = run_name(path, base)
            if bname not in done:                          # the base's record (from the cache; measured if needed)
                runs[bname] = run_one(path, base, G, runs.get(bname))
                done.add(bname)
            runs[name] = {**runs[bname], **design_record(G, arm), "name": name, "arm": arm,
                          "description": ARMS[arm].description, "same": bname}
            ia_game._progress(name, 0.0, True, setup.progress_path, same=bname)
        done.add(name)
        paths[str(path)] = G.info()
        record["scale"] = setup.scale
        ia_game.write_json(setup.game_path, record)
    return record


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m size_and_pack.game")
    # No separate `calibration` command (Ruling R17): κ is chosen inside the curve (`curve.choose_kappa`, R8);
    # the κ table and the SS24 fit are in `PathInputs.curve_diagnosis()` and game.json `paths.<p>.curve_diagnosis`.
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid", help="the game grid (output/game.json, output/progress.jsonl)")
    g.add_argument("--block", default="all", choices=[*BLOCK_ORDER, "all"])
    g.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    g.add_argument("--name", action="append", help="only these arms or runs (repeatable)")
    a = ap.parse_args(argv)
    ia_game.keep_awake()
    t0 = time.perf_counter()
    scale = a.scale.lower()
    setup = Setup(scale=scale, output=constants.OUTPUT if scale == "full" else constants.OUTPUT / "small")
    run_all(a.block, setup, names=None if a.name is None else set(a.name))
    print(f"grid done: {time.perf_counter() - t0:.0f} s", flush=True)


# The measurement code's digest, once at import (after every function is defined)
MEASURE_DIGEST = measure_digest(measure_texts(), MEASURE_VERSION)


if __name__ == "__main__":
    main()
