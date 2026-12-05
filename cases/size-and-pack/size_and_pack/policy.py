"""Pack policy: pack rows added to the world's copy, the pack choice by the store's pattern, and
an initial allocation that ships Lumoda's shipped packs (spec §0/5–7, §0/11, §0/14, §4.2).

    df, pack_map = add_packs(w.packs, patterns)                    # the simulation builds the world copy from it
    PackChoice(assignment, pack_map, patterns=..., options=...)    # the engine's pack_choice(view, o) -> [M] index
    ShippedInitialAllocation(ns, base, options)                    # the engine's initial_allocation(view, o) -> [M] packs

Rule: a decision module. It imports neither `perakende_veri`, nor the referee, nor the
measurement modules (AST lock, `tests/test_leak.py`). The policies are plain callables taking
`(view, o)` and read only the public fields of the English world `view.world`
(`stores.store_id`, `options.option_id`, `options.size_set`; `initial_allocation.engine.View`).
The engine's hooks and Lumoda's rule (`base`) are set up in the simulation (`simulation`).

**Pack index.** The engine reads the pack content once at the start of a run with its
`paket_tablosu(w.paketler)`: the index is the order in which a `pack_id` first appears in the
table (the categories of `shipment.pack_id` are built in that order too), and a size set's
standard pack is that set's first pack in the table (`setdefault`). `pack_indexes` is a copy of
that rule (so as not to import v4; the test checks it against v4 exactly). `add_packs` appends
the new rows **after** the standard packs: the standard indexes do not change, and Lumoda's rules
(`lumoda_paket_secimi`, the pack units of `lumoda_ilk_dagitim`) see the standard pack in the copy
too.

**Patterns.** `patterns` [K, 5] integers: the units of size order 1..5 (7- or 12-unit; both may
stand in the same copy). Every five-size size set (a set whose standard pack carries size orders
1..5; not the accessories' one-size 6-unit pack) gets one pack per pattern, five rows (a size with
zero units is a row too; the engine ships no zero units). The pattern content is the same in
every set (spec §0/14: a store's pattern is the same in every option).

**Designed pack ids.** `{standard pack_id}{DESIGNED_SEPARATOR}{d:02d}` (d the pattern's row index;
the digits widen for K > 100), e.g. `PK01_00`: stable from the set and the pattern index. The
Turkish edition writes `PKD{d:02d}-{standard pack_id}` (`PKD00-PKT01`). The English form is chosen
so that the generator's own (Turkish-side) copy of the pack table, which the simulation builds
with ids `PKT01_00`, is relabelled by the glossary's pack_id rule (`codes.tsv`: prefix PKT → PK
followed by digits and underscores) to exactly these ids: the engine's English `World` and its
table relabelling then work unchanged. The id text changes no number: the pack indexes follow the
order of first appearance, and the new packs come after the standard ones.

`pack_map`: (size_set, d) → pack index; (size_set, `STANDARD`) the standard pack of every set.

**Pack choice** (`PackChoice`). If the option is in `options` (the game options) and its set has
received patterns, the store takes the pack of its `assignment[store_id]` pattern in that set; a
store outside the assignment, an option outside the game and a set that is not five-size take the
standard pack. A choice without an assignment is Lumoda's choice (the validation arm).

**Initial allocation** (`ShippedInitialAllocation`). In a game option [M] = `ns[(option_id,
store_id)]` (0 if absent): the number of packs Lumoda **shipped** to the store in the same option
(after the engine; spec §0/11). In an option outside the game `base(view, o)` unchanged (Lumoda's
rule). As the pack design meets the DC limit the engine does not clip in these arms; if it does,
the clip shows in the runner's metrics.

Identity (`parameters()`, enters the cache key): canonical JSON lists. `PackChoice` carries the
patterns, the assignment, the map and the option set; `ShippedInitialAllocation` the content
digest of ns (SHA-256), its total and the option set. The engine's `policy_identity` recurses into
`base`, as the Turkish engine recurses into its `temel`: Lumoda's rule enters the key the same way.
"""

import hashlib
import json
from collections.abc import Mapping

import numpy as np
import pandas as pd

from size_and_pack import constants, ordering

STANDARD = -1                   # pack_map: (size_set, STANDARD) → the set's standard pack
DESIGNED_SEPARATOR = "_"        # designed pack ids: <standard pack_id>_<d> (published ones: PK..)
COLUMNS = ("pack_id", "size_set", "size_order", "units")


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def pattern_array(patterns) -> np.ndarray:
    """[K, 5] int64; a pattern that is not five long, negative or empty is a `ValueError`."""
    a = np.asarray(patterns)
    if a.size == 0:
        return np.zeros((0, constants.SIZE_COUNT), dtype=np.int64)
    if a.ndim != 2 or a.shape[1] != constants.SIZE_COUNT:
        raise ValueError(f"patterns must be [K, {constants.SIZE_COUNT}]: {a.shape}")
    if not np.issubdtype(a.dtype, np.integer) and not np.array_equal(a, np.round(a)):
        raise ValueError("patterns must be integers")
    a = a.astype(np.int64)
    if (a < 0).any() or (a.sum(axis=1) <= 0).any():
        raise ValueError("pattern units cannot be negative, a pattern cannot be empty")
    return a


def pack_indexes(packs: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
    """(`pack_ids` [P] in order of first appearance, size set → standard pack index): the
    engine's `paket_tablosu` rule (module note)."""
    ids = packs["pack_id"].drop_duplicates().to_numpy()
    idx = {p: i for i, p in enumerate(ids)}
    standard: dict[str, int] = {}
    for size_set, pid in zip(packs["size_set"], packs["pack_id"]):
        standard.setdefault(size_set, idx[pid])
    return ids, standard


def _five_size_sets(packs: pd.DataFrame, ids, standard: dict) -> list[str]:
    """The sets whose standard pack carries size orders 1..5 (in table order)."""
    expected = set(range(1, constants.SIZE_COUNT + 1))
    result = []
    for size_set, i in standard.items():
        order = set(packs.loc[packs["pack_id"] == ids[i], "size_order"].astype(int))
        if order == expected:
            result.append(size_set)
    return result


def _is_designed(pack_ids: pd.Series) -> pd.Series:
    """Is the id a designed pack (`<standard id>_<d>`)? Published ids carry no separator."""
    return pack_ids.astype(str).str.contains(DESIGNED_SEPARATOR, regex=False)


def add_packs(packs: pd.DataFrame, patterns) -> tuple[pd.DataFrame, dict[tuple, int]]:
    """One pack per pattern for every five-size set, after the standard packs (module note).
    Returns (the new table, its columns and types those of `packs`, the first rows unchanged;
    `pack_map`). A table that already carries designed packs is a `ValueError`."""
    if tuple(packs.columns) != COLUMNS:
        raise ValueError(f"the pack columns must be {COLUMNS}: {tuple(packs.columns)}")
    if _is_designed(packs["pack_id"]).any():
        raise ValueError("the table already has designed packs (add_packs called twice)")
    D = pattern_array(patterns)
    ids, standard = pack_indexes(packs)
    width = max(2, len(str(max(len(D) - 1, 0))))
    rows = []
    new_id = {}
    for size_set in _five_size_sets(packs, ids, standard):
        for d, pattern in enumerate(D):
            pid = f"{ids[standard[size_set]]}{DESIGNED_SEPARATOR}{d:0{width}d}"
            new_id[(size_set, d)] = pid
            rows += [(pid, size_set, b, int(a)) for b, a in enumerate(pattern, start=1)]
    new = pd.DataFrame(rows, columns=list(COLUMNS))
    df = pd.concat([packs, new], ignore_index=True).astype(packs.dtypes.to_dict())
    ids2, standard2 = pack_indexes(df)
    if standard2 != standard:                     # the standard packs must not change after adding
        raise RuntimeError("add_packs: the standard pack indexes changed")
    position = {p: i for i, p in enumerate(ids2)}
    pack_map = {(size_set, STANDARD): i for size_set, i in standard.items()}
    pack_map |= {k: position[pid] for k, pid in new_id.items()}
    return df, pack_map


def _assignment_dict(assignment) -> dict[str, int]:
    if isinstance(assignment, pd.Series):
        assignment = assignment.to_dict()
    return {str(m): int(d) for m, d in dict(assignment or {}).items()}


def _as_map(pack_map: Mapping) -> dict[tuple, int]:
    return {(str(size_set), int(d)): int(i) for (size_set, d), i in pack_map.items()}


class PackChoice:
    """The engine's `pack_choice(view, o) -> [M]` hook (module note).

    assignment  store_id → pattern index (a row of `patterns`; a pd.Series or a dict)
    pack_map    the map of `add_packs`
    patterns    [K, 5] (for the identity and checks; the content is in the world copy)
    options     the option_ids the patterns apply to (the game options)"""

    def __init__(self, assignment, pack_map: Mapping, *, patterns, options):
        self.assignment = _assignment_dict(assignment)
        self.pack_map = _as_map(pack_map)
        self.patterns = pattern_array(patterns)
        self.options = frozenset(str(o) for o in np.asarray(list(options), dtype=object))
        K = len(self.patterns)
        bad = {m: d for m, d in self.assignment.items() if not 0 <= d < K}
        if bad:
            raise ValueError(f"pattern index outside [0, {K}) in the assignment: {dict(list(bad.items())[:5])}")
        sets = {size_set for size_set, d in self.pack_map if d != STANDARD}
        missing = [(size_set, d) for size_set in sets for d in range(K) if (size_set, d) not in self.pack_map]
        if missing:
            raise ValueError(f"pattern packs missing from the map: {missing[:5]}")

    def __call__(self, view, o: int) -> np.ndarray:
        w = view.world
        size_set = str(w.options.at[o, "size_set"])
        std = self.pack_map[(size_set, STANDARD)]
        M = len(w.stores)
        if (str(w.options.at[o, "option_id"]) not in self.options or not self.assignment
                or (size_set, 0) not in self.pack_map):
            return np.full(M, std, dtype=np.int64)
        d = w.stores["store_id"].astype(str).map(self.assignment).fillna(STANDARD).to_numpy(dtype=np.int64)
        return np.array([std if x == STANDARD else self.pack_map[(size_set, int(x))] for x in d], dtype=np.int64)

    def parameters(self) -> dict:
        return {"patterns": self.patterns.tolist(),
                "assignment": [[m, self.assignment[m]] for m in ordering.sort_values(self.assignment, "store_id")],
                "map": sorted(([size_set, d, i] for (size_set, d), i in self.pack_map.items()),
                              key=lambda r: (ordering.key("size_set", r[0]), r[1], r[2])),
                "option_ids": ordering.sort_values(self.options, "option_id")}


class ShippedInitialAllocation:
    """The engine's `initial_allocation(view, o) -> [M]` hook: Lumoda's shipped packs in a game
    option, `base` in the others (module note).

    ns        (option_id, store_id) → packs (≥ 0); the rows of options outside the game are ignored
    base      Lumoda's initial allocation rule (from the simulation; this module does not import v4)
    options   the option_ids ns applies to"""

    def __init__(self, ns: Mapping, base, options):
        self.base = base
        self.options = frozenset(str(o) for o in np.asarray(list(options), dtype=object))
        table: dict[str, dict[str, int]] = {}
        for (o, m), n in ns.items():
            n = int(n)
            if n < 0:
                raise ValueError(f"ns cannot be negative: {(o, m)} → {n}")
            if str(o) in self.options and n > 0:
                table.setdefault(str(o), {})[str(m)] = n
        self._ns = table

    def __call__(self, view, o: int) -> np.ndarray:
        w = view.world
        oid = str(w.options.at[o, "option_id"])
        if oid not in self.options:
            return self.base(view, o)
        d = self._ns.get(oid, {})
        return w.stores["store_id"].astype(str).map(d).fillna(0).to_numpy(dtype=np.int64)

    def parameters(self) -> dict:
        rows = [[o, m, self._ns[o][m]] for o in ordering.sort_values(self._ns, "option_id")
                for m in ordering.sort_values(self._ns[o], "store_id")]
        return {"ns_digest": _digest(rows), "row_count": len(rows), "total": int(sum(r[2] for r in rows)),
                "option_ids": ordering.sort_values(self.options, "option_id")}
