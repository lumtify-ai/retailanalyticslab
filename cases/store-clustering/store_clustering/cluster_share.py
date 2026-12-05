"""Cluster share: Initial Allocation's lookalike index (`cases/initial-allocation/initial_allocation/
lookalike.py`) computed at **cluster** level instead of store level (spec §4.4). The share dictionary
that goes to Initial Allocation's cluster arms comes from here (`ClusterIndex.shares`; the
`early_demand` of `initial_allocation.policy.OracleArm`).

Rule: this is a decision module; it does not import `perakende_veri`, the hidden truth or the
measurement modules (`referee`, `metrics`, `game`) (AST lock, `tests/test_leak.py`). It does not import
the `initial_allocation` package either (the dependency between the cases is one-way: Initial
Allocation's non-run `game.py` calls this module). So its input is a DataFrame:

**Learning table** (`table`): the rows of Initial Allocation's `learning.learning_table` (the
censoring-corrected first-6-week demand of every (physical store, option) pair of the past seasons),
with these columns:

    option        the past option's id (the `option_id` string in Initial Allocation); in `shares`
                  compared with the option decided on (the same one: a leak, an error)
    store_id      the store id (the world's id of the `store` index of the Initial Allocation table)
    in_stock_days the number of days in the window with at least one size in stock (> 0 is an
                  observation)
    demand        early demand corrected for censoring (NaN = no observation)
    season_code   "SS23", "AW23", … (the season filter looks at the prefix)
    category, subcategory, price_segment, fit     the hierarchy's columns (`COLUMNS`)

The other columns (`sales`, `initial_buy`, …) are not read. The table must be built from the seasons
closed on the decision day (Initial Allocation's `learning.learning_table` guarantees it); this module
sees no dates.

**Relative rate** (the same as the lookalike's). For each past option `o'` the store's relative rate

    g(m, o') = demand(m, o') / mean_{m' observed} demand(m', o')

The mean is over ALL the stores with an observation in that option (a store without a cluster, e.g.
one closed later, enters the normalisation, not the cluster's rate). An option that never sold in its
observed stores carries no information and is not learnt.

**The cluster's relative rate.** `G(c, o') = mean_{m ∈ c, observed} g(m, o')` (undefined if the cluster
has no observed member in that option). Pooling in the cluster reduces the store noise; fine levels with
few observations at store level (subcategory × price segment × fit) may become usable at cluster level
(a hypothesis; measured in Initial Allocation).

**Level** (`HIERARCHY`, from the most specific to the most general; the last level `()` is the whole past
Collection). For a new option the level is the first one with at least `min_count` past options matching
the new option on every column of that level; if none has, the last level (the lookalike's rule). The
cluster's index is the mean of `G` over the chosen level's options; a cluster without an observation at
that level takes the next level's value, a cluster without an observation at any level is 1 (the average
cluster). The hierarchy may be given with its finest levels skipped (`HIERARCHY[i:]`; the calibration's
grid); its last level is always `()`.

**Scale** (`scale`). The store's overall relative rate `r(m)` = the mean of `g(m, o')` over all the past
options (of the season kind) (the lookalike's index at its last level: the ratio of the store's past
Collection demand to the average store's); the scale `r(m) ÷ mean_{m' ∈ c(m), observed} r(m')`. A store
without a history (a new one) takes its cluster's **median** scale (spec §0/12); if its cluster has no
observed store, 1. "History" is after the season filter: a store that sold only in the other season kind
takes the median too (`median_scaled`).

**Share** (`ClusterIndex.shares`): `share(o, m) = index(c(m), o) × scale(m)`; each candidate store is a key
of the dictionary (`(option_id, store_id)`). A candidate without a cluster or a scale is an error: Initial
Allocation's `OracleArm` silently gives 0 to a candidate not in the dictionary (spec §0/12).

**Season kind.** `season_kind="SS"` (default; Initial Allocation Ruling R9) narrows the table to the SS
seasons; `None` does not filter.

**Identity.** `ClusterIndex.identity` is a content digest of what was learnt (SHA-256; independent of the
row order, of the label Series' order and of object identity). `freeze()` gives a copy that computes the
digest once and keeps it.

**Order.** The past options stand in canonical option-id order and the stores in canonical store-id order
(`retail_analytics.order`, the Turkish `sorted` of the ids; options are looked up by position, not by a
sorted search), so the cluster's rate sums over its stores and the index over its options in the Turkish
order; the clusters stand in canonical label order.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from store_clustering import ordering

# the same form and value as Initial Allocation's `lookalike.HIERARCHY` (an Initial Allocation test checks it)
HIERARCHY = (("subcategory", "price_segment", "fit"), ("subcategory", "price_segment"),
             ("subcategory",), ("category",), ())
COLUMNS = tuple(dict.fromkeys(c for level in HIERARCHY for c in level))
SEASON_KINDS = ("SS", "AW")
REQUIRED = ("option", "store_id", "in_stock_days", "demand", "season_code") + COLUMNS


def _read_only(a: np.ndarray, dtype) -> np.ndarray:
    a = np.array(a, dtype=dtype, copy=True)
    a.flags.writeable = False
    return a


def _hierarchy(h) -> tuple[tuple[str, ...], ...]:
    h = tuple(tuple(str(c) for c in level) for level in h)
    if not h or h[-1] != ():
        raise ValueError(f"the hierarchy's last level must be the general one (()): {h}")
    unknown = sorted({c for level in h for c in level} - set(COLUMNS))
    if unknown:
        raise ValueError(f"an unknown column in the hierarchy: {unknown}")
    return h


def _store_items(pairs) -> list[tuple[str, str]]:
    """(store_id, cluster) pairs in canonical store-id order."""
    return sorted(pairs, key=lambda p: ordering.key("store_id", p[0]))


def _label(label: pd.Series | Mapping) -> dict[str, str]:
    e = pd.Series(label)
    if e.isna().any():
        raise ValueError("an empty value in the label")
    ids = e.index.astype(str)
    if ids.duplicated().any():
        raise ValueError("a duplicated store id in the label")
    return dict(_store_items((m, str(v)) for m, v in zip(ids, e.to_numpy())))


def _observations(table: pd.DataFrame, season_kind: str | None) -> pd.DataFrame:
    """The observation rows (`in_stock_days > 0`, demand defined; the season filter), in (option,
    store_id) order."""
    missing = [c for c in REQUIRED if c not in table.columns]
    if missing:
        raise KeyError(f"a column missing in the learning table: {missing}")
    if season_kind is not None and season_kind not in SEASON_KINDS:
        raise ValueError(f"the season kind must be one of {SEASON_KINDS}: {season_kind!r}")
    t = table[(table["in_stock_days"] > 0).to_numpy() & table["demand"].notna().to_numpy()]
    if season_kind is not None:
        t = t[t["season_code"].astype(str).str.startswith(season_kind).to_numpy()]
    t = t.assign(option=t["option"].astype(str), store_id=t["store_id"].astype(str))
    t = ordering.sort_frame(t, [("option", "option_id"), ("store_id", "store_id")]).reset_index(drop=True)
    if t.duplicated(["option", "store_id"]).any():
        raise ValueError("learning table: several observation rows for the same (option, store)")
    return t


def _relative(t: pd.DataFrame):
    """(option [K], store [Ms], relative [K, Ms]); an option that never sold drops. The mean over a row
    in store order (the summation order from the content)."""
    options = np.array(ordering.sort_values(t["option"].unique(), "option_id"), dtype=object)
    stores = np.array(ordering.sort_values(t["store_id"].unique(), "store_id"), dtype=object)
    demand = np.full((len(options), len(stores)), np.nan)
    row = pd.Index(options).get_indexer(t["option"].to_numpy())
    col = pd.Index(stores).get_indexer(t["store_id"].to_numpy())
    demand[row, col] = t["demand"].to_numpy(dtype=np.float64)
    n = (~np.isnan(demand)).sum(axis=1)
    mean = np.nansum(demand, axis=1) / np.maximum(n, 1) if len(options) else np.zeros(0)
    keep = mean > 0
    return options[keep], stores, demand[keep] / mean[keep][:, None]


def _mean(a: np.ndarray, axis: int) -> np.ndarray:
    """A NaN-free mean; NaN where there is no value (without a warning)."""
    n = (~np.isnan(a)).sum(axis=axis)
    s = np.nansum(a, axis=axis)
    return np.divide(s, n, out=np.full(s.shape, np.nan), where=n > 0)


@dataclass(frozen=True, eq=False)
class ClusterIndex:
    """The cluster-level lookalike knowledge learnt (read-only). K past options, C clusters.

    min_count   the level threshold (at least this many lookalike past options)
    hierarchy   the levels used (from the most specific to the most general; the last level `()`)
    option      [K] past option id (canonical order)
    attributes  column (`COLUMNS`) -> [K] str
    clusters    [C] cluster name (str, canonical label order)
    relative    [K, C] the cluster's relative rate; NaN = the cluster has no observed member in that option
    label       store id -> cluster name (the statically assigned new stores included)

    `eq=False`: equality by object identity; content equality through `identity`."""

    min_count: int
    hierarchy: tuple
    option: np.ndarray
    attributes: Mapping[str, np.ndarray]
    clusters: tuple
    relative: np.ndarray
    label: Mapping[str, str]
    _identity: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "min_count", int(self.min_count))
        object.__setattr__(self, "hierarchy", _hierarchy(self.hierarchy))
        object.__setattr__(self, "option", _read_only(np.asarray(self.option).astype(str), str))
        object.__setattr__(self, "attributes", {c: _read_only(np.asarray(self.attributes[c]).astype(str), str)
                                                for c in COLUMNS})
        object.__setattr__(self, "clusters", tuple(str(c) for c in self.clusters))
        object.__setattr__(self, "relative", _read_only(self.relative, np.float64))
        object.__setattr__(self, "label", dict(_store_items((str(m), str(c)) for m, c in self.label.items())))
        K = len(self.option)
        if self.relative.shape != (K, len(self.clusters)):
            raise ValueError("ClusterIndex: inconsistent array shapes")
        if any(len(v) != K for v in self.attributes.values()):
            raise ValueError("ClusterIndex: an attribute's length is not K")
        if not set(self.label.values()) <= set(self.clusters):
            raise ValueError("ClusterIndex: a cluster in the label is not in the cluster list")

    # --- identity ------------------------------------------------------------

    def _digest(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"min_count": self.min_count, "hierarchy": self.hierarchy, "size": list(self.relative.shape),
                             "option": self.option.tolist(), "clusters": list(self.clusters),
                             "label": list(self.label.items()),
                             "attributes": {c: self.attributes[c].tolist() for c in COLUMNS}},
                            ensure_ascii=False).encode("utf-8"))
        a = np.where(np.isnan(self.relative), np.nan, self.relative)          # a single NaN form
        h.update(b"\0relative\0" + np.ascontiguousarray(a, dtype="<f8").tobytes())
        return h.hexdigest()

    @property
    def identity(self) -> str:
        """Content digest (SHA-256 hex): the kept one if frozen, computed otherwise."""
        return self._identity if self._identity is not None else self._digest()

    def freeze(self) -> "ClusterIndex":
        """A copy that computes the identity once and keeps it (itself if already frozen)."""
        if self._identity is not None:
            return self
        e = ClusterIndex(min_count=self.min_count, hierarchy=self.hierarchy, option=self.option,
                         attributes=self.attributes, clusters=self.clusters, relative=self.relative,
                         label=self.label)
        object.__setattr__(e, "_identity", e._digest())
        return e

    # --- query ---------------------------------------------------------------

    def _matches(self, row: Mapping) -> list[np.ndarray]:
        out = []
        for level in self.hierarchy:
            e = np.ones(len(self.option), dtype=bool)
            for c in level:
                e &= self.attributes[c] == str(row[c])
            out.append(e)
        return out

    def _level(self, matches: list[np.ndarray]) -> int:
        return next((i for i, e in enumerate(matches) if e.sum() >= self.min_count), len(self.hierarchy) - 1)

    def cluster_index(self, row: Mapping) -> tuple[np.ndarray, int]:
        """`(index [C], level)` for a new option (module note); the level is a `hierarchy` index."""
        matches = self._matches(row)
        chosen = self._level(matches)
        index = np.full(len(self.clusters), np.nan)
        for e in matches[chosen:]:
            rest = np.isnan(index)
            if not rest.any():
                break
            index[rest] = _mean(self.relative[e][:, rest], axis=0)
        return np.where(np.isnan(index), 1.0, index), chosen

    def _rows(self, options: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in ("option_id",) + COLUMNS if c not in options.columns]
        if missing:
            raise ValueError(f"an attribute missing in the new option table: {missing}")
        o = options.assign(option_id=options["option_id"].astype(str))
        if o["option_id"].duplicated().any():
            raise ValueError("a duplicated option_id in the new option table")
        leak = ordering.sort_values(set(o["option_id"]) & set(self.option.tolist()), "option_id")
        if leak:
            raise ValueError(f"an option decided on is in the learning table (post-decision information): {leak[:5]}")
        return o.set_index("option_id")

    def levels(self, options: pd.DataFrame) -> dict[str, int]:
        """option_id -> the chosen level (a `hierarchy` index)."""
        o = self._rows(options)
        return {oid: self._level(self._matches(r)) for oid, r in o.iterrows()}

    def shares(self, options: pd.DataFrame, candidates: Mapping[str, Sequence[str]],
               scale: Mapping[str, float]) -> dict[tuple[str, str], float]:
        """`(option_id, store_id) -> share` (module note), for each pair of `candidates`.

        options     the new options: `option_id` + `COLUMNS` (Initial Allocation's
                    `learning.option_attributes` + `option_id`)
        candidates  option_id -> candidate store ids (each must be in `label`)
        scale       store_id -> scale (`scale(...)`; for each candidate)"""
        o = self._rows(options)
        position = {c: i for i, c in enumerate(self.clusters)}
        out: dict[tuple[str, str], float] = {}
        for oid, stores in candidates.items():
            oid = str(oid)
            if oid not in o.index:
                raise KeyError(f"an option given candidates is not in the new option table: {oid}")
            index, _ = self.cluster_index(o.loc[oid])
            for m in stores:
                m = str(m)
                if m not in self.label:
                    raise ValueError(f"{oid}: candidate {m} has no cluster (the cluster share must cover every candidate)")
                if m not in scale:
                    raise ValueError(f"{oid}: candidate {m} has no scale")
                v = float(index[position[self.label[m]]] * float(scale[m]))
                if not np.isfinite(v) or v < 0:
                    raise ValueError(f"({oid}, {m}): the share must be finite and not negative: {v}")
                out[(oid, m)] = v
        return out


def learn(table: pd.DataFrame, label: pd.Series | Mapping, min_count: int, hierarchy=HIERARCHY, *,
          season_kind: str | None = "SS") -> ClusterIndex:
    """`ClusterIndex` from the learning table (the columns in the module note) and the store → cluster label.

    `label` carries every store the cluster share will cover (new stores with their static assignment);
    a store without a label enters only the option mean (the relative rate's denominator)."""
    if int(min_count) < 1:
        raise ValueError(f"min_count must be >= 1: {min_count}")
    h = _hierarchy(hierarchy)
    lb = _label(label)
    t = _observations(table, season_kind)
    options, stores, g = _relative(t)
    clusters = tuple(ordering.label_sort(set(lb.values())))
    G = np.full((len(options), len(clusters)), np.nan)
    member = np.array([lb.get(m) for m in stores], dtype=object)
    for j, c in enumerate(clusters):
        col = member == c
        if col.any() and len(options):
            G[:, j] = _mean(g[:, col], axis=1)
    first = t.drop_duplicates("option").set_index("option").reindex(options)
    return ClusterIndex(min_count=int(min_count), hierarchy=h, option=options,
                        attributes={c: first[c].astype(str).to_numpy() for c in COLUMNS}, clusters=clusters,
                        relative=G, label=lb)


def _scale(table: pd.DataFrame, label, season_kind: str | None) -> tuple[dict[str, float], list[str]]:
    """(store_id -> scale, the stores taking their cluster's median scale); module note."""
    lb = _label(label)
    t = _observations(table, season_kind)
    _, stores, g = _relative(t)
    r = dict(zip(stores.tolist(), _mean(g, axis=0))) if len(stores) else {}
    r = {m: v for m, v in r.items() if m in lb and np.isfinite(v)}
    out: dict[str, float] = {}
    for c in ordering.label_sort(set(lb.values())):
        members = [m for m, k in lb.items() if k == c]
        observed = [m for m in members if m in r]
        mean = float(np.mean([r[m] for m in observed])) if observed else 0.0
        ratio = {m: r[m] / mean for m in observed} if mean > 0 else {m: 1.0 for m in observed}
        median = float(np.median(list(ratio.values()))) if ratio else 1.0
        for m in members:
            out[m] = float(ratio.get(m, median))
    return dict(_store_items(out.items())), ordering.sort_values((m for m in lb if m not in r), "store_id")


def scale(table: pd.DataFrame, label: pd.Series | Mapping, *, season_kind: str | None = "SS") -> dict[str, float]:
    """store_id -> scale (module note), for each store of `label`: in an observed store its overall relative
    rate's ratio to the mean of its cluster's observed members, in an unobserved (new) store its cluster's
    median scale, 1 if its cluster has no observed store."""
    return _scale(table, label, season_kind)[0]


def median_scaled(table: pd.DataFrame, label: pd.Series | Mapping, *, season_kind: str | None = "SS") -> list[str]:
    """The stores whose scale comes from their cluster's median (canonical order): those without an
    observation after the season filter (a new store; a store with history only in the other season kind
    too)."""
    return _scale(table, label, season_kind)[1]
