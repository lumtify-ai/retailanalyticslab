"""Lookalike index (rule-based): a new option's store share, from the relative rate of sale of
the past options that look like it in that store.

Rule: this module does not touch the hidden truth (`perakende_veri`), the engine
(`initial_allocation.engine`) or the referee; its input is `learning.learning_table`.

**Likeness** through the public attribute hierarchy (`HIERARCHY`, from the most specific to
the most general; the last level `()` is the store's whole past Collection). For a new option
the level is the first one with at least `min_count` past options matching the new option on
every column of that level; if none has, the last level.

**Relative rate of sale.** For each past option `o'` the store's relative rate is

    relative(m, o') = demand(m, o') / mean_{m' ∈ candidates(o')} demand(m', o')

`candidates(o')` = the stores with an observation in that option (`in_stock_days > 0`; demand
corrected for censoring). Options with different scales and candidate sets thus meet in the
same unit. An option that never sold in its observed stores (mean 0) carries no information
and is not learnt.

**Index.** A store's index is the mean of its relative rate over the lookalike options of the
chosen level. A candidate store without an observation at that level takes the value of the
next (more general) level; a candidate store without an observation at any level (e.g. one
opened later) is the average store (index 1). A store that is not a candidate gets 0.

**Absolute forecast** (for the coverage cap): the mean early demand over the lookalike options
that give the store its index × (the new option's initial buy ÷ the mean initial buy of the
same options). A candidate store without history takes the mean of the observed candidates;
if no candidate has history, NaN (no forecast: the cap cannot bind). 0 for a store that is not
a candidate.

**Season kind.** `learn(..., season_kind="SS")` narrows the learning table to the SS seasons
(spec §3.3: SS options learn from the SS23 + SS24 Collection). The learning table also carries
the AW seasons (LightGBM uses them as a feature); the lookalike arm chooses the season kind
explicitly.

**Identity.** `LookalikeIndex.identity` is a content digest of what was learnt (SHA-256;
independent of the row order and of object identity); it enters the run cache key through the
policy identity. `freeze()` gives a copy that computes the digest once and keeps it.

Ported from the Turkish `allocation/benzer.py`. The attribute values the identity digests are
the English labels, so an English identity differs from the Turkish one; nothing learnt here
depends on the order of labels (likeness is equality of labels; the axes are option and store
indexes), so every number equals the Turkish run's.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HIERARCHY = (("subcategory", "price_segment", "fit"), ("subcategory", "price_segment"),
             ("subcategory",), ("category",), ())
# the attribute columns the hierarchy uses (in the order they first appear)
COLUMNS = tuple(dict.fromkeys(c for level in HIERARCHY for c in level))
SEASON_KINDS = ("SS", "AW")


def _read_only(a: np.ndarray, dtype) -> np.ndarray:
    a = np.array(a, dtype=dtype, copy=True)
    a.flags.writeable = False
    return a


@dataclass(frozen=True, eq=False)
class LookalikeIndex:
    """What the lookalike rule learnt (read-only). K past options, M stores.

    min_count   the level threshold (at least this many lookalike past options)
    option      [K] past option index (increasing)
    attributes  column (`COLUMNS`) -> [K] str
    initial_buy [K] the past option's initial buy
    demand      [K, M] early demand corrected for censoring; NaN = no observation
    relative    [K, M] relative rate (demand ÷ the option's mean over observed stores); NaN = none

    `eq=False`: equality by object identity; content equality through `identity`."""

    min_count: int
    option: np.ndarray
    attributes: Mapping[str, np.ndarray]
    initial_buy: np.ndarray
    demand: np.ndarray
    relative: np.ndarray
    _identity: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        K = len(self.option)
        object.__setattr__(self, "min_count", int(self.min_count))
        object.__setattr__(self, "option", _read_only(self.option, np.int64))
        object.__setattr__(self, "attributes", {c: _read_only(np.asarray(self.attributes[c]).astype(str), str)
                                                for c in COLUMNS})
        object.__setattr__(self, "initial_buy", _read_only(self.initial_buy, np.float64))
        object.__setattr__(self, "demand", _read_only(self.demand, np.float64))
        object.__setattr__(self, "relative", _read_only(self.relative, np.float64))
        if self.demand.shape != self.relative.shape or self.demand.shape[0] != K or self.initial_buy.shape != (K,):
            raise ValueError("LookalikeIndex: inconsistent array shapes")
        if any(len(v) != K for v in self.attributes.values()):
            raise ValueError("LookalikeIndex: an attribute's length is not K")

    def __reduce__(self):
        return (_restore_index, (self.min_count, self.option, dict(self.attributes), self.initial_buy,
                                 self.demand, self.relative, self._identity))

    # --- identity ------------------------------------------------------------

    def _digest(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"min_count": self.min_count, "hierarchy": HIERARCHY, "size": list(self.demand.shape),
                             "attributes": {c: self.attributes[c].tolist() for c in COLUMNS}},
                            ensure_ascii=False).encode("utf-8"))
        for name, a, kind in (("option", self.option, "<i8"), ("initial_buy", self.initial_buy, "<f8"),
                              ("demand", self.demand, "<f8"), ("relative", self.relative, "<f8")):
            a = np.where(np.isnan(a), np.nan, a) if a.dtype.kind == "f" else a   # a single NaN form
            h.update(b"\0" + name.encode("ascii") + b"\0")
            h.update(np.ascontiguousarray(a, dtype=kind).tobytes())
        return h.hexdigest()

    @property
    def identity(self) -> str:
        """Content digest (SHA-256 hex): the kept one if frozen, computed otherwise."""
        return self._identity if self._identity is not None else self._digest()

    def freeze(self) -> "LookalikeIndex":
        """A copy that computes the identity once and keeps it (itself if already frozen)."""
        if self._identity is not None:
            return self
        e = LookalikeIndex(min_count=self.min_count, option=self.option, attributes=self.attributes,
                           initial_buy=self.initial_buy, demand=self.demand, relative=self.relative)
        object.__setattr__(e, "_identity", e._digest())
        return e

    # --- query ---------------------------------------------------------------

    def _compute_index(self, attributes: Mapping, candidates: np.ndarray):
        """(index [M], level, absolute [M], coefficient of variation [M]; NaN = undefined)."""
        candidates = np.asarray(candidates, dtype=bool)
        M = len(candidates)
        K, Mt = self.demand.shape
        if M < Mt:
            raise ValueError(f"candidates cover {M} stores; the index was learnt from {Mt} stores")
        G = np.full((K, M), np.nan)
        T = np.full((K, M), np.nan)
        G[:, :Mt], T[:, :Mt] = self.relative, self.demand

        match = []
        for level in HIERARCHY:
            e = np.ones(K, dtype=bool)
            for c in level:
                e &= self.attributes[c] == str(attributes[c])
            match.append(e)
        chosen = next((i for i, e in enumerate(match) if e.sum() >= self.min_count), len(HIERARCHY) - 1)

        initial_buy = float(attributes["initial_buy"])
        index, absolute = np.zeros(M), np.zeros(M)
        cv = np.full(M, np.nan)
        remaining = candidates.copy()
        for e in match[chosen:]:
            idx = np.flatnonzero(remaining)
            if idx.size == 0:
                break
            g = G[np.ix_(e, idx)]
            observed = ~np.isnan(g)
            n = observed.sum(axis=0)
            new = n > 0
            if not new.any():
                continue
            m, g, observed, n = idx[new], g[:, new], observed[:, new], n[new]
            mean = np.where(observed, g, 0.0).sum(axis=0) / n
            index[m] = mean
            t = np.where(observed, T[np.ix_(e, m)], 0.0).sum(axis=0) / n
            ib = (np.where(observed, self.initial_buy[e][:, None], 0.0)).sum(axis=0) / n
            absolute[m] = np.divide(t * initial_buy, ib, out=np.full(len(m), np.nan), where=ib > 0)
            two = (n >= 2) & (mean > 0)
            if two.any():
                deviation = np.where(observed, g - mean, 0.0)[:, two]
                std = np.sqrt((deviation ** 2).sum(axis=0) / (n[two] - 1))
                cv[m[two]] = std / mean[two]
            remaining[m] = False
        observed_any = candidates & ~remaining
        index[remaining] = 1.0
        absolute[remaining] = np.nanmean(absolute[observed_any]) \
            if observed_any.any() and np.isfinite(absolute[observed_any]).any() else np.nan
        return index, chosen, absolute, cv

    def index(self, attributes: Mapping, candidates: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
        """`(index [M], level, absolute forecast [M])` for a new option (module note).

        attributes  the new option's `COLUMNS` values and its `initial_buy` (e.g.
                    `learning.option_attributes(w, [o]).iloc[0]`)
        candidates  [M] bool; M may not be smaller than the number of stores learnt
        level       the `HIERARCHY` index (the chosen level; single stores may have fallen
                    to a more general level)"""
        index, level, absolute, _ = self._compute_index(attributes, candidates)
        return index, level, absolute


def _restore_index(min_count, option, attributes, initial_buy, demand, relative, identity) -> LookalikeIndex:
    """`LookalikeIndex` from a pickle: the content freezes again; the kept identity must match
    the content."""
    e = LookalikeIndex(min_count=min_count, option=option, attributes=attributes, initial_buy=initial_buy,
                       demand=demand, relative=relative)
    if identity is None:
        return e
    s = e.freeze()
    if s.identity != identity:
        raise ValueError("LookalikeIndex: the kept identity does not match the content")
    return s


def learn(table: pd.DataFrame, min_count: int, season_kind: str | None = None) -> LookalikeIndex:
    """A `LookalikeIndex` from the learning table (`learning.learning_table`).

    An observation = a row with `in_stock_days > 0` and a defined demand. With `season_kind`
    ("SS" / "AW") only that kind's seasons (the `season_code` prefix). The store axis runs to
    the table's largest store index; a query widens it to the length of the candidate array.

    Every floating-point sum (the option mean) is independent of the row order: the table is
    first put in (option, store) order, the mean is taken along a row of the `[K, M]` matrix in
    store order; so `identity` depends only on the content. An (option, store) pair may not
    carry more than one observation row (`ValueError`)."""
    if int(min_count) < 1:
        raise ValueError(f"min_count must be >= 1: {min_count}")
    if season_kind is not None and season_kind not in SEASON_KINDS:
        raise ValueError(f"season_kind must be one of {SEASON_KINDS}: {season_kind!r}")
    t = table[(table["in_stock_days"] > 0).to_numpy() & table["demand"].notna().to_numpy()]
    if season_kind is not None:
        t = t[t["season_code"].astype(str).str.startswith(season_kind).to_numpy()]
    # option and store are integer indexes: this order is the same in both editions
    t = t.sort_values(["option", "store"], kind="stable", ignore_index=True)
    if t.duplicated(["option", "store"]).any():
        raise ValueError("learn: more than one observation row for the same (option, store)")
    all_options = np.unique(t["option"].to_numpy().astype(np.int64))
    M = int(t["store"].max()) + 1 if len(t) else 0
    demand = np.full((len(all_options), M), np.nan)
    demand[np.searchsorted(all_options, t["option"].to_numpy()), t["store"].to_numpy()] = (
        t["demand"].to_numpy(dtype=np.float64))
    # every row has at least one observation (from the observed options); summed in store order
    mean = np.nansum(demand, axis=1) / (~np.isnan(demand)).sum(axis=1) if len(all_options) else np.zeros(0)
    keep = mean > 0                     # an option that never sold carries no information
    options, demand, mean = all_options[keep], demand[keep], mean[keep]
    relative = demand / mean[:, None]
    first = t.drop_duplicates("option").set_index("option").reindex(options)
    return LookalikeIndex(min_count=int(min_count), option=options,
                          attributes={c: first[c].astype(str).to_numpy() for c in COLUMNS},
                          initial_buy=first["initial_buy"].to_numpy(dtype=np.float64), demand=demand,
                          relative=relative)


def uncertainty(index: LookalikeIndex, attributes: Mapping, candidates: np.ndarray) -> float:
    """The mean, weighted by the absolute forecast, of the per-store coefficient of variation
    (std, ddof=1 ÷ mean) of the lookalike options' relative rates; a candidate measure (Task 7
    chooses).

    Each candidate store with the options of the level that gives its index; a store without
    two observations there does not enter the mean. NaN if defined in no store."""
    _, _, absolute, cv = index._compute_index(attributes, candidates)
    w = np.where(np.isfinite(cv) & np.isfinite(absolute), absolute, 0.0)
    if not (w > 0).any():
        return float("nan")
    return float((w * np.where(w > 0, cv, 0.0)).sum() / w.sum())
