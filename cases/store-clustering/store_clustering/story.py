"""Story choice: the scene of article 1, from the data (the ladder of spec §6).

Rule: this is a decision module; it reads only tables that come from the published data and does not
touch the referee or the measurement modules (AST lock, `tests/test_leak.py`). **The hidden segment
comes into this module only as the `choose(..., hidden=)` argument, as a `Series`**; this module does
not read it itself. The measurement side gives the argument (`story_run`: reads it from `referee`, calls
`story`, writes `output/story.json`; `python -m store_clustering.story_run`). As the lock does not let a
decision module reach `referee`, the CLI is not in this module but in that measurement-side module.

**The scene.** Two pairs and a shared lesson:

Pair 1 (same group, selling differently). Two stores in the same **planning cell**: the same region
and the same sales volume grade (Lumoda's K3 cell, unmerged); both **metro** stores (the same city; the
location rule cannot tell them apart, spec §0/10) and one an Istanbul (Ali's) store; the sales mix
distance in the **upper quartile** (`>=` the 0.75 quantile of the distances of all the clustered
store pairs); **different ML clusters**.

Pair 2 (different group, selling alike). Two stores in **different regions**, one Istanbul (Ali's) and
one not (**Anatolian**, Veli's: not metro; the Ankara and Izmir stores do not count as "Anatolian
stores", because the location rule puts them in Istanbul's class); the mix distance in the **lower
quartile** (`<=` the 0.25 quantile); **the same ML cluster**.

Mix distance: the Euclidean distance of the S1 family (`features.standardise(X, "S1")`); the same space
the ML clustering is built in. The quantiles are over all the clustered store pairs.

**Lesson items.** (Not the "most separating" items enter the article but "separating" items; see
below.) The same 2–3 features are shown in both pairs: separating in pair 1, not separating in pair 2
(score = pair 1's difference − pair 2's difference, divided by the standard deviation across stores);
the share differs by at least `ITEM_DIFF_MIN` (three points), pair 2's difference is less than half of
pair 1's; at most one item from each attribute (subcategory, price segment, fit); without at least
`ITEM_MIN` items the scene is not valid. This ranking is a **plain z difference** (raw share difference ÷
the standard deviation across stores): the items are not the biggest contributors to the weighted mix
distance (`standardise`: equal variance per block and sub-block) but the features that best separate /
do not separate in the two pairs. What each feature measures is said by `reading` (beside each item in
`as_dict()` and the JSON).

**Scene order.** All the candidate scenes are ranked: first a **shared store** (a store in both pairs:
the same Istanbul store both parts from a neighbour and resembles an Anatolian store, "Ali's Anatolian
store"), then the contrast (pair 1's distance − pair 2's distance, larger is better), then the store
ids. A shared store is not required, it is a preference in the ranking.

**Referee.** If `hidden` is given, the first **verified** scene in the scene order is chosen: pair 1's
hidden segments differ, pair 2's are the same. The number of scenes skipped for failing the verification
is in `rejected`; if it is above zero the choice differs from the choice without the referee and the
article knows it. If no scene is verified: an error.

**Relaxing.** If the strict ladder finds no scene it relaxes step by step (`STEPS`, `LADDER`); each step
adds to the previous one and the relaxed record is written to `relaxed`: (1) the cell becomes the same K3
group (a cell of merged grades); (2) pair 1 need not be two metro stores; (3) pair 1 does not look for an
Istanbul store ("preferably Istanbul", relaxes early); (4) distance quantiles 0.70/0.30, (5) 0.60/0.40;
(6) pair 2's Anatolian store may be metro too; (7) 0.50/0.50; (8) pair 2's "one Istanbul, one Anatolian"
condition goes. That last condition is the cast's consistency (the Istanbul store is Ali's, the
Anatolian Veli's) and relaxes **last**; pair 1's Istanbul condition is a separate flag (`istanbul1` /
`istanbul2`). The ML conditions (pair 1 different, pair 2 the same) and pair 2's different-region
condition never relax. If no step has a scene: an error.

**Alternative scene.** A second scene found by the same ladder excluding the first scene's stores
(`alternative`); otherwise `None`.

**Forcing.** `force=((a, b), (c, d))` makes the given pairs the scene directly (only clustered, known,
distinct stores); the strict ladder's conditions that do not hold are written to `relaxed` ("forced" is
the first record).

**Order.** Stores sort by canonical `store_id`, features at an equal score by the feature key
(`ordering`), the scene key compares store ids by their canonical keys: the Turkish order.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from retail_analytics import order

from store_clustering import features, ordering

FAMILY = "S1"
ITEM_DIFF_MIN = 0.03         # the least share difference of pair 1 in a lesson item (three points)
ITEM_COUNT = 3
ITEM_MIN = 2
UPPER, LOWER = 0.75, 0.25    # the strict quantiles


@dataclass(frozen=True)
class Rung:
    """A rung of the ladder: the conditions sought and the record of what relaxed up to it."""
    cell: str           # "region_grade" (the same region and K2 grade) | "k3" (the same K3 group)
    metro: bool         # pair 1: both stores metro
    istanbul1: bool     # pair 1: one an Istanbul (Ali's) store ("preferably", relaxes early)
    istanbul2: bool     # pair 2: one Istanbul, one Anatolian (the cast's consistency; relaxes last)
    anatolia: bool      # pair 2: the non-Istanbul store is an Anatolian store (not metro)
    upper: float        # pair 1: distance >= this quantile
    lower: float        # pair 2: distance <= this quantile
    relaxed: tuple[str, ...]


# (field, new value, record text); the order is the relaxing order, each step adds to the previous one.
# Pair 1's Istanbul condition is "preferably" and early, pair 2's Istanbul–Anatolia condition is the cast's
# consistency (the Istanbul store is Ali's, the Anatolian Veli's) and goes last.
STEPS = (
    ("cell", "k3", "the same cell: the same K3 group (a cell of merged grades) instead of the same region and grade"),
    ("metro", False, "pair 1: the condition that both stores are metro went"),
    ("istanbul1", False, "pair 1: the Istanbul store condition went"),
    ("tails", (0.70, 0.30), "distance threshold: pair 1 the upper 30%, pair 2 the lower 30% (instead of quartiles)"),
    ("tails", (0.60, 0.40), "distance threshold: pair 1 the upper 40%, pair 2 the lower 40%"),
    ("anatolia", False, "pair 2: the non-Istanbul store may be metro too (Ankara, Izmir)"),
    ("tails", (0.50, 0.50), "distance threshold: pair 1 the upper half, pair 2 the lower half"),
    ("istanbul2", False, "pair 2: the Istanbul–Anatolia pair condition went (the cast's consistency breaks)"),
)


def _ladder() -> tuple[Rung, ...]:
    k = Rung("region_grade", True, True, True, True, UPPER, LOWER, ())
    out = [k]
    for name, value, text in STEPS:
        new = {"upper": value[0], "lower": value[1]} if name == "tails" else {name: value}
        k = replace(k, **new, relaxed=k.relaxed + (text,))
        out.append(k)
    return tuple(out)


LADDER = _ladder()


@dataclass(frozen=True)
class Story:
    """The chosen scene.

    pair1, pair2   (m_a, m_b) and (m_c, m_d); a shared store is first in both pairs
    items          [(feature, value_a, value_b)]: pair 1's lesson items
    items2         [(feature, value_c, value_d)]: the same features, pair 2
    distance       (pair 1's, pair 2's) mix distance
    thresholds     {"upper": pair 1's threshold, "lower": pair 2's threshold} (the quantiles used)
    tails          (upper quantile, lower quantile)
    relaxed        the record of relaxed conditions (empty: the strict ladder); in forcing "forced" + those not holding
    rejected       the number of scenes skipped for failing the hidden verification
    verification   None (no hidden given) or {"pair1_differ", "pair2_same", "segments"}
    alternative    the second scene (with exclusions) or None"""
    pair1: tuple[str, str]
    pair2: tuple[str, str]
    items: list
    items2: list
    distance: tuple[float, float]
    thresholds: dict
    tails: tuple[float, float]
    relaxed: list
    rejected: int = 0
    verification: dict | None = None
    alternative: "Story | None" = field(default=None)

    def as_dict(self) -> dict:
        """The JSON-writable form (`output/story.json`)."""
        return {
            "pair1": list(self.pair1), "pair2": list(self.pair2),
            "items": [{"feature": o, "reading": reading(o), "a": float(a), "b": float(b)}
                      for o, a, b in self.items],
            "items2": [{"feature": o, "reading": reading(o), "c": float(c), "d": float(d)}
                       for o, c, d in self.items2],
            "distance": [float(x) for x in self.distance],
            "thresholds": {k: float(v) for k, v in self.thresholds.items()},
            "tails": [float(x) for x in self.tails],
            "relaxed": list(self.relaxed), "rejected": int(self.rejected),
            "verification": self.verification,
            "alternative": None if self.alternative is None else self.alternative.as_dict(),
        }


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


class _World:
    """The clustered stores' distances, attributes and labels (sorted by id)."""

    def __init__(self, feature_table, scope, rule_labels, ml_label):
        for name in ("k2", "k3"):
            if name not in rule_labels:
                raise KeyError(f"rule_labels[{name!r}] needed")
        sc = scope.copy()
        sc["store_id"] = sc["store_id"].astype(str)
        sc = sc.set_index("store_id")
        ids = ordering.sort_values(sc.index[sc["clusterable"].astype(bool)], "store_id")
        missing = [m for m in ids if m not in feature_table.index.astype(str)]
        if missing:
            raise ValueError(f"a clustered store not in the feature table: {missing[:5]}")
        ml = ml_label.copy()
        ml.index = ml.index.astype(str)
        missing = [m for m in ids if m not in ml.index]
        if missing:
            raise ValueError(f"a clustered store without an ML label: {missing[:5]}")
        X = feature_table.copy()
        X.index = X.index.astype(str)
        self.X = X.loc[ids]
        self.ids = ids
        self.region = sc.loc[ids, "region"].astype(str)
        self.istanbul = sc.loc[ids, "istanbul"].astype(bool)
        self.metro = sc.loc[ids, "metro"].astype(bool)
        self.ml = ml.loc[ids]
        self.k2 = self._label(rule_labels["k2"], ids, "k2")
        self.k3 = self._label(rule_labels["k3"], ids, "k3")
        Z = features.standardise(self.X, FAMILY)
        A = Z.to_numpy(dtype="float64")
        self.D = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(-1))
        self.position = {m: i for i, m in enumerate(ids)}
        self.distances = self.D[np.triu_indices(len(ids), 1)]

    @staticmethod
    def _label(s, ids, name):
        s = s.copy()
        s.index = s.index.astype(str)
        missing = [m for m in ids if m not in s.index]
        if missing:
            raise ValueError(f"a clustered store without a {name} label: {missing[:5]}")
        return s.loc[ids]

    def d(self, a, b):
        return float(self.D[self.position[a], self.position[b]])

    def thresholds(self, rung):
        return (float(np.quantile(self.distances, rung.upper)),
                float(np.quantile(self.distances, rung.lower)))


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------


def _attribute(column: str) -> str:
    """The attribute of a `mix/<group>/<attribute>/<value>` column."""
    p = str(column).split(features.SEPARATOR)
    return p[2] if len(p) > 2 else p[0]


_ATTRIBUTE_TEXT = {"subcategory": "the {} subcategory", "price_segment": "the {} price segment",
                   "fit": "the {} fit"}
_GROUP_TEXT = {"Collection": "Collection", "Basic+NOS": "Basic and NOS"}


def reading(column: str) -> str:
    """What a feature column measures, in the form the article uses: `mix/Collection/subcategory/
    Sweatshirt` → "the share of Collection units in the Sweatshirt subcategory"."""
    p = str(column).split(features.SEPARATOR)
    if len(p) != 4 or p[0] != "mix" or p[2] not in _ATTRIBUTE_TEXT:
        return str(column)
    return f"the share of {_GROUP_TEXT.get(p[1], p[1])} units in " + _ATTRIBUTE_TEXT[p[2]].format(p[3])


def _items(w: _World, pair1, pair2, *, strict: bool):
    """Lesson items: (items, items2) or None if too few (`strict`: with the thresholds)."""
    a, b = pair1
    c, d = pair2
    X = w.X
    sd = X.std(axis=0, ddof=0)
    f1 = (X.loc[a] - X.loc[b]).abs()
    f2 = (X.loc[c] - X.loc[d]).abs()
    score = ((f1 - f2) / sd.where(sd > 1e-12)).dropna()
    eligible = score.index
    if strict:
        eligible = [s for s in score.index if f1[s] >= ITEM_DIFF_MIN and f2[s] < f1[s] / 2]
    ranked = sorted(eligible, key=lambda s: (-round(float(score[s]), 12), ordering.feature_key(s)))
    chosen, attributes = [], set()
    for s in ranked:
        if _attribute(s) in attributes:
            continue
        chosen.append(s)
        attributes.add(_attribute(s))
        if len(chosen) == ITEM_COUNT:
            break
    if strict and len(chosen) < ITEM_MIN:
        return None
    return ([(s, float(X.at[a, s]), float(X.at[b, s])) for s in chosen],
            [(s, float(X.at[c, s]), float(X.at[d, s])) for s in chosen])


# ---------------------------------------------------------------------------
# Candidates and ranking
# ---------------------------------------------------------------------------


def _pairs(w: _World, excluded):
    ids = [m for m in w.ids if m not in excluded]
    return [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]


def _pair1_candidates(w: _World, rung, upper, excluded):
    out = []
    for a, b in _pairs(w, excluded):
        if w.region[a] != w.region[b] or w.ml[a] == w.ml[b]:
            continue
        cell = (w.k2[a] == w.k2[b]) if rung.cell == "region_grade" else (w.k3[a] == w.k3[b])
        if not cell:
            continue
        if rung.metro and not (w.metro[a] and w.metro[b]):
            continue
        if rung.istanbul1 and not (w.istanbul[a] or w.istanbul[b]):
            continue
        if w.d(a, b) >= upper - 1e-12:
            out.append((a, b))
    return out


def _pair2_candidates(w: _World, rung, lower, excluded):
    out = []
    for a, b in _pairs(w, excluded):
        if w.region[a] == w.region[b] or w.ml[a] != w.ml[b]:
            continue
        if rung.istanbul2 and w.istanbul[a] == w.istanbul[b]:
            continue
        if rung.anatolia and (w.metro[a] and not w.istanbul[a] or w.metro[b] and not w.istanbul[b]):
            continue
        if w.d(a, b) <= lower + 1e-12:
            out.append((a, b))
    return out


def _order_pair(w: _World, pair, shared):
    """The shared store first; otherwise the Istanbul store first; then the id."""
    a, b = pair
    if shared in pair:
        return (shared, b if a == shared else a)
    if w.istanbul[b] and not w.istanbul[a]:
        return (b, a)
    return (a, b)


def _ids_key(pair) -> tuple:
    return tuple(order.key("store_id", m) for m in pair)


def _scenes(w: _World, rung, excluded):
    """All the rung's candidate scenes, in scene order: (pair1, pair2, upper, lower)."""
    upper, lower = w.thresholds(rung)
    p1 = _pair1_candidates(w, rung, upper, excluded)
    p2 = _pair2_candidates(w, rung, lower, excluded)
    scene = []
    for c1 in p1:
        for c2 in p2:
            shared = ordering.sort_values(set(c1) & set(c2), "store_id")
            if len(shared) > 1:                       # the same pair (or the same two stores): not a scene
                continue
            o = shared[0] if shared else None
            k1, k2 = _order_pair(w, c1, o), _order_pair(w, c2, o)
            key = (0 if o else 1, -(w.d(*k1) - w.d(*k2)), _ids_key(k1), _ids_key(k2))
            scene.append((key, k1, k2))
    scene.sort(key=lambda s: s[0])
    return [(k1, k2) for _, k1, k2 in scene], upper, lower


def _verify(hidden, c1, c2):
    seg = {m: str(hidden[m]) for m in (*c1, *c2)}
    return {"pair1_differ": seg[c1[0]] != seg[c1[1]], "pair2_same": seg[c2[0]] == seg[c2[1]],
            "segments": seg}


def _prepare_hidden(hidden, w: _World):
    if hidden is None:
        return None
    g = hidden.copy()
    g.index = g.index.astype(str)
    missing = [m for m in w.ids if m not in g.index]
    if missing:
        raise ValueError(f"a clustered store without a hidden segment: {missing[:5]}")
    return g


def _find(w: _World, hidden, excluded) -> Story | None:
    rejected = 0
    for rung in LADDER:
        scenes, upper, lower = _scenes(w, rung, excluded)
        for c1, c2 in scenes:
            it = _items(w, c1, c2, strict=True)
            if it is None:
                continue
            ver = None
            if hidden is not None:
                ver = _verify(hidden, c1, c2)
                if not (ver["pair1_differ"] and ver["pair2_same"]):
                    rejected += 1
                    continue
            return Story(pair1=c1, pair2=c2, items=it[0], items2=it[1],
                         distance=(w.d(*c1), w.d(*c2)), thresholds={"upper": upper, "lower": lower},
                         tails=(rung.upper, rung.lower), relaxed=list(rung.relaxed),
                         rejected=rejected, verification=ver)
    if rejected:
        raise ValueError(f"no story found: the referee did not verify {rejected} candidate scenes "
                         f"(pair 1's hidden segments different, pair 2's the same)")
    raise ValueError("no suitable story scene found: no step of the ladder has a scene")


# ---------------------------------------------------------------------------
# Forcing
# ---------------------------------------------------------------------------


def _forced(w: _World, force, hidden) -> Story:
    try:
        (a, b), (c, d) = force
    except (TypeError, ValueError) as e:
        raise ValueError("force: ((m_a, m_b), (m_c, m_d)) expected") from e
    c1, c2 = (str(a), str(b)), (str(c), str(d))
    for m in (*c1, *c2):
        if m not in w.position:
            raise ValueError(f"force: not among the clustered stores: {m!r}")
    if c1[0] == c1[1] or c2[0] == c2[1]:
        raise ValueError("force: a pair cannot be one store twice")
    k = LADDER[0]
    upper, lower = w.thresholds(k)
    (a, b), (c, d) = c1, c2
    record = ["forced"]
    if w.region[a] != w.region[b]:
        record.append("pair 1: the regions differ (should be the same region)")
    elif w.k2[a] != w.k2[b]:
        record.append("pair 1: the volume grades differ (should be the same)")
    if not (w.metro[a] and w.metro[b]):
        record.append("pair 1: not both stores metro")
    if not (w.istanbul[a] or w.istanbul[b]):
        record.append("pair 1: no Istanbul store")
    if w.ml[a] == w.ml[b]:
        record.append("pair 1: the ML clusters are the same (should differ)")
    if w.d(a, b) < upper - 1e-12:
        record.append("pair 1: the mix distance is not in the upper quartile")
    if w.region[c] == w.region[d]:
        record.append("pair 2: the same region (should be different regions)")
    if w.istanbul[c] == w.istanbul[d]:
        record.append("pair 2: not an Istanbul–Anatolia pair")
    elif any(w.metro[m] and not w.istanbul[m] for m in (c, d)):
        record.append("pair 2: the non-Istanbul store is metro (not an Anatolian store)")
    if w.ml[c] != w.ml[d]:
        record.append("pair 2: the ML clusters differ (should be the same)")
    if w.d(c, d) > lower + 1e-12:
        record.append("pair 2: the mix distance is not in the lower quartile")
    shared = ordering.sort_values(set(c1) & set(c2), "store_id")
    o = shared[0] if len(shared) == 1 else None
    c1, c2 = _order_pair(w, c1, o) if o else c1, _order_pair(w, c2, o) if o else c2
    it = _items(w, c1, c2, strict=False)
    ver = None if hidden is None else _verify(hidden, c1, c2)
    return Story(pair1=c1, pair2=c2, items=it[0], items2=it[1], distance=(w.d(*c1), w.d(*c2)),
                 thresholds={"upper": upper, "lower": lower}, tails=(k.upper, k.lower), relaxed=record, rejected=0,
                 verification=ver)


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------


def choose(feature_table: pd.DataFrame, scope: pd.DataFrame, rule_labels: Mapping[str, pd.Series],
           ml_label: pd.Series, hidden: pd.Series | None = None, force=None) -> Story:
    """Chooses the scene (module note).

    feature_table   store × raw S1 features (the `mix/<group>/<attribute>/<value>` shares)
    scope           `source.scope`: `store_id, region, istanbul, metro, clusterable`
    rule_labels     {"k2": volume grade, "k3": region×grade} (indexed by store_id)
    ml_label        store → ML cluster (the recommended clustering)
    hidden          store → hidden segment (optional; verification only)
    force           ((m_a, m_b), (m_c, m_d)): the given pairs become the scene"""
    w = _World(feature_table, scope, rule_labels, ml_label)
    g = _prepare_hidden(hidden, w)
    if force is not None:
        return _forced(w, force, g)
    first = _find(w, g, frozenset())
    try:
        alt = _find(w, g, frozenset({*first.pair1, *first.pair2}))
    except ValueError:
        alt = None
    return Story(**{**first.__dict__, "alternative": alt})
