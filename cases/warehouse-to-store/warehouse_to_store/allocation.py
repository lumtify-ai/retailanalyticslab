"""Constrained allocation: loose units first, then full cartons (spec §3.4–3.5, §0 decision 10).

The arm's cell request (`need.split_to_sizes`, [C]) is turned into a shipment with the
shadow ledger's stock. **A carton is never opened:** DC stock is either in a closed carton
or loose; goods in a carton go to a store only as a full carton.

  0. Mask: nothing goes to a cell outside `mask_c` (`engine_mask`: the cells whose
     request the engine would zero; a zeroed request would come back to the ledger as an
     "inflow").
  1. **Loose stage.** As far as the loose stock per SKU and the weekly loose picking cap
     (`cap`, units; ∞ = unlimited) allow, unit by unit, by priority.
  2. **Carton stage.** For the remaining need, per (store, option) a full carton if the
     pack rule (`pack_allowed`) passes and the option has a closed carton, by priority; the
     remaining need is re-evaluated after every carton. **Cartons never count against the
     cap, even a finite one** (Ruling R16; the cap limits weekly loose picking, the v2
     meaning); the only limit of the carton stage is the closed-carton stock. If the cell
     of one of the carton's content sizes is masked, no carton goes to that pair.

The ledger is drawn down inside `allocate` (`ledger.take_loose`, `ledger.take_cartons`).

**Unconstrained** (`UNCONSTRAINED`, cap ∞): all stock behaves as loose (a closed carton's
units go unit by unit too; the ledger opens as many cartons as needed by itself, for the
count only); the split is still made by `priority`. The v4 single-unit shipment.

**Priority** (the order in both stages; a (store, option) pair):

    cover         (shelf + in transit + shipped + extra) / max(forecast, 0.1), the
                  smallest pair first; extra is 1 loose, the carton units in the carton
                  stage (v2)
    need          the largest remaining need (sum over the pair's sizes) first
    equal         the fewest units shipped first, ties by cover
    proportional  loose: the largest remainder in proportion to the request within a SKU
                  (the same arithmetic as the engine's `orantili_kes`), cut to the cap by
                  the same rule over all cells if the cap is exceeded; cartons: D'Hondt
                  (the need at the start of the carton stage / (cartons shipped + 1), the
                  largest first), the counterpart of a proportional split with full cartons

Ties go to the smaller pair index (pairs in `source.build_cell_map` order: store, option
ascending). Inside the chosen pair a loose unit goes to the size with the smallest
`(shipped + 1) / request` (ties in size order): sizes fill in proportion to the request.
A pair's key changes only with its own shipments; the shared SKU / carton stock is checked
when the pair comes off the heap (a heap entry never goes stale).

`engine_mask(view)`: the cells whose replenishment request the engine does not zero
(`perakende_veri/v4/motor/dongu.py`, step 10), from public fields only.

This module does not import `perakende_veri`, `warehouse_to_store.engine` or the referee
(`tests/test_leak.py`); it reads only the world's public fields (`cell_*`, `sku_option`,
`options`, `products`, `packs`). Everything here is indexed by numbers (cells, pairs,
SKUs, options); no id or label is sorted.
"""

import heapq
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .ledger import carton_contents, size_skus

Priority = Literal["cover", "need", "equal", "proportional"]
PRIORITIES = ("cover", "need", "equal", "proportional")
FORECAST_FLOOR = 0.1       # the cover denominator: a pair with a forecast of 0 must not go to infinite cover (v2)


# ---------------------------------------------------------------------------
# Pack rule
# ---------------------------------------------------------------------------

_REQUIRED = {"none": (), "unconstrained": (), "A": ("alpha", "beta"), "B": ("gamma",),
             "C": ("alpha", "beta", "gamma")}


@dataclass(frozen=True)
class PackRule:
    """For the remaining need `n` (the pair's sizes) and the carton content `content`
    (carton units = Σ content; standard 7, accessories 6):

        A              Σn ≥ α × carton units and in every size (content − n) < β
        B              Σ min(content, n) / carton units ≥ γ
        C              A and B
        none           no carton ever goes (loose picking only, with the cap)
        unconstrained  no carton constraint: all stock as loose (cap ∞)
    """

    name: str
    alpha: float | None = None
    beta: int | None = None
    gamma: float | None = None

    def __post_init__(self):
        if self.name not in _REQUIRED:
            raise ValueError(f"unknown pack rule: {self.name!r}")
        missing = [a for a in _REQUIRED[self.name] if getattr(self, a) is None]
        if missing:
            raise ValueError(f"missing parameter for pack rule {self.name}: {missing}")


def _none() -> PackRule:
    return PackRule("none")


def _a(alpha: float = 0.6, beta: int = 2) -> PackRule:
    return PackRule("A", alpha=alpha, beta=beta)


def _b(gamma: float = 0.6) -> PackRule:
    return PackRule("B", gamma=gamma)


def _c(alpha: float = 0.6, beta: int = 2, gamma: float = 0.6) -> PackRule:
    return PackRule("C", alpha=alpha, beta=beta, gamma=gamma)


# Builders (the defaults are v2's: α = 0.6, β = 2, γ = 0.6); the calibration grid overrides them
PACK_RULES = {"none": _none, "A": _a, "B": _b, "C": _c}
UNCONSTRAINED = PackRule("unconstrained")


def _allowed(n: np.ndarray, contents: np.ndarray, rule: PackRule) -> np.ndarray:
    """bool[k]: `pack_allowed` row by row for `n`, `contents` [k, B]."""
    if rule.name in ("none", "unconstrained"):
        return np.zeros(len(n), dtype=bool)
    units = contents.sum(axis=1)
    out = np.ones(len(n), dtype=bool)
    if rule.name in ("A", "C"):
        out &= n.sum(axis=1) >= rule.alpha * units
        out &= (contents - n).max(axis=1, initial=-1) < rule.beta
    if rule.name in ("B", "C"):
        out &= np.minimum(contents, n).sum(axis=1) / np.maximum(units, 1) >= rule.gamma
    return out & (units > 0)


def pack_allowed(n_size: np.ndarray, contents: np.ndarray, rule: PackRule) -> bool:
    """Does the pack rule pass for the remaining need `n_size` [B] (`contents` [B] the
    carton's units per size, in the same order; carton units `contents.sum()`)."""
    n = np.asarray(n_size, dtype=np.int64).reshape(1, -1)
    ct = np.asarray(contents, dtype=np.int64).reshape(1, -1)
    if n.shape != ct.shape:
        raise ValueError(f"n_size has {n.shape[1]} sizes, contents {ct.shape[1]}")
    return bool(_allowed(n, ct, rule)[0])


# ---------------------------------------------------------------------------
# Indexes from the world
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Indexes:
    cell_sku: np.ndarray       # [C]
    cell_pair: np.ndarray      # [C] (build_cell_map order)
    cell_column: np.ndarray    # [C] the cell's size column within its option
    sku_option: np.ndarray     # [S]
    pair_option: np.ndarray    # [OC]
    pair_cell: np.ndarray      # [OC, B] the column's cell; −1 if none
    contents: np.ndarray       # [O, B] carton content (in size_skus columns)
    carton_units: np.ndarray   # [O]
    content_sku: np.ndarray    # [S]


def _build(w) -> _Indexes:
    """Cell / pair / SKU / carton indexes (on every call; public fields only)."""
    cs = np.asarray(w.cell_store, dtype=np.int64)
    co = np.asarray(w.cell_option, dtype=np.int64)
    ck = np.asarray(w.cell_sku, dtype=np.int64)
    so = np.asarray(w.sku_option, dtype=np.int64)
    O, S, C = len(w.options), len(so), len(ck)
    pairs, pair = np.unique(cs * O + co, return_inverse=True)
    pair = pair.reshape(-1).astype(np.int64)
    skus = size_skus(w)
    contents, carton_units = carton_contents(w)
    sku_column = np.full(S, -1, dtype=np.int64)
    has = skus >= 0
    sku_column[skus[has]] = np.nonzero(has)[1]
    column = sku_column[ck]
    pair_cell = np.full((len(pairs), skus.shape[1]), -1, dtype=np.int64)
    pair_cell[pair, column] = np.arange(C)
    if (pair_cell >= 0).sum() != C:
        raise ValueError("more than one cell for the same (store, SKU)")
    content_sku = np.zeros(S, dtype=np.int64)
    content_sku[skus[has]] = contents[has]
    return _Indexes(cell_sku=ck, cell_pair=pair, cell_column=column, sku_option=so,
                    pair_option=(pairs % O).astype(np.int64), pair_cell=pair_cell,
                    contents=contents, carton_units=carton_units, content_sku=content_sku)


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Dispatch:
    """The result of `allocate`.

    cell_units      int64[C] units shipped per cell (loose + cartons)
    loose_units     units picked in the loose stage (in the unconstrained case the whole
                    shipment)
    carton_count    full cartons shipped
    carton_units    units shipped in cartons
    cap_fill        loose units / ⌊cap⌋ (the loose stage picks at most ⌊cap⌋ units; 1.0
                    on a binding fractional cap). 0 if the cap is ∞ or ⌊cap⌋ = 0 (the loose
                    units are 0 too then). Carton units do not count.
    """

    cell_units: np.ndarray
    loose_units: int
    carton_count: int
    carton_units: int
    cap_fill: float


def _array(x, n: int, name: str, dtype) -> np.ndarray:
    a = np.asarray(x)
    if a.shape != (n,):
        raise ValueError(f"{name}: shape {a.shape}, expected ({n},)")
    return a.astype(dtype)


def _largest_remainder(request: np.ndarray, group: np.ndarray, capacity: np.ndarray) -> np.ndarray:
    """If the group's total request exceeds the capacity, cuts in proportion to the
    request: each element ⌊request × capacity / total⌋, the leftover units to the elements
    with the largest fraction (ties to the smaller index). The engine's `orantili_kes`
    arithmetic (v3)."""
    G = len(capacity)
    total = np.bincount(group, request, minlength=G).astype(np.int64)
    constrained = total > capacity
    if not constrained.any():
        return request.astype(np.int64)
    ratio = np.where(constrained, capacity / np.maximum(total, 1), 1.0)
    target = request * ratio[group]
    floor = np.where(constrained[group], np.floor(target + 1e-9), request).astype(np.int64)
    floor = np.minimum(floor, request)
    left = capacity - np.bincount(group, floor, minlength=G).astype(np.int64)
    fraction = np.where(constrained[group] & (request > floor), target - floor, -1.0)
    order = np.lexsort((np.arange(len(request)), -fraction, group))
    group_sorted = group[order]
    rank = np.arange(len(order)) - np.searchsorted(group_sorted, group_sorted, side="left")
    give = (fraction[order] > 0) & (rank < np.maximum(left, 0)[group_sorted])
    out = floor.copy()
    out[order[give]] += 1
    return out


def _loose_proportional(request, z: _Indexes, stock, cap_units) -> np.ndarray:
    x = _largest_remainder(request, z.cell_sku, stock)
    if cap_units is not None and x.sum() > cap_units:
        x = _largest_remainder(x, np.zeros(len(x), dtype=np.int64), np.array([cap_units]))
        assert x.sum() <= cap_units, "the proportional cut exceeded the cap"
    return x


def _loose_in_order(request, z: _Indexes, stock, cap_units, priority, on_hand_pair, f) -> np.ndarray:
    """The loose stage, unit by unit (heap; see the module docstring)."""
    C = len(request)
    out = np.zeros(C, dtype=np.int64)
    candidates = np.flatnonzero((request > 0) & (stock[z.cell_sku] > 0))
    if candidates.size == 0 or cap_units == 0:
        return out
    # The pair's requesting cells (in size order); the need total from all requesting cells
    requesting = np.flatnonzero(request > 0)
    requesting = requesting[np.lexsort((z.cell_column[requesting], z.cell_pair[requesting]))]
    pair_req = z.cell_pair[requesting]
    active = np.unique(z.cell_pair[candidates])
    start = np.searchsorted(pair_req, active, side="left")
    end = np.searchsorted(pair_req, active, side="right")
    R = np.bincount(z.cell_pair[requesting], request[requesting], minlength=len(f))

    request_l = request.tolist()
    sku_l = z.cell_sku.tolist()
    stock_l = stock.astype(np.int64).tolist()
    shipped_l = [0] * C
    requesting_l = requesting.tolist()
    E = {int(p): float(on_hand_pair[p]) for p in active}
    F = {int(p): float(f[p]) for p in active}
    G = dict.fromkeys(E, 0)
    Rd = {int(p): int(R[p]) for p in active}
    cells = {int(p): requesting_l[b:e] for p, b, e in zip(active.tolist(), start.tolist(), end.tolist())}

    if priority == "cover":
        def key(p):
            return ((E[p] + G[p] + 1) / F[p], p)
    elif priority == "need":
        def key(p):
            return (-Rd[p], p)
    else:  # equal
        def key(p):
            return (G[p], (E[p] + G[p] + 1) / F[p], p)

    limit = math.inf if cap_units is None else cap_units
    total = 0
    heap = [key(p) for p in E]
    heapq.heapify(heap)
    while heap and total < limit:
        p = heapq.heappop(heap)[-1]
        pc = cells[p]
        while True:
            chosen = -1
            for c in pc:
                if shipped_l[c] < request_l[c] and stock_l[sku_l[c]] > 0:
                    if chosen < 0 or (shipped_l[c] + 1) * request_l[chosen] < (shipped_l[chosen] + 1) * request_l[c]:
                        chosen = c
            if chosen < 0:
                break                                   # no size of the pair left to ship
            shipped_l[chosen] += 1
            stock_l[sku_l[chosen]] -= 1
            G[p] += 1
            Rd[p] -= 1
            total += 1
            if total >= limit:
                break
            k = key(p)
            if heap and k > heap[0]:
                heapq.heappush(heap, k)
                break
    out[:] = shipped_l
    return out


def _carton_stage(remaining, mask, z: _Indexes, closed, rule, priority, on_hand_pair, f,
                  shipped_pair) -> np.ndarray:
    """[OC] full cartons shipped per pair (see the module docstring)."""
    OC = len(z.pair_option)
    cartons = np.zeros(OC, dtype=np.int64)
    has = z.pair_cell >= 0
    cell = np.maximum(z.pair_cell, 0)
    ct = z.contents[z.pair_option]
    # Every content size of the carton has a cell, inside the mask
    complete = (~(ct > 0) | (has & mask[cell])).all(axis=1)
    n = np.where(has, remaining[cell], 0)
    candidates = np.flatnonzero(complete & (closed[z.pair_option] > 0) & (n.sum(axis=1) > 0))
    if candidates.size == 0:
        return cartons
    candidates = candidates[_allowed(n[candidates], ct[candidates], rule)]
    if candidates.size == 0:
        return cartons
    n_start = n.sum(axis=1)
    cu = z.carton_units[z.pair_option]
    G = shipped_pair.astype(float)

    def key(p):
        if priority == "cover":
            return ((on_hand_pair[p] + G[p] + cu[p]) / f[p], p)
        if priority == "need":
            return (-int(n[p].sum()), p)
        if priority == "equal":
            return (G[p], (on_hand_pair[p] + G[p] + cu[p]) / f[p], p)
        return (-n_start[p] / (cartons[p] + 1), p)        # proportional: D'Hondt

    heap = [key(int(p)) for p in candidates]
    heapq.heapify(heap)
    while heap:
        p = heapq.heappop(heap)[-1]
        o = z.pair_option[p]
        if closed[o] == 0:
            continue                                    # the option's cartons ran out
        closed[o] -= 1
        cartons[p] += 1
        G[p] += cu[p]
        n[p] = np.maximum(n[p] - ct[p], 0)
        if closed[o] > 0 and _allowed(n[p:p + 1], ct[p:p + 1], rule)[0]:
            heapq.heappush(heap, key(p))
    return cartons


def _open_cartons(ledger, z: _Indexes, sku_units: np.ndarray) -> None:
    """Unconstrained: for a SKU whose loose stock is not enough the option's cartons are
    opened in the ledger as far as needed (the content goes to loose); for the count only."""
    ct = z.content_sku
    short = np.maximum(sku_units - ledger.loose, 0)
    if (short[ct == 0] > 0).any():
        raise AssertionError("a shipment beyond loose stock on a SKU not in a carton")
    need = -(-short // np.maximum(ct, 1))
    cartons = np.zeros(len(z.carton_units), dtype=np.int64)
    np.maximum.at(cartons, z.sku_option, need)
    ledger.take_cartons(cartons)
    ledger.loose += cartons[z.sku_option] * ct   # in place (as take_cartons): the ledger's array stays the same


def allocate(
    request_c: np.ndarray,
    ledger,
    w,
    *,
    rule: PackRule,
    cap: float,
    priority: Priority,
    forecast_pair: np.ndarray,
    on_hand_c: np.ndarray,
    mask_c: np.ndarray,
) -> Dispatch:
    """Turns the cell request into a shipment with the shadow ledger's stock and draws the
    ledger down.

    request_c      [C] the arm's cell request (negative counts as 0)
    ledger         `ShadowLedger` (closed cartons and loose units; drawn down here)
    w              the world (public fields only)
    rule           `PackRule` (`PACK_RULES[...]()` or `UNCONSTRAINED`)
    cap            the weekly loose picking cap, units (∞ = none; must be ∞ when unconstrained)
    priority       "cover" | "need" | "equal" | "proportional"
    forecast_pair  [OC] the pair's forecast (`build_cell_map` order; the cover denominator)
    on_hand_c      [C] shelf + in transit (the cover numerator)
    mask_c         [C] bool; nothing goes outside it (`engine_mask`)
    """
    z = _build(w)                     # ~0.03 s in the FULL world: no cache needed
    C, OC, S = len(z.cell_sku), len(z.pair_option), len(z.sku_option)
    if priority not in PRIORITIES:
        raise ValueError(f"unknown priority: {priority!r}")
    cap = float(cap)
    if math.isnan(cap) or cap < 0:
        raise ValueError(f"the cap must be ≥ 0: {cap}")
    unconstrained = rule.name == "unconstrained"
    if unconstrained and math.isfinite(cap):
        raise ValueError("the cap must be ∞ in an unconstrained allocation")
    mask = _array(mask_c, C, "mask_c", bool)
    request = np.where(mask, np.maximum(_array(request_c, C, "request_c", np.int64), 0), 0)
    f = np.maximum(_array(forecast_pair, OC, "forecast_pair", float), FORECAST_FLOOR)
    on_hand_pair = np.bincount(z.cell_pair, _array(on_hand_c, C, "on_hand_c", float), minlength=OC)
    if np.isnan(f).any() or np.isnan(on_hand_pair).any():
        raise ValueError("NaN in the forecast or the stock on hand")

    # 1) Loose stage
    stock = ledger.loose + (ledger.closed_units() if unconstrained else 0)
    cap_units = int(math.floor(cap)) if math.isfinite(cap) else None
    if priority == "proportional":
        loose = _loose_proportional(request, z, stock, cap_units)
    else:
        loose = _loose_in_order(request, z, stock, cap_units, priority, on_hand_pair, f)
    loose_sku = np.bincount(z.cell_sku, loose, minlength=S).astype(np.int64)
    if unconstrained:
        _open_cartons(ledger, z, loose_sku)
    ledger.take_loose(loose_sku)

    # 2) Carton stage
    carton_cell = np.zeros(C, dtype=np.int64)
    cartons = np.zeros(OC, dtype=np.int64)
    if rule.name in ("A", "B", "C"):
        shipped_pair = np.bincount(z.cell_pair, loose, minlength=OC)
        cartons = _carton_stage(request - loose, mask, z, ledger.closed.copy(), rule, priority,
                                on_hand_pair, f, shipped_pair)
        has = (z.pair_cell >= 0) & (cartons > 0)[:, None]
        units = cartons[:, None] * z.contents[z.pair_option]
        np.add.at(carton_cell, z.pair_cell[has], units[has])
        ledger.take_cartons(np.bincount(z.pair_option, cartons, minlength=len(z.carton_units)).astype(np.int64))

    loose_units = int(loose.sum())
    return Dispatch(
        cell_units=loose + carton_cell,
        loose_units=loose_units,
        carton_count=int(cartons.sum()),
        carton_units=int(carton_cell.sum()),
        cap_fill=loose_units / cap_units if cap_units else 0.0,
    )


# ---------------------------------------------------------------------------
# The engine's zeroing mask
# ---------------------------------------------------------------------------


def engine_mask(view) -> np.ndarray:
    """bool[C]: the cells whose replenishment request the engine does not zero (v4
    `dongu.py` step 10): the option's initial allocation finished before today
    (`initial_allocation_day < day`), the option has not exited (`day < exit_day`), the
    cell is physical and not in the outlet transfer, the store is open today."""
    w = view.world
    d = int(view.day)
    co = np.asarray(w.cell_option)
    cs = np.asarray(w.cell_store)
    exit_day = w.options["exit_day"].to_numpy()
    return (
        (np.asarray(view.initial_allocation_day)[co] < d) & (d < exit_day[co])
        & ~np.asarray(w.cell_online, dtype=bool) & ~np.asarray(w.cell_outlet_transfer, dtype=bool)
        & np.asarray(view.store_open, dtype=bool)[cs]
    )
