"""Wanted together: brings products picked on the same tour closer to one another with swaps on the same level.

**Pair weight.** A tour with `n` different products makes `n − 1` passages between products; which two are picked one after the other depends on
the slotting. The passages are divided equally over all pairs: each pair gets `2 / n`, and the total of the tour is `n − 1`.

**The objective is a stand-in**, not the time of a tour: Σ over pairs, weight × walk between the two slots. A tour visits its slots by a short path,
not in a random order; the fall in the stand-in is larger than the fall in the real walk. The engine measures the real effect.
The gain of a swap (sec) is the fall in the stand-in plus the gain `worthwhile` writes for the same swap: expected lines × difference in cost − moving
time; the rule for a product without goods is that module's too. At each step the swap of two products on the same level with the largest gain is
made and the gains are renewed; it stops when no swap gains anything or after `most` swaps. Gains are rounded to `cost.DIGITS` digits, and on
ties the pair with the smaller product numbers is taken. Moving to an empty slot is not a candidate.

**The moving time** is counted from the arrangement the search starts with, which changes with every swap, not from last night's: if `worthwhile` has
already moved the product the same night, its second move is paid for again here. This is not the moving that goes into the hours, which is the
difference between the night's old and new slotting (`moving`).

**Speed.** As levels do not mix, only the gains of pairs on the same level are kept. The matrix product is taken once at the start; a swap changes the
gains of the other pairs by the differences of two arrays, and those of the swapped products from scratch (`_Level`). The result is the same as
computing everything again at every step.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from .constants import MAX_SWAPS
from .cost import DIGITS
from .worthwhile import MOVE_SEC, _duration, _gain, _validate

BLOCK_ROWS = 32  # the matrix of gains is renewed in blocks that fit the cache
# A weight is rounded to a multiple of this (error 5e-10): sums are exact in floating point, and the order of the tours does not change a single bit
WEIGHT_STEP = 2.0 ** -30


class Swap(NamedTuple):
    product: int  # the product with the smaller number
    other: int
    gain: float  # sec
    duration: float  # the moving time deducted from the gain, sec


def pair_weight(tours, products) -> np.ndarray:
    """Pair weights of `products` (product numbers), in that order: symmetric, zero diagonal.

    `tours`: per line `tour` and `product_no` (`history.Tours`). A product counts once on a tour. A product that is not listed enters the
    tour's `n` but has no pairs."""
    products, product_no = np.asarray(products, np.int64), np.asarray(tours.product_no, np.int64)
    c = np.zeros((len(products),) * 2)
    if not len(products) or not len(product_no):
        return c
    size = int(max(products.max(), product_no.max())) + 1
    tour, u = np.divmod(np.unique(np.asarray(tours.tour, np.int64) * size + product_no), size)
    _, tour, n = np.unique(tour, return_inverse=True, return_counts=True)
    column = np.full(size, -1)
    column[products] = np.arange(len(products))
    inside = column[u] >= 0
    col, tour, weight = column[u[inside]], tour[inside], (np.rint(2 / n / WEIGHT_STEP) * WEIGHT_STEP)[tour[inside]]
    # every line is paired with the lines of its tour after it
    left = np.searchsorted(tour, tour, side="right") - 1 - np.arange(len(tour))
    first = np.repeat(np.arange(len(tour)), left)
    second = first + 1 + np.arange(len(first)) - np.repeat(np.cumsum(left) - left, left)
    c = np.bincount(col[first] * len(c) + col[second], weights=weight[first], minlength=c.size).reshape(c.shape)
    return c + c.T


class _Level:
    """The products of a level and the (unrounded) gains `k` of the swaps between them. `product`: product numbers, rising; `column`: their
    places among all products; `pair` and `distance`: the level's products × all products.

    Let m[a, b] = Σ s pair[a, s] × distance[b, s]. When a and b swap, the stand-in rises by m[a, b] + m[b, a] − m[a, a] − m[b, b]
    + 2 × pair[a, b] × distance[a, b]; the distance between the two does not change. Only the diagonal of m is kept. `k` is
    symmetric: the half below the diagonal blocks is not kept up to date and is not read."""

    def __init__(self, product: np.ndarray, column: slice, pair: np.ndarray, distance: np.ndarray, worthwhile: np.ndarray):
        self.product, self.column, self.pair, self.distance = product, column, pair, distance
        m = pair @ distance.T
        self.diagonal = np.diag(m).copy()
        self.k = worthwhile - 2 * pair[:, column] * distance[:, column] + ((self.diagonal[:, None] + self.diagonal) - (m + m.T))

    def _blocks(self) -> list[tuple[slice, slice]]:
        n = len(self.product)
        return [(slice(a, a + BLOCK_ROWS), slice(a, n)) for a in range(0, n, BLOCK_ROWS)]

    def add(self, c: np.ndarray, d: np.ndarray) -> None:
        """A swap of two other products: c[a] × d[b] is added to m[a, b], and so (c[a] − c[b]) × (d[a] − d[b]) to k[a, b]."""
        self.diagonal += c * d
        for a, b in self._blocks():
            extra = c[a, None] - c[b]
            extra *= d[a, None] - d[b]
            self.k[a, b] += extra

    def renew(self, a: int, pair_a: np.ndarray, distance_a: np.ndarray, worthwhile: np.ndarray) -> None:
        """The swaps of `a`, whose slot has changed, from scratch; `pair_a`, `distance_a`: a × all products. The diagonal is up to date."""
        k = (worthwhile - 2 * pair_a[self.column] * distance_a[self.column]
             + ((self.diagonal + self.diagonal[a]) - (self.distance @ pair_a + self.pair @ distance_a)))
        self.k[a], self.k[:, a] = k, k

    def best(self) -> tuple[float, int, int]:
        """(−gain, smaller product, larger product); smaller is better, and the first is 0 if no swap gains anything. Every row that could
        be the largest once rounded is looked at."""
        top = np.concatenate([self.k[a, b].max(axis=1) for a, b in self._blocks()])
        result = 0.0, -1, -1
        for a in np.flatnonzero(top >= top.max() - 2 * 10.0 ** -DIGITS):
            k = np.round(self.k[a, a + 1:], DIGITS)
            if len(k) and -k.max() < result[0]:
                b = int(k.argmax())
                result = -float(k[b]), int(self.product[a]), int(self.product[a + 1 + b])
        return result


def swaps(place: np.ndarray, lines: np.ndarray, cost: np.ndarray, stocked: np.ndarray, pair: np.ndarray, distance: np.ndarray,
          level: np.ndarray, move_sec: float = MOVE_SEC, most: int = MAX_SWAPS) -> Iterator[Swap]:
    """The swaps of `side_by_side`, in the order they are made."""
    place, cost, level = np.asarray(place, np.int64), np.asarray(cost, float), np.asarray(level)
    _validate(place, len(cost))
    if not len(place):
        return
    # inside, products are level by level, and in number order within a level: the rows of a level are contiguous
    product = np.argsort(level[place], kind="stable")
    inner = np.argsort(product)
    place, lines, stocked = place[product], np.asarray(lines, float)[product], np.asarray(stocked, bool).astype(float)[product]
    pair, apart = pair[np.ix_(product, product)], distance[np.ix_(place, place)]

    def worthwhile(a, b) -> np.ndarray:
        """The gain of `worthwhile` for a swap of a and b."""
        return _gain(lines[a], cost[place[a]], stocked[a], lines[b], cost[place[b]], stocked[b], apart[a, b], move_sec)

    all_, cuts = np.arange(len(place)), np.append(0, np.cumsum(np.unique(level[place], return_counts=True)[1]))
    # `pair[s]` and `apart[s]` are views: `apart` changes in place with a swap, and the levels see the new one
    levels = [_Level(product[s], s, pair[s], apart[s], worthwhile(all_[s, None], all_[s])) for s in map(slice, cuts, cuts[1:])]
    for _ in range(most):
        minus, i, j = min(s.best() for s in levels)
        if minus >= 0:
            return
        a, b = inner[i], inner[j]
        yield Swap(i, j, -minus, float(_duration(stocked[a], stocked[b], apart[a, b], move_sec)))
        i, j = a, b
        c, d = pair[i] - pair[j], apart[j] - apart[i]
        place[[i, j]] = place[[j, i]]
        apart[[i, j]] = apart[[j, i]]
        apart[:, [i, j]] = apart[:, [j, i]]
        for s in levels:
            s.add(c[s.column], d[s.column])
            if s.column.start <= i < s.column.stop:
                a, b = i - s.column.start, j - s.column.start
                s.diagonal[a], s.diagonal[b] = pair[i] @ apart[i], pair[j] @ apart[j]
                s.renew(a, pair[i], apart[i], worthwhile(i, all_[s.column]))
                s.renew(b, pair[j], apart[j], worthwhile(j, all_[s.column]))


def side_by_side(place: np.ndarray, lines: np.ndarray, cost: np.ndarray, stocked: np.ndarray, pair: np.ndarray, distance: np.ndarray,
                 level: np.ndarray, move_sec: float = MOVE_SEC, most: int = MAX_SWAPS, record: list | None = None) -> np.ndarray:
    """Product -> slot number once the swaps are done; `place` is not changed and products stay on their level. If `record` is given, the swaps
    are added to it in order.

    The inputs are those of `worthwhile.improve`; in addition product × product `pair` (sec per metre between the two slots, over the whole horizon;
    scaled from `pair_weight`) and `level` per slot."""
    result = np.array(place, np.int64)
    for t in swaps(place, lines, cost, stocked, pair, distance, level, move_sec, most):
        result[[t.product, t.other]] = result[[t.other, t.product]]
        if record is not None:
            record.append(t)
    return result
