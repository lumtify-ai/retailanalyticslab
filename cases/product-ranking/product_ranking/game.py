"""Plays a method day by day: in the morning it looks at its own record and ranks, in the evening the clicks fall into the record."""

from __future__ import annotations

import numpy as np

from .engine import CATEGORY_KIND, Cells, Record, Result, World


def measure(world: World, d: int, cells: Cells, base: Cells, in_stock: np.ndarray, s: Result) -> None:
    """The referee: expected clicks, with the hidden interest and with Lumoda's list traffic of that day (no chance in it)."""
    m = world.measured[cells.list]
    l, op = cells.list[m], cells.option[m]
    p = world.click_probability(cells.position[m], cells.interest[op])
    L = len(world.lists)
    s.expected[d] = np.bincount(l, p, L)
    s.sized[d] = np.bincount(l, p * in_stock[d, op], L)
    s.weight[d] = np.where(world.measured, base.list_share * base.views, 0)
    np.add.at(s.option_clicks[d], op, p * s.weight[d, l])
    sales = world.sales[d]
    k = world.list_kind[cells.list] == CATEGORY_KIND
    for i, top in enumerate((5, 10, 24)):
        t = k & (cells.position <= top)
        s.sales_by_position[d, :, i] = np.bincount(cells.list[t], sales[cells.option[t]], L)
    s.sales_by_position[d, :, 3] = np.bincount(world.category_list, sales, L)


def play(world: World, method, first: int, last: int, record: Record, in_stock: np.ndarray, seed: int, keep_positions: bool = False) -> Result:
    """`method.score(d, view, record)` → a score per option; `method.arrange` turns it into the order of a list. `record` carries the
    shared history before `first`. With no method the ranking is Lumoda's."""
    D, O, L = world.last + 1, world.options, len(world.lists)
    s = Result(np.zeros((D, L)), np.zeros((D, L)), np.zeros((D, L)), np.zeros((D, O)), np.zeros(D), np.zeros((D, L, 4)))

    def rank(view, lists):
        score = method.score(view.day, view, record)
        return {l: method.arrange(view, world.lists[l], a, score) if world.measured[l] else a for l, a in lists.items()}

    for d in range(first, last + 1):
        base = world.lumoda(d)
        cells = base if method is None else world.cells(d, rank)
        measure(world, d, cells, base, in_stock, s)
        g = world.day(d, cells, seed)
        record.add(d, g, world.measured)
        s.realised[d] = g.clicks[world.measured[g.list]].sum()
        if keep_positions:
            s.positions[d] = (cells.list.astype(np.int16), cells.position.astype(np.int16), cells.option.astype(np.int32))
    return s
