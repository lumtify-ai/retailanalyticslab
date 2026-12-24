"""Measuring a chunk (half a month) with a slotting and a picking method.

The code that splits the window, builds the plan and measures it is the picking case's (`warehouse_picking`); here only the slots of the lines are
written. The plan does not depend on the path and is built once. Neither method leaves work that crosses the end of a chunk: K2's ledger of
carried orders is not needed.

The slotting is written only to orders whose natural picking day is in the chunk (or the day before it): the overnight orders of the last day are in
the table read but are not the window's work, and the slotting need not cover the day after the window.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from warehouse_picking import chunk as pchunk
from warehouse_picking import measure
from warehouse_picking.arms import ARMS, Arm
from warehouse_picking.combination import FULL_PLAIN
from warehouse_picking.constants import SORTING_SEC
from warehouse_picking.decomposition import working
from warehouse_picking.setting import Setting

from . import slotting
from .constants import F_SETTING


def method_arm(method: str) -> tuple[Arm, Setting]:
    """The picking method's arm and setting in the picking case."""
    if method == "O":
        return ARMS["K0"], Setting()
    if method == "F":
        return FULL_PLAIN, F_SETTING
    raise ValueError(f"unknown picking method: {method!r}")


def measure_chunk(p: pchunk.Chunk, d: pd.DataFrame, method: str, paths: Sequence[int], read: pchunk.Read) -> dict:
    """The chunk's plan and measurement with the slotting `d`: `plan` (digest), `lines`, `line_digest` and, per path, `breakdown`
    (`warehouse_picking.measure`) and `working` (`warehouse_picking.decomposition`). The moving hours are not here. `d` is validated first
    (`slotting.validate`): an overlapping slotting is a `ValueError`."""
    arm, setting = method_arm(method)

    def placed(start, end):
        data = measure.window_data(read(start, end), start, end, SORTING_SEC)
        slotting.validate(d, data.tables["dc_location"])
        return slotting.apply(data, d)

    data, g = pchunk.chunk_input(p, placed)
    plan = pchunk.chunk_plan(arm, setting, p, g, {})
    pv = pchunk.plan_data(data, plan, p, SORTING_SEC)
    release = plan.drop_duplicates(["date", "tour_no"])[["date", "tour_no", "not_before_min"]] if "not_before_min" in plan else None
    breakdown, worked = {}, {}
    for path in paths:
        a = measure.detailed(plan, pv, path)
        tour = a.tour if release is None else a.tour.merge(release, on=["date", "tour_no"], validate="1:1")
        breakdown[path], worked[path] = a.breakdown, working(tour, g.shift, g.picker)
    return {"plan": pchunk.plan_digest(plan), "lines": len(plan), "line_digest": pchunk.line_digest(plan),
            "breakdown": breakdown, "working": worked}


def chunk_digest(p: pchunk.Chunk, read: pchunk.Read) -> dict:
    """The number of the chunk's published lines and their digest independent of order. If those of `measure_chunk` are equal, every order line is in
    the plan exactly once."""
    st = measure.window_data(read(p.start, p.end), p.start, p.end, SORTING_SEC).tables["pick_line"]
    return {"lines": len(st), "line_digest": pchunk.line_digest(st)}
