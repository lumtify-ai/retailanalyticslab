"""Chunk: splitting the window into half-month chunks, and planning and measuring each chunk on its own.

A window (two years, 2.5 million orders) fits in memory once, but not in several processes at the same time. In the
measurement engine days are independent; when a chunk is measured on its own with the orders **picked** on its days, the
tours of those days are the same as in the whole window. Two kinds of work cross a day boundary:

- **K4 and K5 with the setting that defers the evening.** A day's evening orders are the next day's work. The previous
  day's evening and an empty next day are added to the chunk's input, and only the chunk's days are taken from the plan.
- **K2's open batch.** The orders of a batch not yet full at the end of a chunk carry over to the next chunk and enter
  at the head of its input. The carry-overs are computed in sequence (`ledger`); after that the chunks do not wait for
  one another.

At the two ends of the window the rule is that of the whole window: no work comes from the day before, the last day is
not deferred, and the last open batch closes.

**The ledger** is built before the arms: per chunk the number of orders and lines, the line digest (`line_digest`: an
additive digest of the lines, independent of order), K2's carry-overs and the published measurement. If the digests of an
arm's chunk plans add up to the ledger's, every order line of the window is in the plans exactly once (the engine
sees only the inside of a chunk).

**The batch ledger** (`BatchLedger`) stores the pool batchings of K3–K5. The key is the content of the pool (volume per
order, slots of the lines), the order limit and the sorting time: the same day with the same wave start and end is
the same pool, whichever arm or setting asked for it.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import inputs, measure
from .engine import LogisticsData
from .setting import Setting
from .inputs import ArmInput
from .batching import k2_open
from .arms import ARMS, Arm
from .plan import start_flags
from .proximity import Batcher, Pool, batch_all
from .local_search import improve_all

ONE_DAY = pd.Timedelta(days=1)
Read = Callable[[pd.Timestamp, pd.Timestamp], LogisticsData]  # `measure.read_window`, or the tests' tables


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    start: pd.Timestamp
    end: pd.Timestamp
    window: tuple[pd.Timestamp, pd.Timestamp]

    @property
    def name(self) -> str:
        return f"{self.start:%Y%m%d}"

    @property
    def days(self) -> pd.DatetimeIndex:
        return inputs.day_index(self.start, self.end)


def chunks(window: tuple) -> list[Chunk]:
    """Days 1–15 of the month, and the rest. Month and year boundaries are not crossed: year totals are chunk totals."""
    g = inputs.day_index(*window)
    cuts = np.flatnonzero(start_flags(g.year.to_numpy(), g.month.to_numpy(), g.day.to_numpy() > 15))
    return [Chunk(g[a], g[b - 1], (g[0], g[-1])) for a, b in zip(cuts, np.append(cuts[1:], len(g)))]


def chunk_input(p: Chunk, read: Read) -> tuple[LogisticsData, ArmInput]:
    """Tables and input of the chunk and (if in the window) of the day before it."""
    start = max(p.start - ONE_DAY, p.window[0])
    data = read(start, p.end)
    return data, inputs.arm_input(data, start, p.end)


def _extend(p: Chunk, g: ArmInput, carried: Sequence[str], evening: bool, next_day: bool) -> ArmInput:
    """The chunk's orders, the `carried` orders and, on request, the previous day's orders released after the cutoff."""
    e = g.order
    inside = (e.workday >= p.start).to_numpy()
    if len(carried):
        i = pd.Index(e.pick_order_id).get_indexer(carried)
        if (i < 0).any():
            raise ValueError(f"{p.name}: a carried order is older than the previous day: {np.asarray(carried)[i < 0][:5].tolist()}")
        inside[i] = True
    if evening:
        inside |= (e.online & (e.effective_cutoff_min >= 1440)).to_numpy()
    return inputs.select_orders(g, inside, inputs.day_index(g.days[0], p.end + ONE_DAY if next_day else p.end))


def chunk_plan(arm: Arm, setting: Setting, p: Chunk, g: ArmInput, d: dict, batcher: Batcher | None = None) -> pd.DataFrame:
    """The lines of the arm's whole-window plan on the chunk's days. `g` comes from `chunk_input`, `d` from `ledger`."""
    carried = rest = ()
    if arm.name == "K2":
        x = d["chunks"][p.name]
        carried, rest = (x[a].get(str(min(setting.n, setting.max_orders))) for a in ("carried", "rest"))
        if carried is None:
            raise ValueError(f"n = {min(setting.n, setting.max_orders)} is not in the ledger")
    next_day = setting.defer_evening and p.end < p.window[1]
    plan = arm.plan(_extend(p, g, carried, setting.defer_evening, next_day), setting, batcher)
    keep_ = ((plan.date >= p.start) & (plan.date <= p.end)).to_numpy()
    if len(rest):
        keep_ &= ~plan.pick_order_id.isin(rest).to_numpy()
    plan = plan[keep_].reset_index(drop=True)
    day, tour_no = plan.date.to_numpy(), plan.tour_no.to_numpy()
    tour = np.cumsum(start_flags(day, tour_no)) - 1  # the numbers of the dropped tours are closed up
    plan["tour_no"] = (tour - np.maximum.accumulate(np.where(start_flags(day), tour, 0))).astype(np.int32)
    return plan


def plan_data(data: LogisticsData, plan: pd.DataFrame, p: Chunk, sorting_sec: float) -> measure.WindowData:
    """The chunk's measurement tables: only the orders of `plan`, and all their lines."""
    e, st = data.tables["pick_order"], data.tables["pick_line"]
    orders = plan.pick_order_id.astype("category").cat.remove_unused_categories().cat.categories
    return with_sorting(measure.WindowData(
        {**data.tables, "pick_order": e[e.pick_order_id.isin(orders)].reset_index(drop=True),
         "pick_line": st[st.pick_order_id.isin(orders)].reset_index(drop=True)}, data.seed, p.days), sorting_sec)


def with_sorting(pv: measure.WindowData, sorting_sec: float) -> measure.WindowData:
    return replace(pv, tables={**pv.tables, "picking_setting": pd.DataFrame({"sorting_sec": [float(sorting_sec)]})})


# ---------------------------------------------------------------------------
# Digests and the ledger
# ---------------------------------------------------------------------------


def line_digest(lines: pd.DataFrame) -> int:
    """An additive (mod 2^64) digest of the (`pick_order_id`, `product_id`, `units`) lines, independent of their order."""
    h = pd.util.hash_pandas_object(lines[["pick_order_id", "product_id", "units"]].astype({"units": np.int64}), index=False)
    return int(h.sum())


def plan_digest(plan: pd.DataFrame) -> str:
    """Digest of all the plan's columns in line order (independent of category codes)."""
    h = hashlib.sha256(",".join(plan.columns).encode())
    h.update(pd.util.hash_pandas_object(plan, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def ledger(chunks_: Sequence[Chunk], read: Read, ns: Iterable[int], published: Path | None = None) -> dict:
    """The ledger of the module docstring. `ns` are the batch sizes whose K2 carry-over is computed; `published` is the
    layer's folder (if given, the summary of the published measurement is included)."""

    d, open_ = {}, {str(n): [] for n in sorted(set(ns))}
    for p in chunks_:
        data, g = chunk_input(p, read)
        inside = _extend(p, g, (), False, False)
        online = inside.order.online.to_numpy()
        day = inside.order.groupby([inside.order.workday, online]).size().unstack(fill_value=0).reindex(p.days)
        if not (day.sum(axis=1) > 0).all():
            raise ValueError(f"{p.name}: a day without orders")
        rest = {}
        for n, carried in open_.items():
            k = _extend(p, g, carried, False, False)
            rest[n] = k.order.pick_order_id.iloc[k2_open(k, Setting(n=int(n)))].tolist() if p.end < p.window[1] else []
        d[p.name] = {"day": [f"{x:%Y%m%d}" for x in p.days], "order": len(inside.order), "online": int(online.sum()),
                     "lines": len(inside.lines), "line_digest": line_digest(inside.lines),
                     "day_online": day[True].astype(int).tolist(), "day_store": day.get(False, 0 * day[True]).astype(int).tolist(),
                     "carried": open_, "rest": rest}
        if published is not None:
            k0 = ARMS["K0"].plan(inside, Setting())
            d[p.name]["published"] = measure.published_summary(k0, plan_data(data, k0, p, 0.0), published)
        open_ = rest
    return {"chunks": d}


# ---------------------------------------------------------------------------
# Batch ledger
# ---------------------------------------------------------------------------


class BatchLedger:
    """Pool -> batches; persistent in `file_` (npz). One process at a time uses a file."""

    def __init__(self, file_: Path):
        self.file_, self.dirty, self.batches = Path(file_), False, {}
        if self.file_.exists():
            with np.load(self.file_) as z:
                key, size, batch = z["key"], z["size"], z["batch"]
            self.batches = dict(zip((bytes(k) for k in key), np.split(batch, np.cumsum(size)[:-1])))

    def __len__(self) -> int:
        return len(self.batches)

    def write(self) -> None:
        if not self.dirty:
            return
        temporary = self.file_.with_name(f"{self.file_.name}.{os.getpid()}.tmp")
        with open(temporary, "wb") as f:
            np.savez(f, key=np.array([np.frombuffer(k, np.uint8) for k in self.batches]),
                     size=np.array([len(x) for x in self.batches.values()]), batch=np.concatenate(list(self.batches.values())))
        put_in_place(temporary, self.file_)
        self.dirty = False

    def _take(self, pools: Sequence[Pool], setting: Setting, local_rounds: int, compute) -> list[np.ndarray]:
        keys = []
        for h in pools:
            k = hashlib.sha256(f"{setting.max_orders};{setting.sorting_sec!r};{local_rounds};{len(h)}".encode())
            for a in (h.volume, h.line_order.astype(np.int64), h.x, h.y):
                k.update(np.ascontiguousarray(a).tobytes())
            keys.append(k.digest())
        missing = [i for i, k in enumerate(keys) if k not in self.batches]
        if missing:
            for i, batch in zip(missing, compute(missing), strict=True):
                self.batches[keys[i]] = batch.astype(np.uint16)
            self.dirty = True
        return [self.batches[k].astype(np.int64) for k in keys]

    def _close(self, pools: Sequence[Pool], setting: Setting) -> list[np.ndarray]:
        return self._take(pools, setting, 0, lambda i: batch_all([pools[k] for k in i], setting))

    def _local(self, pools: Sequence[Pool], setting: Setting) -> list[np.ndarray]:
        def compute(i):
            h = [pools[k] for k in i]
            return improve_all(h, self._close(h, setting), setting)
        return self._take(pools, setting, setting.local_rounds, compute) if setting.local_rounds else self._close(pools, setting)

    def batcher(self, arm: str) -> Batcher | None:
        """The function that splits the arm's waves; `None` for an arm without waves."""
        return {"K3": self._close, "K4": self._close, "K5": self._local}.get(arm)


# ---------------------------------------------------------------------------
# Chunk job (in the worker process)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmJob:
    """The plan of an arm with one setting and the measurements wanted: (path, sorting time)."""
    arm: str
    setting: Setting
    measurements: tuple[tuple[int, float], ...]

    @property
    def file_(self) -> str:
        return f"{self.arm}_{self.setting.identity}.json"


def measurement_name(path: int, sorting_sec: float) -> str:
    return f"{path}|{float(sorting_sec)}"


def put_in_place(temporary: Path, destination: Path) -> None:
    """`os.replace`; if another program (a virus scanner) is holding the file, waits a little and tries again."""
    for wait in (0.1, 0.5, 2, 5, None):
        try:
            return os.replace(temporary, destination)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def write_json(d: dict, destination: Path, indent_: int | None = 1) -> None:
    """Writes under a temporary name and puts it in place: no half-written file is left."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(d, ensure_ascii=False, indent=indent_, default=lambda x: x.item(),
                                    separators=None if indent_ else (",", ":")), encoding="utf-8")
    put_in_place(temporary, destination)


def chunk_job(p: Chunk, jobs: Sequence[ArmJob], d: dict, folder: Path, batch_file: Path, read: Read) -> None:
    """Makes the missing measurements of `jobs`; writes after each (arm, setting)."""
    data, g = chunk_input(p, read)
    batch_file.parent.mkdir(parents=True, exist_ok=True)
    batches = BatchLedger(batch_file)
    for i in jobs:
        y = folder / i.file_
        old = json.loads(y.read_text(encoding="utf-8")) if y.exists() else None
        plan = chunk_plan(ARMS[i.arm], i.setting, p, g, d, batches.batcher(i.arm))
        batches.write()
        new = {"plan": plan_digest(plan), "lines": len(plan), "line_digest": line_digest(plan), "measurement": {}}
        if old is not None:
            if old["plan"] != new["plan"]:
                raise RuntimeError(f"{y}: the same arm and setting gave a different plan")
            new["measurement"] = old["measurement"]
        pv = plan_data(data, plan, p, 0.0)
        for path, sec in i.measurements:
            if measurement_name(path, sec) not in new["measurement"]:
                new["measurement"][measurement_name(path, sec)] = measure.detailed(plan, with_sorting(pv, sec), path).breakdown
        write_json(new, y, indent_=None)
