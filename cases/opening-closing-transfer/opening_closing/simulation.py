"""The case's runs: the world, the base run, the arm runs, the cache.

    t = base(path)                                         # the path's Lumoda run + the recorded decisions
    k = arm(t, EVENTS["S077"], "reduce_distribute", {"closure": Distribute(), "replenishment": Replenishment("reduce", m)})

The base run (`Base`) runs the whole chain to the end of the data. An arm run changes the decision of one event only; RPT, markdown
and manual transfers are replayed from the base run, and it stops at the end of the window. Kept: sales, substitute sales, permanent
loss and shipments inside the window; the Monday stock of the event's store; the closing stock; a digest of the sales and
shipments before the window.

Cache key: the code that changes the simulated result (this package's `CODE` and `perakende_veri/v4`), the arm's hooks and their
parameters, the path, the scale, the window, the library versions.
"""

import hashlib
import json
import os
import pickle
import shutil
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from opening_closing import constants as c
from opening_closing import engine
from opening_closing.replay import Recorder, Replayer

PACKAGE = Path(__file__).resolve().parent
RUNS = PACKAGE.parent / "output" / "runs"
CODE = ("constants", "forecast", "optimiser", "opening", "closure", "replay", "simulation", "engine")
REPLAYED = ("rpt", "markdown", "manual_transfer")
TABLES = ("sales", "substitute_sales", "hidden_loss", "shipments", "stock")


def world(scale: str = engine.FULL):
    return engine.world(scale)


def demand_seed(path: int) -> int | None:
    return None if path == 0 else c.DEMAND_SEED_BASE + path


def store_index(w, store_id: str) -> int:
    return int(np.flatnonzero((w.stores["store_id"] == store_id).to_numpy())[0])


def data_end() -> int:
    """The last day of the published data + 1."""
    return engine.day_index(engine.END) + 1


def _event_row(w, event: c.Event):
    e = w.store_events
    return e[(e["store_id"] == event.store) & (e["event"] == event.kind)]


def decision_day(w, event: c.Event) -> int:
    return engine.day_index(_event_row(w, event)["decision_date"].iloc[0])


def event_day(w, event: c.Event) -> int:
    return engine.day_index(_event_row(w, event)["event_date"].iloc[0])


def window(w, event: c.Event) -> tuple[int, int]:
    """[decision day, the season's exit + 84), limited by the end of the data."""
    return decision_day(w, event), min(engine.season_exit(event.season) + c.OUTLET_DAYS, data_end())


@lru_cache(maxsize=1)
def code_digest() -> str:
    h = hashlib.sha256()
    for p in [PACKAGE / f"{m}.py" for m in CODE] + sorted(engine.V4_ROOT.rglob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def before_digest(sales: pd.DataFrame, shipments: pd.DataFrame, start: int) -> str:
    """A content digest of the sales and shipments before `start`: an arm and the base run must agree."""
    h = hashlib.sha256()
    for t, columns in ((sales, ["day", "cell", "units"]), (shipments, ["day", "source", "destination", "sku", "units"])):
        a = t.loc[t["day"].to_numpy() < start, columns].to_numpy(dtype=np.int64)
        h.update(a.tobytes() + b"\0")
    return h.hexdigest()


@dataclass
class Run:
    name: str
    path: int
    start: int
    end: int
    tables: dict                   # TABLES → DataFrame (day ≥ start)
    closing_stock: np.ndarray      # [cell] shelf + in transit, at the end of the run
    closing_dc: np.ndarray         # [SKU] DC + in transit
    before: str
    meta: dict


@dataclass
class Base:
    path: int
    scale: str
    tables: dict               # TABLES → DataFrame (every day)
    demand: pd.DataFrame       # day, cell, units: the true demand in the event stores
    record: dict               # hook → {day: decision}
    meta: dict

    def run(self, event: c.Event, w) -> Run:
        """The base run cut to the event's window (the same form as the arm runs). The closing stock is not known at the end of the
        window; the conservation of goods is read from sales."""
        start, end = window(w, event)
        t = {a: d[(d["day"] >= start) & (d["day"] < end)] for a, d in self.tables.items()}
        m = store_index(w, event.store)
        t["stock"] = t["stock"][w.cell_store[t["stock"]["cell"].to_numpy()] == m]
        return Run("lumoda", self.path, start, end, t, None, None,
                   before_digest(self.tables["sales"], self.tables["shipments"], start), dict(self.meta))


def _key(content: dict) -> str:
    content = {**content, "code": code_digest(), "versions": [np.__version__, pd.__version__, scipy.__version__]}
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _write(folder: Path, tables: dict, obj: dict) -> None:
    temp = folder.with_name(f"{folder.name}.{os.getpid()}.tmp")
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True)
    for name, d in tables.items():
        d.to_parquet(temp / f"{name}.parquet", index=False)
    with open(temp / "object.pkl", "wb") as f:
        pickle.dump(obj, f)
    shutil.rmtree(folder, ignore_errors=True)
    temp.rename(folder)


def _read(folder: Path, names) -> tuple[dict, dict] | None:
    if not (folder / "object.pkl").exists():
        return None
    with open(folder / "object.pkl", "rb") as f:
        obj = pickle.load(f)
    return {a: pd.read_parquet(folder / f"{a}.parquet") for a in names}, obj


def base(path: int, scale: str = engine.FULL, root: Path = RUNS) -> Base:
    key = _key({"name": "lumoda", "path": path, "scale": scale})
    folder = Path(root) / f"lumoda_p{path}_{key}"
    read = _read(folder, (*TABLES, "demand"))
    if read is None:
        t0 = time.perf_counter()
        w = world(scale)
        recorders = {a: Recorder(engine.fresh_lumoda(a)) for a in REPLAYED}
        raw = engine.simulate(w, recorders, data_end(), demand_seed(path), record_demand=True)
        present = set(w.stores["store_id"])
        index = [store_index(w, m) for m in c.EVENTS if m in present]
        cells = np.flatnonzero(np.isin(w.cell_store, index))
        part = engine.demand(raw)[:, cells]
        g, j = np.nonzero(part)
        demand = pd.DataFrame({"day": g.astype(np.int32), "cell": cells[j].astype(np.int32),
                               "units": part[g, j].astype(np.int32)})
        _write(folder, {**engine.thin(raw), "demand": demand},
               {"record": {a: k.record for a, k in recorders.items()},
                "meta": {"key": key, "seconds": round(time.perf_counter() - t0, 1)}})
        read = _read(folder, (*TABLES, "demand"))
    t, obj = read
    return Base(path, scale, {a: t[a] for a in TABLES}, t["demand"], obj["record"], obj["meta"])


def _identity(policy) -> dict:
    inner = policy.__self__ if hasattr(policy, "__self__") else policy      # a bound method (Reserve.replenishment)
    if hasattr(inner, "native"):                                            # one of Lumoda's own rules
        inner = policy = inner.native
    p = getattr(inner, "parameters", None)
    name = f"{type(inner).__module__}.{type(inner).__qualname__}" if p else f"{policy.__module__}.{policy.__qualname__}"
    return {"type": name, "parameters": p() if p else {}}


def arm(t: Base, event: c.Event, name: str, hooks: dict, root: Path = RUNS) -> Run:
    """`hooks`: {"opening" | "closure" | "replenishment": policy}. The opening or closure decision applies to the store of `event`
    only; the other events are Lumoda's."""
    w = world(t.scale)
    start, end = window(w, event)
    m = store_index(w, event.store)
    content = {"name": name, "path": t.path, "scale": t.scale, "event": event.store, "start": start, "end": end,
               "base": t.meta["key"], "hooks": {a: _identity(p) for a, p in hooks.items()}}
    key = _key(content)
    folder = Path(root) / f"{event.store}_{name}_p{t.path}_{key}"
    read = _read(folder, TABLES)
    if read is None:
        t0 = time.perf_counter()
        policies = {a: Replayer(k) for a, k in t.record.items()}
        for a, p in hooks.items():
            policies[a] = p if a == "replenishment" else _OnlyStore(p, engine.lumoda(a), m)
        raw = engine.simulate(w, policies, end, demand_seed(t.path))
        tables = engine.thin(raw)
        before = before_digest(tables["sales"], tables["shipments"], start)
        tables = {a: d[d["day"] >= start] for a, d in tables.items()}
        s = tables["stock"]
        tables["stock"] = s[w.cell_store[s["cell"].to_numpy()] == m]
        closing_stock, closing_dc = engine.closing(raw)
        _write(folder, tables, {"closing_stock": closing_stock, "closing_dc": closing_dc, "before": before,
                                "meta": {**content, "key": key, "seconds": round(time.perf_counter() - t0, 1)}})
        read = _read(folder, TABLES)
    tables, n = read
    return Run(name, t.path, start, end, tables, n["closing_stock"], n["closing_dc"], n["before"], n["meta"])


class _OnlyStore:
    def __init__(self, policy, lumoda, m: int):
        self.policy, self.lumoda, self.m = policy, lumoda, m

    def __call__(self, view, m: int):
        return (self.policy if int(m) == self.m else self.lumoda)(view, m)
