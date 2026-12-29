"""The runs: arm × click stream, `output/runs/`.

    python -m product_ranking.runs            # everything that is missing
    python -m product_ranking.runs corrected exploration
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

from . import constants as c
from . import data, methods as y
from .constants import ARMS, END, HISTORY_START, START, STREAMS
from .engine import Record, load_world, verify
from .game import play
from .position import curve
from .referee import Oracle

#: What a run keeps, day by day.
KEPT = ("expected", "sized", "weight", "option_clicks", "realised", "sales_by_position")


def folder():
    """Where the runs are kept (read when called, so that the output folder can be moved)."""
    return c.OUTPUT / "runs"


def prepare(check: bool = True) -> dict:
    """The world, the master data, the stock by size, the position's share learnt from the past record, and the shared history (the
    published record)."""
    world = load_world()
    k = data.list_record(HISTORY_START, data.date(data.day(START) - 1))
    h = {"world": world, "products": data.products(world.option_id), "in_stock": data.sizes_in_stock(world.option_id, world.last + 1),
         "record": k, "curve": curve(k)}
    if check and not os.environ.get("LUMODA_PR_TRIAL"):
        h["check"] = verify(world, k, int(k.day.max()))
    return h


def history(h: dict) -> Record:
    world, k = h["world"], h["record"][h["record"].listed]
    out = Record.empty(world.last + 1, world.options, world.sales, h["curve"])
    i = {x: j for j, x in enumerate(world.option_id)}
    d, o = k.day.to_numpy(), k.option_id.map(i).to_numpy()
    np.add.at(out.clicks, (d, o), k.clicks.to_numpy())
    np.add.at(out.impressions, (d, o), k.impressions.to_numpy())
    np.add.at(out.effective, (d, o), k.impressions.to_numpy() * h["curve"][k.position.to_numpy() - 1])
    return out


def method_of(arm: str, h: dict, stream: int):
    u, in_stock = h["products"], h["in_stock"]
    return {
        "lumoda": lambda: None,
        "random": lambda: y.Random(stream),
        "clicks": lambda: y.Clicks(),
        "rate": lambda: y.Rate(),
        "corrected": lambda: y.Corrected(u),
        "exploration": lambda: y.Exploration(u, seed=stream),
        "tree": lambda: y.Corrected(u, y.Tree(u)),
        "reserved": lambda: y.Reserved(),
        "lumoda_sized": lambda: y.LumodaSized(in_stock),
        "corrected_sized": lambda: y.Sized(y.Corrected(u), in_stock),
        "zip": lambda: y.Zip(u),
        "zip_clicks": lambda: y.ZipClicks(),
        "zip_sized": lambda: y.ZipSized(u, in_stock),
        "multiplied": lambda: y.Multiplied(u),
        "oracle": lambda: Oracle(h["world"]),
        "oracle_sized": lambda: Oracle(h["world"], in_stock),
    }[arm]()


def run(arm: str, stream: int, h: dict) -> None:
    world = h["world"]
    a, b = data.day(START), data.day(END)
    s = play(world, method_of(arm, h, stream), a, b, history(h), h["in_stock"], world.seed + stream, keep_positions=stream == 0)
    folder().mkdir(parents=True, exist_ok=True)
    out = {x: getattr(s, x)[a:b + 1] for x in KEPT}
    if s.positions:
        out["positions"] = np.concatenate([np.stack([np.full(len(v[0]), d), *v]).astype(np.int32) for d, v in s.positions.items()], axis=1)
    temporary = folder() / f"{arm}_{stream}.temporary.npz"
    np.savez_compressed(temporary, **out)
    os.replace(temporary, folder() / f"{arm}_{stream}.npz")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    arms = sys.argv[1:] or ARMS
    todo = [(k, a) for a in range(STREAMS) for k in arms if not (folder() / f"{k}_{a}.npz").exists()]
    if not todo:
        return
    h = prepare()
    print("the engine rebuilt the published record:", h.get("check"), flush=True)
    for k, a in todo:
        t = time.perf_counter()
        run(k, a, h)
        print(f"{k:22s} stream {a} {time.perf_counter() - t:5.0f} s", flush=True)


if __name__ == "__main__":
    main()
