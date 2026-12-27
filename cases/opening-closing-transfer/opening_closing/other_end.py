"""The other end of the transfer: who gave the goods at an opening, where the goods went at a closure. Read from the shipments of the
runs in the cache.

    python -m opening_closing.other_end          # output/other_end.json
"""

import json

import numpy as np
import pandas as pd

from opening_closing import constants as c
from opening_closing import simulation as sim
from opening_closing.game import CLOSURE_ARMS, OPENING_ARMS, OUTPUT

TARGET = OUTPUT / "other_end.json"


def other_end(w, event: c.Event, shipments: pd.DataFrame) -> dict:
    """The seasonal units moved on the event day, by the other end."""
    m = sim.store_index(w, event.store)
    opening = event.kind == c.OPENING
    s = shipments[(shipments["kind"].astype(str) == ("opening_transfer" if opening else "closure_transfer"))
                  & (shipments["destination" if opening else "source"] == m)]
    s = s[w.options["seasonal"].to_numpy(dtype=bool)[w.sku_option[s["sku"].to_numpy()]]]
    end, units = s["source" if opening else "destination"].to_numpy(), s["units"].to_numpy()
    city, kind = w.stores["city"].to_numpy(), w.stores["type"].to_numpy()
    store = end >= 0
    outlet = store & (kind[end] == "Outlet")
    istanbul = store & (city[end] == "Istanbul")
    # Which of the SKUs asked of the stores were at the DC as well: in the week after the decision the DC sent them to some store
    day = int(s["day"].iloc[0]) if len(s) else 0
    v = shipments[(shipments["source"] < 0) & (shipments["destination"] >= 0) & (shipments["day"] > day)
                  & (shipments["day"] <= day + 7)]
    also_in_dc = store & np.isin(s["sku"].to_numpy(), v["sku"].to_numpy())
    shares = np.bincount(end[store], weights=units[store], minlength=len(w.stores)).astype(int)
    order = [i for i in np.argsort(-shares, kind="stable")[:6] if shares[i] > 0]
    return {"dc": int(units[~store].sum()), "stores": int(units[store & ~outlet].sum()), "outlet": int(units[outlet].sum()),
            "istanbul": int(units[istanbul].sum()), "also_in_dc": int(units[also_in_dc].sum()),
            "largest": [[w.stores["name"].iloc[i], int(shares[i])] for i in order]}


def season_start(w, event: c.Event) -> dict:
    """The seasonal options that can be on the shelf on the opening day: how many exit within a month, and how many days to the
    earliest and the latest exit."""
    m, d = sim.store_index(w, event.store), sim.event_day(w, event)
    cells = (w.cell_store == m) & ~w.cell_outlet_transfer
    o = np.unique(w.cell_option[cells])
    t = w.options.iloc[o]
    t = t[t["seasonal"].astype(bool) & (t["launch_day"] <= d) & (t["exit_day"] > d)]
    left = t["exit_day"].to_numpy() - d
    return {"options": len(t), "exiting_within_a_month": int((left <= 28).sum()), "earliest": int(left.min()),
            "latest": int(left.max())}


def main() -> None:
    w = sim.world()
    result = {"code": sim.code_digest(), "rows": [], "season_start": {}}
    for e in c.EVENTS.values():
        if e.kind == c.OPENING:
            result["season_start"][e.store] = season_start(w, e)
        for arm in OPENING_ARMS if e.kind == c.OPENING else CLOSURE_ARMS:
            for y in c.PATHS:
                p = list(sim.RUNS.glob(f"{e.store}_{arm}_p{y}_*"))
                if not p:
                    continue          # not every arm is run for the season-start openings
                if len(p) > 1:
                    raise RuntimeError(f"{e.store} {arm} p{y}: more than one run, delete the old one: {p}")
                result["rows"].append({"event": e.store, "arm": arm, "path": y,
                                       **other_end(w, e, pd.read_parquet(p[0] / "shipments.parquet"))})
    TARGET.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
