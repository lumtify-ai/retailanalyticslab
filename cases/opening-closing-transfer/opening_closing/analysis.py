"""The decision moments laid out: the need, the DC, the sending stores, the receiving stores (in the path's Lumoda world).

    python -m opening_closing.analysis            # output/analysis.json

One run per path: Lumoda's decisions are applied, and at the event moments the arms' forecasts are written down as a side calculation.
The true demand (hidden) is read only to measure how close the forecast was; it enters no decision.
"""

import json

import numpy as np

from opening_closing import closure as cl
from opening_closing import constants as c
from opening_closing import engine, forecast, metrics
from opening_closing import opening as op
from opening_closing import simulation as sim
from opening_closing.fill import fill
from opening_closing.game import OUTPUT
from opening_closing.replay import Replayer

FILE = OUTPUT / "analysis.json"
LUMODA = OUTPUT / "lumoda.json"
SCENE = ("S077", "S037")      # the story's question: the closing store, and the new store its goods might go to


def _actual(t, cells, start, end) -> np.ndarray:
    """[len(cells)] the true demand over [start, end) (the referee)."""
    d = t.demand
    d = d[(d["day"] >= start) & (d["day"] < end)]
    return np.bincount(d["cell"].to_numpy(), weights=d["units"].to_numpy(), minlength=int(cells.max()) + 1)[cells]


def _wape(forecast_, actual, group) -> float:
    n = int(group.max()) + 1
    x, y = (np.bincount(group, weights=v, minlength=n) for v in (forecast_, actual))
    return float(np.abs(x - y).sum() / y.sum())


def opening_moment(t, view, m: int) -> dict:
    w, d = view.world, view.day
    stores = w.stores
    a = forecast.opening_day(w, m)
    b = forecast.similar(view, m)
    cells = forecast.opening_cells(w, m)
    cells = cells[op.seasonal_cell(w, cells)]
    sku, opt = w.cell_sku[cells], w.cell_option[cells]
    r = {"similar": str(stores["store_id"].iloc[b]), "similar_name": str(stores["name"].iloc[b]),
         "similar_km": float(w.distance_km[m, b]), "similar_sqm": int(stores["area_sqm"].iloc[b]),
         "sqm": int(stores["area_sqm"].iloc[m]), "day": d, "opening": a, "seasonal_options": int(np.unique(opt).size)}
    filled, median = fill(view)
    r |= {"capacity": int(stores["capacity"].iloc[m]), "fill_median": median,
          "fill_max": float(filled[forecast.candidate_stores(view)].max())}
    if cells.size == 0:
        return r
    dc = view.dc_stock[sku]
    bc = np.flatnonzero((w.cell_store == b) & ~w.cell_outlet_transfer & np.isin(w.cell_option, opt))
    r["similar_stock"] = int(view.store_stock[bc].sum())
    r["similar_options"] = int(np.unique(w.cell_option[bc][view.store_stock[bc] > 0]).size)
    for u in (28, 56):
        need = np.rint(forecast.need(view, m, cells, a, a + u))
        plan = np.rint(forecast.plan_range(w, a, a + u)[cells])
        actual = _actual(t, cells, a, min(a + u, sim.data_end()))
        r[f"need_{u}"], r[f"plan_{u}"], r[f"actual_{u}"] = int(need.sum()), int(plan.sum()), int(actual.sum())
        r[f"from_dc_{u}"], r[f"plan_from_dc_{u}"] = int(np.minimum(need, dc).sum()), int(np.minimum(plan, dc).sum())
        r[f"wape_need_{u}"], r[f"wape_plan_{u}"] = _wape(need, actual, opt), _wape(plan, actual, opt)
    wanted = np.rint(forecast.need(view, m, cells, a, a + c.HORIZON)).astype(np.int64)
    shortfall = np.maximum(wanted - dc, 0)
    vs, stock, surplus = op.donor_surplus(view, m, sku, c.HORIZON)
    gives = np.minimum(surplus, shortfall)
    total = np.sort(gives.sum(axis=1))[::-1]
    r |= {"shortfall": int(shortfall.sum()), "shortfall_in_other_stores": int(np.minimum(stock.sum(axis=0), shortfall).sum()),
          "shortfall_surplus_elsewhere": int(np.minimum(surplus.sum(axis=0), shortfall).sum()), "donor_candidates": int(vs.size),
          "largest_givers": [int(x) for x in total[:5]], "over_threshold": int((total >= c.ROUTE_THRESHOLD).sum()),
          "chain_store_stock": int(stock.sum()), "dc_stock": int(dc.sum())}
    return r


def closure_moment(view, m: int) -> dict:
    w = view.world
    sku, units, seasonal = cl._stock(view, m)
    s, a = sku[seasonal], units[seasonal]
    r = {"day": view.day, "stock_seasonal": int(a.sum()), "stock_continuity": int(units[~seasonal].sum()), "seasonal_skus": int(s.size),
         "seasonal_options": int(np.unique(w.sku_option[s]).size)}
    o = cl.nearest_outlet(view, m)
    r["outlet"], r["outlet_km"] = str(w.stores["store_id"].iloc[o]), float(w.distance_km[m, o])
    if s.size == 0:
        return r
    list_price = w.products["list_price"].to_numpy(dtype=float)[s]
    left = w.options["exit_day"].to_numpy()[w.sku_option[s]] - view.day
    rs, need = cl.receiver_need(view, m, s, c.HORIZON)
    takes = np.minimum(need, a[None, :])
    order = np.argsort(-takes.sum(axis=1), kind="stable")
    r |= {"list_value_mtry": float((list_price * a).sum() / 1e6), "days_left": sorted({int(x) for x in left}),
          "largest_receivers": [[str(w.stores["name"].iloc[rs[i]]), int(takes[i].sum()), float(w.distance_km[m, rs[i]])]
                                for i in order[:3]],
          "over_threshold": int((takes.sum(axis=1) >= c.ROUTE_THRESHOLD).sum()),
          "receiver_count": int((takes.sum(axis=1) > 0).sum()),
          "needed_in_chain": int(np.minimum(need.sum(axis=0), a).sum()),
          "remnant_to_outlet": int(a[cl.remnant_destination(view, m, s) >= 0].sum()), "dc_same_skus": int(view.dc_stock[s].sum())}
    return r


def _scene(view, m: int, target: str) -> dict:
    """The story's question: if the closing store's seasonal goods went to the `target` store, how much of them does it need?"""
    w = view.world
    h = sim.store_index(w, target)
    sku, units, seasonal = cl._stock(view, m)
    s, a = sku[seasonal], units[seasonal]
    rs, need = cl.receiver_need(view, m, s, c.HORIZON)
    i = int(np.flatnonzero(rs == h)[0])
    cells = np.flatnonzero((w.cell_store == h) & ~w.cell_outlet_transfer)
    cells = cells[op.seasonal_cell(w, cells)]
    everything = np.maximum(np.floor(forecast.ahead(view, cells, view.day, view.day + c.HORIZON)) - view.store_stock[cells]
                            - view.in_transit[cells], 0)
    return {"target": target, "km": float(w.distance_km[m, h]), "needed": int(np.minimum(need[i], a).sum()),
            "in_range": int(a[op.cell_table(w, h)[s] >= 0].sum()), "target_total_shortfall": int(everything.sum())}


def path_analysis(path: int) -> dict:
    w, t = sim.world(), sim.base(path)
    return analyse(w, t)


def analyse(w, t) -> dict:
    present = set(w.stores["store_id"])
    events = [e for e in c.EVENTS.values() if e.store in present]
    event = {sim.store_index(w, e.store): e for e in events}
    result = {e.store: {} for e in events}
    decision_monday = {}
    for m, e in event.items():
        if e.kind == c.CLOSURE:
            k = sim.decision_day(w, e)
            decision_monday[k + (7 - w.calendar["date"].iloc[k].dayofweek) % 7] = (m, e)
    lumoda_opening, lumoda_closure, lumoda_replenishment = (engine.lumoda(a) for a in ("opening", "closure", "replenishment"))

    def opening(view, m):
        result[event[m].store]["moment"] = opening_moment(t, view, m)
        return lumoda_opening(view, m)

    def closure(view, m):
        result[event[m].store]["moment"] = closure_moment(view, m)
        if event[m].store == SCENE[0]:
            result[SCENE[0]]["scene"] = _scene(view, m, SCENE[1])
        return lumoda_closure(view, m)

    def replenishment(view):
        if view.day in decision_monday:
            m, e = decision_monday[view.day]
            cells = np.flatnonzero((w.cell_store == m) & ~w.cell_outlet_transfer)
            seasonal = op.seasonal_cell(w, cells)
            expected = forecast.ahead(view, cells, view.day, forecast.closing_day(w, m))
            result[e.store]["decision"] = {
                "day": view.day, "closure": forecast.closing_day(w, m),
                "stock_seasonal": int(view.store_stock[cells][seasonal].sum()),
                "stock_continuity": int(view.store_stock[cells][~seasonal].sum()),
                "expected_seasonal": float(expected[seasonal].sum()), "expected_continuity": float(expected[~seasonal].sum()),
                "short": int(np.maximum(np.ceil(expected) - view.store_stock[cells] - view.in_transit[cells], 0).sum())}
        return lumoda_replenishment(view)

    policies = {a: Replayer(k) for a, k in t.record.items()}
    last = max(sim.event_day(w, e) for e in events) + 1
    engine.simulate(w, {**policies, "opening": opening, "closure": closure, "replenishment": replenishment}, last,
                    sim.demand_seed(t.path))
    # What Lumoda sent and sold from the decision to the closure
    v, s = t.tables["shipments"], t.tables["sales"]
    seasonal_s = w.options["seasonal"].to_numpy(dtype=bool)[w.sku_option]
    for m, e in event.items():
        if e.kind != c.CLOSURE:
            continue
        k, end = sim.decision_day(w, e), sim.event_day(w, e)
        x = v[(v["destination"] == m) & (v["day"] >= k) & (v["day"] < end) & (v["kind"].astype(str) == "replenishment")]
        y = s[(s["day"] >= k) & (s["day"] < end) & (w.cell_store[s["cell"].to_numpy()] == m) & (s["units"] > 0)]
        result[e.store]["between"] = {
            "sent_seasonal": int(x["units"][seasonal_s[x["sku"].to_numpy()]].sum()), "sent": int(x["units"].sum()),
            "sold": int(y["units"].sum())}
    return result


def lumoda_levels() -> dict:
    """Per event, in path order, Lumoda's own unmet demand."""
    w, result = sim.world(), {e: [] for e in c.EVENTS}
    for y in c.PATHS:
        t = sim.base(y)
        for e in c.EVENTS.values():
            b = t.run(e, w)
            result[e.store].append(metrics.unmet(t, b, w, e)
                                   | {"transfer_seasonal": metrics.level(b, w, e)["transfer_seasonal"]})
    return result


def main() -> None:
    LUMODA.write_text(json.dumps(lumoda_levels(), indent=1), encoding="utf-8")
    result = {str(y): path_analysis(y) for y in c.PATHS}
    FILE.write_text(json.dumps({"code": sim.code_digest(), "paths": result}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
