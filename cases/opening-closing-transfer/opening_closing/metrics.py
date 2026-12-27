"""Arm − Lumoda. The whole chain, the event's window.

    net = Δ seasonal net revenue + Δ continuity (net revenue − cost of goods) − Δ transport

Seasonal goods have already been bought: every unit sold brings its revenue. A continuity unit that sells is bought again.
"""

import numpy as np

from opening_closing import constants as c
from opening_closing import simulation as sim
from opening_closing.delivery import returned_early

FIRST_DAYS = 84      # the new store's first 12 weeks
_TRANSFER_KIND = {c.OPENING: "opening_transfer", c.CLOSURE: "closure_transfer"}


def _attributes(w, event: c.Event):
    seasonal_o = w.options["seasonal"].to_numpy(dtype=bool)
    return seasonal_o[w.cell_option], seasonal_o[w.sku_option], sim.store_index(w, event.store)


def transport(shipments, w, package: c.CostPackage) -> dict:
    """Picking on every unit; carriage on every (day, source, destination) route that leaves a store; wear on goods that leave a
    store. Goods that leave the DC travel on the weekly lorry."""
    s = shipments[shipments["source"] != shipments["destination"]]
    m = s[s["source"] >= 0]
    cost_price = w.products["cost_price"].to_numpy(dtype=float)
    units = int(s["units"].sum())
    routes = len(m[["day", "source", "destination"]].drop_duplicates())
    wear = float((m["units"].to_numpy() * cost_price[m["sku"].to_numpy()]).sum()) * package.wear_rate
    return {"units": units, "routes": routes,
            "try": units * package.picking_unit_try + routes * package.carriage_route_try + wear}


def level(k: sim.Run, w, event: c.Event) -> dict:
    """A run's totals over the window."""
    seasonal_c, seasonal_s, m = _attributes(w, event)
    s = k.tables["sales"]
    cell, units, revenue = (s[a].to_numpy() for a in ("cell", "units", "revenue"))
    cost_price = w.products["cost_price"].to_numpy(dtype=float)[w.cell_sku[cell]]
    seasonal = seasonal_c[cell]
    store = w.cell_store[cell]
    gross = revenue - units * cost_price
    result = {
        "seasonal_revenue": float(revenue[seasonal].sum()), "seasonal_units": int(units[seasonal].sum()),
        "continuity_revenue": float(revenue[~seasonal].sum()), "continuity_profit": float(gross[~seasonal].sum()),
        "continuity_units": int(units[~seasonal].sum()),
        "store_revenue": np.bincount(store, weights=revenue, minlength=len(w.stores)),
        "store_seasonal_revenue": np.bincount(store[seasonal], weights=revenue[seasonal], minlength=len(w.stores)),
        "store_seasonal_units": np.bincount(store[seasonal], weights=units[seasonal], minlength=len(w.stores)),
    }
    for name, p in c.PACKAGES.items():
        result[f"transport_{name}"] = transport(k.tables["shipments"], w, p)["try"]
    v = k.tables["shipments"]
    result["routes"] = transport(v, w, c.PACKAGES["medium"])["routes"]
    result["shipped_units"] = int(v["units"].sum())
    opening = event.kind == c.OPENING
    o = v[(v["kind"].astype(str) == _TRANSFER_KIND[event.kind]) & ((v["destination"] == m) if opening else (v["source"] == m))]
    result["transfer"] = o
    o_seasonal = seasonal_s[o["sku"].to_numpy()]
    o_units = o["units"].to_numpy()
    other = (o["source"] if opening else o["destination"]).to_numpy()
    result["transfer_seasonal"] = int(o_units[o_seasonal].sum())
    result["transfer_continuity"] = int(o_units[~o_seasonal].sum())
    result["transfer_seasonal_stores"] = int(o_units[o_seasonal & (other >= 0)].sum())
    result["transfer_routes"] = len(np.unique(other[other >= 0]))
    return result


def unmet(t: sim.Base, k: sim.Run, w, event: c.Event) -> dict:
    """In the event's store: demand − sales from its own shelf (sales that came by substitution left out). For an opening the first
    84 days, for a closure from the decision to the closure. Demand is the same in every arm (the same customers, the same
    markdown)."""
    seasonal_c, _, m = _attributes(w, event)
    opening = event.kind == c.OPENING
    start = sim.event_day(w, event) if opening else k.start
    end = min(start + FIRST_DAYS, k.end) if opening else sim.event_day(w, event)
    result = {}

    def total(d):
        g, h = d["day"].to_numpy(), d["cell"].to_numpy()
        a = d["units"].to_numpy()
        v = (g >= start) & (g < end) & (w.cell_store[h] == m) & (a > 0)
        return np.array([a[v & seasonal_c[h]].sum(), a[v & ~seasonal_c[h]].sum()], dtype=np.int64)
    demand = total(t.demand)
    own = total(k.tables["sales"]) - total(k.tables["substitute_sales"])
    for i, name in enumerate(("seasonal", "continuity")):
        result[f"demand_{name}"] = int(demand[i])
        result[f"unmet_{name}"] = int(demand[i] - own[i])
    return result


def conservation(t: sim.Base, k: sim.Run, w, event: c.Event) -> None:
    """Is the run valid: the same as the base run before the decision; seasonal goods sold + left come from the same supply as the
    base run's; the closed store is empty."""
    b = t.run(event, w)
    label = f"{event.store}/{k.name}/p{k.path}"
    if k.before != b.before:
        raise RuntimeError(f"{label}: differs from the base run before the decision")
    if event.kind == c.OPENING and (n := returned_early(w, sim.store_index(w, event.store), k.tables["shipments"])):
        raise RuntimeError(f"{label}: {n} units arrived before the opening and went back to the DC")
    if k.closing_stock is None:
        return
    if (k.closing_stock < 0).any() or (k.closing_dc < 0).any():
        raise RuntimeError(f"{label}: negative stock")
    if event.kind == c.CLOSURE:
        m = sim.store_index(w, event.store)
        if k.closing_stock[w.cell_store == m].sum() != 0:
            raise RuntimeError(f"{label}: goods were left in the closed store")


def seasonal_holding(k: sim.Run, w) -> int:
    """Seasonal units sold in the window + left at its end (shelf, DC, in transit): must be the same in every arm."""
    seasonal_o = w.options["seasonal"].to_numpy(dtype=bool)
    s = k.tables["sales"]
    sold = s["units"].to_numpy()[seasonal_o[w.cell_option[s["cell"].to_numpy()]]].sum()
    return int(sold + k.closing_stock[seasonal_o[w.cell_option]].sum() + k.closing_dc[seasonal_o[w.sku_option]].sum())


GAPS = ("seasonal_revenue", "seasonal_units", "continuity_revenue", "continuity_profit", "continuity_units", "shipped_units", "routes",
        "transport_low", "transport_medium", "transport_high")


def measure(t: sim.Base, k: sim.Run, w, event: c.Event) -> dict:
    """A one-row result: the gaps (arm − Lumoda), the net gain, unmet demand, the breakdown of the transfer."""
    conservation(t, k, w, event)
    b = t.run(event, w)
    x, y = level(k, w, event), level(b, w, event)
    r = {"event": event.store, "arm": k.name, "path": k.path, "start": k.start, "end": k.end}
    r |= {f"d_{a}": x[a] - y[a] for a in GAPS}
    for p in c.PACKAGES:
        r[f"net_{p}"] = r["d_seasonal_revenue"] + r["d_continuity_profit"] - r[f"d_transport_{p}"]
    r["net_seasonal"] = r["d_seasonal_revenue"] - r["d_transport_medium"]
    r |= {a: x[a] for a in ("transfer_seasonal", "transfer_continuity", "transfer_seasonal_stores", "transfer_routes")}
    r |= unmet(t, k, w, event)
    # The roles of the stores: the event's store, the stores at the other end of the transfer, online, the rest
    m = sim.store_index(w, event.store)
    gap, gap_s = x["store_revenue"] - y["store_revenue"], x["store_seasonal_revenue"] - y["store_seasonal_revenue"]
    ends = x["transfer"]["source" if event.kind == c.OPENING else "destination"].to_numpy()
    ends = np.unique(ends[ends >= 0])
    online = (w.stores["type"] == "Online").to_numpy()
    role = np.full(len(w.stores), 3)
    role[online] = 2
    role[ends] = 1
    role[m] = 0
    for i, name in enumerate(("own", "other_end", "online", "rest")):
        r[f"d_revenue_{name}"] = float(gap[role == i].sum())
        r[f"d_seasonal_{name}"] = float(gap_s[role == i].sum())
    r["holding"] = seasonal_holding(k, w) if k.closing_stock is not None else None
    return r
