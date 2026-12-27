"""The case's report: the source of every number in the articles and in the demo.

    ..\\..\\.venv\\Scripts\\python turkish_run.py
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python report.py --run output\\turkish_run > output\\report.txt

Input: result.json (`opening_closing.game measure`), analysis.json and lumoda.json (`opening_closing.analysis`), other_end.json
(`opening_closing.other_end`), in the folder given with `--run` (default `output/`). Runs nothing.

The English edition makes no full run of this case: the folder is the Turkish full run's, put in this case's names by
`turkish_run.py`. The report has one line for every line of the Turkish `rapor.txt`, with the same numbers (`tests/test_parity.py`).
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

from opening_closing import constants as c
from opening_closing import simulation as sim
from opening_closing.game import CLOSURE_ARMS, HEADLINE, OPENING_ARMS, SEASON_START_ARMS, arms

OUTPUT = Path(__file__).resolve().parent / "output"
ARM_NAME = {"similar_dc": "work the need out properly, DC only", "reserve": "reserve a share at the DC",
            "rule": "DC + deep stores (rule)", "season_rule": "the same rule, looking to the end of the season",
            "valued_rule": "unit-by-unit value, by ranking",
            "capped_56": "with the fill cap, 56 days from the DC",
            "capped_value": "with the fill cap, 28 days from the DC", "opt": "DC + stores (programme)",
            "cut": "cut replenishment", "reduce": "reduce replenishment", "distribute": "keep replenishing, distribute the stock",
            "reduce_distribute": "reduce + distribute (rule)", "reduce_valued": "reduce + unit-by-unit value, by ranking",
            "reduce_opt": "reduce + distribute (programme)"}


def number(x: float, decimals: int = 0, sign: bool = False) -> str:
    x = round(float(x), decimals) + 0.0
    return ("−" if x < 0 else "+" if sign and x > 0 else "") + f"{abs(x):,.{decimals}f}"


def thousands(x: float) -> str:
    """TRY → thousand TRY, signed, a whole number."""
    return number(x / 1e3, 0, True)


def table(head: list[str], rows: list[list[str]]) -> None:
    width = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, *rows]:
        print("  " + "  ".join(str(x).ljust(n) if i == 0 else str(x).rjust(n) for i, (x, n) in enumerate(zip(r, width))))


class Data:
    def __init__(self, result: dict, analysis: dict):
        self.code = result["code"]
        self.printed_code = result.get("turkish_code", self.code)
        self.s = {(r["event"], r["arm"], r["path"]): r for r in result["rows"]}
        self.a = analysis["paths"]
        if analysis["code"] != self.code:
            raise RuntimeError("result.json and analysis.json come from different code")

    def paths(self, event: str, arm: str, field) -> list[float]:
        f = field if callable(field) else (lambda r: r[field])
        return [f(self.s[event, arm, y]) for y in c.PATHS if (event, arm, y) in self.s]

    def med(self, event, arm, field) -> float:
        return st.median(self.paths(event, arm, field))

    def total(self, events, arm, field) -> list[float]:
        """Per path, the sum over the events (the events are separate runs; the sum is not one run)."""
        return [sum(self.s[e, arm, y][field] for e in events) for y in c.PATHS]

    def moment(self, event, path=0, part="moment") -> dict:
        return self.a[str(path)][event][part]


def ahead(x: list[float]) -> str:
    return f"{sum(v > 0 for v in x)}/{len(x)}"


def window_text(v: Data, e: c.Event) -> str:
    r = next(r for r in v.s.values() if r["event"] == e.store)
    return f"window {r['end'] - r['start']} days"


OPENINGS = [e for e in c.EVENTS.values() if e.kind == c.OPENING and e.mid_season]
SEASON_START = [e for e in c.EVENTS.values() if e.kind == c.OPENING and not e.mid_season]
CLOSURES = [e for e in c.EVENTS.values() if e.kind == c.CLOSURE]


def net_field(kind: str) -> str:
    """The headline (R5, R7 of the design): for an opening seasonal revenue − transport; for a closure the profit on continuity
    products is in it too."""
    return "net_seasonal" if kind == c.OPENING else "net_medium"


def headline(v: Data, events, their_arms) -> None:
    for e in events:
        print(f"\n--- {e.name} [{e.store}], {window_text(v, e)} ---")
        rows = []
        for k in their_arms:
            n = v.paths(e.store, k, net_field(e.kind))
            other = v.paths(e.store, k, "net_medium" if e.kind == c.OPENING else "net_seasonal")
            continuity = v.paths(e.store, k, "d_continuity_profit")
            rows.append([ARM_NAME[k], thousands(st.median(n)), ahead(n), f"{thousands(min(n))}…{thousands(max(n))}",
                         thousands(v.med(e.store, k, "d_seasonal_revenue")), thousands(v.med(e.store, k, "d_transport_medium")),
                         number(v.med(e.store, k, "d_seasonal_units"), 0, True), thousands(st.median(continuity)),
                         f"{thousands(min(continuity))}…{thousands(max(continuity))}", thousands(st.median(other)), ahead(other)])
        table(["arm (thousand TRY; median of 5 paths)", "net", "ahead", "least…most", "seasonal revenue", "transport",
               "seasonal units", "continuity profit", "continuity least…most",
               "the other measure*", "ahead*"], rows)


DEMO_ARM = {c.OPENING: {"cheap": "reserve", "rule": "rule", "value": "capped_value"},
            c.CLOSURE: {"cheap": "reduce", "rule": "reduce_distribute", "value": "reduce_valued"}}
CHEAP_NAME = {c.OPENING: "set a share aside at the warehouse", c.CLOSURE: "reduce replenishment"}
DEMO_NOTE = {
    c.OPENING: {
        "lumoda": "The new store gets only what is left in the warehouse.",
        "cheap": "From the opening decision on, the new store's share is set aside at the warehouse and does not go to other stores.",
        "rule": "The warehouse gives first; stores that hold more than they need make up the rest of the seasonal stock.",
        "value": "Every unit goes where it will earn most by the end of the season; the new store does not open fuller than the chain's median store."},
    c.CLOSURE: {
        "lumoda": "Replenishment runs until the closure; what is left goes back to the warehouse.",
        "cheap": "The store is sent only what it will sell before it closes; what is left goes back to the warehouse.",
        "rule": "Replenishment is reduced and the seasonal stock goes to stores that need it; the rest goes to the outlet if the season has less than eight weeks left, otherwise to the warehouse.",
        "value": "Replenishment is reduced, and every seasonal unit goes to the store, the outlet or the warehouse, wherever it will earn most."}}


DEMO_NET = {c.OPENING: " Net is seasonal revenue less transport; the profit on the other products is shown separately. Every figure is the median of five scenarios.",
            c.CLOSURE: " Net adds the profit on the other products to seasonal revenue and takes off transport. Every figure is the median of five scenarios."}
DECISION_NAME = {"lumoda": "Lumoda's decision", "rule": "the eight-week rule", "value": "unit-by-unit value"}
HAPPENING = {c.OPENING: "is opening", c.CLOSURE: "is closing"}


def demo_rows(v: Data) -> dict:
    """(store, decision) → {card, verdict}; the median of five paths, each card on its own. The transfer of the Lumoda row comes
    from the base run."""
    result = {}
    for e in OPENINGS + CLOSURES:
        for decision in ("lumoda", "cheap", "rule", "value"):
            if decision == "lumoda":
                card = {"seasonal_moved": v.lumoda_transfer[e.store], "between_stores": 0, "event_routes": 0,
                        "seasonal_revenue_ktry": 0, "continuity_profit_ktry": 0, "transport_gap_ktry": 0, "net_gap_ktry": 0}
            else:
                k = DEMO_ARM[e.kind][decision]
                m = lambda a, b=1: round(v.med(e.store, k, a) / b)  # noqa: E731, B023
                card = {"seasonal_moved": m("transfer_seasonal"), "between_stores": m("transfer_seasonal_stores"),
                        "event_routes": m("transfer_routes"), "seasonal_revenue_ktry": m("d_seasonal_revenue", 1e3),
                        "continuity_profit_ktry": m("d_continuity_profit", 1e3), "transport_gap_ktry": m("d_transport_medium", 1e3),
                        "net_gap_ktry": m(net_field(e.kind), 1e3)}
            result[e.store, decision] = {"card": card, "verdict": {
                "word": f"{e.name} {HAPPENING[e.kind]}",
                "name": CHEAP_NAME[e.kind] if decision == "cheap" else DECISION_NAME[decision],
                "note": DEMO_NOTE[e.kind][decision] + ("" if decision == "lumoda" else DEMO_NET[e.kind])}}
    return result


def breakdown(v: Data) -> None:
    """Where the programme's gain comes from: the gap between arms, per path the sum over the events."""
    print("\n=== WHERE THE GAIN COMES FROM === (gap between arms; sum over the events, path median, thousand TRY)")
    rows = []
    a, k = [e.store for e in OPENINGS], [e.store for e in CLOSURES]
    for name, ids, net, x, y in (
            ("opening: Lumoda → rule (56 days)", a, "net_seasonal", None, "rule"),
            ("opening: rule → looking to the end of the season", a, "net_seasonal", "rule", "season_rule"),
            ("opening: → unit-by-unit value", a, "net_seasonal", "season_rule", "valued_rule"),
            ("opening: unit-by-unit value → fill cap (56 days from the DC)", a, "net_seasonal", "valued_rule", "capped_56"),
            ("opening: fill cap, 56 → 28 days from the DC", a, "net_seasonal", "capped_56", "capped_value"),
            ("opening: rule → value with the fill cap", a, "net_seasonal", "rule", "capped_value"),
            ("opening: unit-by-unit value → solver", a, "net_seasonal", "valued_rule", "opt"),
            ("closure: Lumoda → reduce", k, "net_medium", None, "reduce"),
            ("closure: reduce → distribute by the rule", k, "net_medium", "reduce", "reduce_distribute"),
            ("closure: reduce → distribute by unit-by-unit value", k, "net_medium", "reduce", "reduce_valued"),
            ("closure: unit-by-unit value → solver", k, "net_medium", "reduce_valued", "reduce_opt")):
        t = v.total(ids, y, net)
        if x:
            t = [p - q for p, q in zip(t, v.total(ids, x, net))]
        rows.append([name, thousands(st.median(t)), ahead(t), f"{thousands(min(t))}…{thousands(max(t))}"])
    table(["step", "extra net", "ahead", "least…most"], rows)
    print("\n  sum over the events, path median: units taken from stores, routes; who gained, who lost (seasonal revenue, thousand TRY)")
    rows = []
    for ids, ks in ((a, OPENING_ARMS), (k, CLOSURE_ARMS)):
        for arm in ks:
            m = lambda field: st.median(v.total(ids, arm, field))  # noqa: E731, B023
            rows.append([("opening: " if ids is a else "closure: ") + ARM_NAME[arm], number(m("transfer_seasonal_stores")),
                         number(m("transfer_routes")), thousands(m("d_seasonal_own")), thousands(m("d_seasonal_other_end")),
                         thousands(m("d_seasonal_online")), thousands(m("d_seasonal_rest"))])
    table(["arm", "units between stores/outlets", "routes", "the event's store", "those at the other end", "online", "the rest"], rows)


def report(v: Data) -> None:
    print("Opening and closing transfers — v4 report. Source: result.json, analysis.json.")
    print("Net (arm − Lumoda, the whole chain, from the decision day to the season's exit + 84 days): for an opening, seasonal net "
          "revenue − transport (R5); for a closure, seasonal net revenue + the profit on continuity products − transport (R7). The other "
          "measure*: for an opening with the continuity profit in it, for a closure without. A separate run per event; 5 paths, the "
          "median and in how many it is ahead.")
    p = c.PACKAGES["medium"]
    print(f"Transport: {number(p.picking_unit_try)} TRY picking per unit, {number(p.carriage_route_try)} TRY carriage per route, "
          f"wear of {number(p.wear_rate * 100)}% of cost on goods that leave a store. Thresholds: need horizon {c.HORIZON} days, "
          f"{c.CONTINUITY_HORIZON} days for continuity products, route threshold {c.ROUTE_THRESHOLD} units, remnants to the outlet at ≤ "
          f"{c.REMNANT_OUTLET_DAYS} days to the exit; rate of sale from the last {c.RATE_WINDOW} days.")

    print("\n=== NEED === (the opening moment, seasonal; path 0 and the median of the paths)")
    for e in OPENINGS + SEASON_START:
        a = v.moment(e.store)
        print(f"\n--- {e.name} [{e.store}]: {number(a['sqm'])} m²; similar store {a['similar_name']} [{a['similar']}], "
              f"{number(a['similar_sqm'])} m², {number(a['similar_km'])} km; the opening transfer is decided "
              f"{a['opening'] - a['day']} days before the opening ---")
        if "need_28" not in a:
            print("  no seasonal option that could be on the shelf that day")
            continue
        print(f"  seasonal options {a['seasonal_options']}; in the similar store {a['similar_options']} options, {number(a['similar_stock'])} units")
        table(["seasonal units, path 0", "28 days", "56 days"],
              [[name, number(a[f"{k}_28"]), number(a[f"{k}_56"])] for name, k in
               (("Lumoda's plan", "plan"), ("need from the similar store", "need"), ("true demand (the referee)", "actual"),
                ("of the plan, held at the DC", "plan_from_dc"), ("of the need, held at the DC", "from_dc"))])
        med = lambda k: st.median(v.moment(e.store, y)[k] for y in c.PATHS)  # noqa: E731
        for u in (28, 56):
            print(f"  error at option level (WAPE), {u} days, path median: plan {number(100 * med(f'wape_plan_{u}'))}%, "
                  f"similar store {number(100 * med(f'wape_need_{u}'))}%; total ÷ actual: plan "
                  f"{number(med(f'plan_{u}') / med(f'actual_{u}'), 2)}, similar {number(med(f'need_{u}') / med(f'actual_{u}'), 2)}")
        s = a["shortfall"]
        print(f"  of the 56-day need the DC cannot cover {number(s)} units; {number(a['shortfall_in_other_stores'])} of them are "
              f"on the shelves of other stores, {number(a['shortfall_surplus_elsewhere'])} are more than those stores' own 56 days")
        print(f"  the largest givers among {a['donor_candidates']} candidate donors: {' · '.join(number(x) for x in a['largest_givers'])} "
              f"units; over {c.ROUTE_THRESHOLD} units (before sharing) {a['over_threshold']} stores; of the same SKUs, these stores hold "
              f"{number(a['chain_store_stock'])}, the DC {number(a['dc_stock'])} units")

    print("\n=== UNMET === (the new store's first 84 days; demand − sales from its own shelf)")
    rows = []
    for e in OPENINGS + SEASON_START:
        ks = list(OPENING_ARMS) if e.mid_season else list(SEASON_START_ARMS)
        for k in ks:
            x = v.paths(e.store, k, lambda r: 100 * r["unmet_seasonal"] / r["demand_seasonal"])
            rows.append([e.name, ARM_NAME[k], number(st.median(x), 1) + "%", number(v.med(e.store, k, "demand_seasonal")),
                         number(v.med(e.store, k, "unmet_seasonal"))])
        rows.append([e.name, "Lumoda", number(st.median(v.lumoda_unmet[e.store]), 1) + "%", "", ""])
    table(["store", "arm", "seasonal unmet", "demand", "unmet units"], rows)

    print("\n=== OPENING ===")
    headline(v, OPENINGS, OPENING_ARMS)
    print("\n--- fill on the opening day: all the goods sent to the store ÷ the capacity on its card (path median); the chain's median and fullest store ---")
    rows = []
    for e in OPENINGS:
        capacity = v.moment(e.store)["capacity"]
        med = lambda a: st.median(v.moment(e.store, y)[a] for y in c.PATHS)  # noqa: E731, B023
        rows.append([e.name, number(capacity), number(med("fill_median"), 2), number(med("fill_max"), 2)]
                    + [number(v.med(e.store, k, lambda r: r["transfer_seasonal"] + r["transfer_continuity"]) / capacity, 2)
                       for k in OPENING_ARMS])
    table(["store", "capacity", "chain median", "fullest", *OPENING_ARMS], rows)
    print("\n--- the transfer broken down (path median): who gained, who lost (seasonal revenue, thousand TRY) ---")
    rows = []
    for e in OPENINGS:
        for k in OPENING_ARMS:
            m = lambda a: v.med(e.store, k, a)  # noqa: E731, B023
            rows.append([f"{e.name}, {ARM_NAME[k]}", number(m("transfer_seasonal")), number(m("transfer_seasonal_stores")),
                         number(m("transfer_routes")), thousands(m("d_seasonal_own")), thousands(m("d_seasonal_other_end")),
                         thousands(m("d_seasonal_online")), thousands(m("d_seasonal_rest"))])
    table(["event, arm", "seasonal units", "from stores", "routes", "the new store", "the givers", "online", "the rest"], rows)
    print("\n=== SEASON-START OPENINGS (for comparison) ===")
    headline(v, SEASON_START, SEASON_START_ARMS)

    print("\n=== FROM THE DECISION TO THE CLOSURE === (path 0; the median of the paths in brackets)")
    rows = []
    for e in CLOSURES:
        k, r = v.moment(e.store, 0, "decision"), v.moment(e.store, 0, "between")
        med = lambda p, a: st.median(v.moment(e.store, y, p)[a] for y in c.PATHS)  # noqa: E731, B023
        rows.append([e.name, str(k["closure"] - k["day"]), number(k["stock_seasonal"] + k["stock_continuity"]),
                     number(k["expected_seasonal"] + k["expected_continuity"]), number(k["short"]),
                     f"{number(r['sent'])} ({number(med('between', 'sent'))})", number(r["sent_seasonal"]),
                     f"{number(r['sold'])} ({number(med('between', 'sold'))})"])
    table(["store", "days (from the first Monday)", "on the shelf", "expected to sell", "shortfall of the SKUs the shelf will not cover",
           "sent by Lumoda", "seasonal part", "sold"], rows)
    print("\n  Unmet demand in the closing store from the decision to the closure, units (path median; seasonal + continuity)")
    rows = []
    for e in CLOSURES:
        rows.append([e.name, number(st.median(v.lumoda_closure[e.store]))] + [
            number(st.median(v.paths(e.store, k, lambda r: r["unmet_seasonal"] + r["unmet_continuity"])))
            for k in ("cut", "reduce")])
    table(["store", "Lumoda", "cut replenishment", "reduce replenishment"], rows)

    print("\n=== THE CLOSING DAY === (path 0)")
    for e in CLOSURES:
        a = v.moment(e.store)
        print(f"  {e.name} [{e.store}]: continuity {number(a['stock_continuity'])}, seasonal {number(a['stock_seasonal'])} units, {a['seasonal_options']} options, "
              f"{a['seasonal_skus']} SKUs, {number(a['list_value_mtry'], 2)} M TRY at list price; {' · '.join(map(str, a['days_left']))} days to the exit")
        largest = " · ".join(f"{name} {number(n)} units ({number(km)} km)" for name, n, km in a["largest_receivers"])
        print(f"    stores with a need {a['receiver_count']}; over {c.ROUTE_THRESHOLD} units {a['over_threshold']}; the largest receivers {largest}; "
              f"needed in the chain in total {number(a['needed_in_chain'])}; of the same SKUs at the DC {number(a['dc_same_skus'])}; "
              f"nearest outlet {a['outlet']} {number(a['outlet_km'])} km, could go there under the remnant rule {number(a['remnant_to_outlet'])}")

    print("\n=== CLOSURE ===")
    headline(v, CLOSURES, CLOSURE_ARMS)
    print("\n--- the transfer broken down (path median; seasonal revenue, thousand TRY) ---")
    rows = []
    for e in CLOSURES:
        for k in CLOSURE_ARMS:
            m = lambda a: v.med(e.store, k, a)  # noqa: E731, B023
            rows.append([f"{e.name}, {ARM_NAME[k]}", number(m("transfer_seasonal")), number(m("transfer_continuity")),
                         number(m("transfer_seasonal_stores")), number(m("transfer_routes")), number(m("d_shipped_units"), 0, True),
                         thousands(m("d_seasonal_own")), thousands(m("d_seasonal_other_end")), thousands(m("d_seasonal_online")),
                         thousands(m("d_seasonal_rest"))])
    table(["event, arm", "seasonal", "continuity", "to stores/outlets", "routes", "shipped in the chain", "the closing store",
           "the receivers", "online", "the rest"], rows)

    print("\n=== TOTAL === (the sum of the events' separate runs; path median, thousand TRY)")
    rows = []
    for name, events, ks in (("opening, 4 events", OPENINGS, OPENING_ARMS),
                             ("opening, the 3 events whose season has closed", [e for e in OPENINGS if e.store != "S044"], OPENING_ARMS),
                             ("closure, 4 events", CLOSURES, CLOSURE_ARMS)):
        for k in ks:
            ids = [e.store for e in events]
            net = net_field(events[0].kind)
            t = {a: v.total(ids, k, a) for a in ("net_low", "net_medium", "net_high", "net_seasonal", "d_seasonal_revenue",
                                                 "d_transport_medium", "d_continuity_profit", "d_transport_low", "d_transport_high")}
            other = "net_medium" if net == "net_seasonal" else "net_seasonal"
            low, high = t["net_low"], t["net_high"]
            if net == "net_seasonal":
                low, high = ([a - b for a, b in zip(t["d_seasonal_revenue"], t[f"d_transport_{x}"])] for x in ("low", "high"))
            rows.append([f"{name}: {ARM_NAME[k]}", thousands(st.median(t[net])), ahead(t[net]),
                         thousands(st.median(low)), thousands(st.median(high)), thousands(st.median(t["d_seasonal_revenue"])),
                         thousands(st.median(t["d_transport_medium"])), thousands(st.median(t["d_continuity_profit"])),
                         ahead(t["d_continuity_profit"]), thousands(st.median(t[other])), ahead(t[other])])
    table(["arm", "net", "ahead", "net, cheap transport", "net, dear transport", "seasonal revenue", "transport", "continuity profit",
           "continuity ahead", "the other measure*", "ahead*"], rows)

    breakdown(v)

    print("\n=== SENSITIVITY === (path 0; net, thousand TRY)")
    rows = []
    for e in OPENINGS + CLOSURES:
        k0 = HEADLINE[e.kind]
        n = net_field(e.kind)
        rows.append([e.name, thousands(v.s[e.store, k0, 0][n])]
                    + [thousands(v.s[e.store, k, 0][n]) for k in arms(e, "sensitivity")])
    table(["event", "56 days, 50 units", "28 days", "84 days", "25 units", "100 units"], rows)

    print("\n=== THE OTHER END === (seasonal units, path median: who gave the goods at an opening, who took them at a closure)")
    rows = []
    for e in c.EVENTS.values():
        for arm in OPENING_ARMS if e.kind == c.OPENING else CLOSURE_ARMS:
            r = [x for x in v.other_end["rows"] if x["event"] == e.store and x["arm"] == arm]
            if r:
                rows.append([f"{e.name}, {ARM_NAME[arm]}"] + [number(st.median(x[a] for x in r)) for a in ("dc", "stores", "outlet", "istanbul")]
                            + [", ".join(f"{name} {number(n)}" for name, n in r[0]["largest"][:3])])
    table(["event, arm", "DC", "stores", "outlet", "of these, in Istanbul", "largest (path 0)"], rows)
    print("\n  of the units asked of stores at an opening, those in SKUs the DC held as well (in the 7 days after the decision the DC "
          "sent that SKU to a store); sum over the 4 events, path median")
    rows = []
    for arm in ("rule", "season_rule", "valued_rule", "capped_56", "capped_value", "opt"):
        r = [[x for x in v.other_end["rows"] if x["arm"] == arm and x["path"] == y and x["event"] in {e.store for e in OPENINGS}]
             for y in c.PATHS]
        rows.append([ARM_NAME[arm], number(st.median(sum(x["stores"] + x["outlet"] for x in q) for q in r)),
                     number(st.median(sum(x["also_in_dc"] for x in q) for q in r)),
                     number(st.median(100 * sum(x["also_in_dc"] for x in q) / sum(x["stores"] + x["outlet"] for x in q) for q in r)) + "%"])
    table(["arm", "from stores", "also at the DC", "share"], rows)
    print("  seasonal options in the range on the opening day: " + "; ".join(
        f"{c.EVENTS[m].name} {x['options']}, exiting within a month {x['exiting_within_a_month']}, {x['earliest']} days to the first exit"
        for m, x in v.other_end["season_start"].items()))

    print("\n=== THE SCENE === (path 0)")
    s, k, a = v.moment("S077", 0, "scene"), v.moment("S077"), v.moment("S037")
    print(f"  On its closing day Kars 1 has {number(k['stock_seasonal'] + k['stock_continuity'])} units on the shelf: {number(k['stock_seasonal'])} seasonal, "
          f"{number(k['stock_continuity'])} continuity. Antalya 1 opened {k['day'] - a['opening']} days earlier, {number(s['km'])} km away. Of Kars's seasonal goods "
          f"{number(s['in_range'])} are in Antalya's range, and it needs {number(s['needed'])} units; Antalya's "
          f"56-day seasonal shortfall that day is {number(s['target_total_shortfall'])} units")

    print("\n=== DEMO === (the median of five paths, each column on its own; thousand TRY)")
    table(["store, decision", "seasonal moved", "between stores", "routes", "seasonal revenue", "continuity profit", "transport", "net"],
          [[f"{c.EVENTS[m].name}, {k}"] + [number(x, 0, a.endswith("_ktry")) for a, x in s_["card"].items()]
           for (m, k), s_ in demo_rows(v).items()])

    print("\n=== CONSERVATION ===")
    print(f"  {len(v.s)} runs measured; in every one the sales and shipments before the decision are Lumoda's (a run that fails is not measured)")
    for e in c.EVENTS.values():
        for y in c.PATHS:
            if len({r["holding"] for r in v.s.values() if r["event"] == e.store and r["path"] == y}) > 1:
                raise RuntimeError(f"{e.store} p{y}: the seasonal supply differs between arms")
    print("  in every event and path the seasonal goods sold + left are the same between arms, to the unit")
    print(f"  code digest {v.printed_code[:12]}")


def read(run: Path = OUTPUT) -> Data:
    def load(name):
        return json.loads((Path(run) / name).read_text(encoding="utf-8"))
    v = Data(load("result.json"), load("analysis.json"))
    if v.code != sim.code_digest():
        raise RuntimeError("result.json is not from today's code: python -m opening_closing.game measure, or turkish_run.py")
    v.other_end = load("other_end.json")
    if v.other_end["code"] != v.code:
        raise RuntimeError("other_end.json is not from today's code: python -m opening_closing.other_end")
    lum = load("lumoda.json")
    v.lumoda_unmet = {m: [100 * x["unmet_seasonal"] / x["demand_seasonal"] for x in d] for m, d in lum.items()}
    v.lumoda_closure = {m: [x["unmet_seasonal"] + x["unmet_continuity"] for x in d] for m, d in lum.items()}
    v.lumoda_transfer = {m: round(st.median(x["transfer_seasonal"] for x in d)) for m, d in lum.items()}
    return v


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=OUTPUT, help="the folder of the four result files")
    report(read(p.parse_args(argv).run))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
