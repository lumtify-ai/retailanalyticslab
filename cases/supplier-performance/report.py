"""The case's report: the source of every number in the articles and in the demo.

    ..\\..\\.venv\\Scripts\\python turkish_run.py
    ..\\..\\.venv\\Scripts\\python report.py --run output\\turkish_run > output\\report.txt

Input: `analysis.json` (written by `supplier_performance.analysis`, or by `turkish_run.py` from the Turkish edition's full run). It
runs nothing and reads no data. The published articles take their numbers from the Turkish edition's full run of the same case (its
`cikti/rapor.txt`); this report prints the same lines from the same run, in English.
"""

import argparse
import json
import sys
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "output"
ARM_NAME = {
    "lumoda": "Lumoda's habit", "raw": "cheapest on average", "score": "the 100-point scorecard", "narrow": "cheapest like for like (proven)",
    "wide": "cheapest like for like (proven + specialist)", "total": "TOTAL COST (headline)", "total_narrow": "total cost (proven only)",
    "domestic": "domestic first (control)", "lumoda_no_far_repeat": "same supplier, no repeat order to the Far East",
    "wide_no_far_repeat": "cheapest like for like + no repeat order to the Far East",
    "total_no_far_repeat": "total cost + no repeat order to the Far East (added later)",
    "oracle_price": "truly cheapest (referee)", "oracle_total": "total cost, with the true values (referee)",
}
DEMO_ARMS = ("raw", "narrow", "total", "lumoda_no_far_repeat")
ORIGINS = ("Domestic", "Nearshore", "Far East")
SEASONS = ("AW24", "SS25", "AW25")


def number(x: float, decimals: int = 0, sign: bool = False) -> str:
    x = round(float(x), decimals) + 0.0
    return ("−" if x < 0 else "+" if sign and x > 0 else "") + f"{abs(x):,.{decimals}f}"


def percent(x: float, decimals: int = 0, sign: bool = False) -> str:
    return number(100 * x, decimals, sign) + "%"


def million(x: float, decimals: int = 1, sign: bool = True) -> str:
    return number(x / 1e6, decimals, sign)


def table(head, rows) -> None:
    rows = [[str(x) for x in r] for r in rows]
    width = [max(len(r[i]) for r in [list(head), *rows]) for i in range(len(head))]
    for r in [list(head), *rows]:
        print("  " + "  ".join(x.ljust(n) if i == 0 else x.rjust(n) for i, (x, n) in enumerate(zip(r, width))))


def section(name: str, *notes: str) -> None:
    print(f"\n{name}\n{'=' * len(name)}")
    for s in notes:
        print(s)


def read(run: Path = OUTPUT) -> dict:
    return json.loads((Path(run) / "analysis.json").read_text(encoding="utf-8"))


def demo_rows(a: dict) -> dict:
    """(subcategory, arm) → the cards, with the digits the report prints."""
    subcategories = [k for k, _ in sorted(a["demo"]["total"].items(), key=lambda x: -x[1]["options"])]
    return {(sub, arm): {"purchases_gap_mtry": round(a["demo"][arm][sub]["purchases"]["median"] / 1e6, 1) + 0.0,
                         "revenue_gap_mtry": round(a["demo"][arm][sub]["revenue"]["median"] / 1e6, 1) + 0.0,
                         "gap_after_purchases_mtry": round(a["demo"][arm][sub]["net"]["median"] / 1e6, 1) + 0.0,
                         "repeat_gap_units": int(round(a["demo"][arm][sub]["repeat"]["median"]))}
            for sub in subcategories for arm in DEMO_ARMS}


def report(a: dict) -> None:
    k, f, h, s = a["scorecard"], a["price"], a["speed"], a["result"]

    section("DATA", f"18 suppliers; {number(a['orders_total'])} orders in the whole data. Deliveries planned before the decision day and on the "
                    f"scorecard: {number(k['deliveries'])}, {number(k['units'])} units.",
            f"Seasonal options decided: {a['decision_options']}; in the two measured seasons {s['options']['measured']}. Number of paths {a['paths']}.")

    section("SCORECARD", "deviation = actual − planned (days). 'past launch' = the share of deliveries more than 7 days late. "
                         "defective = defective units ÷ units delivered.")
    table(("supplier", "origin", "deliveries", "units", "avg deviation", "max", "late", "past launch", "avg overrun days", "defective", "wrong denominator", "score"),
          [(r["name"], r["origin"], number(r["deliveries"]), number(r["units"]), number(r["deviation"], 1), number(r["max_deviation"]), percent(r["late_share"]),
            percent(r["past_launch"]), number(r["overrun_days"], 1), percent(r["defect_rate"], 1), percent(r["wrong_rate"]), number(r["score"])) for r in k["rows"]])
    print()
    table(("origin", "deliveries", "avg deviation", "max", "defective", "initial orders", "initial orders arriving after launch"),
          [(m, number(d["deliveries"]), number(d["deviation"], 1), number(d["max"]), percent(d["defective"], 1), number(k["initial_order"][m]["n"]),
            percent(k["initial_order"][m]["past_launch"])) for m, d in k["origin"].items()])
    e = k["overflow_example"]
    print(f"\n  Defective across the chain: {number(k['defective'])} units, {percent(k['defect_rate'], 1)}. Deliveries whose defective units look larger "
          f"than the sample: {percent(k['overflow_share'])}")
    print(f"  An example delivery: {number(e['units'])} units, sample {number(e['sample_size'])}, defective {number(e['defective'])} (divided by the sample "
          f"{percent(e['defective'] / e['sample_size'])}, divided by the delivery {percent(e['defective'] / e['units'], 1)})")
    print(f"  Rank agreement with the hidden profile (1 = the same order): delay {number(k['agreement']['deviation'], 2)}, defective "
          f"{number(k['agreement']['defective'], 2)}, defective with the wrong denominator {number(k['agreement']['wrong'], 2)}")
    print(f"  Delay order from the origin average alone, without looking at a single delivery {number(k['agreement']['origin_only'], 2)}; with the whole "
          f"record, inside the Far East {number(k['agreement']['deviation_far'], 2)}")
    table(("first deliveries", "delay agreement", "inside the Far East only", "defective agreement", "suppliers with this many deliveries"),
          [(n, number(d["deviation"], 2), number(d["deviation_far"], 2), number(d["defective"], 2), d["enough"]) for n, d in k["learning"].items()])

    defect = {r["name"]: r["defect_rate"] for r in k["rows"]}
    section("LIKE-FOR-LIKE PRICE", "saleable unit = like-for-like ÷ (1 − defect rate).",
            f"{f['model']} model × supplier pairs. like-for-like = what the supplier charges for the same product (1 = average); truth = the hidden "
            "cost multiplier ÷ its average.",
            f"Specialist discount {percent(1 - f['specialism'], 1)} (its truth in the hidden record {percent(1 - f['specialism_truth'])}); the unexplained "
            f"movement in a model's price {percent(f['noise'])}.")
    table(("supplier", "origin", "models", "average cost price TRY", "like-for-like", "± error", "saleable unit", "truth"),
          [(r["name"], r["origin"], r["model"], number(r["raw"]), number(r["like_for_like"], 2), number(r["error"], 2),
            number(r["like_for_like"] / (1 - defect[r["name"]]), 2), number(r["truth"], 2)) for r in sorted(f["rows"], key=lambda r: r["raw"])])
    print(f"\n  Rank agreement with the true cost: average cost price {number(f['agreement']['raw'], 2)}, like-for-like price "
          f"{number(f['agreement']['like_for_like'], 2)}")
    print(f"  Bridge sets ({len(f['bridges'])}): " + " | ".join(f"{len(x)}: {', '.join(x)}" for x in f["bridges"]))
    print("  Subcategories with a single proven supplier: " + ", ".join(f["single_supplier"]))
    table(("subcategory", "supplier", "models", "like-for-like multiplier for the same product"),
          [(sub, r["name"], r["model"], number(r["multiplier"], 2)) for sub, x in f["by_subcategory"].items() for r in x])

    section("SPEED", f"Closed full seasons: {len(h['seasons'])}. gain = the extra sales the repeat order brought − its cost; ratio = gain ÷ value of "
                     "the initial buy.")
    table(("origin", "wave", "options", "with repeat", "repeat units", "extra sold", "share sold", "repeat cost m", "gain m", "initial buy m", "ratio"),
          [(r["origin"], r["wave"], r["options"], r["with_repeat"], number(r["repeat_units"]), number(r["extra_units"]),
            percent(r["extra_units"] / r["repeat_units"]) if r["repeat_units"] else "—",
            million(r["repeat_cost"], 1, False), million(r["gain"]), million(r["initial_value"], 1, False), percent(r["ratio"], 1, True)) for r in h["cells"]])
    for m in ORIGINS:
        x = [r for r in h["cells"] if r["origin"] == m]
        top = {q: sum(r[q] for r in x) for q in ("options", "with_repeat", "repeat_units", "extra_units", "gain", "initial_value")}
        print(f"  {m}: {top['with_repeat']} of {top['options']} options had a repeat order, {number(top['repeat_units'])} units; sold "
              f"{percent(top['extra_units'] / top['repeat_units'])}; gain TRY {million(top['gain'])} million, {percent(top['gain'] / top['initial_value'], 1, True)} "
              "of the initial buy")
    print("  Stated repeat lead time (weeks): " + ", ".join(f"{m} {low}–{high}" for m, (low, high) in h["repeat_order_weeks"].items()))
    print("  Overrun on the scorecard × cost per day: "
          + ", ".join(f"{r['name']} {percent(r['overrun_days'] * h['per_day']['per_day'], 1)}" for r in k["rows"] if r["overrun_days"] > 0))
    g, gg = h["late_arrivals"], h["per_day"]
    print(f"\n  Initial orders from the Far East: on time {g['on_time']['n']} options, {percent(g['on_time']['p28'])} of the initial buy sold in the first "
          f"28 days, {percent(g['on_time']['all'])} by the end;")
    print(f"  arriving after launch {g['late']['n']} options: {percent(g['late']['p28'])} and {percent(g['late']['all'])}")
    print(f"  The upper-limit cost of one day late, against the product's cost price {percent(gg['per_day'], 1)}: the share of the first 28 days "
          f"{percent(gg['first28_share'])}, average before the markdown TRY {number(gg['price_before'])}, after TRY {number(gg['price_after'])}, cost price "
          f"TRY {number(gg['cost'])}")

    section("ASSIGNMENT", "changed = the share of options that go to a different supplier from Lumoda's (the decision of the three seasons)")
    table(("arm", "changed", *ORIGINS), [(ARM_NAME[x], percent(v["changed"]), *(percent(v["origin"].get(m, 0)) for m in ORIGINS)) for x, v in a["assignment"].items()])
    for x in ("lumoda", "narrow", "total"):
        print(f"\n  {ARM_NAME[x]}")
        for sub, v in a["assignment"][x]["by_subcategory"].items():
            print(f"    {sub:<11} " + ", ".join(f"{t} {n}" for t, n in v.items()))

    q = a["candidates"]
    print(f"\n  Candidates per option: proven {number(q['candidates_narrow'], 1)}, proven + specialist {number(q['candidates_wide'], 1)}; options with a "
          f"single proven candidate (or none) {percent(q['single_candidate_narrow'])}")
    table(("arm", "going to a supplier unproven in that subcategory", "neither proven nor specialist", "suppliers given work", "supplier × season at full capacity"),
          [(ARM_NAME[x], percent(v["unproven"]), percent(v["not_candidate"]), v["suppliers"], f"{v['full']}/{v['cells']}") for x, v in q["arm"].items()])

    e = a["example"]
    y = lambda x, sign=False: number(100 * x, 0, sign)
    section("EXAMPLE", f"{e['subcategory']}: the cost of a product an average supplier makes for TRY 100, item by item (TRY). speed = what the repeat "
                       "order returned in the past, taken off the total.",
            "The waves of the options decided: " + ", ".join(f"wave {d}: {n}" for d, n in sorted(e["wave"].items())))
    table(("supplier", "origin", "models", "proven", "like-for-like", "defective", "delay", "speed 1", "speed 2", "speed 3", "total 1", "total 2", "total 3"),
          [(r["name"], r["origin"], r["model"], "yes" if r["proven"] else "no", y(r["like_for_like"]), y(r["defective"], True), y(r["late"], True),
            *(y(r["speed"][d], True) for d in "123"), *(y(r["total"][d]) for d in "123")) for r in e["rows"]])

    l = s["arm"]["lumoda"]["measured"]
    section("RESULT", "The two completed seasons, decision options; the median of the five paths, TRY million, against Lumoda. plus = the number of "
                      "paths where the gap is positive.",
            f"Lumoda: revenue {million(l['revenue']['level'], 0, False)}, purchases {million(l['purchases']['level'], 0, False)}, revenue − purchases "
            f"{million(l['net']['level'], 0, False)}; cost of defective goods {million(l['defective_try']['level'], 1, False)}; repeat "
            f"{number(l['repeat']['level'])} units; initial orders arriving after launch {number(l['late']['level'])} options")
    row = lambda x, d: (ARM_NAME[x], million(d["purchases"]["median"]), million(d["revenue"]["median"]), million(d["net"]["median"]), f"{d['net']['plus']}/5",
                        million(min(d["net"]["paths"])), million(max(d["net"]["paths"])), percent(d["net"]["median"] / l["net"]["level"], 1, True),
                        million(d["defective_try"]["median"]), number(d["repeat"]["median"], 0, True), number(d["late"]["median"], 0, True))
    table(("arm", "purchases", "revenue", "revenue − purchases", "plus", "min", "max", "against Lumoda", "defective cost", "repeat units", "late"),
          [row(x, v["measured"]) for x, v in s["arm"].items() if x != "lumoda"])
    print("\n  The gap between two arms (revenue − purchases, on the same path):")
    table(("arm | minus arm", "median", "plus", "first season", "second season", "third (half)"),
          [(" | ".join(ARM_NAME[y] for y in x.split("|")), million(v["median"]), f"{v['plus']}/5", *(million(v["seasons"][z]) for z in SEASONS)) for x, v in s["pairs"].items()])
    print("\n  Leftover stock: worth nothing in the measure. Alongside, what the gap would be if it were counted at cost price (an upper limit), against "
          "Lumoda, TRY million:")
    table(("arm", "leftover stock (at cost)", "gap, leftover at nothing", "gap, leftover at cost", "leftover in the third season", "third, leftover at nothing",
           "third, leftover at cost", "repeat units to the Far East"),
          [(ARM_NAME[x], million(v["measured"]["leftover_try"]["level"], 1, False), million(v["measured"]["net"]["median"]), million(v["measured"]["net_with_leftover"]["median"]),
            million(v["AW25"]["leftover_try"]["level"], 1, False), million(v["AW25"]["net"]["median"]), million(v["AW25"]["net_with_leftover"]["median"]),
            number(v["measured"]["far_repeat"]["level"])) for x, v in s["arm"].items()])
    print("\n  Season by season and outside the measure (revenue − purchases). The third season's data is cut before the season ends; for products outside "
          "the decision revenue − purchases also carries the period's change in stock.")
    table(("arm", "first season", "second season", "third (half)", "outside the decision"),
          [(ARM_NAME[x], *(million(v[z]["net"]["median"]) for z in (*SEASONS, "outside_decision"))) for x, v in s["arm"].items() if x != "lumoda"])
    print("\n  If the defective goods were not paid for (revenue − purchases + cost of defective goods):")
    table(("arm", "gap"), [(ARM_NAME[x], million(v["measured"]["net"]["median"] + v["measured"]["defective_try"]["median"])) for x, v in s["arm"].items() if x != "lumoda"])

    section("BREAKDOWN", "The two completed seasons, TRY million, the median of the five paths.")
    for x, d in a["breakdown"].items():
        print(f"\n  {ARM_NAME[x]}: {d['changed']} options changed supplier")
        table(("origin to origin", "options", "purchases", "revenue", "revenue − purchases", "repeat units"),
              [(m.replace(">", " → "), v["n"], million(v["purchases"]), million(v["revenue"]), million(v["net"]), number(v["repeat"], 0, True)) for m, v in d["origin"].items()])
        table(("subcategory", "purchases", "revenue", "revenue − purchases", "plus", "repeat units"),
              [(m, million(v["purchases"]), million(v["revenue"]), million(v["net"]), f"{v['net_plus']}/5", number(v["repeat"], 0, True))
               for m, v in sorted(d["by_subcategory"].items(), key=lambda q: -q[1]["net"])])

    section("SCENE", f"The moves inside a subcategory made by '{ARM_NAME[a['scene']['arm']]}' (the two completed seasons). unit = the average cost price "
                     "of the initial buy, TRY.")
    table(("subcategory", "old", "new", "options", "unit old", "unit new", "purchases", "repeat cost", "revenue", "revenue − purchases", "plus", "repeat old",
           "repeat new", "late old", "late new"),
          [(r["subcategory"], r["old"], r["new"], r["n"], number(r["unit_old"]), number(r["unit_new"]), million(r["gap"]["purchases"]["median"]),
            million(r["gap"]["repeat_try"]["median"]), million(r["gap"]["revenue"]["median"]), million(r["gap"]["net"]["median"]),
            f"{r['gap']['net']['plus']}/5", number(r["gap"]["repeat"]["level"] - r["gap"]["repeat"]["median"]), number(r["gap"]["repeat"]["level"]),
            number(r["gap"]["late"]["level"] - r["gap"]["late"]["median"]), number(r["gap"]["late"]["level"]))
           for r in a["scene"]["rows"]])

    section("ONE MODEL", "What is left when the model that adds most to the result in its own direction (all its colours) is taken out (revenue − "
                         "purchases, TRY million). better = the options that come out better than Lumoda's, on the median of the five paths.")
    table(("set", "options", "moved or sold differently", "better", "gap", "model", "subcategory", "colours", "cost price TRY", "the model's share",
           "without the model", "plus"),
          [({"narrow": ARM_NAME["narrow"], "wide": ARM_NAME["wide"], "total": ARM_NAME["total"], "scene": "the story's dresses"}[x], v["options"], v["moved"],
            v["better"], million(v["whole"]), v["model"], v["subcategory"], v["colours"], number(v["cost"]),
            million(v["share"]), million(v["rest"]), f"{v['rest_plus']}/5") for x, v in a["one_model"].items()])
    print("  Options that come out better among the story's dresses, path by path: " + ", ".join(str(x) for x in a["one_model"]["scene"]["better_paths"]))

    q = a["capacity"]
    section("CAPACITY", "In the main runs capacity limits the initial order only. Two measured seasons, 36 supplier × season; medians.")
    table(("arm", "initial + repeat over capacity", "repeat units above capacity", "all repeat units", "share"),
          [(ARM_NAME[x], number(v["over"]), number(v["excess"]), number(v["repeat"]), percent(v["excess"] / v["repeat"])) for x, v in q["main"].items()])
    print("\n  Sensitivity (added later): the repeat order takes room from the season capacity too, in every arm. Against the Lumoda of that world, TRY "
          "million:")
    names = {**ARM_NAME, "total_reserved": "total cost, keeping room for the repeat order from the start"}
    table(("arm", "purchases", "revenue", "revenue − purchases", "plus", "min", "max", "leftover at cost", "repeat units", "first season", "second season", "third (half)"),
          [(names[x], million(v["measured"]["purchases"]["median"]), million(v["measured"]["revenue"]["median"]), million(v["measured"]["net"]["median"]),
            f"{v['measured']['net']['plus']}/5", million(min(v["measured"]["net"]["paths"])), million(max(v["measured"]["net"]["paths"])),
            million(v["measured"]["net_with_leftover"]["median"]), number(v["measured"]["repeat"]["level"]), *(million(v[z]["net"]["median"]) for z in SEASONS))
           for x, v in q["arm"].items()])
    print(f"  Total cost keeping room − (cheapest like for like + no repeat order to the Far East): {million(q['reserved_vs_wide']['median'])}, "
          f"{q['reserved_vs_wide']['plus']}/5. {percent(q['reserved_assignment']['changed'])} of its assignment differs from the total cost's; "
          + ", ".join(f"{m} {percent(x)}" for m, x in q["reserved_assignment"]["origin"].items()))

    section("THE RULE'S OWN EXPECTATION", "The change in cost the total cost expects by its own measure, subcategory by subcategory (the two measured "
                                          "seasons, TRY million; minus is good), and the gap in revenue − purchases that happened.")
    table(("subcategory", "expected cost", "gap that happened"),
          [(x, million(v), million(a["breakdown"]["total"]["by_subcategory"][x]["net"])) for x, v in sorted(a["own_cost"].items(), key=lambda z: z[1])])

    section("SENSITIVITY", "The share of options whose supplier under the total cost changes when an assumption changes, and the domestic share (no run).")
    table(("assumption", "changed", "domestic share"),
          [({"no_delay_cost": "the cost of delay is nothing", "speed_half": "the speed table halved",
             "speed_one_and_half": "the speed table one and a half times"}[x], percent(v["changed"]), percent(v["domestic"])) for x, v in a["sensitivity"].items()])

    section("DEMO", "Subcategory × rule, the two completed seasons, against Lumoda, TRY million (the median of the five paths).")
    table(("subcategory", "rule", "purchases", "revenue", "revenue − purchases", "repeat units"),
          [(sub, ARM_NAME[arm], number(v["purchases_gap_mtry"], 1, True), number(v["revenue_gap_mtry"], 1, True), number(v["gap_after_purchases_mtry"], 1, True),
            number(v["repeat_gap_units"], 0, True)) for (sub, arm), v in demo_rows(a).items()])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=OUTPUT)
    report(read(p.parse_args(sys.argv[1:]).run))
