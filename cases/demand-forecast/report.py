"""The case's report: the source of every number in the articles and in the demo.

    ..\\..\\.venv\\Scripts\\python turkish_run.py
    ..\\..\\.venv\\Scripts\\python report.py --run output\\turkish_run > output\\report.txt

Input: `analysis.json` (written by `demand_forecast.analysis`, or by `turkish_run.py` from the Turkish edition's full run). It runs
nothing and reads no data. The published articles take their numbers from the Turkish edition's full run of the same case (its
`cikti/rapor.txt`); this report prints the same lines from the same run, in English.
"""

import argparse
import json
import sys
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "output"
CLOSED = ("SS24", "AW24", "SS25")
OPEN = "AW25"
SEASON = {"SS23": "first summer", "AW23": "first winter", "SS24": "second summer", "AW24": "second winter", "SS25": "third summer", "AW25": "third winter (half)"}
ARM_NAME = {
    "lumoda": "Lumoda's buy", "last_sales": "last year's sales", "last_growth": "last year's sales × growth", "rebuilt": "last year's rebuilt demand × growth",
    "tree": "tree model", "bias": "PLAN × ONE BIAS (headline)", "bias_category": "plan × bias per category", "x090": "Lumoda × 0.90", "x110": "Lumoda × 1.10 (cheap fix)",
    "x120": "Lumoda × 1.20", "x130": "Lumoda × 1.30", "x150": "Lumoda × 1.50 (added later)", "oracle_total": "knows the total demand (referee)",
    "oracle": "knows the category demand (referee)", "oracle_x120": "knows the category demand × 1.20 (referee, added later)",
}
STEP = {"last_year": "the same week of last year", "promotion": "+ promotions", "stores": "+ stores", "growth": "+ growth", "tree": "tree model", "plan": "Lumoda's budget",
        "target": "always the target for growth", "growth_known": "had growth been known", "tree_level_known": "tree, had the level been known"}
DEMO_ARMS = ("last_sales", "rebuilt", "bias", "x110")
ASKED = {"x090": "10% less asked for; ", "x110": "10% more asked for; ", "x120": "20% more asked for; ", "x130": "30% more asked for; ", "x150": "50% more asked for; "}
STORY = ("SS25", "Skirt")       # the scene of the story: the skirts of the third summer
BUY_RATIO = 0.93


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
    """(subcategory, arm) → the cards, with the digits the report prints. The total of the three seasons."""
    k, p = a["category"]["rows"], a["money"]["demo"]
    # The categories of all measured seasons: coats exist in winter only, shorts in summer only. The largest first; the order in
    # which the analysis wrote them (the Turkish edition's order of labels) settles a tie.
    found = list(dict.fromkeys(sub for arm in p.values() for sub in arm))
    subcategories = sorted({sub for s in CLOSED for sub in k[s]}, key=lambda sub: (-sum(k[s][sub]["true_demand"] for s in CLOSED if sub in k[s]), found.index(sub)))
    d = {}
    for sub in subcategories:
        g = sum(k[s][sub]["true_demand"] for s in CLOSED if sub in k[s])
        for arm in DEMO_ARMS:
            t = sum(k[s][sub][arm] for s in CLOSED if sub in k[s])
            d[sub, arm] = {"forecast_gap_pct": int(round(100 * (t / g - 1))), "initial_buy_gap_units": int(round(p[arm][sub]["initial"])),
                           "leftover_gap_mtry": round(p[arm][sub]["leftover"] / 1e6, 1) + 0.0, "gap_after_purchases_mtry": round(p[arm][sub]["net"] / 1e6, 1) + 0.0}
    return d


def report(a: dict) -> None:
    h = lambda x: f"{percent(x['error'], 1)} ({percent(x['bias'], 1, True)})"
    R = a["rebuilding"]

    section("SALES AND DEMAND", "The full-price period (from launch to markdown), seasonal products, units. sales = gross; true = the generator's hidden expected demand, "
            "at that day's promotion price (the measure only); ticket = had there been no promotion at all.",
            "rebuilt: sales = the product's weekly rate × the store's strength × the size's share × the days on the shelf; demand = had every place been on the shelf.")
    table(("season", "options", "sales", "returns", "net", "rebuilt", "true", "Lumoda's initial buy", "sales ÷ true", "net ÷ true", "rebuilt ÷ true", "share of time on shelf"),
          [(SEASON[s], x["options"], number(x["sales"]), number(x["returns"]), number(x["sales"] - x["returns"]), number(x["demand"]), number(x["true_demand"]), number(x["initial"]),
            percent(x["sales"] / x["true_demand"]), percent((x["sales"] - x["returns"]) / x["true_demand"]), percent(x["demand"] / x["true_demand"]), percent(x["shelf_share"]))
           for s, x in R.items()])
    print()
    table(("thousand units", "sales", "rebuilt", "true", "ticket", "Lumoda's plan", "added by promotions", "plan ÷ true", "plan ÷ ticket"),
          [(SEASON[s], *(number(x[col] / 1e3) for col in ("sales", "demand", "true_demand", "ticket")), number(x["initial"] / BUY_RATIO / 1e3),
            percent(x["true_demand"] / x["ticket"] - 1, 0, True), percent(x["initial"] / BUY_RATIO / x["true_demand"]), percent(x["initial"] / BUY_RATIO / x["ticket"])) for s, x in R.items()])
    print()
    table(("season", "category error: sales", "rebuilt", "error product by product: sales", "rebuilt"),
          [(SEASON[s], h(x["error_sales"]), h(x["error_demand"]), h(x["option_error_sales"]), h(x["option_error_demand"])) for s, x in R.items()])
    t = {col: sum(x[col] for x in R.values()) for col in ("sales", "returns", "demand", "true_demand", "ticket")}
    print(f"\n  Total of the five seasons: sales {number(t['sales'])}, returns {number(t['returns'])} ({percent(t['returns'] / t['sales'])}), rebuilt {number(t['demand'])}, "
          f"true {number(t['true_demand'])}; sales ÷ true {percent(t['sales'] / t['true_demand'])}, rebuilt ÷ true {percent(t['demand'] / t['true_demand'])}")
    print(f"  Return rate (all sales): online {percent(a['returns']['online'])}, stores {percent(a['returns']['store'], 1)}")
    o = a["example"]
    print(f"\n  Example: {o['name']} ({o['option_id']}): initial buy {number(o['initial'])}, sales {number(o['sales'])}, returns {number(o['returns'])}, rebuilt {number(o['demand'])}, "
          f"true {number(o['true_demand'])}, share of time on shelf {percent(o['shelf_share'])}")
    most = max(g for _, _, g in o["weeks"])
    print("    week: " + " ".join(f"{i + 1}:{number(s)} ({percent(g / most)})" for i, s, g in o["weeks"]) + "  (sales; in brackets the shelf presence, against the fullest week)")
    sub = STORY[1]
    print(f"\n  {sub}:")
    table(("season", "sales", "returns", "net", "rebuilt", "true", "initial buy"),
          [(SEASON[s], *(number(v) for v in (x["sales"], x["returns"], x["sales"] - x["returns"], x["demand"], x["true_demand"], x["initial"])))
           for s, x in ((s, R[s]["category"][sub]) for s in R if sub in R[s]["category"])])

    B = a["budget"]
    section("MONTHLY BUDGET", "Net units sold by month × channel × category; five months, the decision seven months ahead. Every cell: absolute error (bias of the total).")
    steps = list(STEP)
    table(("method", *(SEASON[s] for s in B), "all four"), [(STEP[k], *(h(x["error"][k]) for x in B.values()), h(a["budget_total"][k])) for k in steps])
    print()
    table(("season", "elasticity", "Black Friday", "growth used", "measured", "range of the monthly growth", "growth needed"),
          [(SEASON[s], number(x["elasticity"], 2), number(x["black_friday"], 1), percent(x["growth"] - 1, 1, True), "yes" if x["measured"] else "no, the target",
            f"{percent(min(x['monthly_growth'].values()), 1, True)} … {percent(max(x['monthly_growth'].values()), 1, True)}" if x["measured"] else "—",
            percent(x["needed_growth"] - 1, 1, True)) for s, x in B.items()])
    print("  Growth needed, by kind of product: " + "; ".join(
        f"{SEASON[s]} seasonal {percent(x['needed_by_kind'][0] - 1, 1, True)}, sold all year round {percent(x['needed_by_kind'][1] - 1, 1, True)} "
        f"(its share of last year's units {percent(x['continuity_share'])})" for s, x in B.items()))
    e = B["SS25"]["elasticity"]
    print(f"  In a promotion at 25% off, sales rise to {number(0.75 ** -e, 1)} times (elasticity {number(e, 2)}).")
    for s, x in B.items():
        if x["monthly_growth"]:
            print(f"  {SEASON[s]}, growth measured month by month: " + " ".join(percent(v, 1, True) for v in x["monthly_growth"].values()))
    for s, x in B.items():
        print(f"\n  {SEASON[s]}: bias of the total, month by month")
        table(("month", "actual", *(STEP[k] for k in steps[:6])), [(m[-2:], number(v["actual"]), *(percent(v[k] / v["actual"] - 1, 0, True) for k in steps[:6])) for m, v in x["months"].items()])
        print("   " + " | ".join(f"{'stores' if k == 'store' else k}: " + ", ".join(f"{STEP[q]} {percent(v[q] / v['actual'] - 1, 0, True)}" for q in ("last_year", "growth", "plan")) for k, v in x["channel"].items()))

    print("\n  Days with a promotion that covers the whole chain, this year (last year):")
    for s, x in a["promotion_days"].items():
        print(f"    {SEASON[s]}: " + ", ".join(f"month {m[-2:]}: {b} ({g})" for m, (b, g) in x.items()))

    K = a["category"]
    section("CATEGORY FORECAST", "Full-price demand per subcategory, absolute error against the hidden truth (bias of the total). In the last year's sales arms, sales net of returns.")
    sz = list(K["error"])
    table(("method", *(SEASON[s] for s in sz)), [(ARM_NAME[k], *(h(K["error"][s][k]) for s in sz)) for k in ARM_NAME])
    print("\n  Sensitivity: the same error against the units that would have been asked for had there been no promotion at all (demand at the ticket price)")
    table(("method", *(SEASON[s] for s in sz)), [(ARM_NAME[k], *(h(K["error_ticket"][s][k]) for s in sz)) for k in ARM_NAME])
    print()
    table(("buy, against Lumoda", *(SEASON[s] for s in sz)), [(ARM_NAME[k], *(number(K["purchases"][k][s] / K["purchases"]["lumoda"][s], 2) for s in sz)) for k in ARM_NAME])
    print()
    for s in sz:
        x, y = K["bias"][s], K["bias_range"][s]
        print(f"  The plan's bias at the {SEASON[s]} decision: one number {number(x['overall'], 3)}; season by season " + ", ".join(f"{SEASON[q]} {number(v, 2)}" for q, v in x["season"].items())
              + f"; by category lowest {y['lowest'][0]} {number(y['lowest'][1], 2)}, highest {y['highest'][0]} {number(y['highest'][1], 2)}")
    for s in sz:
        print(f"\n  {SEASON[s]}, category by category (thousand units)")
        q = ("lumoda", "last_sales", "rebuilt", "tree", "bias", "bias_category")
        table(("category", "true", *(ARM_NAME[k] for k in q)), [(sub, number(v["true_demand"] / 1e3, 1), *(number(v[k] / 1e3, 1) for k in q))
                                                             for sub, v in sorted(K["rows"][s].items(), key=lambda t: -t[1]["true_demand"])])

    if "money" not in a:
        return
    P = a["money"]
    section("MONEY", "net revenue − purchases, the gap against Lumoda, TRY million; the seasonal products of the three closed seasons, the median of five customer streams "
            "[lowest … highest], the number of streams that came out positive.",
            "Across the five streams the daily luck changes; the season's true demand is the same. leftover at cost: the goods unsold at the end of the season are written back at cost price.")
    table(("Lumoda", "revenue m", "purchases m", "initial buy", "RPT", "sold", "sold at full price"),
          [(SEASON[s], million(x["revenue"], 1, False), million(x["purchases"], 1, False), number(x["initial"]), number(x["repeat"]), number(x["sold"]), number(x["sold_full_price"])) for s, x in P["baseline"].items()])
    print(f"  Total of the three seasons: revenue {million(sum(P['baseline'][s]['revenue'] for s in CLOSED), 1, False)}, purchases {million(sum(P['baseline'][s]['purchases'] for s in CLOSED), 1, False)}, "
          f"the difference of the two {million(sum(P['baseline'][s]['revenue'] - P['baseline'][s]['purchases'] for s in CLOSED), 1, False)}")
    print()
    table(("arm", "NET", "range", "positive", *(SEASON[s] for s in CLOSED), "leftover at cost", "positive", "purchases", "revenue", "leftover", SEASON[OPEN], "products sold all year round", "whole chain"),
          [(ARM_NAME[k], million(x["closed"]["net"]["median"]), f"{million(x['closed']['net']['lowest'])} … {million(x['closed']['net']['highest'])}", f"{x['closed']['net']['positive']}/5",
            *(million(x[s]["net"]["median"]) for s in CLOSED), million(x["closed"]["net_leftover"]["median"]), f"{x['closed']['net_leftover']['positive']}/5",
            million(x["closed"]["purchases"]["median"]), million(x["closed"]["revenue"]["median"]), million(x["closed"]["leftover"]["median"]),
            million(x[OPEN]["net"]["median"]), million(x["continuity"]["net"]["median"]), million(x["whole_chain"]["net"]["median"])) for k, x in P["arm"].items()])
    print()
    table(("arm, gap in units", "initial buy", "RPT", "sold", "sold at full price"),
          [(ARM_NAME[k], *(number(x["closed"][col]["median"], 0, True) for col in ("initial", "repeat", "sold", "sold_full_price"))) for k, x in P["arm"].items()])
    print("\n  Supplier capacity cuts the increase: the increase asked for and how much the order really changed (three seasons, initial buy), and the net per piece changed:")
    initial = sum(P["baseline"][s]["initial"] for s in CLOSED)
    for k, x in P["arm"].items():
        o = x["closed"]
        print(f"    {ARM_NAME[k]}: {ASKED.get(k, '')}initial buy {percent(o['initial']['median'] / initial, 1, True)}, per piece changed TRY {number(o['net']['median'] / o['initial']['median'], 0, True)}")
    print("\n  Customers who moved to the products sold all year round (outside the measured seasons, the whole period; median [lowest … highest]) and the net gap of the whole chain "
          "(without the unfinished third winter):")
    for k, x in P["arm"].items():
        g = lambda o: f"{million(o['median'])} [{million(o['lowest'])} … {million(o['highest'])}], {o['positive']}/5"
        print(f"    {ARM_NAME[k]}: revenue {g(x['continuity']['revenue'])}; net {g(x['continuity']['net'])}; whole chain net {g(x['whole_chain']['net'])}, leftover at cost {g(x['whole_chain']['net_leftover'])}")
    print("\n  Leftover at cost, season by season:")
    table(("arm", *(SEASON[s] for s in CLOSED)), [(ARM_NAME[k], *(million(x[s]["net_leftover"]["median"]) for s in CLOSED)) for k, x in P["arm"].items()])
    pair = lambda x: "; ".join(f"{e} {million(x[col]['median'])} [{million(x[col]['lowest'])} … {million(x[col]['highest'])}], {x[col]['positive']}/5" for col, e in (("net", "net"), ("net_leftover", "leftover at cost")))
    print("\n  The gap between two arms on the same stream (median [lowest … highest], positive):")
    for name, x in P["pairs"].items():
        p, q = name.split("-")
        print(f"    {ARM_NAME[p]} − {ARM_NAME[q]}: " + pair(x))
    print("\n  The gap between two arms on the same stream over the whole chain (without the third winter):")
    for name, x in P["pairs_whole"].items():
        p, q = name.split("-")
        print(f"    {ARM_NAME[p]} − {ARM_NAME[q]}: " + pair(x))
    print("\n  The categories the gap comes from most (net, TRY m):")
    for k, v in P["concentration"].items():
        print(f"    {ARM_NAME[k]}: " + ", ".join(f"{sub} {million(x)}" for sub, x in v))

    season, sub = STORY
    print(f"\n  {sub}, {SEASON[season]} (the scene of the story); the gap against Lumoda, the median of five streams:")
    b = P["baseline_category"][season][sub]
    print(f"    Lumoda: initial buy {number(b['initial'])}, RPT {number(b['repeat'])}, sold {number(b['sold'])}, sold at full price {number(b['sold_full_price'])}, revenue {million(b['revenue'], 1, False)} m")
    table(("arm", "initial buy", "RPT", "sold", "sold at full price", "revenue m", "purchases m", "leftover m", "net m"),
          [(ARM_NAME[k], *(number(P["demo_season"][k][season][sub][col], 0, True) for col in ("initial", "repeat", "sold", "sold_full_price")),
            *(million(P["demo_season"][k][season][sub][col]) for col in ("revenue", "purchases", "leftover", "net"))) for k in P["arm"]])

    section("DEMO", "The total of the three seasons. forecast gap = forecast ÷ true demand − 1; the others against Lumoda, the median of five streams.")
    table(("category", "arm", "forecast gap", "initial buy gap", "leftover m", "net m"),
          [(sub, ARM_NAME[arm], number(v["forecast_gap_pct"], 0, True), number(v["initial_buy_gap_units"], 0, True), number(v["leftover_gap_mtry"], 1, True), number(v["gap_after_purchases_mtry"], 1, True))
           for (sub, arm), v in demo_rows(a).items()])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=OUTPUT, help="the folder that holds analysis.json")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    report(read(a.run))


if __name__ == "__main__":
    main(sys.argv[1:])
