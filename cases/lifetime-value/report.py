"""The case's report: the source of every number in the articles and in the demo.

    ..\\..\\.venv\\Scripts\\python turkish_run.py
    ..\\..\\.venv\\Scripts\\python report.py --run output\\turkish_run > output\\report.txt

Input: `analysis.json` (written by `lifetime_value.analysis`, or by `turkish_run.py` from the Turkish edition's full run). It runs
nothing and reads no data. The published articles take their numbers from the Turkish edition's full run of the same case (its
`cikti/rapor.txt`); this report prints the same lines from the same run, in English.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lifetime_value import constants
from lifetime_value.constants import COSTS, GIFTS, WAITS

NAME = {"dice": "dice", "basket": "amount of the first basket (BASELINE)", "basket_contribution": "contribution of the first basket",
        "pieces": "number of items", "dearest": "dearest item (cheap fix)", "premium": "premium or not, then the amount (later)",
        "table": "TABLE: segment × discount (headline)", "tree": "tree model", "hidden": "tree + hidden type and rate (referee)",
        "knowing": "knowing the outcome", "spend": "spend up to that day", "table_came": "table × came again or not",
        "same": "the first year repeats as it is", "retained": "first year × the chain's retention share",
        "classic": "classic model (Pareto/NBD)", "retained_less_basket": "first year less the first basket × retention (later)"}
SEGMENT_NAME = {"entry": "entry", "mid": "mid", "premium": "premium"}
TYPE_NAME = {"family_shopper": "family shopper", "passer_by": "passer-by", "bargain_hunter": "bargain hunter", "classic_basics": "classic basics",
             "online_devotee": "online devotee", "premium_loyal": "premium loyal", "trend_hunter": "trend hunter"}
CHANNEL_NAME = {"store": "store", "online": "online"}
STATUS_NAME = {"new": "new", "came": "came", "absent": "absent"}


def number(x, decimals: int = 0, sign: bool = False) -> str:
    if abs(x) < 0.5 / 10 ** decimals:
        x = 0.0
    return ("−" if x < 0 else "+" if sign and x > 0 else "") + f"{abs(x):,.{decimals}f}"


def percent(x, decimals: int = 0, sign: bool = False) -> str:
    """A share (0 to 1) as a percentage."""
    return number(100 * x, decimals, sign) + "%"


def cell_label(k: str) -> str:
    a, b = k.split("|")[:2]
    return f"{SEGMENT_NAME[a]}, {'discounted' if b == 'discounted' else 'full price'}"


def summary(p, name: str, v: dict) -> None:
    p(f"  {name:<34} {number(v['n']):>8} people  first basket {number(v['basket']):>6} TRY (contribution {number(v['basket_contribution']):>6})  "
      f"remaining {number(v['remaining']):>6}  median {number(v['median']):>6}  did not come again {percent(v['absent']):>4}  visits {number(v['visits'], 1):>4}")


def read(run: Path | None = None) -> dict:
    return json.loads((Path(run or constants.OUTPUT) / "analysis.json").read_text(encoding="utf-8"))


def report(a: dict) -> None:
    p = print
    w = a["windows"]
    p("LIFETIME VALUE: report\n")
    p(f"The hidden record equals the published receipts exactly: {number(a['referee']['receipts'])} receipts, {a['referee']['difference']} differences.")
    p(f"Learning: {number(w['learning'])} new customers; measurement: {number(w['measurement'])} new customers, {number(w['weeks'], 1)} weeks, "
      f"{number(w['measurement'] / w['weeks'])} a week.")
    p("Contribution = net sales − cost of goods, returns taken off. Remaining = the contribution of the 364 days after the first day; the first "
      "basket is not in it. Amounts in TRY, per person.\n")

    v = a["value"]
    p("VALUE (the arrivals of one calendar year, followed for two years)\n=====")
    p(f"  {number(v['n'])} people. First basket {number(v['basket_revenue'])} TRY of revenue, {number(v['basket'])} TRY of contribution. "
      f"12 months {number(v['year1'])}, 24 months {number(v['year2'])}; the second year adds {number(v['year2'] - v['year1'])} "
      f"({percent((v['year2'] - v['year1']) / v['year2'])}), the first basket's share {percent(v['basket'] / v['year2'])}, the first year's share "
      f"{percent(v['year1'] / v['year2'])}.")
    p(f"  In 24 months through the till {number(v['gross24'])}, returns {number(v['returns24'])} ({percent(v['returns24'] / v['gross24'])}), "
      f"net revenue {number(v['revenue24'])}, cost of goods {number(v['revenue24'] - v['year2'])}, contribution {number(v['year2'])} "
      f"({percent(v['year2'] / v['revenue24'])} of net revenue).")
    p(f"  Median {number(v['median24'])}; below the mean {percent(v['below_mean'])}. Percentiles: "
      + ", ".join(f"{k}th {number(x)}" for k, x in v["percentiles"].items()) + ".")
    p("  Share of the total contribution: " + ", ".join(f"most valuable {k}% → {percent(x)}" for k, x in v["share"].items())
      + f". Did not come again: {percent(v['absent12'])} in 12 months, {percent(v['absent24'])} in 24 months.")
    p("  Slices of 73 days (contribution per person / share who came in the slice): "
      + "  ".join(f"{d['q'] + 1}: {number(d['contribution'])} / {percent(d['coming'])}" for d in v["slices"]) + "\n")

    p("FALLACY (rank correlation; measurement period)\n=======")
    for k, name in (("amount", "amount of the first basket"), ("contribution", "contribution of the first basket"), ("pieces", "number of items"),
                    ("dearest", "dearest item")):
        x = a["fallacy"][k]
        p(f"  {name:<32} first basket inside the target {number(x['inside'], 2)}, outside {number(x['outside'], 2)}")
    H = a["cells"]
    p("  By number of items:")
    for k, x in H["pieces"].items():
        summary(p, f"{k}{' or more' if k == '5' else ''} item{'' if k == '1' else 's'}", x)
    p("  Full-price premium, by number of items:")
    for k, x in H["premium_full_pieces"].items():
        summary(p, f"{k}{' or more' if k == '3' else ''} item{'' if k == '1' else 's'}", x)
    p("  The scene:")
    summary(p, "5+ items, not premium, mixed", H["scene"]["big_bag"])
    summary(p, "one item, full-price premium", H["scene"]["single"])
    q = H["scene"]
    p(f"  The single item's remaining value is {number(q['single']['remaining'] / q['big_bag']['remaining'], 1)} times the full basket's; the full "
      f"basket's amount is {number(q['big_bag']['basket'] / q['single']['basket'], 1)} times the single item's.")
    p("  Channel of the first purchase:")
    summary(p, "store", H["channel"]["store"])
    summary(p, "online", H["channel"]["online"])

    p("\nTABLE (six cells)\n=====")
    for d, name in (("learning", "learning"), ("measurement", "measurement")):
        p(f"  {name}:")
        for k, x in H[d].items():
            summary(p, cell_label(k), x)
    p("  Arrived on a discount − arrived at full price, remaining value:")
    for k, x in H["discount_gap"].items():
        p(f"    {SEGMENT_NAME[k]:<8} raw {number(x['raw'])} ({percent(x['raw'] / x['full'])}), with the hidden type held fixed {number(x['type_held'])} "
          f"({percent(x['type_held'] / x['full'])}); {percent(1 - x['type_held'] / x['raw'])} of the gap is who arrived "
          f"(with the type mix of the full-price arrivals {percent(1 - x['type_held_full'] / x['raw'])})")
    p("  Hidden types (referee): share within the cell")
    for k, x in H["types"].items():
        p(f"    {cell_label(k):<20} " + ", ".join(f"{TYPE_NAME[t]} {percent(z)}" for t, z in x.items()))
    for k, x in H["type_value"].items():
        summary(p, TYPE_NAME[k], x)

    L = a["list"]
    p("\nLIST (a fifth of each week's arrivals)\n=====")
    z = L["all"]
    p(f"  Everyone: {number(z['n'])} people, remaining total {number(z['total_mtry'], 1)} million TRY, per person {number(z['per_person'])}, "
      f"did not come again {percent(z['absent'])}.")
    for k, x in L["chosen"].items():
        p(f"  {NAME[k]:<40} {number(x['n'])} people  {number(x['total_mtry'], 1):>6} million TRY  per person {number(x['per_person']):>6}  "
          f"share of the total {percent(x['share']):>4}  did not come again {percent(x['absent']):>4}  rank correlation {number(L['correlation'][k], 2)}")
    for k, x in L["difference"].items():
        m, n = k.split(" − ")
        p(f"  {NAME[m]} − {NAME[n]}: {number(x['mtry'], 1, True)} million TRY (±{number(x['half_width'], 1)}), {percent(x['pct'] / 100, 1, True)}; "
          f"people on both lists {percent(x['shared'])}")
    x = L["chosen"]
    p(f"  The table closes {percent((x['table']['total_mtry'] - x['basket']['total_mtry']) / (x['knowing']['total_mtry'] - x['basket']['total_mtry']))} "
      "of the way from the baseline to knowing the outcome.")
    q = L["without_returns"]
    p(f"  Sensitivity: the returns of the first basket are in the target (per person {number(q['returns_per_person'])} TRY). Taken out: basket "
      f"{number(q['list']['basket'], 1)}, dearest item {number(q['list']['dearest'], 1)}, table {number(q['list']['table'], 1)} million TRY; "
      f"table − basket {percent(q['list']['table'] / q['list']['basket'] - 1, 1, True)}; the scene {number(q['single'])} / {number(q['big_bag'])} "
      f"({number(q['single'] / q['big_bag'], 1)} times); correlation amount {number(q['correlation']['amount'], 2)}, items "
      f"{number(q['correlation']['pieces'], 2)}.")
    for k, x in L["who_is_listed"].items():
        p(f"  Who is on the list, {NAME[k]}: premium {percent(x['premium'])}, discounted {percent(x['discounted'])}, items {number(x['pieces'], 1)}, "
          f"first basket {number(x['basket'])} TRY")
    p("  By month of arrival (million TRY; baseline / dearest item / table / tree): "
      + "  ".join(f"month {k}: " + " / ".join(number(x[m], 1) for m in ("basket", "dearest", "table", "tree")) for k, x in L["month"].items()))
    p("  Quarter by quarter (learning in each: the arrivals whose year had closed before it):")
    for k, x in a["quarters"].items():
        p(f"    quarter {k}: {number(x['n'])} people (learning {number(x['learning'])}); baseline {number(x['basket'], 1)}, dearest item "
          f"{number(x['dearest'], 1)}, table {number(x['table'], 1)} ({percent(x['table'] / x['basket'] - 1, 1, True)}), tree {number(x['tree'], 1)}")
    p(f"  Verdict (ahead in all three quarters and all six months): {'HELD' if a['verdict'] else 'DID NOT HOLD'}")

    p("\nWAITING (the same people, the decision n days later; remaining = days n+1 to 364)\n=======")
    B = a["waiting"]
    for n in map(str, WAITS):
        b = B[n]
        p(f"  day {n}: share of the 365 days' contribution already in {percent(b['elapsed_share'])}, remaining per person {number(b['per_person'])}, "
          f"total {number(b['total_mtry'], 1)} million TRY")
        for k in ("basket", "spend", "table", "table_came", "tree", "knowing"):
            if k in b["arms"]:
                x = b["arms"][k]
                p(f"      {NAME[k]:<38} {number(x['total_mtry'], 1):>6} million TRY  per person {number(x['per_person']):>6}  "
                  f"share of the remaining {percent(x['share']):>4}  did not come again {percent(x['absent']):>4}  rank correlation "
                  f"{number(b['correlation'][k], 2)}")
        if "came" in b:
            p(f"      came again {percent(b['came_share'])}")
            summary(p, "    came again", b["came"])
            summary(p, "    not yet", b["not_yet"])
    t0 = B["0"]["arms"]["table"]["total_mtry"]
    p("  Against the table of the first day (per cent): "
      + "; ".join(f"day {n} table × came again or not {percent(B[str(n)]['arms']['table_came']['total_mtry'] / t0 - 1, 1, True)}, "
                  f"tree {percent(B[str(n)]['arms']['tree']['total_mtry'] / t0 - 1, 1, True)}, "
                  f"spend {percent(B[str(n)]['arms']['spend']['total_mtry'] / t0 - 1, 1, True)}" for n in WAITS[1:]))
    p("  95% half-width of the difference (million TRY, weeks as clusters): "
      + "; ".join(f"day {n} table × came again or not {number(B[str(n)]['arms']['table_came']['total_mtry'] - t0, 1, True)} "
                  f"(±{number(B[str(n)]['difference']['table_came'], 1)}), tree {number(B[str(n)]['arms']['tree']['total_mtry'] - t0, 1, True)} "
                  f"(±{number(B[str(n)]['difference']['tree'], 1)})" for n in WAITS[1:]))
    t1 = B["0"]["arms"]["tree"]["total_mtry"]
    p("  The tree, against itself on the first day: "
      + "; ".join(f"day {n} {percent(B[str(n)]['arms']['tree']['total_mtry'] / t1 - 1, 1, True)}" for n in WAITS[1:]))
    p("  Cells, day 30:")
    for k, x in B["30"]["cells"].items():
        summary(p, f"{cell_label(k)}, {'came' if k.endswith('|came') else 'did not come'}", x)

    i = a["second_year"]
    p("\nSECOND YEAR (the first 365 days are known, the next 365 days are asked)\n===========")
    p(f"  {number(i['n'])} people. First year {number(i['year1'])} TRY, second year {number(i['year2'])} TRY ({percent(i['year2'] / i['year1'])}). "
      f"First year {number(i['visits1'], 1)} visits, second year {number(i['visits2'], 1)}; came in the second year {percent(i['came2'])}.")
    p("  The chain's retention share (of everyone who came in a half-year, old customers included, those who came back in the next 365 days): "
      f"{percent(i['retention'])}. Visits the classic model expects {number(i['expected_visits'], 1)}.")
    for k, x in i["forecasts"].items():
        p(f"  {NAME.get(k, 'knowing the outcome'):<52} per person {number(x['per_person']):>6}  total deviation {percent(x['deviation'] / 100, 0, True):>6}  "
          f"rank correlation {number(x['correlation'], 2)}  true share of the tenth it picks {percent(x['top_tenth_share'])}")
    p(f"  First year less the first basket {number(i['year1_less_basket'])} TRY. The arm that takes the first basket out was added after the first "
      "run, to show why `retained` overshoots.")
    e = i["calendar"]
    p(f"  Had retention been measured from calendar year to calendar year ({percent(e['share'])}): first year × share {number(e['retained'])} "
      f"({percent(e['retained'] / i['year2'] - 1, 0, True)}); first year less the first basket × share {number(e['less_basket'])} "
      f"({percent(e['less_basket'] / i['year2'] - 1, 0, True)}).")
    e = i["new_and_old"]
    p(f"  Newcomers and old customers: share of a half-year's visitors who came back in the next 365 days, new {percent(e['retention_new'])}, old "
      f"{percent(e['retention_old'])}; from calendar year to calendar year, new {percent(e['calendar_new'])}, old {percent(e['calendar_old'])}.")
    b, t = i["deciles"][-1], i
    p(f"  The most valuable tenth: share kept from the first year to the second {percent(b['year2'] / b['year1'])} (everyone "
      f"{percent(t['year2'] / t['year1'])}); less the first basket {number(b['year1_less_basket'])} → {number(b['year2'])}, "
      f"{percent(b['year2'] / b['year1_less_basket'])} (everyone {percent(t['year2'] / t['year1_less_basket'])}).")
    p("  Tenths of the first year (first year → second year actual / classic): "
      + "  ".join(f"{x['q']}: {number(x['year1'])} → {number(x['year2'])} / {number(x['classic'])}" for x in i["deciles"]))
    f = i["formula"]
    p(f"  Formula: annual contribution {number(f['annual_contribution'])} ÷ annual loss {percent(f['loss23'])} = {number(f['value'])} TRY "
      f"(a life of {number(f['years'], 1)} years). What a newcomer leaves in two years {number(v['year2'])}, {percent(v['year2'] / f['value'])} of the formula.")
    u = i["three_years"]
    p(f"  The {number(u['n'])} people who arrived in the first month were followed for close on three years ({number(u['days'])} days): first year "
      f"{number(u['year1'])}, two years {number(u['year2'])}, {number(u['days'])} days {number(u['total'])}.")
    p(f"  Those who stay are more loyal ({number(i['tenure']['n'])} people, by calendar year): share of the first year's visitors who came in the "
      f"second {percent(i['tenure']['second'])}, share of the second year's visitors who came in the third {percent(i['tenure']['third'])}.")

    d = a["cost"]
    p("\nCOST (c paid per customer is an assumption; the contribution of 365 days, first basket included)\n====")
    p(f"  Mean: learning {number(d['mean_learning'])}, measurement {number(d['mean'])}.")
    for k, x in d["cells"].items():
        p(f"  {cell_label(k):<20} learning {number(x['learning']):>6}  measurement {number(x['measurement']):>6}")
    for c in COSTS:
        x = d["cost"][str(c)]
        p(f"  c = {number(c)}: one decision for everyone {number(x['single'], 1)} million TRY; by basket {number(x['by_basket'], 1)} million TRY "
          f"(difference {number(x['by_basket'] - x['single'], 1, True)}), customers acquired {percent(x['acquired'])}")
    p("  Cumulative contribution (those followed for two years) and the month in which c comes back (30 days):")
    for k, x in d["cumulative"].items():
        p(f"  {'all' if k == 'all' else cell_label(k):<20} " + "  ".join(f"month {m} {number(z)}" for m, z in x["month"].items()) + "  | "
          + "  ".join(f"{number(c)} → {x['payback'][str(c)] or 'not within the two years'}" for c in COSTS))

    e = a["experiment"]
    p("\nDRAW (the table's list; a gift for half, none for half; the measure is the remaining contribution of 364 days; 80% power, 5% error)\n====")
    p(f"  {number(e['weeks'])} people a week on the list, mean remaining {number(e['mean'])}, standard deviation {number(e['deviation'])}.")
    for k, x in e["effect"].items():
        p(f"  an effect of {k}% ({number(x['in_try'])} TRY): {number(x['group'])} people per group, {number(x['weeks'])} weeks of list")
    for g in GIFTS:
        x = e["gift"][str(g)]
        p(f"  a gift of {g} TRY: to break even the remaining value must rise by {number(x['required_pct'], 1)}% (on the dice list "
          f"{number(x['for_everyone'], 1)}%); to see that effect {number(x['group'])} people per group, {number(x['weeks'])} weeks of list")

    g = a["visibility"]
    p("\nUNSEEN (referee)\n======")
    for k, name in (("store", "first identified purchase in a store"), ("online", "first identified purchase online")):
        p(f"  {name}: {number(g[k]['n'])} people; had come without a card before {percent(g[k]['before'])}; of the days they came in the next 364 days, "
          f"on record {percent(g[k]['visible'])}")

    p("\nDEMO\n====")
    p(f"  {'first basket':<20} {'channel':<9} {'status':<9} {'people':>7} {'mean':>9} {'median':>8} {'absent %':>10} {'in the top fifth %':>25}")
    for r in demo(a):
        p(f"  {cell_label(r['basket']):<20} {CHANNEL_NAME[r['channel']]:<9} {STATUS_NAME[r['status']]:<9} {number(r['n']):>7} "
          f"{number(r['remaining_mean_try']):>9} {number(r['remaining_median_try']):>8} {number(r['absent_pct']):>10} {number(r['top_fifth_pct']):>25}")


def demo(a: dict) -> list[dict]:
    return [{"basket": r["basket"], "channel": r["channel"], "status": r["status"], "n": r["n"], "remaining_mean_try": round(r["remaining"]) + 0,
             "remaining_median_try": round(r["median"]) + 0, "absent_pct": round(100 * r["absent"]), "top_fifth_pct": round(100 * r["top_fifth"])}
            for r in a["demo"]]


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=None, help="the folder that holds analysis.json (default: the case's output folder)")
    report(read(p.parse_args(argv).run))


if __name__ == "__main__":
    main(sys.argv[1:])
