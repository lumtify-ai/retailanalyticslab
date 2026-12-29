"""The case's report: the source of every number in the articles and in the demo.

    ..\\..\\.venv\\Scripts\\python turkish_run.py
    ..\\..\\.venv\\Scripts\\python report.py --run output\\turkish_run > output\\report.txt

Input: `analysis.json` (written by `product_ranking.analysis`, or by `turkish_run.py` from the Turkish edition's full run). It runs
nothing and reads no data. The published articles take their numbers from the Turkish edition's full run of the same case (its
`cikti/rapor.txt`); this report prints the same lines from the same run, in English.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from product_ranking import constants as c
from product_ranking.constants import ARMS, HEADLINE

ARM_NAME = {
    "lumoda": "Lumoda (sales of the last 7 days)", "random": "the dice", "clicks": "clicks of the last 7 days", "rate": "clicks ÷ impressions, 28 days",
    "corrected": "CORRECTED INTEREST (headline)", "exploration": "corrected interest + exploration", "tree": "corrected interest + tree model",
    "reserved": "Lumoda + places for new products (cheap fix)", "lumoda_sized": "Lumoda + broken size runs last (cheap fix)",
    "corrected_sized": "corrected interest × share of sizes", "zip": "ZIP (candidate for the recommendation, added after the trial)",
    "zip_clicks": "zip, uncorrected: clicks of 7 days (control, added after all arms were tried)",
    "zip_sized": "zip × share of sizes (control, added after all arms were tried)", "multiplied": "interest × sales (added after the trial)",
    "oracle": "hidden interest (ceiling)", "oracle_sized": "hidden interest × share of sizes (ceiling)",
}
DEMO_ARMS = ["lumoda", "clicks", "corrected", "zip", "zip_sized", "multiplied"]
PAIR = " − "
WIDTH = max(map(len, ARM_NAME.values()))


def number(x: float, decimals: int = 1, sign: bool = False) -> str:
    if abs(x) < 0.5 / 10 ** decimals:
        x = 0.0
    return ("−" if x < 0 else "+" if sign and x > 0 else "") + f"{abs(x):,.{decimals}f}"


def percent(x: float, decimals: int = 1, sign: bool = False) -> str:
    return number(x, decimals, sign) + "%"


def interval(o: dict, decimals: int = 1, form=number, **k) -> str:
    return f"{form(o['median'], decimals, **k)} [{form(o['lowest'], decimals, **k)} … {form(o['highest'], decimals, **k)}]"


def list_label(name: str) -> str:
    """A list as a reader would call it: `category:Bottoms:Women` is Women's Bottoms, `search:Skirt` is search: Skirt."""
    p = name.split(":")
    if p[0] != c.CATEGORY:
        return f"{c.SEARCH}: {p[1]}"
    return f"{p[2] if p[2] == 'Unisex' else p[2] + chr(39) + 's'} {p[1]}".replace(" & ", " and ")


def read(run: Path | None = None) -> dict:
    return json.loads((Path(run or c.OUTPUT) / "analysis.json").read_text(encoding="utf-8"))


def report(a: dict) -> None:
    K = a["arm"]
    p = print
    p("PRODUCT RANKING: report\n")
    if "check" in a:
        p(f"The engine rebuilds the published list row by row: {number(a['check']['rows'], 0)} rows, {a['check']['difference']} differences.")
    p(f"Measured: two years, {a['traffic']['days']} days, on average {number(a['traffic']['views_per_day'], 0)} list views a day (category and search).")
    p("Clicks = expected clicks per 100 list views (the hidden interest, Lumoda's list traffic). In this data the ranking does not move sales; "
      "there is no claim about money.\n")

    p("THE POSITION'S SHARE\n====================")
    e = a["curve"]
    p("Position 1 = 1. raw: clicks ÷ impressions; corrected: the same product, the same day, two lists; hidden: the generator's curve.")
    p(f"  {'position':>8} {'raw':>7} {'corrected':>10} {'hidden':>7}")
    for i in (1, 2, 3, 5, 8, 10, 15, 20, 24, 30, 33, 40, 48):
        p(f"  {i:>8} {number(e['raw'][i - 1], 3):>7} {number(e['corrected'][i - 1], 3):>10} {number(e['hidden'][i - 1], 3):>7}")
    p(f"  The corrected curve's largest deviation from the hidden one is {percent(e['max_deviation_pct'])}.")
    p(f"  Position 1 is seen {number(1 / e['corrected'][9])} times as much as position 10, {number(1 / e['corrected'][32])} times as much as position 33 and "
      f"{number(1 / e['corrected'][47])} times as much as position 48 (raw: {number(1 / e['raw'][9])} / {number(1 / e['raw'][32])} / {number(1 / e['raw'][47])}).")
    p("  Share of the clicks in the category lists: the first 5 positions " + percent(a["top_click_share"]["5"], 0) + ", the first 10 "
      + percent(a["top_click_share"]["10"], 0) + ", the first 24 " + percent(a["top_click_share"]["24"], 0) + ".\n")

    z = a["two_lists"]
    p(f"  In the learning year {number(z['product_days'], 0)} product-days are in both lists at once; in {number(z['same_position'], 0)} of them the position is the "
      f"same too. Clicks per hundred impressions at the same position: category {number(z['category'], 2)}, search {number(z['search'], 2)} "
      f"(ratio {number(z['search_over_category'], 3)}).")
    p(f"  In {percent(z['search_higher_pct'], 0)} of the product-days that are in both lists the search position is the higher one.\n")

    p("ARMS\n====")
    p("The median of five click streams [lowest … highest]. top 10 sales: what per cent of the units sold online that day were of a product in the "
      "first 10 positions of its category list.")
    p(f"  {'arm':<{WIDTH}} {'clicks':>8} {'difference from Lumoda':>26} {'plus':>5} {'ceiling share':>13} {'top 10 sales':>12} {'top 5':>7} {'top 24':>7} "
      f"{'sized clicks':>12} {'diff.':>8} {'unsized':>9} {'new':>9} {'new diff.':>10}")
    for k in ARMS:
        v = K[k]
        p(f"  {ARM_NAME[k]:<{WIDTH}} {number(v['clicks_per_100']['median']):>8} {interval(v['difference'], 1, percent, sign=True):>26} {v['difference']['positive']}/5 "
          f"{percent(v['ceiling_share']['median'], 0):>13} {percent(v['top_sales']['10']['median']):>12}"
          f" {percent(v['top_sales']['5']['median']):>7} {percent(v['top_sales']['24']['median']):>7} {number(v['sized']['median']):>12} "
          f"{percent(v['sized_difference']['median'], 1, True):>8} {number(v['unsized']['median']):>9} {number(v['new']['median']):>9} "
          f"{percent(v['new_difference']['median'], 0, True):>10}")
    p("  ceiling share: the part of the gap between Lumoda and the ceiling that is closed. unsized: clicks in proportion to the sizes of the clicked "
      "product that the warehouse does not hold. new: Collection products in their first 28 days.\n")
    L = K["lumoda"]
    for k in ("corrected", "clicks", "zip", "zip_clicks", "zip_sized", "multiplied", "random"):
        v = K[k]
        p(f"  {ARM_NAME[k]}: top 10 sales {number(v['top_sales']['10']['median'] - L['top_sales']['10']['median'], 1, True)} points from Lumoda; "
          f"share of unsized clicks {percent(100 * v['unsized']['median'] / v['clicks_per_100']['median'])}")
    p(f"  Lumoda: share of unsized clicks {percent(100 * L['unsized']['median'] / L['clicks_per_100']['median'])}; corrected interest × share of sizes: "
      f"{percent(100 * K['corrected_sized']['unsized']['median'] / K['corrected_sized']['clicks_per_100']['median'])}\n")

    p("  Click difference (against Lumoda) and top 10 sales, half-year by half-year:")
    p(f"  {'arm':<{WIDTH}} " + " ".join(f"{'half-year ' + x:>20}" for x in "1234"))
    for k in ARMS:
        p(f"  {ARM_NAME[k]:<{WIDTH}} " + " ".join(
            f"{percent(K[k]['half_year'][x]['median'], 1, True) + ' / ' + percent(K[k]['half_year_top10'][x]['median'], 0):>20}" for x in "1234"))
    p(f"  Verdict ({ARM_NAME[HEADLINE]}): plus in five of the five streams and in four of the four half-years → {'HELD' if a['verdict'] else 'DID NOT HOLD'}\n")
    p("  Clicks on everything but new products (per 100 list views): " + "; ".join(
        f"{ARM_NAME[k]} {number(K[k]['other']['median'])} ({percent(K[k]['other_difference']['median'], 1, True)}), added by new products "
        f"{number(K[k]['new']['median'] - K['lumoda']['new']['median'], 1, True)}" for k in ("lumoda", "reserved", "corrected", "zip", "multiplied")))
    p("  Kind of list (click difference): " + "; ".join(
        f"{ARM_NAME[k]}: category {percent(K[k]['kind']['category']['median'], 1, True)}, search {percent(K[k]['kind']['search']['median'], 1, True)}"
        for k in ("corrected", "zip", "multiplied", "reserved")) + "\n")

    p("  The difference between two arms in the same stream:")
    for pair, v in a["pairs"].items():
        x, y = pair.split(PAIR)
        p(f"    {ARM_NAME[x]} − {ARM_NAME[y]}: clicks {interval(v['clicks_per_100'], 1, percent, sign=True)}, {v['clicks_per_100']['positive']}/5; "
          f"sized clicks {percent(v['sized']['median'], 1, True)}, {v['sized']['positive']}/5; new products {percent(v['new']['median'], 1, True)}, {v['new']['positive']}/5")

    p("\nNEW PRODUCTS\n============")
    p("By the days since a Collection product's launch: its clicks as a per cent of the ranking that knows the hidden interest; its median category "
      "position (stream 0).")
    ages = ["0-2", "3-6", "7-13", "14-27"]
    p(f"  {'arm':<{WIDTH}} " + " ".join(f"{'days ' + x:>14}" for x in ages) + "   days outside the list   changes a day in the top 5")
    for k in ARMS:
        v = K[k]
        p(f"  {ARM_NAME[k]:<{WIDTH}} " + " ".join(
            f"{percent(v['age_vs_oracle'][x]['median'], 0) + ' / ' + number(v['position']['new_median_position'][x], 0):>14}" for x in ages)
          + f" {percent(v['position']['new_unlisted_pct']):>14} {number(v['position']['top5_changes'], 2):>12}")
    p("  days outside the list: the share of the days on which a product in its first 28 days, on sale and in the warehouse, could not get into the "
      "48 positions of the category list.")
    p(f"  Over all products {number(L['position']['unlisted_days'], 0)} of {number(L['position']['eligible_days'], 0)} eligible product-days "
      f"({percent(L['position']['unlisted_pct'])}) do not fit into the list; this figure comes from the length of the list and no ranking changes it.")

    p("\nMOST CLICKED, BEST SELLING\n==========================")
    t = a["clicks_and_sales"]
    p("The published record, the measured period. Units bought per 100 clicks: " + ", ".join(f"{k} {number(v)}" for k, v in t["purchases_per_100_clicks"].items())
      + f"; all {number(t['overall'])}.")
    p(f"  Over the {number(t['products'], 0)} products with at least 1,000 clicks: a tenth are at {number(t['purchase_spread']['10'])} or below, the median is "
      f"{number(t['purchase_spread']['50'])}, a tenth are at {number(t['purchase_spread']['90'])} or above.")
    p(f"  {'list':<30} {'products':>8} {'rank agreement, rate of sale ~ interest':>40} {'products shared by the two top 10s':>36}")
    for l, v in t["agreement"].items():
        p(f"  {list_label(l):<30} {v['n']:>8} {number(v['agreement'], 2, True):>40} {t['top10_shared'][l]:>36}")

    p("\nSCENE\n=====")
    q = a["scene"]
    p(f"{q['product']}; {list_label(q['category'])} and {q['search']}; the published record.")
    p(f"  {'day':>4} {'category position':>18} {'clicks':>8} {'impressions':>11} {'per cent':>8} {'search position':>16} {'clicks':>8} {'impressions':>11} "
      f"{'per cent':>8} {'sold':>8} {'sizes in stock':>14}")

    def cells(v):
        if "position" not in v:
            return "not listed", "", "", ""
        return f"{v['position']}/{v['length']}", number(v["clicks"], 0), number(v["impressions"], 0), percent(100 * v["clicks"] / v["impressions"])

    for g in q["by_day"]:
        p("  {:>4} {:>18} {:>8} {:>11} {:>8} {:>16} {:>8} {:>11} {:>8} {:>8} {:>14}".format(
            g["day"], *cells(g["category"]), *cells(g["search"]), number(g["online_sales"], 0), percent(g["sizes"], 0)))
    for name in ("category", "search"):
        for n in (7, 14):
            v = [g[name] for g in q["by_day"][:n] if "position" in g[name]]
            T, G = sum(x["clicks"] for x in v), sum(x["impressions"] for x in v)
            p(f"  first {n} days {name}: listed on {len(v)} days, clicks {number(T, 0)}, impressions {number(G, 0)}, {percent(100 * T / G)}")
    p(f"  The top of the {list_label(q['category'])} list in the first two weeks, and the skirt; interest = clicks ÷ (impressions × the position's share), "
      f"per 100; the list's average {number(100 * q['list_mean_interest'])}:")
    for r in q["first_fortnight"]:
        p(f"    median position {number(r['position'], 1):>5}  {r['name']:<60} clicks in the category {number(r['clicks'], 0):>7}  sold online "
          f"{number(r['online_sales'], 0):>6}  interest {number(100 * r['interest']):>6}  interest rank {r['interest_rank']}")
    t = a["list_kinds"]
    p(f"  In its first two weeks the skirt is also on the `new in` page, at a median position of {number(t['scene_position'], 0)}, with "
      f"{number(t['scene_clicks'], 0)} clicks. The order of that page is the same in every arm and is not part of the click measure.")
    p("  How the clicks of the published record spread over the lists: "
      + ", ".join(f"{k.replace('_', ' ')} {percent(v)}" for k, v in sorted(t["share"].items(), key=lambda x: -x[1])) + ".")
    p("  The skirt's category position, day by day (stream 0): ")
    for k, v in q["arm_positions"].items():
        p(f"    {ARM_NAME[k]:<{WIDTH}} " + " ".join(f"{x if x else '–':>3}" for x in v))

    p("  The first twenty of the list on day 14 (stream 0):")
    for i in range(20):
        p(f"    {i + 1:>2}  " + " | ".join(f"{v[i]:<62}" for v in q["list_day14"].values()))
    for k, v in q["list_day14"].items():
        n = next((i + 1 for i, x in enumerate(v) if x.endswith("*")), None)
        p(f"    * {q['trousers']['name']} (the product with {number(q['trousers']['clicks'], 0)} clicks above), {ARM_NAME[k]}: {n if n else 'not listed'}")

    p("\nLIVE EXPERIMENT\n===============")
    d = a["experiment"]
    p(f"The event record ({number(d['days'], 0)} days): {number(d['sessions_per_day'], 0)} visits a day, {number(d['list_views'] / d['sessions'])} lists a visit; "
      f"{percent(100 * d['order_rate'])} of visits end in an order.")
    p(f"Revenue per visit is more volatile than the share of visits that end in an order: the same relative difference takes {number(d['revenue_factor'])} "
      f"times the visits ({percent(100 * d['fully_returned'])} of orders are returned in full).")
    p("The time needed to see a difference in the share of visits that end in an order; the site is split in two halves, 80% power, 5% error:")
    for f in (1, 2, 5, 10):
        v = d[f"difference_{f}"]
        p(f"  a relative difference of {f}%: {number(v['sessions_per_arm'], 0)} visits per half, {number(v['days'], 1)} days; if the measure is revenue per visit "
          f"(net of returns), {number(v['revenue_days'], 1)} days")

    p("\nDEMO\n====")
    p(f"  {'list':<30} {'arm':<{WIDTH}} {'clicks':>8} {'diff. %':>7} {'top 10 sales %':>14} {'sized':>8}")
    for r in demo(a):
        p(f"  {r['list']:<30} {ARM_NAME[r['arm']]:<{WIDTH}} {number(r['clicks_100']):>8} {number(r['click_difference_pct'], 0, True):>7} "
          f"{number(r['top10_sales_pct'], 0):>14} {number(r['sized_clicks_100']):>8}")


def demo(a: dict) -> list[dict]:
    """The cells of the demo: a category list and a rule, with the digits the report prints."""
    out = []
    for l in a["clicks_and_sales"]["agreement"]:
        for k in DEMO_ARMS:
            v = a["arm"][k]["list"][l]
            out.append({"list": list_label(l), "arm": k, "clicks_100": round(v["clicks_per_100"]["median"], 1),
                        "click_difference_pct": round(v["difference"]["median"]) + 0, "top10_sales_pct": round(v["top10"]["median"]),
                        "sized_clicks_100": round(v["sized"]["median"], 1)})
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=None, help="the folder that holds analysis.json")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    report(read(a.run))


if __name__ == "__main__":
    main(sys.argv[1:])
