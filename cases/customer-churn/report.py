"""The case's report: the source of every number in the articles and in the demo.

    ..\\..\\.venv\\Scripts\\python turkish_run.py
    ..\\..\\.venv\\Scripts\\python report.py --run output\\turkish_run > output\\report.txt

Input: `analysis.json` (written by `customer_churn.analysis`, or by `turkish_run.py` from the Turkish edition's full run). It runs
nothing and reads no data. The published articles take their numbers from the Turkish edition's full run of the same case (its
`cikti/rapor.txt`); this report prints the same lines from the same run, in English.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from customer_churn.constants import LIST, LISTS, MEASUREMENT, RULE_DAYS
from customer_churn.lists import LIST_NAME

OUTPUT = Path(__file__).resolve().parent / "output"
METHOD_NAME = {"silence": "silence", "rhythm": "own rhythm", "classic": "classic model", "logistic": "logistic regression",
               "tree": "decision trees", "informed": "with the hidden information (referee)"}
DEMO_LISTS = ("rule_longest", "rule_spend", "silence_x", "tree_x", "knowing_x")
VOUCHER = 200
GROUP_NAME = {"closed": "closed", "same_city": "same city", "other_cities": "other cities"}
HELD_NAME = {"visits": "visits", "visits, channel": "visits, channel", "visits, channel, last_visit": "visits, channel, last visit"}
SCENE_NAME = {"frequent": "frequent visitor", "rare": "rare visitor"}


def number(x: float, decimals: int = 0, sign: bool = False) -> str:
    x = round(float(x), decimals) + 0.0
    return ("−" if x < 0 else "+" if sign and x > 0 else "") + f"{abs(x):,.{decimals}f}"


def percent(x: float, decimals: int = 0, sign: bool = False) -> str:
    return number(100 * x, decimals, sign) + "%"


def million(x: float, decimals: int = 0) -> str:
    return number(x / 1e6, decimals)


def table(head, rows) -> None:
    width = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, *rows]:
        print("  " + "  ".join(str(x).ljust(n) if i == 0 else str(x).rjust(n) for i, (x, n) in enumerate(zip(r, width))))


def section(name: str, *notes: str) -> None:
    print(f"\n{name}\n{'=' * len(name)}")
    for s in notes:
        print(s)


def read(run: Path = OUTPUT) -> dict:
    return json.loads((Path(run) / "analysis.json").read_text(encoding="utf-8"))


def demo_rows(a: dict) -> dict:
    """(list, list size) → the cards; the values with the digits the report prints."""
    o = {}
    for y in DEMO_LISTS:
        for n in LISTS:
            v = a["list"][str(n)][y]
            o[y, n] = {"absent_customers": v["absentees"], "came_back_customers": v["came_back"],
                       "absent_spend_mtry": round(v["absentees_net"] / 1e6, 1), "median_silence": round(v["silence"])}
    return o


def data(a):
    g, v = a["overall"], a["data"]
    section("DATA", f"Decision day {MEASUREMENT}; history 365 days, horizon 365 days. An identified customer = one with a store purchase "
                    "on a card or an online purchase.")
    print(f"  the referee equals the published receipts exactly: {number(a['verification']['receipts'])} identified receipts, "
          f"{a['verification']['differences']} differences")
    print(f"  identified share of the store sales receipts {percent(v['identified_share'])} (no card {percent(1 - v['identified_share'])})")
    print(f"  the chain's median gap between two consecutive visits {number(v['median_gap'])} days")
    print(f"  customers who came in the history {number(g['customers'])} ({number(g['customers'] / 1e3)} thousand); "
          f"did not come the next year {number(g['absentees'])} ({percent(g['absentees'] / g['customers'])})")
    print(f"  spend in the history (net) TRY {million(g['net'])} million ({number(g['net'] / 1e9, 1)} billion); of those who did not come "
          f"TRY {million(g['absentees_net'])} million ({number(g['absentees_net'] / 1e9, 1)} billion; {percent(g['absentees_net'] / g['net'])})")
    print(f"  share of customers with a single visit {percent(g['single'] / g['customers'])}; "
          f"{percent(g['single_absentees'] / g['absentees'])} of those who did not come had a single visit")
    print(f"  the spend share of the 10% of customers who spend most {percent(g['top10_share'])}")
    for name, s in (("net", "spend in the history (TRY)"), ("tree", "probability of not coming, decision trees"),
                    ("classic", "probability of not coming, classic model")):
        x, y = g["spread"][name]
        d = 0 if name == "net" else 2
        print(f"  {s}: 10th percentile {number(x, d)}, 90th percentile {number(y, d)}, ratio {number(y / x)} times")
    print("\n  REFEREE: what did those who did not come really do?")
    t = g["absentees"]
    table(["", "people", "share of those who did not come"],
          [["had already left on the decision day", number(g["r_absent_churned"]), percent(g["r_absent_churned"] / t)],
           ["left during the year", number(g["r_absent_will_churn"]), percent(g["r_absent_will_churn"] / t)],
           ["had not left, did not come identified", number(g["r_absent_stayed"]), percent(g["r_absent_stayed"] / t)],
           ["  of whom came without a card", number(g["r_absent_stayed_no_card"]), percent(g["r_absent_stayed_no_card"] / t)]])
    print(f"  customers who had left on the decision day {number(g['r_churned'])} ({percent(g['r_churned'] / g['customers'])}); "
          f"came and then left during the year {number(g['r_came_will_churn'])}")


def rule(a):
    section("RULE", "Whoever has not come for X days has gone. False alarm = labelled and came the next year. "
                    "Caught = the labelled share of those who did not come.")
    table(["threshold (days)", "labelled", "thousand", "false alarm", "caught", "referee: had really left", "spend of those who came back (TRY mn)"],
          [[r["days"], number(r["labelled"]), number(r["labelled"] / 1e3), percent(r["false_alarm"]), percent(r["caught"]),
            percent(r["r_churned"]), million(r["came_back_net"])] for r in a["rule"]["threshold"]])
    print("\n  THE SAME SILENCE, BY THE NUMBER OF VISITS IN THE HISTORY: share who came the next year (people in brackets)")
    h = lambda r, k: f"{percent(r[k])} ({number(r[k + '_people'])})" if r[k + "_people"] >= 100 else "–"
    table(["silence (days)", "1 visit", "2–4", "5–9", "10+"],
          [[f"{r['low']}–{r['high'] - 1}", *(h(r, k) for k in ("single", "few", "several", "many"))] for r in a["rule"]["comeback"]])
    print("\n  REFEREE: share who had left on the decision day, in the same cells")
    b = lambda r, k: percent(r[k + "_churned"]) if r[k + "_people"] >= 100 else "–"
    table(["silence (days)", "1 visit", "2–4", "5–9", "10+"],
          [[f"{r['low']}–{r['high'] - 1}", *(b(r, k) for k in ("single", "few", "several", "many"))] for r in a["rule"]["comeback"]])


def method(a):
    section("METHOD", "AUC: the share of pairs in which a random customer who did not come scores higher than a random one who came "
                      "(0.5 a coin toss, 1 perfect).",
            "riskiest 10% = the share of the highest-scoring tenth that did not come the next year.")
    y = a["method"]
    table(["method", "AUC", "in 100 pairs", "AUC, 5+ visits", "riskiest 10% not coming", "AUC, referee: had left"],
          [[METHOD_NAME[k], number(v["auc"], 3), number(100 * v["auc"]), number(v["auc5"], 3), percent(v["top10"]),
            number(v["auc_churned"], 3) if v["auc_churned"] else "–"] for k, v in y.items()])
    r, al, s, b = a["info"]["pareto"]
    print(f"  the classic model's parameters: r {number(r, 2)}, alpha {number(al, 2)}, s {number(s, 2)}, beta {number(b, 2)} (months)")
    print("\n  CALIBRATION: ten equal slices by probability, the share said → the share that did not come")
    table(["slice", *(METHOD_NAME[k] for k in ("classic", "logistic", "tree"))],
          [[i + 1, *(f"{percent(y[k]['calibration'][i][0])} → {percent(y[k]['calibration'][i][1])}" if i < len(y[k]["calibration"]) else "–"
                     for k in ("classic", "logistic", "tree"))] for i in range(10)])


def stability(a):
    k = a["stability"]
    section("STABILITY", "Five decision days, a horizon of 180 days; learning from 180 days earlier. Above the AUC, below the spend of those "
                         "who did not come on the list of 50 thousand (TRY mn).")
    ys = list(k[0]["auc"])
    table(["decision day", "did not come", *(METHOD_NAME[y] for y in ys)],
          [[r["decision_day"], percent(r["absent"]), *(number(r["auc"][y], 3) for y in ys)] for r in k])
    print()
    ls = list(k[0]["list"])
    table(["decision day", *(LIST_NAME[x] for x in ls)], [[r["decision_day"], *(million(r["list"][x]) for x in ls)] for r in k])
    for x, y in (("silence_x", "rule_spend"), ("tree_x", "silence_x"), ("tree_x", "classic_x")):
        f = [r["list"][x] / r["list"][y] - 1 for r in k]
        print(f"  {LIST_NAME[x]} − {LIST_NAME[y]}: {', '.join(percent(v, 1, True) for v in f)}; ahead on {sum(v > 0 for v in f)}/{len(f)} days")


def list_(a):
    base = a["list"][str(LIST)]["rule_spend"]["absentees_net"]
    section("LIST", "Headline: the net spend in the history of the customers on the list who did not come the next year. "
                    "Came back = came the next year with nobody calling.")
    for n in LISTS:
        l = a["list"][str(n)]
        t = l["rule_spend"]["absentees_net"]
        print(f"\n  list of {number(n)}")
        table(["list", "did not come", "share", "came back", "share", "spend of those who did not come (TRY mn)", "against the base",
               "later spend of those who came back (TRY mn)", "median silence", "mean visits"],
              [[LIST_NAME[k], number(v["absentees"]), percent(v["absentees"] / v["people"]), number(v["came_back"]),
                percent(v["came_back"] / v["people"]), million(v["absentees_net"], 1), percent(v["absentees_net"] / t - 1, 0, True),
                million(v["came_back_later"], 1), number(v["silence"]), number(v["visits"], 1)] for k, v in l.items()])
    r = a["list"]["random"]
    print(f"\n  {number(LIST)} people at random: did not come {percent(r['absentees'] / r['people'])}, their spend TRY {million(r['absentees_net'], 1)} million")
    l = a["list"][str(LIST)]
    s, g, b, k = (l[x]["absentees_net"] for x in ("silence_x", "tree_x", "knowing_x", "rule_longest"))
    print(f"  from the base to silence x spend TRY {million(s - base, 1)} million; from there to the trees TRY {million(g - s, 1)} million "
          f"({percent(g / s - 1, 0, True)})")
    print(f"  from the longest silent to the base (ranking by money alone) TRY {million(base - k, 1)} million, {number(base / k, 1)} times")
    print(f"  against the list that knows the outcome: base {percent(base / b)}, silence x spend {percent(s / b)}, trees x spend {percent(g / b)}")
    bb = a["list"]["knowing_today"]
    print(f"  the list that knows who had left on the decision day (and not the future) TRY {million(bb, 1)} million: {percent((bb - g) / (b - g))} "
          "of the trees list's gap to the one that knows the outcome comes from not knowing today, the rest from not knowing the future")
    for name, v in a["list"]["shared"].items():
        x, y = name.split(", ")
        print(f"  customers in common: {LIST_NAME[x]} and {LIST_NAME[y]} {number(v)} ({percent(v / LIST)})")
    print(f"\n  REFEREE, the list of {number(LIST)}: who are these people?")
    table(["list", "had left on the decision day", "will leave during the year (did not come)", "had not left but did not come",
           "spend of those who had left (TRY mn)"],
          [[LIST_NAME[k], percent(v["r_churned"] / v["people"]), percent(v["r_absent_will_churn"] / v["people"]),
            percent(v["r_absent_stayed"] / v["people"]), million(v["r_churned_net"], 1)] for k, v in l.items()])


def break_even(a):
    section("BREAK-EVEN", f"The voucher is an assumption; the data has no campaign. Margin rate {percent(a['margin'])} (net sales of the last "
                          "365 days − purchase cost, the whole chain).",
            "Share needed = the percentage of the customers who would not come that has to come back for the campaign to pay for itself. "
            "Those who come back on their own use the voucher too.")
    l = a["list"][str(LIST)]
    ks = list(next(iter(a["break_even"].values())))
    table(["list", "annual spend of one who came back (TRY)", *(f"voucher TRY {k}" for k in ks), f"wasted vouchers, TRY {VOUCHER} (TRY mn)"],
          [[LIST_NAME[x], number(l[x]["came_back_mean"]), *(percent(v[k], 1) if v[k] != float("inf") else "–" for k in ks),
            million(l[x]["came_back"] * VOUCHER, 1)] for x, v in a["break_even"].items() if x not in ("knowing_x",)])
    v = l["silence_x"]
    k = a["margin"] * v["came_back_mean"]
    print(f"\n  silence x spend: the annual margin of a customer who comes back TRY {number(k)}; voucher TRY {VOUCHER}")
    for c in ks:
        g = a["break_even"]["silence_x"][c] * v["absentees"]
        print(f"  voucher TRY {c}: {number(g)} extra customers to break even; the come-back share of the whole list has to rise by "
              f"{number(100 * g / LIST, 1)} points ({percent(v['came_back'] / LIST, 1)} → {percent((v['came_back'] + g) / LIST, 1)})")


def control(a):
    section("CONTROL", "The silence x spend list, with no campaign at all. A group is set aside from the list at random and its come-back "
                       "share is compared with the rest's (1,000 draws).")
    k = a["control"]
    v = a["list"][str(LIST)]["silence_x"]
    print(f"  came back with nobody calling {percent(k[0]['share'])}: {number(v['came_back'])} people, TRY {million(v['came_back_later'], 0)} million the next year")
    table(["group set aside", "95% interval of the difference (points)"],
          [[number(r["group"]), f"{number(100 * r['low'], 1, True)} … {number(100 * r['high'], 1, True)}"] for r in k])


def reasons(a):
    i = a["returns"]
    section("REASONS", "RETURNS: customers with at least one return in the history and those with none. leaver = referee: had left on the "
                       "decision day or left during the year.")
    table(["", "returned", "did not"],
          [["customers", number(i["raw"]["people"]["True"]), number(i["raw"]["people"]["False"])],
           ["mean visits", number(i["raw"]["visits"]["True"], 1), number(i["raw"]["visits"]["False"], 1)],
           ["did not come the next year", percent(i["raw"]["absent"]["True"]), percent(i["raw"]["absent"]["False"])],
           ["referee: leaver", percent(i["raw"]["churner"]["True"]), percent(i["raw"]["churner"]["False"])]])
    print("\n  at the same number of visits")
    table(["visits", "did not come: returned", "did not", "difference (points)", "leaver: returned", "did not"],
          [[f"{g['visits']}{'+' if g['visits'] == 8 else ''}", percent(g["absent_1"]), percent(g["absent_0"]),
            number(100 * (g["absent_1"] - g["absent_0"]), 1, True), percent(g["churner_1"]), percent(g["churner_0"])] for g in i["group"]])
    print("\n  held fixed → the difference of those who returned (points; weight = the distribution of those who returned)")
    print(f"  nothing: did not come {number(100 * (i['raw']['absent']['True'] - i['raw']['absent']['False']), 1, True)}, "
          f"leaver {number(100 * (i['raw']['churner']['True'] - i['raw']['churner']['False']), 1, True)}")
    for name, v in i["held"].items():
        print(f"  {HELD_NAME[name]}: did not come {number(100 * v['absent'], 1, True)}, leaver {number(100 * v['churner'], 1, True)}")
    print("  the generator's rule: for 90 days after a return the monthly probability of leaving is multiplied by 1.2 (20 per cent more)")
    print("\n  THE STORE THAT CLOSED: customers whose most visited store in the 365 days before the closure was that one, the 365 days after")
    for m, v in a["closure"].items():
        print(f"\n  {m} ({v['city']})")
        table(["customers", "people", "never came", "online the year before", "online the year after", "came to a store",
               "referee: had left before", "referee: left during the year", "referee: had not left but did not come"],
              [[GROUP_NAME[g["group"]], number(g["people"]),
                *(percent(g[k]) for k in ("absent", "online_before", "online", "store", "churned_before", "churned", "stayed_absent"))]
               for g in v["group"]])
        k, o = (next(g for g in v["group"] if g["group"] == name) for name in ("closed", "other_cities"))
        f = {s: 100 * (k[s] - o[s]) for s in ("absent", "stayed_absent")}
        print(f"  closed − other cities: did not come {number(f['absent'], 0, True)} points; of which {number(f['stayed_absent'], 0, True)} points "
              f"are customers who had not left, {number(f['absent'] - f['stayed_absent'], 0, True)} points customers who had left")
        print("  among those who did not come, had left according to the referee: "
              f"{', '.join(GROUP_NAME[g['group']] + ' ' + percent(g['churners_among_absentees']) for g in v['group'])}; "
              f"leavers among all customers: {', '.join(GROUP_NAME[g['group']] + ' ' + percent(g['churner']) for g in v['group'])} "
              f"(closed − other cities {number(100 * (k['churner'] - o['churner']), 0, True)} points)")
    print("\n  The year before for S004 is 260 days (the published data starts on 2023-01-01). The year after the closure of S005 (2025-02-03) "
          "is not complete in the data; it was not measured.")


def scene(a):
    s = a["scene"]
    section("SCENE", f"Ece's list: {number(s['labelled'])} customers who have not come for {RULE_DAYS} days ({number(s['labelled'] / 1e3)} thousand).")
    for k in ("frequent", "rare"):
        m = s[k]
        print(f"  {SCENE_NAME[k]} (candidates {number(s[k + '_candidates'])}): C{m['no']:07d}, {m['visits']} visits, away for {m['silence']} days, "
              f"{m['first_last']} days from first to last (one every {number(m['first_last'] / (m['visits'] - 1))} days on average), "
              f"spend TRY {number(m['net'])}; {len(m['later_days'])} visits the next year")
        if m["later_days"]:
            print(f"    came {(date.fromisoformat(m['later_days'][0]) - date.fromisoformat(MEASUREMENT)).days} days after the decision day")
        print(f"    visits {', '.join(m['visit_days'])}; later {', '.join(m['later_days']) or 'none'}")
        p = s[k + "_profile"]
        print(f"    of the {number(p['people'])} customers with the same profile, {percent(p['came_back'])} came the next year")
        print(f"    probability of not coming: classic model {percent(m['classic'])}, decision trees {percent(m['tree'])}")
    k = s["kars"]
    print(f"  the Kars store's customers: came in the history {number(k['came'])}, on the list {number(k['on_list'])}, did not come the next year "
          f"{number(k['absentees_later'])}; of those on the list, had left according to the referee {number(k['on_list_churned'])}")


def demo(a):
    section("DEMO", "List × list size (scenarios.py writes from this table).")
    table(["list", "size", "did not come", "came back", "spend of those who did not come (TRY mn)", "median silence"],
          [[LIST_NAME[y], number(n), number(v["absent_customers"]), number(v["came_back_customers"]), number(v["absent_spend_mtry"], 1),
            number(v["median_silence"])] for (y, n), v in demo_rows(a).items()])


def report(a: dict) -> None:
    print("CUSTOMER CHURN PREDICTION — report (Lumoda v4 CRM, the published tables; referee = the generator's hidden record)")
    for f in (data, rule, method, stability, list_, break_even, control, reasons, scene, demo):
        f(a)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=OUTPUT, help="the folder of analysis.json")
    run = p.parse_args(argv).run
    if not (run / "analysis.json").exists():
        print(f"Missing: {run / 'analysis.json'} (python -m customer_churn.analysis, or turkish_run.py)", file=sys.stderr)
        return 1
    report(read(run))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
