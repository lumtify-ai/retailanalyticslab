"""The demo file from a run (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py output/demo-site.json            # from output/run.json

The site's demo is the Turkish full run's: `site_demo.py` puts that run in English names and calls `build` here, so every English sentence of the demo is
in this file.

Three choices: the network, the transport rule, the facility a store is tied to. **From the run only.** The input is `run.json`, `story.json` and
`same_goods.json`, read like the report's with the freshness keys (`report.read`: exit code 1 if stale); no arm is run. The cards are the rows of the
report's DEMO table (`report.demo_results`). From the data only the places of the stores and facilities are read (the published `node` table).

Sales give no verdict from a single number: in a network that changes the delivery day the report's three measurements (`Data.measured`) stand side by
side under the names the articles use, the one planned in advance first. A measurement that was not run says "not measured for this combination". There
are two baselines: today's network and the corrected one (a single DC, the rule by load).

The map (NetworkMap.astro draws it as SVG at build time): the places are written once, in `network`; the `assignment` of a result has one character per
store. t, p: from Gebze, mostly by truck, by part load. T, P: from the second facility. -: a store without goods.
"""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

import report
from network_design.arms import CHEAP, FAST
from network_design.engine import EN_LAYER, PART_LOAD_THRESHOLD_KM

ROOT = Path(__file__).resolve().parent
BUDGET = 100 * 1024
START = ("gebze", "today", FAST)

# The key on the page → (the network in the run, the name on the button, the second facility)
NETWORKS = {"gebze": ("Gebze", "Gebze only", None), "izmir": ("Izmir", "+ Izmir cross-dock", "IZMIR"),
            "ankara_cross_dock": ("Ankara cross-dock", f"+ Ankara cross-dock ({report.ASSUMPTION})", "ANKARA"),
            "ankara_dc": ("Ankara DC", "+ Ankara DC", "ANKARA"), "adana": ("Adana", "+ Adana DC", "ADANA")}
RULES = {"today": ("lumoda", "Today's"), "load": ("load", "By load")}
ASSIGNMENTS = {FAST: "The fastest", CHEAP: "The cheapest"}
FACILITIES = {"GEBZE": ("DC", "Gebze"), "IZMIR": ("IZMIR", "Izmir"), "ANKARA": ("ANKARA", "Ankara"), "ADANA": ("ADANA", "Adana")}


def _m(x: float) -> str:
    return report.s(abs(x) / 1e6, 1)


def _card(x: float, decimals: int) -> float:
    """The value of a card, rounded as in the report (half up); zero without a sign."""
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)) + 0.0


def nodes() -> pd.DataFrame:
    return pd.read_parquet(EN_LAYER / "node.parquet", columns=["node_id", "latitude", "longitude"])


def places(v: report.Data, node: pd.DataFrame) -> dict:
    """[longitude, latitude], three decimals; the stores in the run's order (the same in every result)."""
    [order] = {tuple(x["stores"]["store_id"]) for x in v.k["demo"]}
    d = node.set_index("node_id")

    def point(name: str) -> list[float]:
        return [round(float(d.longitude[name]), 3), round(float(d.latitude[name]), 3)]
    return {"stores": [point(m) for m in order], "facilities": {t: {"name": name, "point": point(node_id)} for t, (node_id, name) in FACILITIES.items()}}


# ---------------------------------------------------------------------------
# Texts
# ---------------------------------------------------------------------------

CONDITION = "On two conditions: the part-load carrier delivers on the day it promises, and its tariff stays as it is today."
ONE_FACILITY = "With a single facility the last choice changes nothing."
RIVAL = "The corrected network runs from a single DC; only the transport rule has changed."
NOT_MEASURED = "not measured for this combination"
# The report's measurement (`Data.measured`) → its name in the articles
MEASUREMENTS = {"planned": "The measurement we planned before seeing the result", "cal": "Added later: the same simulation's earlier year",
                "same": "Added later: the same two years with fixed orders"}
SAME_DAYS = "The goods reach the stores on the same days as today, so sales do not change."
TIE_NOTE = "A tie does not mean equal; it means we could not tell them apart."
TO_PART_LOAD = "The bill is lower than today's because some cities' goods move from lorry to part load; that takes no facility."  # the report's THE WEAK BASELINE
IZMIR_DAY = ("This comes from the data set's day rule: the Izmir facility counts as two days from Gebze. If it counted as one, this cross-dock might gain days; "
             "we did not measure its sales.")  # the report's day line
LATER = "In this network the goods arrive later on average; neither a plus nor a minus from a single scenario counts as a gain or a loss."
MINUS = "A minus does not show that goods arriving sooner lower profit."
AT_MOST = "At most: the stock of the two DCs was taken as one pool; in reality expect less."
NO_DIRECTION = "too high or too low, we do not know"
NO_VERDICT = "no verdict"


def _bill(gap: float, verdict: str) -> str:
    """In a network whose days are today's the net gap is the gap of the bill."""
    return "a tie" if verdict == report.TIE else f"TRY {_m(gap)} million a year {verdict}"


def _was_measured(v: report.Data, arm: str, measured: str) -> bool:
    """Did the network's sales run with this measurement? Where they did not, `measured["same"]` is not read: it carries another measurement's number."""
    return measured == "planned" or (measured in v.measured and (measured != "same" or v.sales[arm]["identity"] in v.ran))


def verdict(v: report.Data, x: dict, today_days: float) -> dict:
    """The verdict above the cards; `condition` is the small line under it. The real baseline is the corrected network: looking cheaper than today's network
    does not show that the facility gains anything. A result whose sales ran in a single scenario has no verdict."""
    arm, a0, a2 = x["arm"], x["verdict"], x["verdict_a2"]
    if arm == "A0":
        return {"word": "Today's network", "name": f"against the corrected network, {_bill(x['net_a2'], a2)}", "note": ONE_FACILITY, "condition": f"{RIVAL} {CONDITION}"}
    if arm == "A2":
        return {"word": "The corrected network", "name": f"against today's network, {_bill(x['net'], a0)}",
                "note": f"One DC, two prices before every trip: this network is the rival of a new facility. {ONE_FACILITY}", "condition": CONDITION}
    if v.same_days(arm):
        from_rule = a0 == report.CHEAPER and a2 == report.DEARER and x["rule"] == "load"
        name, notes = _bill(x["net_a2"], a2), [f"Against today's network, {_bill(x['net'], a0)}" + ("; that gain comes from the corrected rule, not from the facility." if from_rule else ".")]
    elif not x["complete"]:
        name, notes = f"{NO_VERDICT}, we measured its sales in a single scenario", [TO_PART_LOAD] * (x["rule"] == "lumoda" and x["cost_gap"] < 0 and x["days"] > today_days)
    else:
        added = [v.measured[o].verdict(arm, "A2")[0] for o in ("cal", "same") if _was_measured(v, arm, o)]
        if added == [a2, a2]:
            name, notes = f"{a2} in all three measurements", []
        else:
            name, notes = f"{a2} in the measurement we planned before seeing the result", []
            if len(added) == 2:
                notes = [f"In both measurements we added later, {added[0]}." if added[0] == added[1]
                         else f"Of the two measurements we added later, {added[0]} in the earlier year and {added[1]} with fixed orders."]
        notes.append(f"Against today's network, {a0} in the first measurement.")
    if x["over"]:
        notes.append(f"The facility exceeds its capacity in {report.s(x['over'])} of {report.s(x['weeks'])} weeks; the extra cost of the goods beyond it is not counted.")
    return {"word": "Against the corrected network", "name": name, "note": " ".join(notes) or "The cards show the gap in the bill; a single scenario cannot say what it becomes once sales are added.",
            "condition": f"{RIVAL} {CONDITION}"}


def sales(v: report.Data, x: dict, today_days: float) -> dict | None:
    """The three measurements of sales: `{rows: [{name, value, extra?, verdict}], note}`. The gross profit gap is against today's network, the verdict against
    the corrected one. Gross profit depends only on the delivery day: networks with the same days are the same run."""
    arm = x["arm"]
    if v.same_days(arm):
        return None if arm == "A0" else {"rows": [], "note": " ".join([SAME_DAYS] + [IZMIR_DAY] * (x["network"] == NETWORKS["izmir"][0]))}
    rows, minus = [], False
    for o, name in MEASUREMENTS.items():
        if not _was_measured(v, arm, o):
            rows.append({"name": name, "value": "—", "verdict": NOT_MEASURED})
            continue
        z = v if o == "planned" else v.measured[o]
        d = z.gap("profit", arm, "A0")
        extra = "a single scenario" if not x["complete"] else NO_DIRECTION if o == "same" and x["upper_bound"] else None
        if o == "planned" and x["complete"]:
            extra = f"between {report.im2(d['lowest'])} and {report.im2(d['highest'])}; of {report.s(len(d['paths']))} scenarios, plus in {report.s(d['plus'])} and minus in {report.s(d['minus'])}"
        minus |= d["median"] < 0
        # with fixed orders two biases push opposite ways, "at most" is not written there (the report's rule)
        rows.append({"name": name, "value": "at most " * (x["upper_bound"] and o != "same") + report.im2(d["median"]), **({"extra": extra} if extra else {}),
                     "verdict": z.verdict(arm, "A2")[0] if x["complete"] else NO_VERDICT})
    later = x["days"] > today_days
    notes = ([TIE_NOTE] * (report.TIE in (x["verdict"], *(z["verdict"] for z in rows))) + [MINUS] * (minus and not later) + [AT_MOST] * x["upper_bound"]
             + ["A single scenario gives no verdict."] * (not x["complete"]) + [LATER] * later)
    return {"rows": rows, "note": " ".join(notes)}


def explanation(v: report.Data, some_single: bool) -> list[str]:
    """The paragraphs of the "How it was worked out" box under the map."""
    s = report.s
    return [
        f"Under today's rule every facility sends its own lorries to the stores up to {s(PART_LOAD_THRESHOLD_KM)} kilometres away; goods for anywhere further go to a part-load carrier, a haulier that carries them on the same "
        "vehicle as other companies' loads. Under the rule by load two prices are compared before every trip: the planned cost of taking that load by lorry and the part-load carrier's charge. The cheaper one is chosen.",
        "A DC holds stock. A cross-dock does not: the goods come from Gebze at night and go out to the stores in the morning. The costs and the capacity of the cross-dock in Ankara are not in the data set, they are our assumption.",
        "The fastest facility is the one that gets the goods to the store in the fewest days; if the days are equal, the nearer one. The cheapest facility is the one that brings goods to the store's city at the lowest cost over a "
        "year; the cities were assigned with the deliveries of a period before the measurement. With Gebze alone this choice changes nothing.",
        f"The annual bill holds the transport to the stores, the transport from Gebze to the facility, the handling in the facility, its fixed cost and the yearly share of its opening cost. We measured the bill {s(len(v.paths))} times, "
        "each time with different luck in the traffic and in the unloading; the numbers are medians. The delivery day is the target day, averaged over all the goods by units; a lorry delayed on the road does not count. "
        "The days gained in the articles count only the goods that replace what the store has sold, so they can differ a little from the gap here. "
        "The day is the data set's rule and rises in steps with the straight-line distance: the Ankara facility counts as one day from Gebze, the Izmir facility as two.",
        f"We simulated sales from start to finish again in {s(len(v.paths))} separate demand scenarios; the only thing that changes from network to network is the delivery day. The number in the table is the change in gross profit "
        "against today's network, the median of the scenarios. The verdict says where the network stands next to the corrected one once this change is taken off the gap in the bill. If the scenarios do not all point the same way, "
        "or the gap is very small next to the corrected network's bill, we call it a tie.",
        "We added the two later measurements because the result of the first one swung so much from scenario to scenario; they do not replace it. From the earlier year we took only the sales; the effect of goods arriving sooner may "
        "not have built up yet that year. With fixed orders we held the DC's orders for the products sold every season at today's network's: even if the goods sell faster, no more of them come to the DC. "
        "So both measurements can show the return on speed in a cross-dock as smaller than it is. In the DCs the stock taken as one pool pulls the other way, and we do not know which way the two add up; \"at most\" speaks of the stock only.",
        *([f"Of the networks built with today's rule that change the delivery day, we measured the sales of the ones with stores assigned to the cheapest facility in a single scenario, so we gave no verdict. We never ran the fixed-order measurement "
           f"for them; they are the places in the table that say \"{NOT_MEASURED}\"."] if some_single else []),
        "Each marker on the map is a store; stores in the same city were moved apart a little so that they do not overlap. A hollow marker is a store with more than half of its deliveries by part load, a filled one a store with at "
        "least half by lorry.",
    ]


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


def _result(v: report.Data, x: dict, facility: str | None, today_days: float) -> dict:
    three = sales(v, x, today_days)
    return {"summary": {"annual_bill_mtry": _card(x["cost"] / 1e6, 1), "gap_to_today_mtry": _card(x["cost_gap"] / 1e6, 1),
                        "gap_to_corrected_mtry": _card(v.gap("cost", x["arm"], "A2")["median"] / 1e6, 1), "mean_delivery_days": _card(x["days"], 2)},
            "rows": [], "verdict": verdict(v, x, today_days), **({"sales": three} if three else {}),
            "assignment": {**({"facility": facility} if facility else {}), "stores": x["delivery"]}}


def rows(v: report.Data) -> dict[str, dict]:
    """The key on the page → the row of the report's DEMO table. With Gebze alone the two assignments are the same row."""
    row = {(x["network"], x["rule"], x["assignment"]): x for x in report.demo_results(v)}
    return {f"{a}|{k}|{m}": row[network, rule, m if facility else None]
            for a, (network, _, facility) in NETWORKS.items() for k, (rule, _) in RULES.items() for m in ASSIGNMENTS}


def build(v: report.Data, node: pd.DataFrame, version: str | None = None) -> dict:
    """The content of the demo file: `{version, parameters, notes, network, results}`."""
    row = rows(v)
    [today_days] = {x["days"] for x in row.values() if x["arm"] == "A0"}
    results = {key: _result(v, x, NETWORKS[key.split("|")[0]][2], today_days) for key, x in row.items()}
    labels = [("network", "Network", {a: name for a, (_, name, _) in NETWORKS.items()}), ("rule", "Transport rule", {k: name for k, (_, name) in RULES.items()}),
              ("assignment", "Which facility serves a store (if there is a second one)", ASSIGNMENTS)]
    return {"version": version if version is not None else _version(),
            "parameters": [{"name": name, "label": label, "values": list(d), "value_labels": dict(d), "start": b} for (name, label, d), b in zip(labels, START)],
            "notes": explanation(v, not all(x["complete"] for x in row.values())), "network": places(v, node), "results": results}


def _version() -> str:
    """The version of the code: HEAD's short digest (no date: two builds from the same commit are the same byte for byte)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001 — no git, a local copy
        return "local"


def text(content: dict) -> str:
    """The JSON text; `ValueError` over the budget (`BUDGET`)."""
    m = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    if len(m.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file is over its budget: {len(m.encode('utf-8'))} bytes ≥ {BUDGET}")
    return m


def write(content: dict, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return target


def read(run: Path) -> report.Data:
    """`report.read`, with the three sales measurements the demo puts side by side."""
    v = report.read(run)
    if v.same is None:
        raise report.Missing(f"{run.with_name('same_goods.json')} is not there: the demo puts the three sales measurements side by side; first: python -m network_design.same_goods_runner")
    return v


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python scenarios.py <target.json>", file=sys.stderr)
        return 1
    try:
        content = build(read(report.RUN), nodes())
    except report.Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    print(f"written: {write(content, Path(argv[0]))}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
