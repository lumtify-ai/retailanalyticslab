"""A made-up `run.json` and `demo.json`: every field the report reads, with consistent but invented numbers.

An arm's hours on a path are the path's Lumoda hours minus the arm's saving; numbers are changed by hand to test the report.
"""

import copy
import dataclasses
import json

import numpy as np
import pandas as pd

from warehouse_picking import decomposition, story, calibration, runner, measure
from warehouse_picking import constants as s
from warehouse_picking.setting import Setting

DAY = {"cal": 364, "2024": 366, "2025": 363}
ONLINE_PER_DAY, STORE_PER_DAY = 1000, 10
SAVING = {"K0": 0.0, "K1": 0.02, "K2": 0.10, "K3": 0.15, "K4": 0.18, "K5": 0.20}  # share of Lumoda's hours
LATE = {"K0": (20, 100), "K1": (20, 100), "K2": (10, 130), "K3": (20, 160), "K4": (12, 80), "K5": (12, 80)}  # per year
K4 = Setting(wave_min=30, last_min=30, evening_wave_min=120)
SETTINGS = {"K0": Setting(), "K1": Setting(), "K2": Setting(n=10), "K3": Setting(wave_min=30), "K4": K4,
            "K5": dataclasses.replace(K4, local_rounds=10)}


def breakdown(name: str, day: int, path: int, sec: float = 10.0) -> dict:
    """Lumoda's hours on a path are 200 + 2 × path a day. Half of the saving is walking, half congestion; every second of
    sorting adds 0.8 hours a day (no sorting in K0 and K1)."""

    lumoda = day * (200.0 + 2 * path)
    sorting = 0.0 if name in ("K0", "K1") else day * 0.8 * sec
    saving = SAVING[name] * lumoda + (0.0 if name in ("K0", "K1") else day * 8.0)
    walking, search = 0.4 * lumoda - saving / 2, 0.3 * lumoda
    uncongested = walking + search + sorting
    hours = uncongested + 0.3 * lumoda - saving / 2
    store, online = (LATE[name][0] * day // 363, (LATE[name][1] + path) * day // 363)
    tours_online = day * (ONLINE_PER_DAY if name in ("K0", "K1") else 100)
    week = [day // 7 + (i < day % 7) for i in range(7)]
    rest = [0] * (len(s.LATE_MIN_EDGES) + 1)
    rest[3] = online
    hourly = [0] * 24
    hourly[10], hourly[20] = day * 600, day * 400
    return {
        "day": day, "tour": tours_online + day * 80, "tours_online": tours_online, "tours_store": day * 80,
        "lines": day * 5500, "lines_online": day * 1500, "units": day * 9000,
        "order": day * (ONLINE_PER_DAY + STORE_PER_DAY), "orders_online": day * ONLINE_PER_DAY, "orders_store": day * STORE_PER_DAY,
        "single_line_online": day * 700, "single_order_tours": tours_online if name in ("K0", "K1") else day * 5,
        "picker_hours": hours, "hours_store": 0.4 * hours, "hours_online": 0.6 * hours, "hours_1_5": 0.55 * hours,
        "uncongested_hours": uncongested, "walk_hours": walking, "search_pick_hours": search, "sorting_hours": sorting,
        "walk_m": walking * 3600, "walk_m_online": walking * 1800, "waiting_hours": day * 90.0,
        "active_total": 12 * tours_online, "missed_cutoff_store": store, "missed_cutoff_online": online,
        "unavoidable_late": online // 2, "overtime_tours": day * 3, "started_after_tours": day, "started_after_hours": day * 0.25,
        "late_release_gap": rest, "online_by_hour": hourly, "week_days": week,
        "week_hours": [hours * h / day for h in week], "week_tours": [h * 1080 for h in week],
        "week_online": [h * ONLINE_PER_DAY for h in week], "week_store": [h * STORE_PER_DAY for h in week]}


def _paths(name, day, sec=10.0) -> dict:
    return {y: breakdown(name, day, y, sec) for y in s.PATHS}


def _calibration() -> dict:
    arms = {}
    for name in ("K2", "K3", "K4", "K5"):
        a = SETTINGS[name]
        o = breakdown(name, DAY["cal"], 0)
        lines = {**dataclasses.asdict(a), "identity": a.identity, "hours": o["picker_hours"], "late_store": o["missed_cutoff_store"],
                 "late_online": o["missed_cutoff_online"], "ratio_store": .5, "ratio_online": .8,
                 "after_hours": o["started_after_hours"], "cost": o["picker_hours"] + 0.5 * o["started_after_hours"]}
        arms[name] = {"setting": {**dataclasses.asdict(a), "identity": a.identity}, "position": 1, "margin_held": name != "K3",
                      "table": [lines | {"identity": "x", "hours": lines["hours"] + 5000, "ratio_store": None}, lines]}
    return {"key": "x", "lumoda": breakdown("K0", DAY["cal"], 0), "arms": arms}


def _waves() -> list[dict]:
    """K3's calibration rows: the first has 5,000 more hours, and the gap is in congestion."""
    o = breakdown("K3", DAY["cal"], 0)
    return [{"wave_min": SETTINGS["K3"].wave_min, "measurement": o | {"picker_hours": o["picker_hours"] + x}} for x in (5000, 0)]


def _day_summary(k: float) -> dict:
    return {"tour": 1100, "tours_online": 1000, "tours_store": 100, "hours": 310.5 * k, "hours_store": 140.25, "hours_online": 170.25,
            "metres": 210000.0, "late_store": 0, "late_online": 1, "orders_per_tour": 1.0, "opening_store": 34, "opening_online": 0,
            "first_online_start": 421.5, "first_store_start": 360.0, "last_store_end": 455.25, "night_last_start_min": 480.0,
            "daytime_wait_median_min": 2.5, "daytime_wait_longest_min": 88.0}


def _scene(arm: str) -> dict:
    orders_ = [{"order": f"O-{i}", "product": f"U{i}", "slot": f"P05-1{i}-1-1", "bay": 10 + i, "units": 1, "picker": f"P00{i % 2}", "release_min": 605 + 7 * i,
                "start_min": 606.0 + 7 * i, "duration_min": 3.25, "metres": 71.5 + i} for i in range(4)]
    return {"day": "20240506", "monday": 104, "online": 1234, "median_online": 1233.5, "arm": arm, "shift_start": 360,
            "roster_first": 34, "roster": [{"shift": "morning", "start_min": 360, "end_min": 840, "headcount": 34}], "store_orders": 50,
            "waiting_at_opening": 210, "arms": {"K0": _day_summary(1), arm: _day_summary(.8)}, "example_clusters": 17,
            "example": {"hours": 10, "aisle": 5, "orders": orders_, "separate_metres": 292.0, "separate_min": 13.0, "together_metres": 74.5,
                        "together_walk_sec": 74.5, "together_sorting_sec": 40.0, "cluster_size": 22, "together_earliest_min": 626,
                        "together_first_waits_min": 21, "together_volume": 12.5,
                        "spread": {name: {"order_count": 22, "tour": n, "max_orders": 23 - n, "moment": None if name == "K0" else n} for name, n in (("K0", 22), ("K2", 19), (arm, 3))},
                        "headline": [{"start_min": 630.0, "duration_min": 15.5, "metres": 160.0, "order_count": 14, "lines": 18, "from_example": 4}]}}


def _fill(day: int) -> list[int]:
    """For `breakdown`: 100 online tours a day, 1,000 orders and 5 single-order tours; 5 are full."""
    n = [0] * (s.MAX_ORDERS + 1)
    n[1], n[5], n[10], n[20] = 5 * day, day, 89 * day, 5 * day
    return n


def _late_days(head: dict, years: dict, arm: str) -> dict:
    """Each year's late orders fall on its first two Mondays (one more than half on the first), none on other days."""
    day = pd.date_range(*s.HEADLINE)
    mondays = {year: np.flatnonzero((day.year == int(year)) & (day.dayofweek == 0))[:2] for year in years}
    arms = {}
    for name in ("K0", arm):
        late = {path: np.zeros(len(day), int) for path in s.PATHS}
        for year, d in years.items():
            for path in s.PATHS:
                n = d[name][path]["missed_cutoff_online"]
                late[path][mondays[year]] = min(n, n // 2 + 1), n - min(n, n // 2 + 1)
        o, n = head[name][0], len(day)
        fixed = {"roster_hours": 424.0, "store_hours": 430.0, "store_last_end": 1250.0, "late_store": 4, "night": 1900, "night_hours": 55.5,
                 "night_first_start": 480.0, "night_last_start": 1053.0, "night_late": 0, "before_store_hours": 410.0, "before_daytime": 33,
                 "priority_share": None if name == "K0" else 0.75}
        arms[name] = {"late": {y: x.tolist() for y, x in late.items()}, "long": {y: [0] * n for y in s.PATHS},
                      "state": {a: [x] * n for a, x in fixed.items()} | {
                          "after_hours": [o["started_after_hours"] / n] * n,
                          "after_last_wave": [None if name == "K0" else 0.2 * o["started_after_hours"] / n] * n,
                          "hours": [o["picker_hours"] / n] * n, "uncongested": [o["uncongested_hours"] / n] * n, "late": late[0].tolist(),
                          "tour": [o["tour"] // n] * n, "active": [o["active_total"] // n] * n, "online": [ONLINE_PER_DAY] * n}}
    return {"day": [f"{x:%Y%m%d}" for x in day], "arms": arms}


ADDED_LATER = {"night_first": (2, -30), "plain_cutoff": (4, -50)}  # gap in late store and late online orders from the current K5, per year


def _added_later(k: dict) -> dict:
    """All three rules hold the margin; `plain_cutoff` has the lowest cost."""
    a = SETTINGS["K5"]
    k5 = k["year2023"]["K5"][0]

    def measurement(o, rule, share):
        o = copy.deepcopy(o)
        if rule != "current":
            m, online = ADDED_LATER[rule]
            n = o["missed_cutoff_online"] + online
            o |= {"missed_cutoff_store": o["missed_cutoff_store"] + m, "missed_cutoff_online": n, "unavoidable_late": 0}
            o["late_release_gap"] = [n if i == 3 else 0 for i in range(len(o["late_release_gap"]))]
            drop = share * o["walk_hours"]
            for x in ("picker_hours", "uncongested_hours", "walk_hours", "hours_online"):
                o[x] -= drop
            o["week_hours"][0] -= drop
        return o
    shares = {"current": 0.0, "night_first": 0.01, "plain_cutoff": 0.05}
    lumoda = k["calibration"]["lumoda"]
    measurements = [(a, measurement(k5, name, p)) for name, p in shares.items()]
    t = calibration.table(measurements, lumoda)
    i, held_ = calibration.choice(t)
    lines = {p: k["window"][p]["lines"] for p in ("cal", "headline")}
    summary = {"line_digest": 123, "tours": "abc", "k5_tours": "abc"}
    return {"choice": {"rule": list(shares)[i], "margin_held": held_,
                       "table": [{"rule": name, **r} for name, r in zip(shares, t.to_dict("records"))]},
            "headline": {name: {year: {path: measurement(o, name, shares[name]) for path, o in d["K5"].items()} for year, d in k["years"].items()}
                         for name in ("plain_cutoff", "night_first")},
            "plans": {"cal": {name: summary | {"lines": lines["cal"]} for name in ("ledger", *ADDED_LATER)},
                      "headline": {name: summary | {"lines": lines["headline"]} for name in ("ledger", *ADDED_LATER)}}}


SPILL = {"K0": 0.1, "K4": 0.9, "K5": 0.8, "plain_cutoff": 0.85, "full_cart": 0.9, "full_plain": 0.9}  # per day, hours that start before the end and run over


def _decomposition(k: dict) -> dict:
    """Full cart: three quarters of K5's saving. After the shift: hours started after + the part that runs over; own-shift overrun 2 hours a day more."""
    def full(k5, lum):
        o, drop = copy.deepcopy(k5), 0.25 * (lum["picker_hours"] - k5["picker_hours"])
        for x in ("picker_hours", "uncongested_hours", "walk_hours", "hours_online"):
            o[x] += drop
        o["week_hours"][0] += drop
        return o

    def working(name, o):
        after = o["started_after_hours"] + SPILL[name] * o["day"]
        return {"worked_after_hours": after, "started_before_hours": SPILL[name] * o["day"], "last_wave_hours": None if name == "K0" else 0.9 * after, "own_shift_overrun_hours": after + 2.0 * o["day"]}

    d = {"cal": {0: full(k["year2023"]["K5"][0], k["year2023"]["K0"][0])},
         "years": {year: {y: full(x["K5"][y], x["K0"][y]) for y in s.PATHS} for year, x in k["years"].items()}}
    old = {name: {"cal": {0: k["year2023"][name][0]}, "years": {year: x[name] for year, x in k["years"].items()}} for name in ("K0", "K4", "K5")}
    old |= {"full_cart": d, "plain_cutoff": {"cal": {0: k["year2023"]["K5"][0]}, "years": k["added_later"]["headline"]["plain_cutoff"]}}
    rule = pd.DataFrame(k["added_later"]["choice"]["table"])
    summary = {p: {"lines": k["window"][p]["lines"], "line_digest": 123} for p in ("cal", "headline")}
    return {"full_cart": d,
            "working": {name: {"cal": {y: working(name, o) for y, o in old[name]["cal"].items()},
                               "years": {year: {y: working(name, o) for y, o in x.items()} for year, x in old[name]["years"].items()}} for name in decomposition.PLANS},
            "choice": {"K2": {"candidate": [1], "old": {"position": 1, "cost": [1.0]}},
                       "rule": decomposition.choose_again(rule, {i: {"worked_after_hours": 100.0, "own_shift_overrun_hours": 200.0} for i in decomposition.candidates(rule)})},
            "plans": {p: {name: dict(o) for name in ("ledger", *decomposition.PLANS)} for p, o in summary.items()}}


def _combination(k: dict) -> dict:
    """The full cart's tours, 40 hours fewer."""
    a = copy.deepcopy(k["decomposition"])
    for o in (*a["full_cart"]["cal"].values(), *(o for x in a["full_cart"]["years"].values() for o in x.values())):
        o["picker_hours"] -= 40.0
    return {"measurement": a["full_cart"], "working": a["working"]["full_cart"],
            "plans": {p: {"ledger": x["ledger"], "full_plain": dict(x["ledger"])} for p, x in a["plans"].items()}}


def choose_added_later(k: dict, rule: str) -> dict:
    """Changes the 2023 numbers so that the choice gives `rule`."""
    d, lumoda = k["added_later"], k["calibration"]["lumoda"]
    if rule == "current":  # the other two are later in stores than the current rule
        for r in d["choice"]["table"][1:]:
            r["late_store"] = 2 * lumoda["missed_cutoff_store"]
            r["ratio_store"] = 2.0
    else:
        d["choice"]["table"][2] |= {"late_store": 2 * lumoda["missed_cutoff_store"], "ratio_store": 2.0}
    i, held_ = calibration.choice(pd.DataFrame(d["choice"]["table"]))
    assert d["choice"]["table"][i]["rule"] == rule
    d["choice"] |= {"rule": rule, "margin_held": held_}
    if rule == "current":
        d["headline"]["current"] = {year: o["K5"] for year, o in k["years"].items()}
    d["headline"] = {name: x for name, x in d["headline"].items() if name in (rule, "night_first")}
    return k


def rebuild(k: dict) -> dict:
    """When the headline (`years`) is changed by hand, rebuilds the fields that depend on it (total, headline arm, sensitivity, limit, scene)."""
    y = k["years"]
    k["headline"] = {name: {path: measure.add_up([y[year][name][path] for year in y]) for path in s.PATHS} for name in s.ARM_ORDER}
    arm, k["passing"] = measure.headline_arm(k["headline"])
    k["headline_arm"] = arm
    d = {name: {float(x): {path: measure.add_up([breakdown(name, DAY[year], path, x) for year in y]) for path in s.PATHS}
                for x in s.SORTING_GRID} for name in dict.fromkeys(x for x in (arm, "K5", "K2") if x)}
    for name in d:
        d[name][10.0] = k["headline"][name]
    k["sensitivity"] = d
    limit = arm or "K5"  # in the tests the headline is not K1
    k["limit"] = {"arm": limit, "measurement": {n: k["headline"][limit if n == 20 else "K2"] for n in s.LIMIT_GRID}}
    k["scene"] = _scene(limit)
    k["late_days"] = _late_days(k["headline"], y, limit)
    k["fill"] = {name: _fill(DAY["2024"] + DAY["2025"]) for name in dict.fromkeys(("K2", "K3", limit))}
    day = DAY["2024"] + DAY["2025"]
    k["fill"]["release"] = [0] * 10 + [day * ONLINE_PER_DAY]
    k["fill"]["release"][3], k["fill"]["release"][10] = day, day * (ONLINE_PER_DAY - 1)
    k["added_later"] = _added_later(k)
    k["decomposition"] = _decomposition(k)
    k["combination"] = _combination(k)
    return k


def run() -> dict:
    window = {name: {"day": g, "order": g * (ONLINE_PER_DAY + STORE_PER_DAY), "online": g * ONLINE_PER_DAY, "lines": g * 5500}
              for name, g in (("cal", DAY["cal"]), ("headline", DAY["2024"] + DAY["2025"]))}
    k = {"keys": runner.keys(), "parameters": {name: getattr(s, name) for name in runner.PARAMETERS},
         "window": window, "calibration": _calibration(), "waves": _waves(), "settings": {name: dataclasses.asdict(a) for name, a in SETTINGS.items()},
         "years": {year: {name: _paths(name, DAY[year]) for name in s.ARM_ORDER} for year in ("2024", "2025")},
         "year2023": {name: _paths(name, DAY["cal"]) for name in s.ARM_ORDER},
         "exact": {"example": [{"order_count": 6 + i % 5, "exact_sec": 300.0, "optimal": i > 0, "K3": 1.5, "K5": 0.25} for i in range(20)],
                   "mean": {"K3": 1.5, "K5": 0.25}, "worst": {"K3": 9.75, "K5": 2.5}}}
    rebuild(k)
    demo = demo_json()
    k["demo"] = {"day": "20240509", "weekdays": 521, "online": 1100, "median_online": 1099.0, "hours": 11, "orders_in_hour": 80,
                 "hour_median": 79.5, "arms": {name: story.demo_total(x["tours"]) | {"late": 0} for name, x in demo["arms"].items()}}
    k["published"] = {name: {a: o[a] for a in ("tour", "picker_hours", "walk_m", "missed_cutoff_store", "missed_cutoff_online")}
                      for name, o in (("cal", k["year2023"]["K0"][0]), ("headline", k["headline"]["K0"][0]))}
    return k


def demo_json() -> dict:
    tour = {"g": [3, 29], "m": 120.5, "min": 6.25, "n": 1, "b": 661.0}
    return {"hours": 11, "dc": {}, "arms": {"K0": {"tours": [tour] * 80, "late": 0}, "K2": {"tours": [tour | {"n": 10}] * 8, "late": 0},
                                            "K5": {"tours": [tour | {"n": 16}] * 5, "late": 0}}}


def write(folder, k: dict, demo: dict | None = None):
    y = folder / "run.json"
    y.write_text(json.dumps(copy.deepcopy(k)), encoding="utf-8")
    (folder / "demo.json").write_text(json.dumps(demo or demo_json()), encoding="utf-8")
    return y
