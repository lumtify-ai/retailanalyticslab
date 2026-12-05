"""Story run (measurement side): chooses the scene on the real data, verifies it with the referee, writes
`output/story.json`.

`python -m store_clustering.story_run [--no-hidden] [--force A,B,C,D]`

Why a separate module: `story` is a decision module and the lock does not let it reach `referee`
(`tests/test_leak.py`). This module reads the hidden segment from `referee` and gives it to
`story.choose(..., hidden=)` as a `Series`; so it is among the measurement modules
(`ALLOWED_MODULES`). The choice logic is in `story`; here there is only building the data, wiring the
referee and writing.

The record (`story.json`): the scene (`Story.as_dict`), the four stores' particulars (name, city,
region, volume grade, ML cluster, net revenue, hidden segment), the recommended ML clustering's
identity and whether the choice without the referee gives the same scene (`same_without_referee`:
`False` if the referee changed the choice).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from store_clustering import constants, features, learn, referee, rules, source, story

PATH = constants.OUTPUT / "story.json"


def inputs(decision_day=constants.DECISION_DAY) -> dict:
    """The inputs of `story.choose` from the published v4 (no hidden truth): scope, the S1 raw features,
    the K1–K4 labels, the recommended ML clustering."""
    con = source.connect()
    try:
        t = source.published_tables(con, ("store", "store_event", "product"))
        daily = con.execute(
            "select distinct date::date::timestamp as date, store_id::varchar as store_id, "
            "1 as units from sales where units > 0 and date < ?", [decision_day]).df()
        k = source.scope(t["store"], t["store_event"], daily, decision_day)
        raw = con.execute("select * from sales where date >= ? and date < ?",
                          [decision_day - pd.DateOffset(years=1), decision_day]).df()
        raw["store_id"] = raw["store_id"].astype(str)
        ids = k.loc[k["clusterable"], "store_id"]
        X = {a: features.feature_table(con, ids, t["product"], decision_day, a) for a in learn.RECOMMENDED_FAMILIES}
    finally:
        con.close()
    k2 = rules.volume_grade(raw, k, decision_day)
    o = learn.recommend(None, k, None, decision_day, features=X)
    return {"scope": k, "features": X[story.FAMILY], "k1": rules.region(k), "k2": k2,
            "k3": rules.region_grade(k, k2), "k4": rules.location(k), "revenue": rules.net_revenue(raw, k, decision_day),
            "recommendation": o}


def run(g: dict, *, hidden: bool = True, force=None):
    """Returns three values: `(h, without_referee, hidden_s)`.

    h                the chosen `Story` (verified with the referee's segments if `hidden=True`)
    without_referee  the same choice without the referee (`None` if `hidden=False`); to compare whether it
                     is the same scene as `h` (`record` → `same_without_referee`)
    hidden_s         store → hidden segment `Series` read from the referee (`None` if `hidden=False`)"""
    labels = {"k2": g["k2"], "k3": g["k3"]}
    ml = g["recommendation"].label
    hidden_s = referee.hidden_segment() if hidden else None
    h = story.choose(g["features"], g["scope"], labels, ml, hidden=hidden_s, force=force)
    without = story.choose(g["features"], g["scope"], labels, ml, force=force) if hidden else None
    return h, without, hidden_s


def _particulars(g: dict, h: story.Story, hidden_s) -> dict:
    k = g["scope"].set_index("store_id")
    out = {}
    for m in (*h.pair1, *h.pair2):
        r = k.loc[m]
        out[m] = {"name": r["name"], "city": r["city"], "region": r["region"], "type": r["type"],
                  "area_sqm": int(r["area_sqm"]), "istanbul": bool(r["istanbul"]),
                  "k2": str(g["k2"][m]), "k3": str(g["k3"][m]), "k4": str(g["k4"][m]),
                  "ml_cluster": int(g["recommendation"].label[m]), "net_revenue": float(g["revenue"][m])}
        if hidden_s is not None:
            out[m]["hidden_segment"] = str(hidden_s[m])
    return out


def record(g: dict, h, without, hidden_s) -> dict:
    o = g["recommendation"]
    out = h.as_dict()
    out["stores"] = _particulars(g, h, hidden_s)
    if h.alternative is not None:
        out["alternative"]["stores"] = _particulars(g, h.alternative, hidden_s)
    out["ml"] = {"family": o.family, "method": o.method, "k": o.k, "identity": o.identity}
    out["same_without_referee"] = None if without is None else (without.pair1, without.pair2) == (h.pair1, h.pair2)
    return out


def arguments(argv=None) -> argparse.Namespace:
    """Command line: `--no-hidden`, `--force A,B,C,D` (`force` parsed: ((A, B), (C, D)) or None),
    `--output`."""
    p = argparse.ArgumentParser(prog="store_clustering.story_run", description=__doc__.splitlines()[0])
    p.add_argument("--no-hidden", action="store_true", help="do not wire the referee (no verification)")
    p.add_argument("--force", help="A,B,C,D: pair 1 A-B, pair 2 C-D")
    p.add_argument("--output", type=Path, default=PATH)
    a = p.parse_args(argv)
    if a.force:
        m = [x.strip() for x in a.force.split(",")]
        if len(m) != 4 or not all(m):
            p.error("--force needs four stores: A,B,C,D")
        a.force = ((m[0], m[1]), (m[2], m[3]))
    else:
        a.force = None
    return a


def main(argv=None) -> int:
    a = arguments(argv)
    g = inputs()
    h, without, hidden_s = run(g, hidden=not a.no_hidden, force=a.force)
    out = record(g, h, without, hidden_s)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"story: pair 1 {h.pair1}, pair 2 {h.pair2}, relaxed {h.relaxed or 'none'}, "
          f"rejected {h.rejected} -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
