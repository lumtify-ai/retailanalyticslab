"""The story run (the measurement side): chooses the scene in the real data, checks it with the
referee, writes `output/story.json`.

    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python -m size_and_pack.story_run [--no-referee]

Why a separate module (the Store clustering `story_run` pattern): `story` is a decision module and
the lock does not let it reach the `referee` (`tests/test_leak.py`). This module reads the hidden
shift from the `referee` and gives it to `story.choose(..., shift=)` as a `Series`; it is one of the
measurement modules (`ALLOWED_MODULES`). The choice's logic lives in `story`; here there is only
building the data, attaching the referee and writing.

The inputs come from the published English v4 data, before the decision day (`DECISION_DAY`): the
curve's tables (`curve.curve_tables`: weekly sales and stock snapshots), `pack` and the
`initial_allocation` rows of `shipment`; the curve is `curve.store_curve` (the same rule and data as
the curve of the game's path 0). Referee: the effective (clipped) hidden shift (`referee.shift`).

The record (`story.json`): the scene (`Story.as_dict`), the two stores' cards (name, city, region,
type, m²), `code` (the digest of the package code; the report rejects an old record) and whether
the choice without the referee gives the same scene (`unrefereed_same`); since the condition "the
target sizes sell out first" was added after the results were seen, the summary of the choice
without it (`first_condition`).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from size_and_pack import constants, curve, referee, source, story

STORY_JSON = constants.OUTPUT / "story.json"
RECORD_VERSION = 1
# The modules that fix the scene. The Turkish list (egri, hikaye_sec, hikaye_kos, kaynak,
# sabitler) plus `ordering`, new in this edition: the scene order and the tie-breaks go through it.
CODE_MODULES = ("curve", "story", "story_run", "source", "constants", "ordering")


def code_digest() -> str:
    """The digest of the code that fixes the scene (`CODE_MODULES`; line ends LF)."""
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for m in CODE_MODULES:
        p = root / f"{m}.py"
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def inputs(decision_day=constants.DECISION_DAY) -> dict:
    """The inputs of `story.choose` from the published English v4 (no hidden truth): tables and
    curve."""
    decision = pd.Timestamp(decision_day)
    con = source.connect()
    try:
        t = curve.curve_tables(con, decision)
        t |= source.published_tables(con, ("pack",))
        t["shipment"] = con.execute(
            "select date, arrival_date, source::varchar as source, destination::varchar as destination, "
            "product_id::varchar as product_id, units, type::varchar as type, pack_id::varchar as pack_id "
            "from shipment where type = ? and date < ?", [story.INITIAL_ALLOCATION, decision]).df()
    finally:
        con.close()
    scope = source.scope(t, decision)
    c = curve.store_curve(t, scope, decision)
    return {"tables": t, "scope": scope, "curve": c, "decision_day": decision}


def execute(g: dict, *, referee_check: bool = True):
    """Returns four values: `(h, unrefereed, shift, without_first)`.

    h              the chosen `Story` (confirmed with the referee's shift if `referee_check`)
    unrefereed     the same choice without the referee (`None` if `referee_check` is False)
    shift          store → the effective hidden shift read from the referee (`None` if
                   `referee_check` is False)
    without_first  the scene the same referee would choose without the "sells out first"
                   condition (added later; `story.choose(first=False)`), or `None` without a scene"""
    shift = referee.shift() if referee_check else None
    h = story.choose(g["tables"], g["curve"], g["decision_day"], shift=shift)
    unrefereed = story.choose(g["tables"], g["curve"], g["decision_day"]) if referee_check else None
    try:
        without_first = story.choose(g["tables"], g["curve"], g["decision_day"], shift=shift, first=False)
    except ValueError:
        without_first = None
    return h, unrefereed, shift, without_first


def _store_cards(g: dict, h: story.Story) -> dict:
    k = g["scope"].set_index("store_id")
    out = {}
    for m in (h.large["store"], h.small["store"]):
        r = k.loc[m]
        out[m] = {"name": str(r["name"]), "city": str(r["city"]), "region": str(r["region"]),
                  "type": str(r["type"]), "area_sqm": int(r["area_sqm"]), "istanbul": bool(r["istanbul"])}
    return out


def _same_scene(a: story.Story, b: story.Story) -> bool:
    return all(a_[x] == b_[x] for a_, b_ in ((a.large, b.large), (a.small, b.small)) for x in ("store", "option"))


def _scene_summary(h: story.Story | None) -> dict | None:
    if h is None:
        return None
    return {"large": h.large["store"], "small": h.small["store"], "option_large": h.large["option"],
            "option_small": h.small["option"], "step": int(h.step), "relaxed": list(h.relaxed),
            "roles": h.roles}


def record(g: dict, h, unrefereed, without_first=None) -> dict:
    out = {"version": RECORD_VERSION, "code": code_digest(), "decision_day": g["decision_day"].date().isoformat(),
           **h.as_dict()}
    out["stores"] = _store_cards(g, h)
    if h.alternative is not None:
        out["alternative"]["stores"] = _store_cards(g, h.alternative)
    out["unrefereed_same"] = None if unrefereed is None else _same_scene(h, unrefereed)
    out["first_condition"] = {"added_later": True, "without": _scene_summary(without_first),
                              "same": None if without_first is None else _same_scene(h, without_first)}
    return out


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="size_and_pack.story_run", description=__doc__.splitlines()[0])
    p.add_argument("--no-referee", action="store_true", help="do not attach the referee (no check)")
    p.add_argument("--output", type=Path, default=STORY_JSON)
    a = p.parse_args(argv)
    g = inputs()
    h, unrefereed, _, without_first = execute(g, referee_check=not a.no_referee)
    out = record(g, h, unrefereed, without_first)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"story: large {h.large['store']} / small {h.small['store']} ({h.large['option']}, "
          f"{h.small['option']}), step {h.step}, relaxed {h.relaxed or 'none'}, roles {h.roles}, "
          f"rejected {h.rejected} -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
