"""The story ladder (spec §6; `story`, toy fixture).

The toy world has a store shifted to large sizes in Anatolia, S06 (Erzurum), and one shifted to
small sizes in Istanbul, S01 (`conftest.PROFILE`); the stock snapshots are normally always full
(`in_stock_days` 7). The tests build the scene by editing the snapshots of the SS24 options: in S06
sizes 4 and 5 see days off the shelf in the first weeks and size 1 stays on the shelf through the
window; in S01 the other way round. The curve is built by hand in the toy (the profile and the
source are the scene's input; the curve's estimate is tested in `test_curve.py`).
"""

import json

import conftest
import numpy as np
import pandas as pd
import pytest

from size_and_pack import constants, curve, source, story, story_run

DECISION = conftest.DECISION
START = pd.Timestamp("2024-02-12")          # the first full week of the toy SS24 initial allocation (arrives on a Saturday)
OPT = "OPT-SS24-A"


def _curve(profile: dict, unreadable=()) -> curve.Curve:
    ids = list(profile)
    E = pd.DataFrame([conftest.SHARE[p] for p in profile.values()], index=pd.Index(ids, name="store_id"),
                     columns=curve.COLUMNS)
    return curve.Curve(store=E, profile=pd.Series(profile, name="profile").rename_axis("store_id"),
                       chain=np.array(conftest.SHARE["medium"]),
                       source={m: "profile" if m in unreadable else "store" for m in ids})


def _scene_curve(**change):
    return _curve({**conftest.PROFILE, **change}, unreadable=(conftest.NEW,))


def _empty(t: dict, store: str, option: str, sizes: dict) -> dict:
    """`sizes`: size order → (week, days off the shelf): in that full week's snapshot after arrival
    (the Monday after the week) `in_stock_days` 7 − days off, units 0 in that snapshot and after."""
    t = dict(t)
    st = t["stock"].copy()
    u = t["product"].set_index("product_id")
    order = st["product_id"].map(u["size_order"])
    opt = st["product_id"].map(u["option_id"]) == option
    for b, (week, off) in sizes.items():
        snapshot = START + pd.Timedelta(days=7 * week)
        m = opt & (order == b) & (st["store_id"] == store)
        same = m & (st["date"] == snapshot)
        after = m & (st["date"] > snapshot)
        st.loc[same, "in_stock_days"] = 7 - off
        st.loc[same | after, "units"] = 0
        st.loc[after, "in_stock_days"] = 0
    t["stock"] = st
    return t


def _scene(tables):
    t = _empty(tables, "S06", OPT, {4: (1, 3), 5: (2, 2)})
    return _empty(t, "S01", OPT, {1: (1, 4), 2: (2, 1)})


def test_story_ladder(tables):
    """The strict step: in the same option, sizes 4–5 sell out in the first two weeks in the large
    Anatolian store and size 1 stays; the other way round in the small Istanbul store; both get the
    standard 1-2-2-1-1 pack."""
    h = story.choose(_scene(tables), _scene_curve(), DECISION)
    assert (h.large["store"], h.small["store"]) == ("S06", "S01")
    assert h.large["option"] == h.small["option"] == OPT
    assert h.step == 0 and h.relaxed == [] and h.roles == "cast"
    assert h.large["pattern"] == h.small["pattern"] == "1-2-2-1-1"
    assert h.large["packs"] == h.small["packs"] == 3
    bl = {r["size_order"]: r for r in h.large["sizes"]}
    assert (bl[4]["sold_out_week"], bl[5]["sold_out_week"], bl[1]["sold_out_week"]) == (1, 2, None)
    assert bl[4]["empty_days"] == 3 + 7 * (story.WINDOW_WEEKS - 1)      # the sell-out week + the empty weeks after
    assert bl[1]["empty_days"] == 0 and bl[1]["left"] > 0
    assert [r["received"] for r in h.large["sizes"]] == [3, 6, 6, 3, 3]
    bs = {r["size_order"]: r for r in h.small["sizes"]}
    assert (bs[1]["sold_out_week"], bs[2]["sold_out_week"], bs[5]["sold_out_week"]) == (1, 2, None)
    assert h.large["sales"] == sum(r["sales"] for r in h.large["sizes"]) > 0
    assert h.check is None and h.rejected == 0
    s = h.as_dict()
    assert s["large"]["store"] == "S06" and s["alternative"] is None


def test_story_relaxes_and_records(tables):
    """If size 2 sells out only in week 3 in the small store, the strict step does not hold: the
    early window relaxes to 3 weeks and the record says so."""
    t = _empty(tables, "S06", OPT, {4: (1, 3), 5: (2, 2)})
    t = _empty(t, "S01", OPT, {1: (1, 4), 2: (3, 1)})
    h = story.choose(t, _scene_curve(), DECISION)
    assert (h.large["store"], h.small["store"]) == ("S06", "S01")
    assert h.step == 1 and len(h.relaxed) == 1 and "3 weeks" in h.relaxed[0]


def test_story_target_sizes_sell_out_first(tables):
    """If a middle size also sells out in the first week in the small store, the lesson weakens
    ("sizes 1 and 2 sell out first" does not hold): the scene is found only when the order condition
    relaxes, and the record says so."""
    t = _empty(tables, "S06", OPT, {4: (1, 3), 5: (2, 2)})
    t = _empty(t, "S01", OPT, {1: (1, 4), 2: (2, 1), 3: (1, 2)})
    h = story.choose(t, _scene_curve(), DECISION)
    assert (h.large["store"], h.small["store"]) == ("S06", "S01")
    assert h.step == len(story.LADDER) - 2 and "order" in h.relaxed[-1]
    h0 = story.choose(t, _scene_curve(), DECISION, first=False)       # without the condition added later: the strict step
    assert (h0.large["store"], h0.small["store"], h0.step) == ("S06", "S01", 0)


def test_story_similar_option(tables):
    """If the small store's mirror image is not in the same option but in another option of the same
    season with the same size set, the similar-option step opens; in the toy B is Women's Numeric (a
    different set), so there is no such option and no scene: an error."""
    t = _empty(tables, "S06", OPT, {4: (1, 3), 5: (2, 2)})
    t = _empty(t, "S01", "OPT-SS24-B", {1: (1, 4), 2: (2, 1)})
    with pytest.raises(ValueError, match="scene"):
        story.choose(t, _scene_curve(), DECISION)


def test_story_roles_reversed(tables):
    """If the data has an Istanbul store shifted to large sizes and an Anatolian one shifted to small
    sizes, and no pair fits the cast, the story follows the data: the roles turn round, the lesson
    stays the same."""
    t = _empty(tables, "S01", OPT, {4: (1, 3), 5: (2, 2)})
    t = _empty(t, "S06", OPT, {1: (1, 4), 2: (2, 1)})
    e = _scene_curve(S01="large", S02="large", S06="small", S07="small")
    h = story.choose(t, e, DECISION)
    assert (h.large["store"], h.small["store"]) == ("S01", "S06")
    assert h.roles == "reversed" and any("roles" in g for g in h.relaxed)


def test_story_referee_rejects_and_alternative(tables):
    """The referee (only a check; the shift comes as an argument): if the first scene's large store is
    not really shifted to large sizes it is rejected and the next scene is chosen. The alternative
    leaves out the first scene's stores."""
    t = _scene(tables)
    t = _empty(t, "S07", OPT, {4: (2, 1), 5: (2, 1)})        # the second large candidate sells out later
    t = _empty(t, "S02", OPT, {1: (2, 1), 2: (2, 1)})
    shift = pd.Series({m: conftest.SHIFT[p] for m, p in conftest.PROFILE.items()}).astype(int)
    h = story.choose(t, _scene_curve(), DECISION, shift=shift)
    assert (h.large["store"], h.small["store"]) == ("S06", "S01") and h.rejected == 0
    assert h.check == {"shift": {"S06": 1, "S01": -1}, "large": True, "small": True}
    assert h.alternative is not None
    assert {h.alternative.large["store"], h.alternative.small["store"]} == {"S07", "S02"}
    wrong = shift.copy()
    wrong["S06"] = 0
    h2 = story.choose(t, _scene_curve(), DECISION, shift=wrong)
    assert h2.large["store"] == "S07" and h2.rejected >= 1


def test_story_does_not_see_after_the_decision(tables):
    """Stock and shipment rows after the decision day do not change the scene; a store with an
    unreadable curve (the fallback curve) does not enter the scene."""
    t = _scene(tables)
    h = story.choose(t, _scene_curve(), DECISION)
    t2 = dict(t)
    st = t["stock"].copy()
    st.loc[st["date"] >= DECISION, "in_stock_days"] = 0
    t2["stock"] = st
    sv = t["shipment"].copy()
    sv.loc[sv["date"] >= DECISION, "units"] = 999
    t2["shipment"] = sv
    assert story.choose(t2, _scene_curve(), DECISION).as_dict() == h.as_dict()
    with pytest.raises(ValueError, match="scene"):
        story.choose(t, _curve(conftest.PROFILE, unreadable=("S06", "S07", conftest.NEW)), DECISION)


def test_story_ladder_definition():
    """The ladder goes from strict to loose; each step adds to the one before; the roles relax before
    the lesson, the lesson (sells out first, two sizes) last."""
    m = story.LADDER
    assert m[0].relaxed == () and m[0].early == story.EARLY_WEEKS
    assert all(len(b.relaxed) == len(a.relaxed) + 1 for a, b in zip(m, m[1:]))
    assert m[-1].two_sizes is False and m[-2].first is False and m[-2].two_sizes is True
    assert m[-3].roles == "free" and m[-3].first is True
    assert constants.CURVE_WINDOW_WEEKS == story.WINDOW_WEEKS


def test_story_scene_order_is_canonical(tables):
    """The ids break ties in the Turkish text order (canonical keys): in the alternative-only toy
    scene the two large candidates tie on every measure, and the one whose id sorts first in the
    Turkish edition wins. Store ids keep their order in English (M… → S…), so S06 before S07."""
    t = _empty(tables, "S06", OPT, {4: (1, 3), 5: (2, 2)})
    t = _empty(t, "S07", OPT, {4: (1, 3), 5: (2, 2)})
    t = _empty(t, "S01", OPT, {1: (1, 4), 2: (2, 1)})
    h = story.choose(t, _scene_curve(), DECISION)
    assert (h.large["store"], h.small["store"]) == ("S06", "S01")
    assert h.alternative is None or h.alternative.large["store"] == "S07"


def test_story_run_record(tables):
    """The measurement side's record: the scene, the two stores' cards, the code digest, whether the
    choice without the referee is the same; it is written to JSON."""
    t = _scene(tables)
    g = {"tables": t, "scope": source.scope(t, DECISION), "curve": _scene_curve(), "decision_day": DECISION}
    h = story.choose(t, g["curve"], DECISION)
    out = story_run.record(g, h, h, story.choose(t, g["curve"], DECISION, first=False))
    assert out["code"] == story_run.code_digest() and out["decision_day"] == "2025-02-07"
    assert set(out["stores"]) == {"S06", "S01"} and out["stores"]["S01"]["istanbul"] is True
    assert out["unrefereed_same"] is True and out["large"]["store"] == "S06"
    assert out["first_condition"]["added_later"] is True and out["first_condition"]["same"] is True
    assert out["first_condition"]["without"]["step"] == 0
    assert json.loads(json.dumps(out, ensure_ascii=False)) == out
