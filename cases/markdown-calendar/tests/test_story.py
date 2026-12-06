"""`markdown_calendar.story`: a jumpsuit's story from the published tables (the toy fixture), the clearance
markdown, the history window, the largest-remainder copy; in the SMALL world the decision moment end to end
(the `View` built from path 0 Lumoda's tables reproduces the arms' logs exactly).

The analysis's toy check (`analysis.option_table`, `season_block`) is here too: it reads the same toy tables.

Ported from the Turkish `tests/test_hikaye.py`: the same tests and numbers.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest
from conftest import toy_connect, toy_tables

import analysis
from markdown_calendar import game, story

OPT = "SS25-a"           # wave 1, launch 2025-02-10, markdown 2025-06-30, exit 2025-08-25; list price 700


def _tables():
    t = toy_tables()
    u = t["product"]
    u["model_name"] = "Dungarees"
    u["colour"] = "Navy"
    u["cost_price"] = u["list_price"] * 0.4
    u["price_segment"] = "mid"
    t["shipment"] = pd.DataFrame({
        "date": pd.to_datetime(["2025-02-03", "2025-02-03", "2025-08-25"]),
        "arrival_date": pd.to_datetime(["2025-02-05", "2025-02-05", "2025-08-27"]),
        "source": ["DC", "DC", "S1"], "destination": ["S1", "ONL", "S2"],
        "product_id": [f"{OPT}-S", f"{OPT}-S", f"{OPT}-M"], "units": [30, 5, 4],
        "type": ["initial_allocation", "initial_allocation", "outlet_transfer"], "pack_id": [None, None, None]})
    t["purchase_order"] = pd.concat([t["purchase_order"], pd.DataFrame({
        "order_id": ["PO9", "PO9", "PO9"], "type": ["initial"] * 3, "option_id": [OPT] * 3,
        "product_id": [f"{OPT}-{b}" for b in "SML"], "supplier_id": ["SUP1"] * 3,
        "order_date": pd.to_datetime(["2024-10-01"] * 3), "planned_delivery": pd.to_datetime(["2025-01-20"] * 3),
        "actual_delivery": pd.to_datetime(["2025-01-27"] * 3), "units": [400, 400, 400]})], ignore_index=True)
    t["purchase_order"]["units"] = t["purchase_order"]["units"].astype("int32")
    return t


@pytest.fixture
def con():
    c = toy_connect(_tables())
    yield c
    c.close()


def test_story_toy(con):
    k = story.profile(con, OPT)
    assert (k["wave"], k["list_price"], k["launch"], k["markdown"], k["exit"]) == (1, 700.0, "2025-02-10",
                                                                                    "2025-06-30", "2025-08-25")
    assert k["decision_day"] == "2025-05-05" and k["markdown_monday"] == "2025-06-30"       # max(I − 56, L + 42)
    assert (k["supply_initial"], k["supply_rpt"], k["rpt"]) == (1200, 0, [])
    series = story.weekly_series(con, OPT, k)
    first, md = series[0], next(r for r in series if r["week"] == 0)
    assert (first["week"], first["launch_week"], first["week_start"]) == (-20, 0, "2025-02-10")
    assert series[-1]["week_start"] == "2025-11-17"                                          # the week of exit + 84
    assert md["sales"] == 2 * 3 * 7 and md["rate"] == pytest.approx(0.3)                     # 7 stores × 3 sizes × 2
    assert md["store_stock"] == 6 * 3 * 10                                                   # ONL's row does not count
    d = story.stock_spread(con, OPT, "2025-06-30", n=2)
    assert (d["store"], d["istanbul"], d["anatolia"], d["store_count"], d["dc"]) == (180.0, 60.0, 120.0, 6, 0.0)
    assert [m["store_id"] for m in d["largest"]] == ["S1", "S2"] and d["largest"][0]["istanbul"]
    t = story.jumpsuit(con, OPT)
    assert t["supply"] == 1200 and t["sales_before"] == 20 * 42 and t["str_markdown"] == pytest.approx(100 * 840 / 1200)
    assert t["lumoda"] == {"deepest": pytest.approx(0.3), "first_markdown_week": 0}
    g = story.shirt(con, OPT)
    assert g["sent_to_stores"] == 30 and g["sales_before_physical"] == 20 * 36              # what went to and sold at ONL does not count
    assert g["str_lumoda"] == pytest.approx(720 / 30) and g["str_supply"] == pytest.approx(840 / 1200)


def test_clearance_markdown():
    assert story.clearance_markdown(100.0, 200.0, 2.0) == pytest.approx(1 - 0.5 ** 0.5)
    assert story.clearance_markdown(300.0, 200.0, 2.0) == 0.0 and story.clearance_markdown(1.0, 0.0, 2.0) == 0.0
    assert math.isnan(story.clearance_markdown(100.0, 200.0, 0.0))
    # the smaller ε, the larger the markdown needed to clear the stock (the plain ε's lesson)
    assert story.clearance_markdown(100.0, 200.0, 0.2) > story.clearance_markdown(100.0, 200.0, 1.8)


def test_window():
    p = story._Window(10, np.arange(12).reshape(4, 3))
    assert p[11:13, np.array([0, 2])].tolist() == [[3, 5], [6, 8]]
    with pytest.raises(IndexError):
        p[9:12, [0]]
    with pytest.raises(TypeError):
        p[10, [0]]


def test_largest_remainder_equals_v4():
    """`story.largest_remainder` is a copy of the generator's `plan.en_buyuk_kalan` (the story does not import
    the generator)."""
    from perakende_veri.v4.plan import en_buyuk_kalan as v4_largest_remainder
    rng = np.random.default_rng(7)
    cases = [(0, np.array([1, 2])), (5, np.zeros(3)), (7, np.array([1, 1, 1])), (10, np.array([3, 3, 3, 1])),
             (1, np.array([1.0, 1.0]))]
    cases += [(int(rng.integers(0, 50)), rng.integers(0, 9, size=int(rng.integers(1, 7)))) for _ in range(30)]
    for n, p in cases:
        np.testing.assert_array_equal(story.largest_remainder(n, p), v4_largest_remainder(n, p))


def test_analysis_toy(con):
    t = analysis.option_table(con, "SS25")
    assert list(t["option_id"]) == [f"SS25-{h}" for h in "abcdef"]
    a = t.set_index("option_id").loc[OPT]
    # weekly sales on Mondays: up to markdown − 28 (06-02) 16 weeks, in the early window 4, in the markdown period 2 (until 07-07)
    assert (a["sales_full"], a["sales_early"], a["sales_markdown"]) == (16 * 42, 4 * 42, 2 * 42)
    assert (a["supply_initial"], a["supply"], a["outlet_transfer"], a["deepest"]) == (1200, 1200, 4, pytest.approx(0.3))
    b = analysis.season_block(con, "SS25")
    assert b["steps"] == {"distribution": {"0.30": 6}}       # the "before the markdown" counts from path 0's run (build)
    assert sum(c["options"] for c in b["str"]["quartiles"]) == 6
    wk = {r["week"]: r["units"] for r in b["weekly"]}
    assert min(wk) == -8 and wk[0] > 0
    q = analysis.quartile_label(np.array([5.0, 1.0, 1.0, 9.0]), np.array(["d", "c", "a", "b"]))
    assert q.tolist() == [3, 2, 1, 4]                                   # ties by option_id


@pytest.fixture(scope="module")
def small_setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("markdown_story")
    setup = game.Setup(scale="small", cache=root / "runs", output=root / "output", learning=root / "learning",
                       progress=False)
    game.run_all("path0", setup, names={"lumoda", "opt_SS25", "opt_trap_SS25"})
    return setup


def test_story_small_decision_moment(small_setup):
    """The decision moment built from path 0 Lumoda's tables reproduces the opt and opt_trap runs' log of that
    Monday exactly (every option's sellable stock; the scene option's rate, forecast sales, expected leftover)."""
    h = story.build(small_setup)
    assert h["scene_fallback"] and h["decision_day_consistent"] and h["scale"] == "small"
    assert set(h["missing_arms"]) == {f"{k}_SS25" for k in game.PATH0_ARMS} - {"opt_SS25", "opt_trap_SS25"}
    e = h["elasticity"]
    for arm in ("opt", "opt_trap"):
        d = e["checks"][arm]
        assert d["equal"] and d["sellable_options"] == d["sellable_equal"] > 1, (arm, d)
    r = {x["name"]: x for x in e["eps_rows"]}
    assert set(r) == {"plain", "markdown", "promotion", "true"} and r["plain"]["eps"] < 1 and r["plain"]["dp_rate"] == 0.0
    assert r["promotion"]["dp_rate"] == e["checks"]["opt"]["log"]["rate"]
    assert {"many", "few", "shirt"} == set(h["arms"]["opt"]["options"]) and "lumoda" in h["arms"]
    with pytest.raises(story.Missing, match="not in the cache"):
        story.build(game.Setup(scale="small", cache=small_setup.cache.parent / "empty", output=small_setup.output,
                               learning=small_setup.learning, progress=False))


def test_analysis_small_metrics_path0_lumoda(small_setup):
    """DATA's metrics blocks equal path 0 Lumoda's game.json metrics and quartiles exactly (Ruling R21); the
    published supply and the DC leftover / dead stock are the same too."""
    a = analysis.build(small_setup)
    o = json.loads(small_setup.game_path.read_text(encoding="utf-8"))["runs"]["lumoda"]
    assert a["lumoda_key"] == o["key"]
    for z, lu in o["metrics"].items():
        b = a["seasons"][z]["metrics"]
        assert all(b["metrics"][k] == pytest.approx(lu[k], abs=1e-6) for k in analysis.METRIC_FIELDS), z
        assert [c["markdown_try"] for c in b["quartiles"]] == pytest.approx([c["markdown_try"] for c in o["quartiles"][z]])
        km = a["seasons"][z]["steps"]                        # with the daily rate (metrics first_md_day)
        assert set(km) == {"distribution", "early_marked_down", "marked_down_before_lumoda"} and "steps" not in b
        assert 0 <= km["marked_down_before_lumoda"] <= km["early_marked_down"] <= sum(km["distribution"].values())
        h = a["seasons"][z]["funnel"]
        assert h["supply"] == lu["supply_units"] and h["left_dc"] == lu["exit_left_dc_units"]
        assert h["dead_stock"] == lu["dead_stock_units"] and abs(h["left_store"] - lu["exit_left_store_units"]) <= 450
