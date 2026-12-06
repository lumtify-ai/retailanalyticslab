"""The story's scene (`sku_rationalisation.story`), the report's SCENE and DEMO sections, the demo scenarios
(`scenarios.py`).

1. **Measurement.** `contribution_table` is the spec §5 contribution split per SKU (its total is
   `metrics.contribution`); `option_table` per cut option the plan, demand, substitution and contribution gap
   (worked out by hand with the toy runs).
2. **Choice.** `candidates` filters out the option not carrying the lesson (demand ÷ plan below the Collection
   median, cutting gains, the model cuts it too) and the lost one whose sibling was cut too, and sorts in two
   directions; `choose_scene` takes the heads of the two directions, `build_scene` the first season with
   candidates in both directions. The two options of the scene have substitution shares on either side of the
   pool's share, the rule cut no other option from the lost one's group (`test_scene_carries_the_lesson`).
3. **Demo.** Every value of the demo file is the cell the report's DEMO section prints
   (`test_demo_values_from_the_report`): both come from `report.demo_cards`. If the real outputs exist (`output/`,
   outside git) the same check runs on them too.

Ported from the Turkish `tests/test_hikaye.py`.
"""

import json
import re

import pandas as pd
import pytest
from toy_run import cut_c1, lumoda

import fake_report
import report
import scenarios
from sku_rationalisation import metrics
from sku_rationalisation import story as story_module

STORY_JSON = story_module.OUTPUT / "story.json"
REPORT_TXT = story_module.OUTPUT / "report.txt"


# ---------------------------------------------------------------------------
# Measurement (toy runs; the hand working is in toy_run.py)
# ---------------------------------------------------------------------------


def test_contribution_table_total_is_the_contribution():
    """The per-SKU contributions sum to the spec §5 contribution (Lumoda and the cutting arm); so do the
    subcategory totals."""
    for k in (lumoda(), cut_c1()):
        t = story_module.contribution_table(k, "AW24")
        assert t["contribution"].sum() == pytest.approx(metrics.contribution(k, "AW24")["contribution"])
        assert t.groupby("subcategory")["contribution"].sum().sum() == pytest.approx(t["contribution"].sum())
        # leftover only in the game season's Collection
        assert (t.loc[~((t["line"] == "Collection") & (t["season_code"] == "AW24")), "leftover_cost"] == 0).all()


def test_option_table_by_hand():
    """The arm that cuts C1 (toy): plan 60 + 40; window demand in Lumoda 12 + 4 + 3; demand when cut 19 =
    substituted 5 + permanent 14; Lumoda contribution 3,250 − 13 × 100 − 80 × 100 = −6,050; neighbour (Coat, mid)
    C2: 6 units, 600 − 6 × 80 = 120 gross → 20 a unit; substitution value 5 × 20 = 100; contribution gap
    100 − (−6,050) = 6,150."""
    t = story_module.option_table(lumoda(), cut_c1(), ["C1"], "AW24")
    assert list(t.columns) == story_module.COLUMNS
    r = t.set_index("option_id").loc["C1"]
    assert (r["plan_units"], r["true_demand"], r["demand_when_cut"], r["substituted"], r["permanent_loss"]) == \
        (100, 19, 19, 5, 14)
    assert r["lumoda_contribution"] == pytest.approx(-6050.0)
    assert (r["neighbour_options"], r["neighbour_units"], r["neighbour_margin"]) == (1, 6, 20.0)
    assert r["substitution_value"] == pytest.approx(100.0)
    assert r["contribution_gap"] == pytest.approx(6150.0)
    assert r["model_carries"]
    # group (Coat, mid): C2 in Lumoda's world; the rule cut no other option → C2 in the rule's world too
    # (neighbour 1)
    assert (r["group_options"], r["cut_in_group"]) == (1, 0)
    assert not story_module.option_table(lumoda(), cut_c1(), ["C1"], "AW24", model_cut=["C1"])["model_carries"].any()
    with pytest.raises(ValueError):
        story_module.option_table(lumoda(), cut_c1(), ["X1"], "AW24")


# ---------------------------------------------------------------------------
# Choice (pure; a fake option table)
# ---------------------------------------------------------------------------


def _row(o, plan, demand, when_cut, moved, gap, *, carries=True, sub="Belt", seg="mid", siblings=0):
    return {"option_id": o, "name": f"{o} name", "subcategory": sub, "price_segment": seg, "plan_units": plan,
            "true_demand": demand, "demand_when_cut": when_cut, "substituted": moved,
            "permanent_loss": when_cut - moved, "lumoda_contribution": 1_000.0 - gap, "group_options": 3 + siblings,
            "cut_in_group": siblings, "neighbour_options": 3, "neighbour_units": 50,
            "neighbour_margin": 0.0, "substitution_value": 1_000.0, "contribution_gap": float(gap),
            "model_carries": carries}


def _table() -> pd.DataFrame:
    # pool share: Σ moved 30+0+0+40+5+10+100+15 = 200 ÷ Σ demand 100×8 = 800 → 0.25
    return pd.DataFrame([
        _row("A", 100, 300, 100, 30, -500),          # moved direction (0.30)
        _row("B", 100, 400, 100, 0, -900),           # lost, demand ÷ plan 4
        _row("C", 100, 800, 100, 0, -100),           # lost, demand ÷ plan 8: ahead of B (the same share)
        _row("D", 100, 200, 100, 40, -50),           # moved direction (0.40): ahead of A
        _row("E", 100, 90, 100, 5, -50),             # demand ≤ plan: does not carry the lesson
        _row("F", 100, 300, 100, 10, 20),            # cutting gains: does not carry the lesson
        _row("G", 100, 300, 100, 100, -10, carries=False),  # the model cuts it too: not a candidate
        _row("H", 100, 300, 100, 15, -10),           # lost (0.15)
    ], columns=story_module.COLUMNS)


def test_candidate_order():
    a = story_module.candidates(_table(), n=5)
    for s in story_module.CANDIDATE_COLUMNS[:9]:
        assert s in a.columns
    assert list(a.loc[a["direction"] == "moved", "option_id"]) == ["D", "A"]
    assert list(a.loc[a["direction"] == "lost", "option_id"]) == ["C", "B", "H"]
    assert list(a.loc[a["direction"] == "lost", "rank"]) == [1, 2, 3]
    assert set(a["option_id"]).isdisjoint({"E", "F", "G"})
    p = story_module.pool(_table())
    assert p["substitution_share"] == pytest.approx(0.25)
    assert (p["cut"], p["model_carried"], p["lesson_carrying"]) == (8, 7, 5)
    assert p["contribution_gap"] == pytest.approx(-500 - 900 - 100 - 50 - 50 + 20 - 10 - 10)
    # n per direction
    b = story_module.candidates(_table(), n=1)
    assert list(b["option_id"]) == ["D", "C"]


def test_lesson_by_the_collection_median():
    """The demand ÷ plan threshold is the Collection median: at a median of 3.5 A (3), D (2), H (3) drop; B (4) and
    C (8) stay."""
    a = story_module.candidates(_table(), n=5, median=3.5)
    assert list(a["option_id"]) == ["C", "B"]
    assert story_module.pool(_table(), 3.5)["lesson_carrying"] == 2
    # an equal ratio does not pass the filter (strictly greater)
    assert "A" not in set(story_module.candidates(_table(), median=3.0)["option_id"])


def test_lost_with_a_cut_sibling_not_a_candidate():
    """In the lost direction an option from whose group the rule cut another option is not a candidate (its low
    share is the result of the joint cut); in the moved direction a cut sibling does not spoil the candidacy."""
    t = _table()
    t.loc[t["option_id"] == "C", ["cut_in_group", "group_options"]] = [1, 4]
    t.loc[t["option_id"] == "D", ["cut_in_group", "group_options"]] = [2, 5]
    a = story_module.candidates(t, n=5)
    assert list(a.loc[a["direction"] == "lost", "option_id"]) == ["B", "H"]
    assert list(a.loc[a["direction"] == "moved", "option_id"]) == ["D", "A"]
    assert (a["group_options"] == a["neighbour_options"] + a["cut_in_group"]).all()


def test_scene_season_first_with_both_directions():
    """The scene is in the first game season with candidates in both directions: if in the winter season every lost
    one's sibling was cut, summer."""
    winter = _table()
    winter.loc[winter["option_id"].isin(["B", "C", "H"]), ["cut_in_group", "group_options"]] = [1, 4]
    base = {"median_ratio": 1.0}
    z, moved, lost = story_module.build_scene({"AW24": winter, "SS25": _table()}, {"AW24": base, "SS25": base})
    assert (z, moved["option_id"], lost["option_id"]) == ("SS25", "D", "C")
    assert story_module.build_scene({"AW24": _table(), "SS25": winter}, {"AW24": base, "SS25": base})[0] == "AW24"
    with pytest.raises(ValueError, match="scene"):
        story_module.build_scene({"AW24": winter}, {"AW24": base})


def test_collection_base_toy():
    """Collection base: the totals are the pairs' totals, the median the ratios' median; the pairs are the referee's
    demand and plan."""
    c = story_module.collection_base(lumoda(), "AW24")
    assert c["n"] == len(c["pairs"]) > 0
    assert c["total_demand"] == sum(d for d, _ in c["pairs"])
    assert c["total_plan"] == sum(p for _, p in c["pairs"])
    assert c["median_ratio"] == pytest.approx(pd.Series([d / p for d, p in c["pairs"]]).median())
    assert [19, 100] in c["pairs"]                                         # C1 (test_option_table_by_hand)


def test_scene_carries_the_lesson():
    """The scene's two options carry the lesson: both are in the tail by plan but their demand is above the middle
    of the Collection (demand ÷ plan > the season's Collection median), cutting loses on both, the model carries
    both; their substitution shares are on either side of the pool's share (one moves to a neighbour, one is lost);
    the rule cut no other option from the lost one's group (its low share is its own neighbourhood's, not the joint
    cut's). On the real `output/story.json` too if it exists."""
    a = story_module.candidates(_table())
    moved, lost = story_module.choose_scene(a)
    assert (moved["option_id"], lost["option_id"]) == ("D", "C")
    _lesson(moved, lost, story_module.pool(_table())["substitution_share"], 1.0)
    with pytest.raises(ValueError, match="lost"):
        story_module.choose_scene(a[a["direction"] == "moved"])
    if STORY_JSON.is_file():
        h = json.loads(STORY_JSON.read_text(encoding="utf-8"))
        sc = h["scene"]
        a = h["candidates"][sc["season"]]
        _lesson(sc["moved"], sc["lost"], a["pool"]["substitution_share"], a["collection"]["median_ratio"])
        assert h["demo"]["subcategory"] == sc["lost"]["subcategory"]


def _lesson(moved, lost, pool_share, median):
    for r in (moved, lost):
        assert r["true_demand"] / r["plan_units"] > median and r["contribution_gap"] < 0 and r["model_carries"]
        assert r["demand_when_cut"] == r["substituted"] + r["permanent_loss"]
        assert r["group_options"] == r["neighbour_options"] + r["cut_in_group"]
    share = lambda r: r["substituted"] / r["demand_when_cut"]  # noqa: E731
    assert share(moved) > pool_share > share(lost)
    assert lost["cut_in_group"] == 0


# ---------------------------------------------------------------------------
# Record and report
# ---------------------------------------------------------------------------


def test_record_identities():
    """story.json carries the path 0 Lumoda key (Ruling R21), the keys of the runs it used and the code digest; it
    carries no year and no calendar date."""
    g = fake_report.inputs()
    h = g["story"]
    assert h["lumoda_key"] == g["game"]["runs"]["lumoda"]["key"]
    assert h["code"] == fake_report.STORY
    for name, a in h["run_keys"].items():
        assert g["game"]["runs"][name]["key"] == a
    assert not report.years(json.dumps(h, ensure_ascii=False))


def _text(tmp_path, g=None) -> str:
    v = report.prepare(**fake_report.write(tmp_path, g))
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0, text
    return text


def _section(text: str, name: str) -> str:
    start = text.index(f"=== {name} ===")
    end = text.find("\n=== ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def test_scene_section_prints(tmp_path):
    m = _section(_text(tmp_path), "SCENE")
    h = fake_report.inputs()["story"]
    for role in ("moved", "lost"):
        r = h["scene"][role]
        assert r["option_id"] in m
        assert report.s(r["plan_units"]) in m and report.s(r["true_demand"]) in m
    assert "winter season [AW24]" in m
    # the Collection base in the printed terms: Σ and the median's middle two ratios (fake: 12,619 ÷ 7,297 both)
    assert "Σ demand 2,650,000 ÷ Σ plan 1,532,340 = 1.73" in m
    assert "per option 1.73 (the middle two ratios averaged: 12,619 ÷ 7,297 and 12,619 ÷ 7,297)" in m
    # the sibling state is written for both options (fake: the moved option's sibling was cut, the lost one's not)
    assert "a sibling was cut too: the rule cut 1 more options of its group" in m
    assert "the rule cut no other option of its group" in m
    assert "the headline is HEADLINE's path median" in m and "the run's measured contribution gap" not in m
    # the candidate table prints the operands (I4)
    for header in ("demand when cut", "moved to a neighbour", "Lumoda contribution (TRY)", "substitution value (TRY)",
                   "option calculation: contribution gap (TRY)", "the rule cut too"):
        assert header in m


@pytest.mark.parametrize("breakage", [
    lambda h: h["scene"]["moved"].__setitem__("substituted", h["scene"]["moved"]["substituted"] + 1),
    lambda h: h["candidates"]["AW24"]["pool"].__setitem__("substituted", 1),
    lambda h: h["scene"].__setitem__("lost", dict(h["scene"]["moved"])),
    lambda h: h["demo"]["seasons"]["SS25"]["arms"]["rule"].__setitem__("cut", []),
    lambda h: h["demo"]["seasons"]["AW24"]["arms"]["model"].__setitem__("sub_contribution", 1.0),
    lambda h: h["demo"]["seasons"]["AW24"]["arms"]["rule"].__setitem__("permanent_loss", 0),
    lambda h: h["candidates"]["SS25"]["collection"].__setitem__("total_demand", 2_650_001),
    lambda h: h["candidates"]["AW24"]["collection"].__setitem__("median_ratio", 1.5),
    lambda h: [r.update(cut_in_group=1, group_options=r["group_options"] + 1)
               for r in (h["scene"]["lost"], h["candidates"]["AW24"]["rows"][-1])],
    lambda h: h["scene"]["moved"].__setitem__("group_options", h["scene"]["moved"]["group_options"] + 1),
    lambda h: h["scene"].__setitem__("season", "SS25"),
], ids=["row_balance", "pool_diagnosis", "scene_candidate", "demo_cut", "demo_same_run", "demo_balance",
        "collection_total", "collection_median", "lost_sibling", "group_reconciliation", "scene_season"])
def test_broken_story_caught(tmp_path, capsys, breakage):
    g = fake_report.inputs()
    breakage(g["story"])
    v = report.prepare(**fake_report.write(tmp_path, g))
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert "conservation broken" in capsys.readouterr().err


@pytest.mark.parametrize("breakage,message", [
    (lambda h: h.__setitem__("code", "old"), "story.json not written with today's code"),
    (lambda h: h["run_keys"].__setitem__("rule_AW24", "old"), "story.json rule_AW24"),
], ids=["code", "run_key"])
def test_old_story_refused(tmp_path, breakage, message):
    g = fake_report.inputs()
    breakage(g["story"])
    with pytest.raises(report.Missing, match=message):
        report.prepare(**fake_report.write(tmp_path, g))


@pytest.mark.parametrize("breakage,message", [
    (lambda h: h["candidates"]["SS25"]["pool"].__setitem__("model_carried", h["candidates"]["SS25"]["pool"]["cut"] - 1),
     "the model carries all the rule's cuts"),
    (lambda h: h["demo"].__setitem__("subcategory", fake_report.BAG), "DEMO: the subcategory"),
], ids=["model_carries_all", "demo_subcategory"])
def test_unmeasured_claim_missing(tmp_path, capsys, breakage, message):
    """If the text's claim does not hold in the measurement the section is not printed, `Missing` (I3): "the model
    carries them all" and "the subcategory of the scene's lost option"."""
    g = fake_report.inputs()
    breakage(g["story"])
    v = report.prepare(**fake_report.write(tmp_path, g))
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert message in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def _demo_row(demo_section: str, season: str, arm: str) -> list[str]:
    block = demo_section[demo_section.index(f"--- {report.SEASON_NAMES[season]} [{season}]"):]
    block = block[:block.find("\n---", 1)] if "\n---" in block[1:] else block
    for line in block.splitlines():
        cells = re.split(r"\s{2,}", line.strip())
        if cells and cells[0] == report.arm_name(arm):
            return cells
    raise AssertionError(f"no DEMO {season} {arm} row")


def _values_from_the_report(content: dict, demo_section: str) -> None:
    column = list(report.DEMO_CARDS)
    for key, cell in content["results"].items():
        arm, sz = key.split("|")
        season = scenarios.SEASON_CODES[sz]
        row = _demo_row(demo_section, season, arm)
        for card, value in cell["summary"].items():
            printed = report.s(value, report.DEMO_CARDS[card])
            assert row[1 + column.index(card)] == printed, (key, card, row)


def test_demo_values_from_the_report(tmp_path):
    """Every value of the demo file appears in the report's DEMO table, in the same arm × season row, in the same
    column as printed (both `report.demo_cards`). If the real outputs exist: the site's file is the one built from
    `output/story.json` and, if `output/report.txt` exists, its values are in its DEMO section."""
    g = fake_report.inputs()
    content = scenarios.build(g["story"])
    _values_from_the_report(content, _section(_text(tmp_path, g), "DEMO"))
    expected = 1
    for p in content["parameters"]:
        expected *= len(p["values"])
    assert len(content["results"]) == expected
    if STORY_JSON.is_file() and scenarios.TARGET.is_file():
        real = json.loads(STORY_JSON.read_text(encoding="utf-8"))
        site = json.loads(scenarios.TARGET.read_text(encoding="utf-8"))
        built = scenarios.build(real)
        if site["version"].startswith("Turkish edition "):
            # rule B: the site file is the Turkish run's, translated (site_demo.py); its version marks the edition
            site, built = {**site, "version": None}, {**built, "version": None}
        assert site == built, "the site demo file was not built from output/story.json (scenarios.py)"
        if REPORT_TXT.is_file() and report.DRAFT_MARK not in (m := REPORT_TXT.read_text(encoding="utf-8")):
            _values_from_the_report(site, _section(m, "DEMO"))


def test_demo_prints_no_season_code_or_date():
    """The site's writing rule: no season code, year or calendar date in the demo file (fake and real)."""
    texts = [scenarios.text(scenarios.build(fake_report.inputs()["story"]))]
    if scenarios.TARGET.is_file():
        texts.append(scenarios.TARGET.read_text(encoding="utf-8"))
    for m in texts:
        assert not re.search(r"(?:AW|SS)\d{2}", m)
        assert not report.years(m)
        assert not re.search(r"\d{4}-\d{2}-\d{2}", m)
