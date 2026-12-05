"""The story's scene (`life_cycle_curve.story`).

What is tested: **the scene candidates.** `story.scene_chart` is a pure function: it takes a
`referee.Trend` and a curve table and works out the E1 ÷ actual ratios of the option × store cells. So the
definition of the ratios and of `excess_expected_units` is computed by hand on small **injected** tables and
tested (no data needed); the `data` tests check what the same definition gives on the real v4 measurement.

Standing rule K-A: the `lesson_carriers` filter (E1 above the truth **and** excess expected units ≥ 1)
does work on the real data — in the SS25 Jumper chart there are cells where E1 stays **below** the truth
and they do not enter the candidate list. If the filter is cut from the code the test fails.

Ported from the Turkish `tests/test_hikaye.py`. Not ported here: the six demo-scenario tests (the Turkish
`senaryolar.py` and its published JSON); the English case has no scenarios module yet, they go with it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from life_cycle_curve import metrics, referee, story

ROOT = Path(__file__).resolve().parents[1]


def _no_record(what: str) -> str:
    """The skip reason says **what was not checked** (the pattern of `test_report.py`).

    `output/` is in .gitignore: a clean checkout has no record and the tests looking at its origin are
    skipped. If the reason said only "no record", the run would pass green while the published JSON's
    origin was **never tested** — the skip-shaped form of the "test that passes by construction" K-A
    forbids (round 6, R34)."""
    return (f"no output/{story.SCENE_NAME} (`output/` is in .gitignore): {what} NOT CHECKED — the published "
            "record's origin counts as untested in this run; the record is made with "
            "`python -m life_cycle_curve.story`")


# The injected scene: window weeks 0–1, phase 2 weeks 4–6 (half-open ranges)
PHASE = metrics.Phases(window=(0, 2), phase1=(3, 4), phase2=(4, 7))
PHASES = {1: PHASE}
SUB, CAT = "Jumper", "Tops"


def trend_table(cells: dict) -> referee.Trend:
    """`{(option, store): {week: (days, lam0, lam0_trend)}}` → an injectable `Trend`."""
    rows = []
    for (opt, store), weeks in cells.items():
        for week, (days, lam0, trend) in weeks.items():
            rows.append({"option_id": opt, "store_id": store, "wave": 1, "subcategory": SUB,
                         "category": CAT, "week": week, "days": days, "lam0": lam0,
                         "lam0_trend": trend})
    return referee.Trend(pd.DataFrame(rows), {"season": "AW24"})


def curve_table(multipliers: list[float]) -> pd.DataFrame:
    return pd.DataFrame([{"season_type": "AW", "level": "subcategory", "group": SUB, "wave": 1,
                          "week": h, "multiplier": c, "source": "subcategory"}
                         for h, c in enumerate(multipliers)])


# The window's (weeks 0–1) daily trend rate 10 (140 ÷ 14), daily λ0 rate 25 (350 ÷ 14): λ0 is NOT a fixed
# multiple of the trend, because an implementation mixing the two numbers could not be told apart then.
# The daily trend of the phase 2 weeks (4–6) is 5 · 2 · 1 → actual ratio 0.5 · 0.2 · 0.1. The curve is 1.0
# in the window, 0.8 in phase 2.
FALLING = {0: (7, 140.0, 70.0), 1: (7, 210.0, 70.0), 2: (7, 140.0, 70.0), 3: (7, 140.0, 70.0),
           4: (7, 70.0, 35.0), 5: (7, 28.0, 14.0), 6: (7, 14.0, 7.0)}
# The same window, but in phase 2's first week the truth is **above** E1 (daily trend 20 → 2.0)
BROKEN = dict(FALLING) | {4: (7, 280.0, 140.0)}
CURVE = curve_table([1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8])


def test_chart_ratios_and_excess_units_from_the_definition():
    """By hand: `e1_ratio` = the curve's phase 2 mean ÷ the window mean = 0.8 ÷ 1.0; `actual_ratio` = the
    phase 2 daily trend ÷ the window daily trend = (56 ÷ 21) ÷ 10 = 0.267; `week` = the phase 2 week with
    the largest excess (6: 0.8 − 0.1); `excess_expected_units` = Σ excess × window daily λ0 × the week's
    days = (0.3 + 0.6 + 0.7) × 25 × 7 = 280."""
    c = story.scene_chart(trend_table({("OPT1", "S001"): FALLING}), CURVE, phases=PHASES)
    assert list(c.columns) == list(story.CHART_COLUMNS)
    assert len(c) == 1
    r = c.iloc[0]
    assert (r["option_id"], r["store_id"], int(r["wave"])) == ("OPT1", "S001", 1)
    assert r["e1_ratio"] == 0.8
    assert r["actual_ratio"] == 0.267
    assert r["excess"] == 0.533
    assert int(r["week"]) == 6
    assert int(r["excess_expected_units"]) == 280
    assert int(r["weeks_above"]) == 3 and int(r["phase2_weeks"]) == 3
    assert r["window_lam0"] == 350.0 and r["phase2_lam0"] == 112.0


def test_excess_units_count_only_the_weeks_above():
    """The excess units are weekly and **negative weeks do not count**: a week where E1 stays below the
    truth cannot melt the other weeks' excess (if it did, the sentence "this many units were expected in
    excess" would be wrong). By hand: (0.6 + 0.7) × 25 × 7 = 227.5 → 228; with no clipping (−1.2 + 0.6 +
    0.7) × 175 = 17.5 → 18."""
    c = story.scene_chart(trend_table({("OPT4", "S001"): BROKEN}), CURVE, phases=PHASES)
    r = c.iloc[0]
    assert int(r["excess_expected_units"]) == 228, r
    assert int(r["weeks_above"]) == 2 and int(r["phase2_weeks"]) == 3, r
    assert int(r["week"]) == 6 and r["actual_ratio"] == 0.767, r


def test_no_candidate_if_e1_below_truth_or_no_units():
    """The filter (K-A): a cell that does not carry the lesson does not enter the candidate list, but it
    stays **in the chart** (the chart is the measurement itself, the filter is the selection). The two
    reasons are tested one by one."""
    rising = dict(FALLING) | {4: (7, 280.0, 140.0), 5: (7, 280.0, 140.0), 6: (7, 280.0, 140.0)}
    small = {h: (g, l / 2000.0, e) for h, (g, l, e) in FALLING.items()}
    # In the pool the truth is **above** E1 (ten times in the first week), but below it in two weeks: the
    # units filter keeps it, the sign filter drops it — the cell that shows both filters are needed
    mixed = dict(FALLING) | {4: (7, 1400.0, 700.0)}
    e = trend_table({("OPT1", "S001"): FALLING, ("OPT2", "S001"): rising,
                     ("OPT3", "S001"): small, ("OPT5", "S001"): mixed})
    c = story.scene_chart(e, CURVE, phases=PHASES)
    assert len(c) == 4
    rec = c.set_index("option_id")
    assert rec.loc["OPT2", "excess"] < 0, rec.loc["OPT2"]       # the truth above E1
    assert int(rec.loc["OPT3", "excess_expected_units"]) == 0, rec.loc["OPT3"]
    assert rec.loc["OPT5", "excess"] < 0 and int(rec.loc["OPT5", "excess_expected_units"]) == 228, \
        rec.loc["OPT5"]
    eligible = story.lesson_carriers(c)
    assert list(eligible["option_id"]) == ["OPT1"], eligible


def test_units_column_name_says_what_it_measures():
    """**Round 6, R29.** The column was born as `unsold_units`; what it measures is **not a balance**, it
    is the units of a demand that never existed. The name "unsold units" pulled the text towards a "351
    units were left on the shelf" sentence and that sentence would be wrong. If the name comes back this
    test fails."""
    names = set(story.COLUMNS) | set(story.CHART_COLUMNS) | set(story.ORDER)
    assert "excess_expected_units" in story.COLUMNS and "excess_expected_units" in story.ORDER
    assert not [a for a in names if "unsold" in a], sorted(names)
    # The definition has to stand in the module note: the name is short, what is measured cannot be told
    # in a short name
    assert "not a stock balance" in story.__doc__
    assert "excess_expected_units = Σ_phase2" in story.__doc__


def test_sort_from_printed_ratios_one_per_option():
    """The ranking is built from the two **printed** columns (excess = e1_ratio − actual_ratio, three
    decimals) and on an equal excess the larger excess expected units go first; the candidate list is one
    cell per option, because the measured excess is the same at option-wave level (the store only changes
    the scale)."""
    cz = pd.DataFrame([
        {"option_id": "A", "store_id": "S1", "e1_ratio": 0.6, "actual_ratio": 0.2, "excess": 0.4,
         "excess_expected_units": 10},
        {"option_id": "A", "store_id": "S2", "e1_ratio": 0.6, "actual_ratio": 0.2, "excess": 0.4,
         "excess_expected_units": 90},
        {"option_id": "B", "store_id": "S3", "e1_ratio": 0.6, "actual_ratio": 0.1, "excess": 0.5,
         "excess_expected_units": 5},
    ])
    assert list(story.sort_candidates(cz)["store_id"]) == ["S3", "S2"]
    assert list(story.sort_candidates(cz, one_option=False)["store_id"]) == ["S3", "S2", "S1"]


# ---------------------------------------------------------------------------
# The scene record (the input of the report's SCENE section)
# ---------------------------------------------------------------------------


def trend_waves(cells: dict) -> referee.Trend:
    """`{(option, store, wave): {week: (days, lam0, lam0_trend)}}` → an injectable `Trend`."""
    rows = []
    for (opt, store, wave), weeks in cells.items():
        for week, (days, lam0, trend) in weeks.items():
            rows.append({"option_id": opt, "store_id": store, "wave": int(wave),
                         "subcategory": SUB, "category": CAT, "week": week, "days": days,
                         "lam0": lam0, "lam0_trend": trend})
    return referee.Trend(pd.DataFrame(rows), {"season": "AW24"})


def curve_waves(multipliers: list[float], waves=(1, 2)) -> pd.DataFrame:
    return pd.DataFrame([{"season_type": "AW", "level": "subcategory", "group": SUB, "wave": d,
                          "week": h, "multiplier": c, "source": "subcategory"}
                         for d in waves for h, c in enumerate(multipliers)])


def cell(multiplier: float = 1.0, scale: float = 1.0) -> dict:
    """Scales `FALLING`'s phase 2 trend by `multiplier` (the actual ratio, i.e. the **excess**, changes) and
    grows the cell's whole λ0 by `scale` (the excess expected **units** change, the ratios do not). A small
    `multiplier` = a lower truth = a larger excess."""
    return {h: (g, l * scale, e * scale * (multiplier if h >= 4 else 1.0))
            for h, (g, l, e) in FALLING.items()}


# The injected pool: three options in wave 1, two in wave 2, every option in two stores. Sorting by
# `multiplier` from small to large takes the excess from large to small: the scene must be A1 (the smallest
# multiplier). The same option's two stores carry **different** multipliers (a 0.03 shift): in the real
# measurement too `actual_ratio` is cell-specific (it changes with the store) and only `e1_ratio` is at
# option-wave level. The old pool, whose stores carried equal multipliers, supported the wrong sentence
# "the store only changes the scale" (review C1).
POOL = {("A1", "S001", 1): cell(0.2, 3.0), ("A1", "S002", 1): cell(0.23, 1.0),
        ("A2", "S001", 1): cell(0.5, 2.0), ("A2", "S002", 1): cell(0.53, 1.0),
        ("A3", "S001", 1): cell(0.9, 2.0), ("A3", "S002", 1): cell(0.93, 1.0),
        ("B1", "S001", 2): cell(0.4, 2.0), ("B1", "S002", 2): cell(0.43, 1.0),
        ("B2", "S001", 2): cell(0.7, 2.0), ("B2", "S002", 2): cell(0.73, 1.0)}
PHASES_TWO = {1: PHASE, 2: PHASE}
CURVE_TWO = curve_waves([1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8])


def test_cell_weeks_give_the_chart_summary():
    """The weekly table and the chart row come from **the same computation** (one code path): the weeks
    computed by hand (actual ratio 0.5 · 0.2 · 0.1; E1 0.8) rebuild the summary the chart prints. Weekly
    units = excess × window daily λ0 (25) × the week's days (7)."""
    e = trend_table({("OPT1", "S001"): FALLING})
    h = story.cell_weeks(e, CURVE, "OPT1", "S001", 1, phases=PHASES)
    assert list(h.columns) == list(story.WEEK_COLUMNS)
    assert list(h["week"]) == [4, 5, 6]
    assert list(h["days"]) == [7.0, 7.0, 7.0]
    assert list(h["e1_ratio"]) == [0.8, 0.8, 0.8]
    assert list(h["actual_ratio"]) == [0.5, 0.2, 0.1]
    assert list(h["excess"]) == [0.3, 0.6, 0.7]
    assert list(h["excess_expected_units"]) == [52.5, 105.0, 122.5]
    c = story.scene_chart(e, CURVE, phases=PHASES).iloc[0]
    assert sum(h["excess_expected_units"]) == 280.0 == c["excess_expected_units"]
    assert int(c["weeks_above"]) == int((h["excess"] > 0).sum()) == 3
    assert int(c["week"]) == int(h.loc[h["excess"].idxmax(), "week"]) == 6
    assert c["window_days"] == 14.0 and c["phase2_days"] == 21.0


def test_percentile_equals_numpy_and_rebuilds_from_neighbours():
    """The percentile definition is **printed**: linear interpolation on the sorted array (`numpy.percentile`'s
    default). The two neighbouring order statistics and the weight enter the record, so the report can
    rebuild the percentile a second way (by arithmetic)."""
    x = [0.1, 0.25, 0.3, 0.44, 0.5, 0.55, 0.6, 0.62]
    for q in story.PERCENTILES:
        p, neighbours = story._percentile(sorted(x), q)
        assert p == pytest.approx(float(np.percentile(x, q)))
        assert neighbours["lower"] + neighbours["weight"] * (neighbours["upper"] - neighbours["lower"]) == \
            pytest.approx(p)
        assert neighbours["lower"] <= p <= neighbours["upper"]


def test_summary_counts_e1_ends_and_ties():
    """`_summary` measures two more things, because the report prints both as a **sentence**:

    * `min_e1` / `max_e1`: `e1_ratio` is at option-wave level, i.e. it must be the same in all of an
      option's cells — the report checks this by conservation (review C1).
    * `max_excess_cells` / `min_excess_cells` (and their unit twins): the number of cells **equal** to the
      end. The report's end phrase said "the largest in the set" and showed a tie as a strict maximum
      (review m1); now it counts."""
    e = trend_waves(POOL)
    chart = story.scene_chart(e, CURVE_TWO, phases=PHASES_TWO)
    o = chart[chart["option_id"] == "A1"]
    summary = story._summary(o)
    # The same option's two stores: e1 the same (the curve is at option-wave level), excess different (the
    # truth is cell-specific), units different (the λ0 scale)
    assert summary["min_e1"] == summary["max_e1"] == 0.8, summary
    assert summary["min_excess"] < summary["max_excess"], summary
    assert summary["max_excess_cells"] == 1 and summary["min_excess_cells"] == 1, summary
    # In the pool e1 may change with the wave (the same if not a separate curve group), excess surely changes
    pool = story._summary(chart)
    assert pool["cells"] == 10 and pool["min_excess"] < pool["max_excess"]
    assert pool["max_excess_cells"] == 1, pool
    # The tie really is counted: a slice that takes two cells to the same end
    tied = chart[chart["excess"] == chart["excess"].max()]
    assert story._summary(pd.concat([tied, tied.assign(store_id="S999")]))["max_excess_cells"] == 2


def test_scene_record_measures_the_head_and_the_pool():
    """The record (the content of `output/scene.json`) **reads** the scene twice (`candidates[0]` and the
    chart row) and the report checks the two agree inside the record; the derivation is one (the head of
    `sort_candidates`), so that conservation catches an old or hand-edited JSON, a drift of the measurement
    is caught by the `data` test (review I1). The pool measures come from here too: the wave cells sum to
    the subcategory."""
    e = trend_waves(POOL)
    chart = story.scene_chart(e, CURVE_TWO, phases=PHASES_TWO)
    candidates = story.sort_candidates(story.lesson_carriers(chart)).head(5)
    candidates = candidates.assign(name=[f"{x} Jumper" for x in candidates["option_id"]],
                                   store_name=[f"Store {x}" for x in candidates["store_id"]])
    head = candidates.iloc[0]
    weeks = story.cell_weeks(e, CURVE_TWO, head["option_id"], head["store_id"],
                             int(head["wave"]), phases=PHASES_TWO)
    k = story.record(candidates, chart, weeks, path=0, season="AW24", phases=PHASE)
    assert k["scene"]["option_id"] == "A1" and k["scene"]["store_id"] == "S001"
    assert k["scene"]["option_id"] == k["candidates"][0]["option_id"]
    assert k["scene"]["store_id"] == k["candidates"][0]["store_id"]
    assert k["scene"]["e1_ratio"] == k["candidates"][0]["e1_ratio"]
    assert k["scene"]["actual_ratio"] == k["candidates"][0]["actual_ratio"]
    assert len(k["weeks"]) == 3 and k["scene"]["phase2_weeks"] == 3
    assert k["code"] == story.code_digest() and k["season"] == "AW24" and k["path"] == 0
    assert k["subcategory"] == story.SUBCATEGORY and k["curve_arm"] == story.CURVE_ARM
    assert k["scene"]["window_range"] == [0, 2] and k["scene"]["phase2_range"] == [4, 7]
    location = k["location"]
    assert location["pool"]["cells"] == 10 == sum(d["cells"] for d in location["waves"])
    assert [d["wave"] for d in location["waves"]] == [1, 2]
    assert location["option"]["option_id"] == "A1" and location["option"]["cells"] == 2
    # The same option's two stores: `e1_ratio` the same (option-wave level), `excess` and units different
    assert location["option"]["min_e1"] == location["option"]["max_e1"]
    assert location["option"]["min_excess"] < location["option"]["max_excess"]
    assert location["option"]["min_units"] < location["option"]["max_units"]
    # The cell count is consistent with the store and option counts (review m5: the bound pinning the count)
    for block in [location["pool"], location["option"], *location["waves"]]:
        assert block["stores"] <= block["cells"] <= block["options"] * block["stores"], block
    for q in story.PERCENTILES:
        p = location["pool"]["percentile"][str(q)]
        assert location["pool"]["median_excess"] <= p <= location["pool"]["max_excess"]
        assert location["pool"]["percentile_at_or_above"][str(q)] >= 1


# ---------------------------------------------------------------------------
# The real measurement
# ---------------------------------------------------------------------------

data = pytest.mark.data


@data
def test_candidates_jumper_and_ranking():
    """The candidates are in the Jumper subcategory (F4), the columns are the brief's list and the ranking
    can be rebuilt from the two printed ratios: no row's `e1_ratio − actual_ratio` can be smaller than the
    next one's."""
    d = story.scene_candidates(path=0, season="AW24", n=5)
    assert list(d.columns) == list(story.COLUMNS)
    assert len(d) == 5
    assert d["option_id"].nunique() == 5, d
    excesses = [round(a - b, 3) for a, b in zip(d["e1_ratio"], d["actual_ratio"])]
    assert excesses == sorted(excesses, reverse=True), excesses
    assert all(x > 0 for x in excesses), excesses
    assert all(story.SUBCATEGORY in name for name in d["name"]), list(d["name"])
    assert all(d["excess_expected_units"] >= 1)
    assert all(isinstance(x, str) and x for x in d["store_name"]), list(d["store_name"])


@data
def test_scene_carries_the_lesson():
    """The chosen scene must carry the lesson: E1 **above** the truth and excess expected units > 0. That
    the filter works is shown too: in the SS25 Jumper chart there are cells where E1 stays below the truth
    (excess ≤ 0), `lesson_carriers` drops them and they enter no candidate list."""
    d = story.scene_candidates(path=0, season="AW24", n=5)
    scene = d.iloc[0]
    assert scene["e1_ratio"] > scene["actual_ratio"], scene
    assert int(scene["excess_expected_units"]) > 0, scene

    chart = story.scene_chart(referee.trend(0, "SS25"), story.e1_curve(0, "SS25"))
    assert (chart["excess"] <= 0).any(), "the SS25 chart has no cell for the filter to drop"
    eligible = story.lesson_carriers(chart)
    assert (eligible["excess"] > 0).all() and (eligible["excess_expected_units"] >= 1).all()
    assert len(eligible) < len(chart)
    for row in story.sort_candidates(eligible, one_option=False).itertuples():
        assert row.e1_ratio > row.actual_ratio and row.excess_expected_units >= 1, row


@data
@pytest.mark.skipif(not (ROOT / "output" / story.SCENE_NAME).is_file(),
                    reason=_no_record("that the scene the SCENE section prints really is the first "
                                      "candidate of `scene_candidates`"))
def test_scene_record_carries_the_first_candidate():
    """**The claim the report's SCENE section rests on.** The published record (`output/scene.json`) must
    carry the **first** candidate of `story.scene_candidates` on the real measurement: the record is
    recomputed and compared with the one on disk. The report compares the two copies inside the record;
    here the record itself is checked to equal the live measurement."""
    on_disk = json.loads((ROOT / "output" / story.SCENE_NAME).read_text(encoding="utf-8"))
    again = story.scene_record(path=on_disk["path"], season=on_disk["season"])
    assert again == on_disk, "output/scene.json changed when made again (it may have been edited by hand)"
    candidates = story.scene_candidates(path=on_disk["path"], season=on_disk["season"], n=5)
    head = candidates.iloc[0]
    assert on_disk["scene"]["option_id"] == head["option_id"], on_disk["scene"]
    assert on_disk["scene"]["store_id"] == head["store_id"], on_disk["scene"]
    assert on_disk["scene"]["e1_ratio"] == head["e1_ratio"]
    assert on_disk["scene"]["actual_ratio"] == head["actual_ratio"]
    assert on_disk["scene"]["excess_expected_units"] == int(head["excess_expected_units"])
