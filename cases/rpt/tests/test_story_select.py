import pandas as pd
import pytest
from test_story import rpt_tables

from repeat_order import source, story_select
from repeat_order.story_select import (
    ARRIVAL_RANGE,
    EMPTY_SHARE_THRESHOLD,
    IN_DC_SHARE_THRESHOLD,
    OUT_OF_STOCK_STORE_MIN,
    choose_from_features,
    funnel,
    hit_flags,
    hit_order,
    ladder,
    late_flags,
    late_order,
    nearest,
    parse_choice,
)

# ---------------------------------------------------------------------------
# Pure criteria logic: hand-built feature tables
# ---------------------------------------------------------------------------

DEFAULT = {
    "origin": "Domestic", "banu_h": True, "wave": 3, "out_of_stock_stores": 5, "sales_to_initial": 0.6,
    "banu_rpt": True, "rpt_arrival_days": 14.0, "empty_share": 0.9, "in_dc_share": 0.9,
    "banu_d_profit": -100.0, "supplier": "Sup", "rpt": 500.0,
}


def table(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame([{**DEFAULT, **r} for r in rows])


def test_flag_thresholds():
    f = table(
        {"option_id": "a", "out_of_stock_stores": OUT_OF_STOCK_STORE_MIN - 1},
        {"option_id": "b", "out_of_stock_stores": OUT_OF_STOCK_STORE_MIN},
        {"option_id": "c", "origin": "Nearshore"},
        {"option_id": "d", "wave": 2},
        {"option_id": "e", "banu_h": False},
    )
    b = hit_flags(f).set_index(f["option_id"])
    assert not b.loc["a", "out_of_stock"] and b.loc["b", "out_of_stock"]
    assert not b.loc["c", "domestic"] and not b.loc["d", "wave3"] and not b.loc["e", "banu_h"]
    assert list(b.columns) == list(story_select.HIT_CRITERIA)
    lo, hi = ARRIVAL_RANGE
    g = table(
        {"option_id": "a", "origin": "Far East", "rpt_arrival_days": lo - 1},
        {"option_id": "b", "origin": "Far East", "rpt_arrival_days": lo},
        {"option_id": "c", "origin": "Far East", "rpt_arrival_days": hi},
        {"option_id": "d", "origin": "Far East", "rpt_arrival_days": hi + 1},
        {"option_id": "e", "origin": "Far East", "empty_share": EMPTY_SHARE_THRESHOLD - 0.01},
        {"option_id": "f", "origin": "Far East", "in_dc_share": IN_DC_SHARE_THRESHOLD - 0.01},
        {"option_id": "g", "origin": "Far East", "empty_share": EMPTY_SHARE_THRESHOLD,
         "in_dc_share": IN_DC_SHARE_THRESHOLD},
        {"option_id": "h", "origin": "Far East", "banu_rpt": False, "rpt_arrival_days": float("nan"),
         "empty_share": float("nan"), "in_dc_share": float("nan")},
    )
    gb = late_flags(g).set_index(g["option_id"])
    assert list(gb["arrival"]) == [False, True, True, False, True, True, True, False]
    assert not gb.loc["e", "empty"] and not gb.loc["f", "in_dc"]
    assert gb.loc["g", "empty"] and gb.loc["g", "in_dc"]
    assert not gb.loc["h", ["banu_rpt", "arrival", "empty", "in_dc"]].any()    # a missing value = does not hold
    assert list(gb.columns) == list(story_select.LATE_CRITERIA)


def test_ladder_exact_match_does_not_relax():
    f = table(
        {"option_id": "exact", "out_of_stock_stores": 4},
        {"option_id": "better_but_wave2", "wave": 2, "out_of_stock_stores": 9},
    )
    cands, rel = ladder(f, hit_flags(f), story_select.HIT_RELAX, hit_order)
    assert list(cands["option_id"]) == ["exact"] and rel == []


def test_ladder_ranks_among_exact_candidates():
    f = table({"option_id": "a", "out_of_stock_stores": 3, "sales_to_initial": 0.9},
              {"option_id": "b", "out_of_stock_stores": 6, "sales_to_initial": 0.5},
              {"option_id": "c", "out_of_stock_stores": 6, "sales_to_initial": 0.7})
    cands, rel = ladder(f, hit_flags(f), story_select.HIT_RELAX, hit_order)
    assert list(cands["option_id"]) == ["c", "b", "a"] and rel == []


def test_ladder_relaxes_one_criterion_and_records_it():
    f = table({"option_id": "wave2", "wave": 2},
              {"option_id": "few_out_of_stock", "out_of_stock_stores": 1},
              {"option_id": "both", "wave": 1, "out_of_stock_stores": 0})
    cands, rel = ladder(f, hit_flags(f), story_select.HIT_RELAX, hit_order)
    # relaxation order wave3 → out_of_stock: the candidate that relaxes wave3 comes first
    assert cands.iloc[0]["option_id"] == "wave2" and rel == ["wave3"]
    f2 = f[f["option_id"] != "wave2"]
    cands, rel = ladder(f2, hit_flags(f2), story_select.HIT_RELAX, hit_order)
    assert cands.iloc[0]["option_id"] == "few_out_of_stock" and rel == ["out_of_stock"]


def test_ladder_single_before_pair():
    """A pair is relaxed only if no single relaxation gives a candidate."""
    f = table({"option_id": "pair", "wave": 1, "out_of_stock_stores": 0, "sales_to_initial": 0.99})
    cands, rel = ladder(f, hit_flags(f), story_select.HIT_RELAX, hit_order)
    assert list(cands["option_id"]) == ["pair"] and rel == ["wave3", "out_of_stock"]
    f = table({"option_id": "pair", "wave": 1, "out_of_stock_stores": 0, "sales_to_initial": 0.99},
              {"option_id": "single", "out_of_stock_stores": 0, "sales_to_initial": 0.1})
    cands, rel = ladder(f, hit_flags(f), story_select.HIT_RELAX, hit_order)
    assert list(cands["option_id"]) == ["single"] and rel == ["out_of_stock"]


def test_ladder_never_relaxed_criterion_raises():
    f = table({"option_id": "bad_origin", "origin": "Far East"},
              {"option_id": "rule_does_not_fire", "banu_h": False})
    with pytest.raises(LookupError) as e:
        ladder(f, hit_flags(f), story_select.HIT_RELAX, hit_order)
    assert "domestic 1" in str(e.value) and "banu_h 0" in str(e.value)       # the funnel is in the message


def test_funnel_sequential():
    f = table({"option_id": "a"}, {"option_id": "b", "origin": "Nearshore"},
              {"option_id": "c", "banu_h": False}, {"option_id": "d", "wave": 1})
    assert funnel(hit_flags(f)) == [("pool", 4), ("domestic", 3), ("banu_h", 2), ("wave3", 1),
                                     ("out_of_stock", 1)]


def test_late_ladder_relaxation_order():
    far = {"origin": "Far East"}
    f = table({"option_id": "not_late", **far, "rpt_arrival_days": 50.0},     # arrival does not hold
              {"option_id": "other_monday", **far, "banu_h": False},          # banu_h does not hold
              {"option_id": "full_store", **far, "empty_share": 0.2})
    cands, rel = ladder(f, late_flags(f), story_select.LATE_RELAX, late_order)
    # relaxation order: arrival, empty, in_dc, banu_h → the candidate that relaxes arrival comes
    assert cands.iloc[0]["option_id"] == "not_late" and rel == ["arrival"]
    f2 = f[f["option_id"] != "not_late"]
    cands, rel = ladder(f2, late_flags(f2), story_select.LATE_RELAX, late_order)
    assert cands.iloc[0]["option_id"] == "full_store" and rel == ["empty"]
    f3 = f[f["option_id"] == "other_monday"]
    cands, rel = ladder(f3, late_flags(f3), story_select.LATE_RELAX, late_order)
    assert rel == ["banu_h"]


def test_late_never_relaxes_origin_and_banu_rpt():
    f = table({"option_id": "domestic_goods", "origin": "Domestic"},
              {"option_id": "no_rpt", "origin": "Far East", "banu_rpt": False})
    with pytest.raises(LookupError, match="far_east 1"):
        ladder(f, late_flags(f), story_select.LATE_RELAX, late_order)


def test_late_loss_criterion_never_relaxes_and_comes_as_data():
    """Ruling R9: in the late scene Banu's RPT must have made a loss against no RPT
    (`banu_d_profit` < 0; the report computes it from the game runs and gives it as a
    column). The criterion never relaxes; without the column the criterion counts as not
    holding (story_select does not see the engine)."""
    far = {"origin": "Far East"}
    f = table({"option_id": "profitable", **far, "banu_d_profit": 5000.0},
              {"option_id": "loss_late_h", **far, "banu_d_profit": -10.0, "banu_h": False})
    gb = late_flags(f).set_index(f["option_id"])
    assert "loss" in story_select.LATE_CRITERIA and "loss" not in story_select.LATE_RELAX
    assert not gb.loc["profitable", "loss"] and gb.loc["loss_late_h", "loss"]
    cands, rel = ladder(f, late_flags(f), story_select.LATE_RELAX, late_order)
    assert cands.iloc[0]["option_id"] == "loss_late_h" and rel == ["banu_h"]
    with pytest.raises(LookupError, match="loss 0"):
        ladder(f.iloc[[0]], late_flags(f.iloc[[0]]), story_select.LATE_RELAX, late_order)
    assert not late_flags(f.drop(columns="banu_d_profit"))["loss"].any()


def test_add_banu_loss():
    f = table({"option_id": "a"}, {"option_id": "b"}).drop(columns="banu_d_profit")
    g = story_select.add_banu_loss(f, pd.Series({"a": -3.0}))
    assert g.set_index("option_id")["banu_d_profit"].to_dict()["a"] == -3.0
    assert pd.isna(g.set_index("option_id").loc["b", "banu_d_profit"])


def test_late_order_nearest_to_target_first():
    far = {"origin": "Far East"}
    f = table({"option_id": "a", **far, "rpt_arrival_days": 22.0, "empty_share": 0.99},
              {"option_id": "b", **far, "rpt_arrival_days": 13.0, "empty_share": 0.7},
              {"option_id": "c", **far, "rpt_arrival_days": 15.0, "empty_share": 0.8})
    cands, rel = ladder(f, late_flags(f), story_select.LATE_RELAX, late_order)
    # b (13 days) and c (15 days) are equally far from the target (14): c, with the higher
    # empty store share, first; a last
    assert list(cands["option_id"]) == ["c", "b", "a"] and rel == []


def test_forced_relaxed_lists_every_criterion():
    f = table({"option_id": "hit_exact"},
              {"option_id": "hit_nearshore", "origin": "Nearshore", "out_of_stock_stores": 0},
              {"option_id": "late_exact", "origin": "Far East"},
              {"option_id": "late_wave", "origin": "Far East", "banu_rpt": False, "rpt_arrival_days": 90.0})
    s = choose_from_features(f, ("hit_nearshore", "late_wave"))
    assert s["hit"]["option_id"] == "hit_nearshore"
    assert s["relaxed"]["hit"] == ["domestic", "out_of_stock"]                 # the never-relaxed listed too
    assert s["relaxed"]["late"] == ["banu_rpt", "arrival"]
    assert s["ladder"] == {"hit": "hit_exact", "late": "late_exact"}


def test_forced_unknown_option_and_same_option():
    f = table({"option_id": "x", "origin": "Far East"}, {"option_id": "y"})
    with pytest.raises(LookupError, match="not in the pool"):
        choose_from_features(f, ("y", "none"))
    with pytest.raises(ValueError, match="the same option"):
        choose_from_features(f, ("x", "x"))


def test_forced_works_with_an_empty_ladder():
    """Even with no candidate meeting the criteria a pair can be chosen with `--story`
    (the ladder's first is None)."""
    f = table({"option_id": "a", "banu_h": False}, {"option_id": "b", "origin": "Nearshore"})
    s = choose_from_features(f, ("a", "b"))
    assert s["ladder"] == {"hit": None, "late": None}
    assert s["relaxed"]["hit"] == ["banu_h"] and "far_east" in s["relaxed"]["late"]
    with pytest.raises(LookupError):
        choose_from_features(f)                                    # the default (ladder) raises


def test_nearest_by_missed_count():
    f = table({"option_id": "two", "wave": 1, "out_of_stock_stores": 0},
              {"option_id": "one", "out_of_stock_stores": 0},
              {"option_id": "zero"})
    d = nearest(f, hit_flags(f), hit_order)
    assert list(d["option_id"]) == ["zero", "one", "two"]
    assert list(d["missed"]) == [0, 1, 2]
    assert d.set_index("option_id").loc["two", "relaxed"] == "wave3, out_of_stock"


def test_parse_choice():
    assert parse_choice("MDL1-A:MDL2-B") == ("MDL1-A", "MDL2-B")
    for bad in ("", "a", "a:b:c", "a:", ":b"):
        with pytest.raises(ValueError, match="HIT_OPTION:LATE_OPTION"):
            parse_choice(bad)


def test_executor_choice_two_different_options():
    hit_, late_ = story_select.EXECUTOR_CHOICE
    assert hit_ != late_ and hit_.startswith("MDL") and late_.startswith("MDL")


# ---------------------------------------------------------------------------
# Collector: toy (can be followed by hand)
# ---------------------------------------------------------------------------


def test_features_toy():
    t, opt = rpt_tables()
    cw = source.cell_week(t, opt, ("SS25",))
    f = story_select.features(t, opt, cw, "SS25", h=2).set_index("option_id")
    a = f.loc["OPT-A"]
    # morning of the 2nd Monday (2025-02-24): sales 61 (S1 42 + S2 3 + ONL 16); out of
    # the DC 103 (initial allocation) + 12 (replenishment) + 5 (outlet) + 7
    # (replenishment, in transit) = 127
    assert a["sold_h"] == 61 and a["shipped_h"] == 127
    assert a["str_h"] == pytest.approx(61 / 127)
    assert a["sales_to_initial"] == pytest.approx(61 / 253)
    # Banu's rule: STR not ≥ 55% and h < 3 (before the 3rd Monday) → does not fire
    assert not a["banu_h"]
    # S1 in stock every day; S2's size mean 5.5 out-of-stock days (threshold 3) → one store
    assert a["carrying_stores"] == 2 and a["out_of_stock_stores"] == 1
    assert a["out_of_stock_max"] == pytest.approx(5.5)
    # the published RPT: 200 ordered, 10 rejected, 190 entered; arrived 3 days before
    # markdown (day 17)
    assert a["banu_rpt"] and a["rpt"] == 200 and a["rpt_in"] == 190
    assert a["rpt_arrival_days"] == 3 and a["rpt_h"] == pytest.approx(-1 / 7)
    # on the arrival Monday (day 14) both stores have goods
    assert a["arrival_carrying"] == 2 and a["arrival_empty"] == 0 and a["empty_share"] == 0
    assert a["in_dc_share"] == pytest.approx(150 / 190)
    # no option without an RPT; OPT-Q has no initial allocation, so no carrying store
    assert f.loc["OPT-Q", "carrying_stores"] == 0
    # the RPT range that went to stores (FIFO; online net sales 14): low 40 − 14 = 26,
    # high min(40, 70) = 40
    assert a["rpt_to_stores_low"] == 26 and a["rpt_to_stores_high"] == 40


def test_read_plan_explicit_path_or_warning(tmp_path, capsys):
    """The plan is not published (it comes from the engine): the CLI does not read the CSV
    quietly. Without a path an explicit warning (stderr) and None; a path that does not
    exist raises; otherwise option_id → season_plan."""
    assert story_select.read_plan(None) is None
    assert "no plan" in capsys.readouterr().err
    with pytest.raises(FileNotFoundError, match="plan"):
        story_select.read_plan(tmp_path / "none.csv")
    path = tmp_path / "plan.csv"
    path.write_text("option_id,season_plan\nA,1500.5\nB,20\n", encoding="utf-8")
    p = story_select.read_plan(path)
    assert p["A"] == 1500.5 and p["B"] == 20 and len(p) == 2


def test_arrival_state_toy_empty_store():
    """A carrying store whose stock is 0 in the Monday snapshot of the arrival week is
    `empty`; if it also had no sales in the last 28 days it is `no_sales`
    (replenishment's "zero sales" rule would send it nothing)."""
    t, opt = rpt_tables()
    cw = source.cell_week(t, opt, ("SS25",))
    # 3rd Monday (day 14): S2's S is 0 but its M is 5 → S2 total 5 (not empty); zero the stock
    st = t["stock"].copy()
    st.loc[(st["date"] == pd.Timestamp("2025-02-24")) & (st["store_id"] == "S2"), "units"] = 0
    t2 = dict(t)
    t2["stock"] = st
    g = story_select.arrival_state(t2, cw, pd.DataFrame({"option_id": ["OPT-A"],
                                                         "arrival": [pd.Timestamp("2025-02-26")]}))
    g = g.set_index("store_id")
    assert g.loc["S2", "empty"] and not g.loc["S1", "empty"]
    # in the last 28 days (11–24 February) S2 sold only on the first 3 days: 3 units → not no_sales
    assert g.loc["S2", "sales_28"] == 3 and not g.loc["S2", "no_sales"]
    assert g.loc["S1", "sales_total"] == 42


# ---------------------------------------------------------------------------
# Real v4 data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def feature(data):
    """The feature table + R9's loss column (from the game runs' cache, with report.py's
    computation)."""
    import report
    from repeat_order import game

    t, opt, cw = data["t"], data["opt"], data["cw"]
    f = story_select.features(t, opt, cw)
    H = game.preparation(0, progress=None)
    return t, opt, cw, story_select.add_banu_loss(f, report.banu_profit_difference(H, story_select.SEASON))


@pytest.mark.data
def test_banu_rule_same_as_published(feature):
    """The rule with the STR built from the tables reproduces exactly the published RPT
    orders placed on the 3rd Monday."""
    _, _, _, f = feature
    published = f["rpt_h"].eq(story_select.STORY_WEEK)
    assert published.sum() > 0
    assert (f["banu_h"] == published).all()
    assert (f.loc[f["banu_h"], "str_h"] >= 0.55).all()


@pytest.mark.data
def test_ladder_has_a_scene_in_real_data(feature):
    """The hit is exact; the late scene is not exact with R9's loss criterion, only once
    banu_h relaxes (in SS25 the candidates with a loss-making RPT fire Banu's rule on the
    4th Monday)."""
    _, _, _, f = feature
    hb, gb = hit_flags(f), late_flags(f)
    assert hb.all(axis=1).sum() >= 1 and gb.all(axis=1).sum() == 0
    assert gb.drop(columns="banu_h").all(axis=1).sum() >= 1
    assert [n for _, n in funnel(hb)][-1] == hb.all(axis=1).sum()
    assert set(f["season_code"]) == {"SS25"} and set(f["line"]) == {"Collection"}


@pytest.mark.data
def test_executor_choice_consistent_with_ladder(feature):
    t, opt, cw, f = feature
    s = choose_from_features(f)
    assert (s["ladder"]["hit"], s["ladder"]["late"]) == story_select.EXECUTOR_CHOICE
    h = story_select.choose(t, opt, cw, f=f)
    assert (h.hit_option, h.late_option) == story_select.EXECUTOR_CHOICE
    assert h.relaxed == {"hit": [], "late": ["banu_h"]}    # late: Banu ordered on the 4th Monday (R9)
    assert h.hit_supplier in set(t["supplier"]["name"]) and h.late_supplier in set(t["supplier"]["name"])
    name = t["store"].set_index("store_id")["name"]
    for scene in ("hit", "late"):
        assert len(h.stores[scene]) >= 3
        assert all(m in name.index and name[m] for m in h.stores[scene])


@pytest.mark.data
def test_relaxed_override_in_real_data(feature):
    t, opt, cw, f = feature
    # if we force a Far East option as the hit, domestic (never relaxed) is recorded as
    # not holding
    far = f[(f["origin"] == "Far East") & f["banu_rpt"]].iloc[0]["option_id"]
    domestic = f[f["origin"] == "Domestic"].iloc[0]["option_id"]
    h = story_select.choose(t, opt, cw, force=(far, domestic), f=f)
    assert "domestic" in h.relaxed["hit"] and "far_east" in h.relaxed["late"]


@pytest.mark.data
def test_summary_consistent_in_real_data(feature):
    t, opt, cw, f = feature
    h = story_select.choose(t, opt, cw, f=f)
    o = story_select.summary(t, opt, cw, f, h, plan=pd.Series({h.hit_option: 1500.0}))
    hit, late = o["hit"], o["late"]
    assert hit["plan"] == 1500 and late["plan"] is None
    for s in (hit, late):
        # the three weeks' weekly sales total = the "sold" built on the decision morning
        # (store + online)
        assert sum(s["weekly_sales"]) == s["sold"]
        assert s["carrying_stores"] >= s["in_stock_stores"] >= 0
        assert s["rpt"]["rpt_dc_at_exit"] + s["rpt"]["to_exit"] == s["rpt"]["entered"]
        assert s["rpt"]["rpt_dc_at_exit"] <= s["rpt"]["dc_at_exit"]
        assert s["rpt"]["to_outlet"] + s["rpt"]["dc_left"] == s["rpt"]["rpt_dc_at_exit"]
        assert s["rpt"]["left_at_end"] == s["rpt"]["dc_last"] + s["rpt"]["shelf_last"]
        assert s["rpt"]["wasted"] <= min(s["rpt"]["entered"], s["rpt"]["left_at_end"])
        assert 0 <= s["rpt"]["to_stores_low"] <= s["rpt"]["to_stores_high"] <= s["rpt"]["to_exit"]
    assert hit["origin"] == "Domestic" and hit["wave"] == 3 and hit["banu_trigger"]
    assert late["origin"] == "Far East"
    assert f.set_index("option_id").loc[h.late_option, "banu_d_profit"] < 0      # R9: Banu's RPT made a loss
    assert story_select.ARRIVAL_RANGE[0] <= late["rpt"]["days_before_markdown"] <= story_select.ARRIVAL_RANGE[1]
    assert late["rpt"]["arrival_empty"] / late["rpt"]["arrival_carrying"] >= EMPTY_SHARE_THRESHOLD


@pytest.mark.data
def test_cli_runs(capsys, feature):
    """The CLI end to end on the real data: the two scenes and the criteria information
    are printed."""
    o = story_select.main(["--candidates"])
    out = capsys.readouterr().out
    assert o["hit"]["option_id"] in out and o["late"]["option_id"] in out
    assert "HIT" in out and "LATE" in out and "nearest candidates" in out
    with pytest.raises(LookupError, match="not in the pool"):
        story_select.main(["--story", "NONE-1:NONE-2"])
