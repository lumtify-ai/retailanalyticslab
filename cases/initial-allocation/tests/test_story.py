"""Story selection (spec §6): every criterion of the ladder, the relaxation order, forcing, the error
when nothing is found, the helper tables and the thin CLI that reads from the cache (a synthetic cache
folder; no run)."""

import json

import numpy as np
import pandas as pd
import pytest

from initial_allocation import source
from initial_allocation import story as st

A = pd.Timestamp("2025-02-10")       # arrival day


def day(n: int) -> pd.Timestamp:
    return A + pd.Timedelta(days=n)


STORES = pd.DataFrame(
    [("I1", "Istanbul 1", "Istanbul", "Mall"), ("A1", "Ankara 1", "Ankara", "Mall"),
     ("A2", "Izmir 1", "Izmir", "High Street"), ("A3", "Bursa 1", "Bursa", "Mall"),
     ("A4", "Konya 1", "Konya", "Mall"), ("O1", "Ankara Outlet", "Ankara", "Outlet"),
     ("ONL", "Online", "Gebze", "Online")],
    columns=["store_id", "name", "city", "type"])


def plan(target: dict | None = None) -> pd.DataFrame:
    """SS25 Tops targets (the outlet the largest: it does not enter the physical rank) + SS24 rows (the
    season filter) + another category."""
    h = {"A1": 900, "I1": 800, "A3": 700, "A2": 600, "A4": 500, "O1": 1000}
    h.update(target or {})
    rows = [("SS25", m, "Tops", v) for m, v in h.items()]
    rows += [("SS24", m, "Tops", 1000 - i) for i, m in enumerate(["A4", "A3", "A2", "I1", "A1"])]
    rows += [("SS25", m, "Bottoms", 100 + i) for i, m in enumerate(["A1", "A2", "A3", "A4", "I1"])]
    return pd.DataFrame(rows, columns=["season_code", "store_id", "category", "sales_target"])


def initial(option="P", units=None, name="Blouse Beige", category="Tops") -> pd.DataFrame:
    a = {"A1": 100, "I1": 60, "A3": 40, "A2": 10, "A4": 20, "O1": 50}
    a.update(units or {})
    return pd.DataFrame({"option_id": option, "name": name, "category": category, "store_id": list(a),
                         "units": list(a.values()), "arrival": A})


def sales(option="P", overflow=5, sellout=9, istanbul=59, extra=()) -> pd.DataFrame:
    s = [(option, "A1", day(3), overflow), (option, "A1", day(28), 50),   # day 28 outside the window
         (option, "A1", day(-1), 30),                                     # before arrival
         (option, "A2", day(2), sellout), (option, "A2", day(14), 5),     # day 14 outside the window
         (option, "A4", day(5), 10), (option, "I1", day(1), istanbul), (option, "A2", day(4), -3)]
    s += list(extra)
    return pd.DataFrame(s, columns=["option_id", "store_id", "date", "units"])


def arm(option="P", units=None) -> pd.DataFrame:
    a = {"A1": 40, "I1": 60, "A3": 60, "A2": 20, "A4": 30}
    a.update(units or {})
    return pd.DataFrame({"option_id": option, "store_id": list(a), "units": list(a.values())})


def select(i=None, s=None, p=None, k=None, **kw):
    return st.select(initial() if i is None else i, sales() if s is None else s, STORES,
                     plan() if p is None else p, arm() if k is None else k, **kw)


# ---------------------------------------------------------------------------
# Every criterion of the ladder
# ---------------------------------------------------------------------------


def test_scene_holding_every_criterion():
    h = select()
    assert h == st.Story(option_id="P", name="Blouse Beige", overflow_store="Ankara 1", sellout_store="Izmir 1",
                         overflow_initial_units=100, overflow_sales_28=5, sellout_initial_units=10, sellout_sales_14=9,
                         overflow_plan_rank=1, arm_overflow_units=40, arm_sellout_units=20, relaxed=[],
                         alternative=None)


def test_criterion1_sales_threshold_relaxes():
    h = select(s=sales(overflow=15))                       # 15% > 10%
    assert h.overflow_sales_28 == 15
    assert h.relaxed == [st.LADDER[1].relaxed[-1]]
    with pytest.raises(st.StoryNotFound):
        select(s=sales(overflow=21))                       # 21%: above the last threshold, 20%, too


def test_criterion1_largest_share_in_istanbul_relaxes_share_rank():
    h = select(i=initial(units={"I1": 150}))               # the largest share is not Veli's
    assert h.overflow_store == "Ankara 1"
    assert h.relaxed == list(st.LADDER[2].relaxed)
    assert "1: top 3 by share" in h.relaxed


def test_criterion3_an_istanbul_overflow_store_is_not_chosen():
    # Istanbul 1 piled the goods and did not sell them (every other criterion of being the overflow store
    # holds: rank 1, 3% sales, plan rank 2, arm 25%): only the Veli criterion leaves it out
    i, s = initial(units={"I1": 150}), sales(istanbul=5)
    k = arm(units={"I1": 30})
    h = st.cells(i, s, STORES, plan(), k).set_index("store_id")
    assert (h.loc["I1", "share_rank"], h.loc["I1", "sales_28"], h.loc["I1", "plan_rank"]) == (1, 5, 2)
    assert not h.loc["I1", "veli"]
    t = st.candidates(i, s, STORES, plan(), k, st.LADDER[0])
    assert len(t) == 0                                     # no Veli overflow store on step 0
    h = select(i=i, s=s, k=k)
    assert h.overflow_store == "Ankara 1" and h.relaxed == list(st.LADDER[2].relaxed)


def test_criterion4_overflow_store_without_plan_rank_0():
    # Ankara 1 has no SS25 Tops plan: rank 0, it cannot be the overflow store until the plan criterion drops
    p = plan()
    p = p[~((p["store_id"] == "A1") & (p["season_code"] == "SS25") & (p["category"] == "Tops"))]
    assert st.cells(initial(), sales(), STORES, p, arm()).set_index("store_id").loc["A1", "plan_rank"] == 0
    for b in st.LADDER[:3]:
        assert st.candidates(initial(), sales(), STORES, p, arm(), b).empty
    h = select(p=p)
    assert h.overflow_store == "Ankara 1" and h.overflow_plan_rank == 0
    assert h.relaxed == list(st.LADDER[3].relaxed)


def test_criterion1_outlet_store_not_in_candidate_total_or_rank():
    h = select(i=initial(units={"O1": 500}))               # the outlet the largest: the rank is among the physical
    assert h.overflow_store == "Ankara 1" and h.relaxed == []


def test_criterion2_sellout_80_percent_in_14_days():
    h = select(s=sales(sellout=8))                         # 8/10 = 80% holds at the boundary
    assert h.sellout_store == "Izmir 1" and h.sellout_sales_14 == 8
    with pytest.raises(st.StoryNotFound):                  # 2 does not relax (A4 50%)
        select(s=sales(sellout=7))


def test_criterion2_sellout_store_took_a_small_share():
    # if Izmir 1 takes a share above the mean (60) it is not a "sellout store"
    i = initial(units={"A2": 80})
    s = sales(sellout=70)
    with pytest.raises(st.StoryNotFound):
        select(i=i, s=s, k=arm(units={"A2": 90}))
    h = select(i=initial(units={"A2": 50}), s=sales(sellout=45), k=arm(units={"A2": 90}))   # mean 54: holds
    assert h.sellout_initial_units == 50


def test_criterion3_istanbul_store_cannot_be_the_sellout_store():
    s = sales(sellout=0, extra=[("P", "I1", day(2), 0)])
    i = initial(units={"I1": 10})                          # Istanbul 1 a small share, 59 sales (> 80%)
    with pytest.raises(st.StoryNotFound):
        select(i=i, s=s, k=arm(units={"I1": 30}))


def test_criterion3_online_and_outlet_left_out():
    m = st.store_table(STORES)
    assert m.set_index("store_id").loc[["I1", "A1", "O1", "ONL"], "veli"].tolist() == [
        False, True, False, False]


def test_store_table_same_as_map(world):
    h = source.build_map(world)
    m = st.store_table(world.stores)
    assert (m["istanbul"].to_numpy() == h.store_istanbul).all()
    assert (m["physical"].to_numpy() == h.store_physical).all()
    assert (m["veli"].to_numpy() == (~h.store_istanbul & h.store_physical)).all()


def test_criterion4_plan_rank_relaxes():
    h = select(p=plan({"A1": 550}))                        # A1 4th in the physical rank
    assert h.overflow_plan_rank == 4
    assert h.relaxed == list(st.LADDER[3].relaxed)
    assert h.relaxed[-1] == "4: plan rank dropped"


def test_plan_rank_season_and_category_among_physical_stores():
    s = st.plan_rank(plan(), STORES, "SS25")
    s = s.set_index(["store_id", "category"])["rank"]
    assert s[("A1", "Tops")] == 1 and s[("I1", "Tops")] == 2 and s[("A4", "Tops")] == 5
    assert s[("I1", "Bottoms")] == 1
    assert ("O1", "Tops") not in s.index


def test_criterion5_ratio_relaxes_but_never_drops():
    h = select(k=arm(units={"A1": 65}))                    # 65% > 50%, ≤ 70%
    assert h.arm_overflow_units == 65 and h.relaxed[-1] == "5: arm to the overflow store ≤ 70%"
    assert h.relaxed == list(st.LADDER[4].relaxed)
    with pytest.raises(st.StoryNotFound):
        select(k=arm(units={"A1": 71}))
    with pytest.raises(st.StoryNotFound):                  # not more to the sellout store
        select(k=arm(units={"A2": 10}))
    with pytest.raises(st.StoryNotFound):                  # the arm did not allocate to the sellout store at all
        select(k=arm().query("store_id != 'A2'"))


def test_ladder_order_and_5_on_every_step():
    assert [d.relaxed for d in st.LADDER][0] == ()
    for a, b in zip(st.LADDER, st.LADDER[1:]):
        assert b.relaxed[:len(a.relaxed)] == a.relaxed and len(b.relaxed) == len(a.relaxed) + 1
    label = [d.relaxed[-1][0] for d in st.LADDER[1:]]
    assert label == ["1", "1", "4", "5"]                   # the thresholds of 1 → 4 → 5's ratio
    assert all(d.arm_ratio < 1 for d in st.LADDER)


# ---------------------------------------------------------------------------
# Relaxation order, ranking, alternative, forcing
# ---------------------------------------------------------------------------


def two_options(q_overflow=100, q_overflow_sales=15):
    """P holds fully (step 0); Q holds only once the sales threshold relaxes and leaves more goods sitting."""
    q = initial("Q", units={"A1": q_overflow}, name="Skirt Black")
    return (pd.concat([initial(), q], ignore_index=True),
            pd.concat([sales(), sales("Q", overflow=q_overflow_sales)], ignore_index=True),
            pd.concat([arm(), arm("Q")], ignore_index=True))


def test_relaxation_order_strict_step_first():
    i, s, k = two_options(q_overflow=300, q_overflow_sales=45)   # Q: 15%, more sitting
    h = select(i=i, s=s, k=k)
    assert h.option_id == "P" and h.relaxed == [] and h.alternative == "Q"


def test_on_the_same_step_more_sitting_comes_first():
    i, s, k = two_options(q_overflow=300, q_overflow_sales=6)    # both hold fully; 294 sit on Q
    h = select(i=i, s=s, k=k)
    assert (h.option_id, h.alternative, h.overflow_initial_units) == ("Q", "P", 300)


def test_candidates_table():
    i, s, k = two_options(q_overflow=300, q_overflow_sales=45)
    a0 = st.candidates(i, s, STORES, plan(), k, st.LADDER[0])
    a1 = st.candidates(i, s, STORES, plan(), k, st.LADDER[1])
    assert a0["option_id"].tolist() == ["P"]
    assert a1["option_id"].tolist() == ["Q", "P"]          # by sitting units
    assert {"overflow_store_id", "sellout_store_id", "sitting", "overflow_share", "sellout_share"} <= set(a1.columns)


def test_ties_break_by_option_and_store_in_canonical_order():
    """A tie on sitting units and sellout ratio breaks by option id, then the store ids, in the Turkish
    edition's order (`retail_analytics.order`): the colour code IND sorts before BLK as İND sorts before
    SYH, though "BLK" < "IND" as text."""
    i, s, k = two_options(q_overflow=100, q_overflow_sales=5)    # Q an exact copy of P
    ren = {"P": "MDL0001-BLK", "Q": "MDL0001-IND"}
    i, s, k = (d.assign(option_id=d["option_id"].map(ren)) for d in (i, s, k))
    t = st.candidates(i, s, STORES, plan(), k, st.LADDER[0])
    assert t["option_id"].tolist() == ["MDL0001-IND", "MDL0001-BLK"]


def test_forcing():
    i, s, k = two_options(q_overflow=300, q_overflow_sales=45)
    h = select(i=i, s=s, k=k, force="Q")
    assert h.option_id == "Q" and h.relaxed == list(st.LADDER[1].relaxed) and h.alternative == "P"
    with pytest.raises(st.StoryNotFound, match="R"):
        select(i=i, s=s, k=k, force="R")


def test_error_when_not_found():
    with pytest.raises(st.StoryNotFound):
        select(s=sales(sellout=1))


def test_sellout_choice_the_fastest_seller():
    # if A4 also sells 100% and took a small share: the highest ratio is the sellout store
    s = sales(extra=[("P", "A4", day(6), 10)])                   # A4 20/20
    h = select(s=s, k=arm(units={"A4": 30}))
    assert h.sellout_store == "Konya 1" and h.sellout_sales_14 == 20


# ---------------------------------------------------------------------------
# Helper tables
# ---------------------------------------------------------------------------

PRODUCT = pd.DataFrame(
    [("P-S", "P", "Blouse", "Beige", "Tops", "SS25", "Collection"),
     ("P-M", "P", "Blouse", "Beige", "Tops", "SS25", "Collection"),
     ("Z-S", "Z", "Blouse", "Blue", "Tops", "SS24", "Collection"),
     ("C-S", "C", "T-shirt", "White", "Tops", "SS25", "Outlet")],
    columns=["product_id", "option_id", "model_name", "colour", "category", "season_code", "line"])


def test_initial_table_sums_skus_first_arrival():
    sv = pd.DataFrame(
        [("initial_allocation", "A1", "P-S", 3, day(1)), ("initial_allocation", "A1", "P-M", 4, day(0)),
         ("replenishment", "A1", "P-S", 9, day(5)), ("initial_allocation", "A1", "Z-S", 5, day(0)),
         ("initial_allocation", "A1", "C-S", 5, day(0)), ("initial_allocation", "A2", "P-S", 2, day(2))],
        columns=["type", "destination", "product_id", "units", "arrival_date"])
    sv["type"] = sv["type"].astype("category")
    t = st.initial_table(sv, PRODUCT, "SS25")
    assert t.to_dict("records") == [
        {"option_id": "P", "name": "Blouse Beige", "category": "Tops", "store_id": "A1", "units": 7,
         "arrival": day(0)},
        {"option_id": "P", "name": "Blouse Beige", "category": "Tops", "store_id": "A2", "units": 2,
         "arrival": day(2)}]


def test_sales_table_option_mapping():
    s = pd.DataFrame([(day(0), "A1", "P-S", 2), (day(0), "A1", "Z-S", 3)],
                     columns=["date", "store_id", "product_id", "units"])
    t = st.sales_table(s, PRODUCT, "SS25")
    assert t.to_dict("records") == [{"option_id": "P", "store_id": "A1", "date": day(0), "units": 2}]


# ---------------------------------------------------------------------------
# Thin CLI: reading from the cache folder (synthetic; no run)
# ---------------------------------------------------------------------------


def _write_run(cache, name, key, tables):
    d = cache / f"{name}_{key[:20]}"
    d.mkdir(parents=True)
    for t, df in tables.items():
        df.to_parquet(d / f"table_{t}.parquet", index=False)
    (d / "meta.json").write_text(json.dumps({"key": key, "name": name, "tables": sorted(tables)}),
                                 encoding="utf-8")
    return d


def _shipment(i: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"type": "initial_allocation", "destination": i["store_id"],
                         "product_id": i["option_id"] + "-S", "units": i["units"], "arrival_date": i["arrival"]})


def _synthetic_cache(tmp_path, arm_name="share_forecast_capped", alias=False):
    i, s, k = two_options(q_overflow=300, q_overflow_sales=45)
    product = pd.DataFrame({"product_id": ["P-S", "Q-S"], "option_id": ["P", "Q"], "model_name": ["Blouse", "Skirt"],
                            "colour": ["Beige", "Black"], "category": "Tops", "subcategory": ["Blouse", "Skirt"],
                            "season_code": "SS25", "line": "Collection"})
    sal = s.assign(product_id=s["option_id"] + "-S").drop(columns="option_id")
    cache = tmp_path / "runs"
    a_l, a_k = "a" * 64, "b" * 64
    _write_run(cache, "lumoda", a_l, {"shipment": _shipment(i), "sales": sal, "product": product, "store": STORES,
                                      "store_plan": plan()})
    base = "share_forecast_capped"
    _write_run(cache, base, a_k, {"shipment": _shipment(k.assign(arrival=A))})
    output = tmp_path / "output"
    output.mkdir()
    runs = {"lumoda": {"key": a_l}, base: {"key": a_k}}
    if alias:
        runs[arm_name] = {"key": a_k, "same_as": base}
    (output / "game.json").write_text(json.dumps({"runs": runs}), encoding="utf-8")
    (output / "choice.json").write_text(json.dumps({"arm": "forecast", "name": arm_name}), encoding="utf-8")
    return cache, output


def test_run_folder_same_as_engine_naming(tmp_path):
    from initial_allocation import engine          # free in a test; the module itself does not import the engine

    assert st.run_folder_path(tmp_path, "lumoda", "c" * 64) == engine._folder(tmp_path, "lumoda", "c" * 64)


def test_run_folder_error_when_key_does_not_hold(tmp_path):
    _write_run(tmp_path, "lumoda", "a" * 64, {"store": STORES})
    assert st.run_folder(tmp_path, "lumoda", "a" * 64).name == "lumoda_" + "a" * 20
    with pytest.raises(FileNotFoundError):
        st.run_folder(tmp_path, "lumoda", "a" * 20 + "x" * 44)
    with pytest.raises(FileNotFoundError):
        st.run_folder(tmp_path, "equal", "a" * 64)


@pytest.mark.parametrize("alias", [False, True])
def test_cli_story_json(tmp_path, capsys, alias):
    cache, output = _synthetic_cache(tmp_path, arm_name="hold_best_t00" if alias else "share_forecast_capped",
                                     alias=alias)
    st.main(["--cache", str(cache), "--output", str(output)])
    j = json.loads((output / "story.json").read_text(encoding="utf-8"))
    assert j["scene"]["option_id"] == "P" and j["scene"]["alternative"] == "Q"
    assert j["scene"]["overflow_store"] == "Ankara 1" and j["scene"]["relaxed"] == []
    assert j["alternative_scene"]["option_id"] == "Q"
    assert j["alternative_scene"]["relaxed"] == list(st.LADDER[1].relaxed)
    assert j["arm"] == {"arm": "forecast", "name": "hold_best_t00" if alias else "share_forecast_capped"}
    assert j["store_ids"] == {"overflow": "A1", "sellout": "A2"}
    arm_k = j["source"]["arm"]
    assert j["source"]["lumoda"] == {"name": "lumoda", "folder": "lumoda_" + "a" * 20, "key": "a" * 64,
                                     "key_source": "output/game.json", "same_as": None}
    assert arm_k["folder"] == "share_forecast_capped_" + "b" * 20 and arm_k["key_source"] == "output/game.json"
    assert arm_k["same_as"] == ("share_forecast_capped" if alias else None)
    assert j["candidate_counts"] == [1, 2, 2, 2, 2]
    assert "P" in capsys.readouterr().out


def test_cli_force_and_candidates(tmp_path, capsys):
    cache, output = _synthetic_cache(tmp_path)
    st.main(["--cache", str(cache), "--output", str(output), "--story", "Q", "--candidates"])
    j = json.loads((output / "story.json").read_text(encoding="utf-8"))
    assert j["scene"]["option_id"] == "Q" and j["force"] == "Q" and j["alternative_scene"]["option_id"] == "P"
    out = capsys.readouterr().out
    assert "step 1" in out and "Skirt Black" in out


def test_cli_error_without_choice(tmp_path):
    cache, output = _synthetic_cache(tmp_path)
    (output / "choice.json").unlink()
    with pytest.raises(SystemExit, match="choice.json"):
        st.main(["--cache", str(cache), "--output", str(output)])


def test_numbers_int():
    h = select()
    for name in ("overflow_initial_units", "overflow_sales_28", "sellout_initial_units", "sellout_sales_14",
                 "overflow_plan_rank", "arm_overflow_units", "arm_sellout_units"):
        assert type(getattr(h, name)) is int and not isinstance(getattr(h, name), np.integer)
