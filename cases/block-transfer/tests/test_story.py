"""Story selection (spec §5): the criteria logic with small synthetic tables.

`pick_from_tables` is a pure function taking DataFrames; `pick` gathers the data and
calls it. The world: three stores in Istanbul (I1, I2 high street, I3 mall), two in
Trabzon (T1 mall, T2 high street), one in Ankara (A1). Size order 1..5; the core
S-M-L = order 2-4."""

from datetime import date

import pandas as pd
import pytest
from retail_lab_data import glossary

from block_transfer import story
from block_transfer.story import Story, pick_from_tables

STORES = pd.DataFrame([
    ("I1", "Istanbul 1", "Istanbul", "High Street"),
    ("I2", "Istanbul 2", "Istanbul", "High Street"),
    ("I3", "Istanbul 3", "Istanbul", "Mall"),
    ("T1", "Trabzon 1", "Trabzon", "Mall"),
    ("T2", "Trabzon 2", "Trabzon", "High Street"),
    ("A1", "Ankara 1", "Ankara", "High Street"),
], columns=["store_id", "name", "city", "type"])

FULL = [2, 2, 2, 2, 2]
BROKEN = [2, 0, 0, 0, 3]          # the ends there, S-M-L zero
CORE_PART = [1, 1, 0, 1, 1]       # M zero but S and L there: not all three zero


def _products(*options):
    """(option_id, subcategory[, line, season, size_count]) → product summary; default Collection, AW25, 5."""
    rows = []
    for o in options:
        opt, sub, *rest = o
        line, season, n = (rest + ["Collection", "AW25", 5][len(rest):])
        rows.append((opt, f"Model {opt}", sub, line, season, n))
    return pd.DataFrame(rows, columns=["option_id", "model_name", "subcategory", "line",
                                       "season_code", "size_count"])


def _criteria(h):
    """The criteria part of `relaxed` (the side-role notes start with `no_`)."""
    return [g for g in h.relaxed if not g.startswith("no_")]


def _stock(**cells):
    """`I1_O1=[...]` → SKU-level stock rows (key: STORE_OPTION)."""
    rows = []
    for key, units in cells.items():
        store, opt = key.split("_")
        for order, n in enumerate(units, start=1):
            rows.append((store, opt, f"{opt}-{order}", order, n))
    return pd.DataFrame(rows, columns=["store_id", "option_id", "product_id", "size_order", "units"])


def _moves(*triples):
    return pd.DataFrame(triples, columns=["donor", "receiver", "option_id"]).assign(units=10, w=100.0)


def _loss(**values):
    """`I1_O1=7` → the receiver cell's window loss (option total)."""
    rows = [(*k.split("_"), v) for k, v in values.items()]
    return pd.DataFrame(rows, columns=["store_id", "option_id", "lost_sales"])


def _cover(**values):
    rows = [(*k.split("_"), v) for k, v in values.items()]
    return pd.DataFrame(rows, columns=["store_id", "option_id", "cover"])


def _w(*triples):
    return pd.DataFrame(triples, columns=["donor", "receiver", "option_id", "w"])


def _pick(products, stock, greedy, loss, mip=None, cover=None, w=None, force=None):
    return pick_from_tables(
        products=products, stores=STORES, stock=stock,
        greedy=greedy, mip=greedy if mip is None else mip, loss=loss,
        cover=_cover() if cover is None else cover,
        w=_w() if w is None else w, force=force)


def test_candidate_meeting_every_criterion_is_picked():
    products = _products(("O1", "Jumper"))
    stock = _stock(I1_O1=BROKEN, T1_O1=FULL,
                   I2_O1=FULL,               # not broken: cannot be a receiver
                   A1_O1=FULL)               # not Trabzon: cannot be the donor
    greedy = _moves(("T1", "I1", "O1"), ("T1", "I2", "O1"), ("A1", "I1", "O1"))
    h = _pick(products, stock, greedy, _loss(I1_O1=7))
    assert isinstance(h, Story)
    assert (h.option_id, h.receiver, h.donor) == ("O1", "I1", "T1")
    assert h.model_name == "Model O1"
    assert _criteria(h) == []
    assert h.mip_moves_too is True


def test_category_priority_jumper_sweatshirt_other_tops():
    # the highest loss is the Coat, the lowest the Jumper: the priority comes before the loss
    products = _products(("O1", "Coat"), ("O2", "Sweatshirt"), ("O3", "Jumper"))
    stock = _stock(I1_O1=BROKEN, I1_O2=BROKEN, I1_O3=BROKEN, T1_O1=FULL, T1_O2=FULL, T1_O3=FULL)
    greedy = _moves(("T1", "I1", "O1"), ("T1", "I1", "O2"), ("T1", "I1", "O3"))
    h = _pick(products, stock, greedy, _loss(I1_O1=90, I1_O2=50, I1_O3=1))
    assert h.option_id == "O3"
    h = _pick(products, stock, greedy.query("option_id != 'O3'"), _loss(I1_O1=90, I1_O2=50))
    assert h.option_id == "O2"


def test_season_line_and_five_sizes_required():
    # AW24, Basic and 4-size options are dropped; if none is left, relaxing does not bring one either
    products = _products(("O1", "Jumper", "Collection", "SS25", 5), ("O2", "Jumper", "Basic", "AW25", 5),
                         ("O3", "Jumper", "Collection", "AW25", 4))
    stock = _stock(I1_O1=BROKEN, T1_O1=FULL, I1_O2=BROKEN, T1_O2=FULL, I1_O3=[2, 0, 0, 3],
                   T1_O3=[2, 2, 2, 2])
    greedy = _moves(("T1", "I1", "O1"), ("T1", "I1", "O2"), ("T1", "I1", "O3"))
    with pytest.raises(LookupError):
        _pick(products, stock, greedy, _loss(I1_O1=9, I1_O2=9, I1_O3=9))
    # the NOS line is valid
    products = _products(("O4", "Jumper", "NOS", "AW25", 5))
    h = _pick(products, _stock(I1_O4=BROKEN, T1_O4=FULL), _moves(("T1", "I1", "O4")), _loss(I1_O4=1))
    assert h.option_id == "O4"


def test_receiver_s_m_l_all_must_be_zero():
    # at I1 only M is zero (S, L there): the criterion is "all three 0" → not a receiver
    products = _products(("O1", "Jumper"))
    stock = _stock(I1_O1=CORE_PART, T1_O1=FULL)
    with pytest.raises(LookupError):
        _pick(products, stock, _moves(("T1", "I1", "O1")), _loss(I1_O1=5))


def test_donor_set_must_be_full():
    products = _products(("O1", "Jumper"))
    stock = _stock(I1_O1=BROKEN, T1_O1=[2, 2, 0, 2, 2])
    with pytest.raises(LookupError):
        _pick(products, stock, _moves(("T1", "I1", "O1")), _loss(I1_O1=5))


def test_orders_by_loss():
    products = _products(("O1", "Jumper"), ("O2", "Jumper"), ("O3", "Jumper"))
    stock = _stock(I1_O1=BROKEN, I1_O2=BROKEN, I1_O3=BROKEN, I2_O3=BROKEN,
                   T1_O1=FULL, T1_O2=FULL, T1_O3=FULL)
    greedy = _moves(("T1", "I1", "O1"), ("T1", "I1", "O2"), ("T1", "I1", "O3"), ("T1", "I2", "O3"))
    h = _pick(products, stock, greedy, _loss(I1_O1=5, I1_O2=9, I1_O3=2, I2_O3=3))
    assert (h.option_id, h.receiver) == ("O2", "I1")
    # on an equal loss the smaller option_id
    h = _pick(products, stock, greedy, _loss(I1_O1=4, I1_O2=4, I1_O3=2))
    assert h.option_id == "O1"


def test_not_picked_if_the_plan_does_not_move_it():
    products = _products(("O1", "Jumper"), ("O2", "Jumper"))
    stock = _stock(I1_O1=BROKEN, I1_O2=BROKEN, T1_O1=FULL, T1_O2=FULL)
    greedy = _moves(("T1", "I1", "O1"))                  # the plan does not move O2
    h = _pick(products, stock, greedy, _loss(I1_O1=1, I1_O2=99))
    assert h.option_id == "O1"
    # the MIP does not move O1
    h = _pick(products, stock, greedy, _loss(I1_O1=1, I1_O2=99), mip=_moves(("T1", "I1", "O2")))
    assert h.option_id == "O1" and h.mip_moves_too is False


def test_one_criterion_relaxes_and_is_recorded():
    # subcategory: only Trousers → the tops criterion relaxes
    h = _pick(_products(("O1", "Trousers")), _stock(I1_O1=BROKEN, T1_O1=FULL),
              _moves(("T1", "I1", "O1")), _loss(I1_O1=3))
    assert (h.option_id, _criteria(h)) == ("O1", ["subcategory"])
    # high street: the receiver is a mall
    h = _pick(_products(("O1", "Jumper")), _stock(I3_O1=BROKEN, T1_O1=FULL),
              _moves(("T1", "I3", "O1")), _loss(I3_O1=3))
    assert (h.receiver, _criteria(h)) == ("I3", ["high_street"])
    # Trabzon: the donor is in Ankara
    h = _pick(_products(("O1", "Jumper")), _stock(I1_O1=BROKEN, A1_O1=FULL),
              _moves(("A1", "I1", "O1")), _loss(I1_O1=3))
    assert (h.donor, _criteria(h)) == ("A1", ["trabzon"])


def test_relaxing_order_singles_first_pairs_later():
    # O1 breaks the high-street criterion only, O2 the subcategory only: 1 (subcategory) first in order
    products = _products(("O1", "Jumper"), ("O2", "Trousers"))
    stock = _stock(I3_O1=BROKEN, T1_O1=FULL, I1_O2=BROKEN, T1_O2=FULL)
    greedy = _moves(("T1", "I3", "O1"), ("T1", "I1", "O2"))
    h = _pick(products, stock, greedy, _loss(I3_O1=50, I1_O2=1))
    assert (h.option_id, _criteria(h)) == ("O2", ["subcategory"])
    # a single candidate breaking both: a pair relaxation, both recorded (order 1 then 2)
    h = _pick(_products(("O1", "Trousers")), _stock(I3_O1=BROKEN, T1_O1=FULL),
              _moves(("T1", "I3", "O1")), _loss(I3_O1=1))
    assert _criteria(h) == ["subcategory", "high_street"]
    h = _pick(_products(("O1", "Trousers")), _stock(I1_O1=BROKEN, A1_O1=FULL),
              _moves(("A1", "I1", "O1")), _loss(I1_O1=1))
    assert _criteria(h) == ["subcategory", "trabzon"]
    h = _pick(_products(("O1", "Jumper")), _stock(I3_O1=BROKEN, A1_O1=FULL),
              _moves(("A1", "I3", "O1")), _loss(I3_O1=1))
    assert _criteria(h) == ["high_street", "trabzon"]


def test_error_if_none():
    # all three broken: more than two criteria do not relax
    with pytest.raises(LookupError):
        _pick(_products(("O1", "Trousers")), _stock(I3_O1=BROKEN, A1_O1=FULL),
              _moves(("A1", "I3", "O1")), _loss(I3_O1=1))
    # the plan moves nothing
    with pytest.raises(LookupError):
        _pick(_products(("O1", "Jumper")), _stock(I1_O1=BROKEN, T1_O1=FULL),
              _moves(), _loss(I1_O1=1))


def test_not_found_error_states_the_funnel():
    # a plan block exists but the receiver is not broken: the funnel says "receiver_broken 0"
    with pytest.raises(LookupError, match="receiver_broken 0"):
        _pick(_products(("O1", "Jumper")), _stock(I1_O1=FULL, T1_O1=FULL),
              _moves(("T1", "I1", "O1")), _loss(I1_O1=1))


def test_force_overrides():
    products = _products(("O1", "Jumper"), ("O2", "Trousers"))
    stock = _stock(I1_O1=BROKEN, T1_O1=FULL, I2_O2=BROKEN, T2_O2=FULL)
    greedy = _moves(("T1", "I1", "O1"), ("T2", "I2", "O2"))
    loss = _loss(I1_O1=99, I2_O2=1)
    h = _pick(products, stock, greedy, loss, force=("O2", "I2", "T2"))
    assert (h.option_id, h.receiver, h.donor) == ("O2", "I2", "T2")
    assert _criteria(h) == ["subcategory"]           # the criterion the forced candidate misses
    # if the plan does not move that block, that is recorded too
    h = _pick(products, stock, greedy, loss, force=("O1", "I2", "T1"))
    assert "greedy_move" in h.relaxed and "receiver_broken" in h.relaxed
    with pytest.raises(LookupError):
        _pick(products, stock, greedy, loss, force=("NONE", "I1", "T1"))


def test_second_receiver_highest_w_of_the_same_block_and_rival_count():
    products = _products(("O1", "Jumper"))
    stock = _stock(I1_O1=BROKEN, I2_O1=FULL, A1_O1=FULL, T1_O1=FULL)
    greedy = _moves(("T1", "I1", "O1"))
    # candidates for the same (T1, O1) block: I2 (90), A1 (40: region does not matter),
    # I3 (70); another donor does not count
    w = _w(("T1", "I2", "O1", 90.0), ("T1", "A1", "O1", 40.0), ("T1", "I3", "O1", 70.0),
           ("T2", "I3", "O1", 500.0), ("T1", "I1", "O1", 999.0))
    h = _pick(products, stock, greedy, _loss(I1_O1=7), w=w)
    assert h.second_receiver == "I2" and h.rival_receiver_count == 3
    assert "no_second_receiver" not in h.relaxed


def test_second_receiver_positive_w_only_negative_rivals_not_counted():
    products = _products(("O1", "Jumper"))
    stock = _stock(I1_O1=BROKEN, T1_O1=FULL)
    greedy = _moves(("T1", "I1", "O1"))
    # I2 is a loss-making candidate (w < 0): neither second receiver nor rival
    w = _w(("T1", "I2", "O1", -11310.8), ("T1", "I3", "O1", 50.0))
    h = _pick(products, stock, greedy, _loss(I1_O1=7), w=w)
    assert (h.second_receiver, h.rival_receiver_count) == ("I3", 1)
    # if only loss-making candidates are left there is no second receiver
    h = _pick(products, stock, greedy, _loss(I1_O1=7), w=_w(("T1", "I2", "O1", -5.0),
                                                             ("T1", "I3", "O1", 0.0)))
    assert (h.second_receiver, h.rival_receiver_count) == (None, 0)
    assert "no_second_receiver" in h.relaxed


def test_second_receiver_ties_window_loss_then_id():
    products = _products(("O1", "Jumper"))
    stock = _stock(I1_O1=BROKEN, T1_O1=FULL)
    greedy = _moves(("T1", "I1", "O1"))
    # w equal when rounded to the kuruş (50.001 and 50.004 → 50.00): I3 with the larger loss leads
    w = _w(("T1", "I2", "O1", 50.001), ("T1", "I3", "O1", 50.004))
    h = _pick(products, stock, greedy, _loss(I1_O1=7, I2_O1=2, I3_O1=9), w=w)
    assert (h.second_receiver, h.rival_receiver_count) == ("I3", 2)
    # if the loss is equal too, the receiver id
    h = _pick(products, stock, greedy, _loss(I1_O1=7, I2_O1=4, I3_O1=4), w=w)
    assert h.second_receiver == "I2"
    # if w differs, the loss is not looked at
    w2 = _w(("T1", "I2", "O1", 60.0), ("T1", "I3", "O1", 50.0))
    h = _pick(products, stock, greedy, _loss(I1_O1=7, I3_O1=99), w=w2)
    assert h.second_receiver == "I2"


def test_counter_donor_same_option_any_region_most_stock():
    products = _products(("O1", "Jumper"))
    stock = _stock(I1_O1=BROKEN, T1_O1=FULL,
                   I3_O1=[5, 5, 5, 5, 5],             # cover 2.5: a candidate
                   A1_O1=[40, 40, 40, 40, 40],        # Ankara, cover 1.0: the most stock, region does not matter
                   T2_O1=[50, 50, 50, 50, 50])        # cover 9: above the floor
    h = _pick(products, stock, _moves(("T1", "I1", "O1")), _loss(I1_O1=7),
              cover=_cover(I3_O1=2.5, A1_O1=1.0, T2_O1=9.0))
    assert (h.counter_donor, h.counter_option_id) == ("A1", "O1")
    assert "counter_donor_other_option" not in h.relaxed


def test_counter_donor_other_option_same_category_istanbul():
    # no store with cover < 6 in O1; in the same subcategory (Jumper, AW25) O2 has
    # Istanbul 3, the one in Ankara holds more stock but is not Istanbul; O3 is a Coat
    # (another category)
    products = _products(("O1", "Jumper"), ("O2", "Jumper"), ("O3", "Coat"))
    stock = _stock(I1_O1=BROKEN, T1_O1=FULL, I3_O2=[5, 5, 5, 5, 5], A1_O2=[40, 40, 40, 40, 40],
                   I2_O3=[90, 90, 90, 90, 90])
    h = _pick(products, stock, _moves(("T1", "I1", "O1")), _loss(I1_O1=7),
              cover=_cover(I3_O2=2.0, A1_O2=1.0, I2_O3=1.0, T1_O1=40.0))
    assert (h.counter_donor, h.counter_option_id) == ("I3", "O2")
    assert "counter_donor_other_option" in h.relaxed


def test_side_roles_none_if_missing():
    products = _products(("O1", "Jumper"))
    stock = _stock(I1_O1=BROKEN, T1_O1=FULL, I3_O1=[5, 5, 5, 5, 5])
    # no other candidate receiver in the block; I3's cover is 6 or more and there is no other option
    h = _pick(products, stock, _moves(("T1", "I1", "O1")), _loss(I1_O1=7),
              cover=_cover(I3_O1=6.0), w=_w(("T2", "I2", "O1", 10.0)))
    assert h.second_receiver is None and h.counter_donor is None
    assert h.rival_receiver_count == 0 and h.counter_option_id is None
    assert h.relaxed == ["no_second_receiver", "no_counter_donor"]


def test_user_choice_must_be_moved_in_both_plans():
    opt, receiver, donor = story.USER_CHOICE
    there = _moves((donor, receiver, opt))
    empty = _moves(("X", "Y", "Z"))
    assert story.default_choice(there, there) == story.USER_CHOICE
    with pytest.raises(LookupError, match="mip"):
        story.default_choice(there, empty)
    with pytest.raises(LookupError, match="greedy"):
        story.default_choice(empty, there)


def test_constants_are_the_turkish_ones_through_the_glossary():
    # The Turkish edition's scene and criteria constants, translated through the
    # glossary: the English names are decided there, not here.
    g = glossary.load()
    assert story.USER_CHOICE == (g.id("option_id", "MDL0673-HAK"), g.id("store_id", "M018"),
                                 g.id("store_id", "M071"))
    assert story.TOPS == tuple(g.lookup("subcategory", v) for v in
                               ("Kazak", "Sweatshirt", "Mont", "Ceket", "Gömlek", "Bluz",
                                "Tişört", "Trençkot"))
    assert story.CATEGORY_PRIORITY == tuple(g.lookup("subcategory", v) for v in ("Kazak", "Sweatshirt"))
    assert story.RECEIVER_CITY == g.lookup("city", "İstanbul")
    assert story.DONOR_CITY == g.lookup("city", "Trabzon")
    assert story.RECEIVER_TYPE == g.lookup("store_type", "Cadde")
    assert story.LINES == tuple(g.lookup("line", v) for v in ("Collection", "NOS"))


def test_nearest_candidates_order_by_missed_count():
    products = _products(("O1", "Jumper"), ("O2", "Trousers"))
    stock = _stock(I1_O1=BROKEN, A1_O1=FULL, I3_O2=BROKEN, A1_O2=FULL, I1_O2=BROKEN)
    greedy = _moves(("A1", "I1", "O1"), ("A1", "I3", "O2"), ("A1", "I1", "O2"))
    nc = story.nearest_candidates(products, STORES, stock, greedy, greedy, _loss(I1_O1=1))
    assert list(nc["n_missed"]) == [1, 2, 3]            # Jumper: trabzon only
    assert nc.loc[0, "missed"] == "trabzon" and nc.loc[0, "option_id"] == "O1"
    assert nc.loc[2, "missed"].startswith("subcategory, high_street")


def _summary_loss_input():
    return pd.DataFrame([("2026-01-05", "SB", "OPT1-3", 12), ("2026-01-05", "SB", "OPT1-1", 3),
                         ("2026-01-12", "SE", "OPT1-2", 2)],
                        columns=["date", "store_id", "product_id", "lost_sales"]
                        ).assign(date=lambda d: pd.to_datetime(d["date"]))


def _summarise(con):
    con.execute("alter table product add column colour varchar")      # the fixture has no colour
    h = Story(option_id="OPT1", model_name="Model OPT1", receiver="SB", donor="SA",
              second_receiver="SC", counter_donor="SA", mip_moves_too=True, relaxed=[],
              rival_receiver_count=1, counter_option_id="OPT2")
    return story.summary(con, date(2025, 12, 29), h, _summary_loss_input())


def test_summary_role_numbers_and_counter_donor_in_another_option(con):
    o = _summarise(con)
    for role in ("receiver", "donor", "second_receiver", "counter_donor"):
        assert sum(o[role]["sizes"].values()) == o[role]["total"]
    assert o["receiver"]["sizes"] == {"XS": 2, "S": 0, "M": 0, "L": 0, "XL": 3}
    assert (o["receiver"]["total"], o["donor"]["total"]) == (5, 12)
    assert o["receiver"]["rate_8w"] == pytest.approx(4.0)
    assert o["donor"]["rate_8w"] == pytest.approx(0.5)
    assert o["receiver"]["window_loss"] == 15 and o["receiver"]["loss_by_size"] == {"M": 12, "XS": 3}
    # the counter donor in another option: the role's option_id and that option's stock
    cd = o["counter_donor"]
    assert cd["option_id"] == "OPT2" and cd["store_id"] == "SA" and cd["total"] == 8
    assert cd["sizes"] == {"XS": 2, "S": 1, "M": 2, "L": 1, "XL": 2}
    assert o["receiver"]["option_id"] == o["donor"]["option_id"] == "OPT1"
    # a cell without stock (no cover row) has no rate: None, not 0
    assert o["second_receiver"]["total"] == 0 and o["second_receiver"]["rate_8w"] is None


def test_summary_unaffected_by_rows_after_the_decision(con, con_later):
    ref, later = _summarise(con), _summarise(con_later)
    for role in ("receiver", "donor", "second_receiver", "counter_donor"):
        for field in ("sizes", "total", "rate_8w", "cover", "sell_through"):
            assert later[role][field] == ref[role][field], (role, field)


def test_cli_story_parsing():
    assert story.parse_story("OPT1:SB:SA") == ("OPT1", "SB", "SA")
    with pytest.raises(ValueError):
        story.parse_story("OPT1:SB")
