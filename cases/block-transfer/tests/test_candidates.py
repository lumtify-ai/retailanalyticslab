from dataclasses import replace
from datetime import date

import pandas as pd

from block_transfer import ordering
from block_transfer.core import candidates, metrics
from block_transfer.core.parameters import Parameters

from conftest import WEEKS

DECISION = date(2025, 12, 29)
P = Parameters()  # donor_cover_floor=6, min_rate=1


def triples(df):
    return set(zip(df.donor, df.receiver, df.option_id))


def test_the_expected_three_candidates(con):
    # OPT3 (SA, cover 16) is a donor but has no receiver with rate ≥ 1 → no candidate
    df = candidates.generate(con, DECISION, P)
    assert triples(df) == {
        ("SA", "SB", "OPT1"),   # broken + fast receiver
        ("SA", "SC", "OPT1"),   # receiver without stock
        ("SA", "SC", "OPT2"),   # outlet receiver without stock
    }


def test_cooling_removes_the_donor(con):
    # SD-OPT1: cover 10/0.125 = 80 ≥ 6, but the 2025-12-22 shipment is cooling
    df = candidates.generate(con, DECISION, P)
    assert not (df.donor == "SD").any()


def test_line_rule_outlet_goods_do_not_go_to_a_full_price_store(con):
    # SB-OPT2 is broken and fast (3/week), but OPT2 is line=Outlet and SB type=High Street
    df = candidates.generate(con, DECISION, P)
    assert ("SA", "SB", "OPT2") not in triples(df)


def test_thresholds_are_scenario_parameters(con):
    narrow = candidates.generate(con, DECISION, replace(P, min_rate=2.0))
    assert ("SA", "SC", "OPT1") not in triples(narrow)          # SC-OPT1 rate 1 < 2
    very_narrow = candidates.generate(con, DECISION, replace(P, donor_cover_floor=30.0))
    assert triples(very_narrow) == {("SA", "SC", "OPT2")}       # SA-OPT1 cover 24, SA-OPT3 16 < 30
    assert very_narrow.iloc[0].units == 8                       # block = all the donor's stock


def test_capacity_gap(con):
    # gap = max(0, peak − decision-day stock); peak = the largest store total of the
    # 8 weekly snapshots (by hand; also in the fixture docstring):
    #   SA 24−24=0 · SB 11−6=5 · SC 8−0=8 · SD 10−10=0 (the phantom 2 does not count) · SE 5−5=0
    b = candidates.capacity_gap(con, DECISION)
    assert b == {"SA": 0, "SB": 5, "SC": 8, "SD": 0, "SE": 0}
    assert all(isinstance(v, int) for v in b.values())


def test_capacity_from_peak_stock(con):
    # SC's peak is in the first 4 weeks (8 units), then 5. The window's lower end is
    # included: peak_weeks=5 → [11-24, 12-29) holds the peak, peak_weeks=4 → [12-01, 12-29) does not.
    assert candidates.capacity_gap(con, DECISION, peak_weeks=5)["SC"] == 8
    assert candidates.capacity_gap(con, DECISION, peak_weeks=4)["SC"] == 5
    # a store without history gets 0 (the capacity column no longer counts)
    con.execute("insert into store values ('SZ', 'New', 'Bursa', 'High Street', 9999, '2020-01-01', NULL)")
    assert candidates.capacity_gap(con, DECISION)["SZ"] == 0
    # if the decision-day stock exceeds the peak the gap does not go negative
    con.execute("insert into stock values ('2025-12-29', 'SB', 'OPT3-1', 100)")
    con.execute("insert into sales values ('2025-12-01', 'SB', 'OPT3-1', 1)")
    assert candidates.capacity_gap(con, DECISION)["SB"] == 0


def test_capacity_only_universe_stores(con):
    assert set(candidates.capacity_gap(con, DECISION)) == {"SA", "SB", "SC", "SD", "SE"}


def test_very_tight_threshold_gives_empty_but_well_formed_frame(con):
    # When the thresholds remove everything it must not crash; the columns stay
    # (the solvers expect an empty frame with these columns).
    empty = candidates.generate(con, DECISION, replace(P, min_rate=99.0))
    assert len(empty) == 0
    assert list(empty.columns) == candidates.COLUMNS


def test_candidate_order_is_deterministic(con):
    # The DuckDB queries have no ORDER BY; if the order moved, the MIP's variable
    # naming would move and the solver would return another of several optima of
    # equal value. The order is canonical (`ordering`).
    df = candidates.generate(con, DECISION, P)
    key = list(zip(df.donor, df.receiver, df.option_id))
    assert key == sorted(key, key=lambda k: ordering.row_key(["donor", "receiver", "option_id"], k))


def test_store_columns_are_categoricals_over_every_store(con):
    # The Turkish edition's store ids are DuckDB ENUMs over the whole store list; the
    # English candidates carry the same categories (`candidates.store_categories`),
    # in canonical order (ONL last).
    df = candidates.generate(con, DECISION, P)
    for column in ("donor", "receiver"):
        assert isinstance(df[column].dtype, pd.CategoricalDtype)
        assert list(df[column].cat.categories) == ["SA", "SB", "SC", "SD", "SE", "SF", "SG",
                                                    "SH", "ONL"]


def test_cap_off_keeps_todays_model(con):
    # The default cap is 0: SE-OPT1 is neither broken nor without stock, it cannot
    # be a candidate. This is the design's backward-compatibility lock.
    df = candidates.generate(con, DECISION, P)
    assert triples(df) == {
        ("SA", "SB", "OPT1"),
        ("SA", "SC", "OPT1"),
        ("SA", "SC", "OPT2"),
    }


def test_cap_opens_a_receiver_about_to_run_out(con):
    # SE-OPT1 cover 5/2.0 = 2.5; a cap of 3 makes it a receiver, a cap of 2 does not.
    wide = candidates.generate(con, DECISION, replace(P, receiver_cover_cap=3.0))
    assert ("SA", "SE", "OPT1") in triples(wide)
    narrow = candidates.generate(con, DECISION, replace(P, receiver_cover_cap=2.0))
    assert ("SA", "SE", "OPT1") not in triples(narrow)


def test_cap_does_not_override_min_rate(con):
    # SA-OPT1 cover 24 but rate 0.5 < min_rate 1 → not a receiver whatever the cap
    df = candidates.generate(con, DECISION, replace(P, receiver_cover_cap=999.0))
    assert not (df.receiver == "SA").any()


def test_candidate_cost_price_column(con):
    df = candidates.generate(con, DECISION, P)
    assert candidates.COLUMNS[-2:] == ["list_price", "cost_price"]
    assert list(df.columns) == candidates.COLUMNS
    assert (df.list_price == 100.0).all() and (df.cost_price == 40.0).all()


def test_rows_after_the_decision_do_not_change_the_core(con, con_later):
    # con_later is a separate connection: sales, arrivals (to the donor too) and a
    # stock snapshot one week after the decision. None of them may leak into the
    # core's output. The DECISION DAY's sales neither (ruling R6): the Monday snapshot
    # is taken before that day's sales, the rate and STR must not see them. An
    # ARRIVAL on the decision day is goods in known at the decision (ruling R7); not
    # added here.
    for store in ("SA", "SB"):
        con_later.execute("insert into sales values (?, ?, 'OPT1-3', 9)", [DECISION, store])
    pd.testing.assert_frame_equal(candidates.generate(con, DECISION, P),
                                  candidates.generate(con_later, DECISION, P))
    assert candidates.capacity_gap(con, DECISION) == candidates.capacity_gap(con_later, DECISION)
    assert candidates._cooling(con, DECISION, 2) == candidates._cooling(con_later, DECISION, 2)
    for f in (lambda c: metrics.sell_through(c, DECISION), lambda c: metrics.rates(c, DECISION, 8)):
        pd.testing.assert_frame_equal(
            f(con).sort_values(["store_id", "option_id"]).reset_index(drop=True),
            f(con_later).sort_values(["store_id", "option_id"]).reset_index(drop=True),
        )
    # with a leak SA-OPT1 (arrival one week after the decision) would be cooling and the candidate would drop
    assert ("SA", "SB", "OPT1") in triples(candidates.generate(con_later, DECISION, P))


def _opt3_cell(con, store, decision_stock, sales=2):
    """OPT3 at `store`: in stock (3) for 8 weeks and selling `sales` a week; `decision_stock` on the decision day."""
    for week in WEEKS:
        con.execute("insert into stock values (?, ?, 'OPT3-1', 3)", [week, store])
        con.execute("insert into sales values (?, ?, 'OPT3-1', ?)", [week, store, sales])
    con.execute("insert into stock values ('2025-12-29', ?, 'OPT3-1', ?)", [store, decision_stock])


def test_phantom_stock_is_not_a_donor(con):
    # SD-OPT3-1: decision day only, 7 units, no arrival, no sale = phantom.
    # Unfiltered it would be a donor with cover 999 and give a candidate in OPT3, which has a receiver.
    con.execute("insert into stock values ('2025-12-29', 'SD', 'OPT3-1', 7)")
    _opt3_cell(con, "SB", decision_stock=0)            # a real receiver for OPT3
    df = candidates.generate(con, DECISION, P)
    assert not (df.donor == "SD").any()
    assert ("SA", "SB", "OPT3") in triples(df)        # the real donor (SA) is unaffected
    # the fixture's own phantom (SD-OPT2-3, 12-15) is in no metric either
    rate = metrics.rates(con, DECISION, 8)
    assert len(rate[(rate.store_id == "SD") & (rate.option_id == "OPT2")]) == 0


def test_broken_cell_is_not_a_donor(con):
    # Ruling R4: a broken (store, option) cell cannot be a donor. A broken set stops
    # selling, its cover looks like ∞; cover alone would make it a donor.
    # Put 10 units on SC-OPT1 in size 1 only on the decision day: total > 0, core
    # sizes 0 → broken; rate 1.0 → cover 10 ≥ 6, not cooling either.
    con.execute("update stock set units = 10 where date = '2025-12-29' "
                "and store_id = 'SC' and product_id = 'OPT1-1'")
    k = metrics.broken(con, DECISION)                 # once: the query gives no row order
    assert ("SC", "OPT1") in set(zip(k.store_id, k.option_id))
    cov = metrics.covers(con, DECISION, P)
    assert cov[(cov.store_id == "SC") & (cov.option_id == "OPT1")].cover.iloc[0] >= P.donor_cover_floor
    df = candidates.generate(con, DECISION, P)
    assert ("SC", "SB", "OPT1") not in triples(df)    # broken donor → broken receiver
    assert not ((df.donor == "SC") & (df.option_id == "OPT1")).any()   # the broken cell (SC, OPT1)
    assert ("SA", "SB", "OPT1") in triples(df)        # the sound donor is unaffected


def test_one_size_option_is_never_broken(con):
    # OPT3 is single size: no core sizes, it cannot be broken. At SB without stock and
    # fast → receiver; at SC in stock (2) and fast (3) → it would be a receiver if broken.
    assert "OPT3" not in set(metrics.broken(con, DECISION).option_id)
    _opt3_cell(con, "SB", decision_stock=0)
    _opt3_cell(con, "SC", decision_stock=2, sales=3)
    assert "OPT3" not in set(metrics.broken(con, DECISION).option_id)
    df = candidates.generate(con, DECISION, P)
    assert ("SA", "SB", "OPT3") in triples(df)       # without stock and fast
    assert ("SA", "SC", "OPT3") not in triples(df)   # in stock, not broken


def _add_arrival(con, product, destination, arrival, type_="manual_transfer", dispatch=None):
    """With `arrival` None, a shipment still in transit (empty arrival date)."""
    arrival_sql = "NULL" if arrival is None else f"timestamp '{arrival}'"
    con.execute(
        f"insert into shipment values (?, {arrival_sql}, 'SX', ?, ?, 3, ?)",
        [dispatch or arrival, destination, product, type_],
    )


def test_cooling_on_every_shipment_type_and_on_arrival(con):
    assert ("SD", "OPT1") in candidates._cooling(con, DECISION, 2)         # replenishment
    # a manual-transfer arrival cools too → SA-OPT1 stops being a donor
    _add_arrival(con, "OPT1-1", "SA", "2025-12-22", type_="manual_transfer")
    assert ("SA", "OPT1") in candidates._cooling(con, DECISION, 2)
    assert triples(candidates.generate(con, DECISION, P)) == {("SA", "SC", "OPT2")}
    # in transit (empty arrival) does not: dispatched in the window but not arrived
    _add_arrival(con, "OPT2-1", "SA", None, dispatch="2025-12-24")
    assert ("SA", "OPT2") not in candidates._cooling(con, DECISION, 2)
    assert ("SA", "SC", "OPT2") in triples(candidates.generate(con, DECISION, P))
    # bounds: an arrival at decision − 2 weeks (12-15) is outside, the decision day inside
    _add_arrival(con, "OPT1-1", "SE", "2025-12-15")
    _add_arrival(con, "OPT1-1", "SB", "2025-12-29")
    cooling = candidates._cooling(con, DECISION, 2)
    assert ("SE", "OPT1") not in cooling
    assert ("SB", "OPT1") in cooling
    # the criterion is the arrival, not the dispatch: early dispatch, arrival in the window
    _add_arrival(con, "OPT2-1", "SC", "2025-12-24", dispatch="2025-12-01")
    assert ("SC", "OPT2") in candidates._cooling(con, DECISION, 2)
