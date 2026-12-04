"""Forward-looking measurement (spec §4.1–4.2): with small tables computed by hand.

The tables are built by hand; the `con` fixture only for `moved` and `donor_sales`."""

from datetime import date

import pandas as pd
import pytest

from block_transfer import measure, prep
from block_transfer.measure import Measurement

DECISION = date(2025, 12, 29)
MOVE_COLUMNS = ["donor", "receiver", "option_id", "units", "w"]


def _moved(*rows):
    """(donor, receiver, product_id, units) → the `moved` format (option_id derived from product_id)."""
    return pd.DataFrame(
        [(v, a, u.rsplit("-", 1)[0], u, n) for v, a, u, n in rows],
        columns=["donor", "receiver", "option_id", "product_id", "units"])


def _loss(*rows):
    return pd.DataFrame(rows, columns=["store_id", "product_id", "lost_sales"])


def _sales(*rows):
    return pd.DataFrame(rows, columns=["store_id", "product_id", "units"])


def test_window_same_as_prep():
    assert measure.window(DECISION, 8) == prep.window(DECISION, 8)
    assert measure.window(DECISION, 8) == (date(2025, 12, 29), date(2026, 2, 23))
    assert measure.window(DECISION) == measure.window(DECISION, 8)
    assert measure.window(DECISION, 1) == (DECISION, date(2026, 1, 5))


def test_size_matching():
    # XS moved, the loss in M: the same option, another SKU → recovered 0
    result = measure.measure(_moved(("V", "A", "OPT1-1", 4)), _loss(("A", "OPT1-3", 5)),
                             _sales(("V", "OPT1-1", 9)))
    assert result.recovered == 0 and result.capture == 0 and result.p_receiver == 0
    assert result.units_moved == 4 and result.denominator == 5


def test_units_cap():
    result = measure.measure(_moved(("V", "A", "OPT1-1", 3)), _loss(("A", "OPT1-1", 10)),
                             _sales(("V", "OPT1-1", 9)))
    assert result.recovered == 3 and result.capture == pytest.approx(0.3)
    result = measure.measure(_moved(("V", "A", "OPT1-1", 10)), _loss(("A", "OPT1-1", 3)),
                             _sales(("V", "OPT1-1", 9)))
    assert result.recovered == 3 and result.capture == 1.0
    assert result.p_receiver == pytest.approx(0.3)


def test_two_donors_do_not_recover_the_same_loss_twice():
    # 2 + 2 from two donors to the same receiver SKU, loss 3 → 3 (not 4)
    moved = _moved(("V1", "A", "OPT1-1", 2), ("V2", "A", "OPT1-1", 2))
    result = measure.measure(moved, _loss(("A", "OPT1-1", 3)),
                             _sales(("V1", "OPT1-1", 5), ("V2", "OPT1-1", 5)))
    assert result.recovered == 3
    assert result.units_moved == 4
    assert result.p_receiver == pytest.approx(0.75)


def test_denominator_excludes_online_and_outside_universe():
    loss = pd.DataFrame({
        "date": pd.to_datetime(["2025-12-30"] * 4),
        "store_id": ["A", "ONL", "OUTSIDE", "A"],
        "product_id": ["OPT1-1", "OPT1-1", "OPT1-1", "OPT1-2"],
        "lost_sales": [3, 100, 50, 4]})
    table = measure.loss_table(loss, DECISION, 8, {"A", "B"}, "lost_sales")
    assert list(table.columns) == ["store_id", "product_id", "lost_sales"]
    assert table.lost_sales.sum() == 7
    assert set(table.store_id) == {"A"}


def test_loss_outside_window_not_counted():
    # window [29 December, 29 December + 7 days): the first day in, the end day and before not
    loss = pd.DataFrame({
        "date": pd.to_datetime(["2025-12-28", "2025-12-29", "2026-01-04", "2026-01-05"]),
        "store_id": ["A"] * 4, "product_id": ["OPT1-1"] * 4, "lost_sales": [1, 10, 100, 1000]})
    table = measure.loss_table(loss, DECISION, 1, {"A"}, "lost_sales")
    assert table.lost_sales.sum() == 110
    assert measure.loss_table(loss, DECISION, 2, {"A"}, "lost_sales").lost_sales.sum() == 1110


def test_fractional_loss_not_cut():
    # The Simple loss is a fractional estimate: two days of the same cell count as
    # 0.6 + 0.6 = 1.2 (cutting to integers would make it 1; across the whole universe
    # the denominator would shrink ~3%). Recovered sees the fractional loss too: 2 units
    # moved, loss 1.2 → recovered 1.2.
    loss = pd.DataFrame({
        "date": pd.to_datetime(["2025-12-30", "2025-12-31", "2025-12-30"]),
        "store_id": ["A", "A", "A"], "product_id": ["OPT1-1", "OPT1-1", "OPT1-2"],
        "lost_sales": [0.6, 0.6, 0.4]})
    table = measure.loss_table(loss, DECISION, 8, {"A"}, "lost_sales")
    values = {(m, u): k for m, u, k in table.itertuples(index=False)}
    assert values == {("A", "OPT1-1"): pytest.approx(1.2), ("A", "OPT1-2"): pytest.approx(0.4)}
    assert table.lost_sales.sum() == pytest.approx(1.6)
    o = measure.measure(_moved(("V", "A", "OPT1-1", 2)), table, _sales())
    assert o.recovered == pytest.approx(1.2)
    assert o.denominator == pytest.approx(1.6)


def test_total_per_cell_and_column_name():
    # the referee format: the loss column is `unmet_demand`; the days of a cell are summed
    referee = pd.DataFrame({
        "date": pd.to_datetime(["2025-12-30", "2025-12-31", "2025-12-30"]),
        "store_id": ["A", "A", "B"], "product_id": ["OPT1-1", "OPT1-1", "OPT1-1"],
        "demand": [5, 5, 5], "unmet_demand": [2, 3, 4]})
    table = measure.loss_table(referee, DECISION, 8, {"A", "B"}, "unmet_demand")
    assert list(table.columns) == ["store_id", "product_id", "lost_sales"]
    values = {(m, u): k for m, u, k in table.itertuples(index=False)}
    assert values == {("A", "OPT1-1"): 5, ("B", "OPT1-1"): 4}


def test_cell_filter():
    # the referee loss is compared on Simple's cell universe: only the cells in `cells` stay
    loss = pd.DataFrame({
        "date": pd.to_datetime(["2025-12-30"] * 4),
        "store_id": ["A", "A", "B", "B"],
        "product_id": ["OPT1-1", "OPT1-2", "OPT1-1", "OPT1-2"],
        "unmet_demand": [1, 10, 100, 1000]})
    cells = pd.DataFrame({"store_id": ["A", "B"], "product_id": ["OPT1-2", "OPT1-1"]})
    table = measure.loss_table(loss, DECISION, 8, {"A", "B"}, "unmet_demand", cells)
    assert {(m, u): k for m, u, k in table.itertuples(index=False)} == {
        ("A", "OPT1-2"): 10, ("B", "OPT1-1"): 100}
    # the filter does not replace the universe filter: a cell of a store outside the
    # universe drops even if listed
    outside = pd.DataFrame({"store_id": ["A", "B"], "product_id": ["OPT1-1", "OPT1-1"]})
    assert measure.loss_table(loss, DECISION, 8, {"A"}, "unmet_demand", outside).lost_sales.sum() == 1
    # an empty filter leaves no cell (not None)
    empty = pd.DataFrame({"store_id": [], "product_id": []})
    assert len(measure.loss_table(loss, DECISION, 8, {"A", "B"}, "unmet_demand", empty)) == 0


def test_category_and_str_types_together():
    # in a parquet/referee table the ids are category, the universe str; the filter can be category too
    loss = pd.DataFrame({
        "date": pd.to_datetime(["2025-12-30", "2025-12-30"]),
        "store_id": pd.Categorical(["A", "ONL"]),
        "product_id": pd.Categorical(["OPT1-1", "OPT1-1"]),
        "unmet_demand": pd.array([4, 9], dtype="int32")})
    cells = pd.DataFrame({"store_id": pd.Categorical(["A", "ONL"]),
                          "product_id": pd.Categorical(["OPT1-1", "OPT1-1"])})
    table = measure.loss_table(loss, DECISION, 8, {"A"}, "unmet_demand", cells)
    assert len(table) == 1 and table.lost_sales.iloc[0] == 4
    # the output is plain text: no category mismatch in measure's joins
    assert not isinstance(table.store_id.dtype, pd.CategoricalDtype)
    assert not isinstance(table.product_id.dtype, pd.CategoricalDtype)
    result = measure.measure(_moved(("V", "A", "OPT1-1", 3)), table, _sales(("V", "OPT1-1", 3)))
    assert result.recovered == 3 and result.capture == 0.75


def test_measure_category_input():
    moved = _moved(("V", "A", "OPT1-1", 2))
    for column in ("donor", "receiver", "product_id"):
        moved[column] = moved[column].astype("category")
    loss = _loss(("A", "OPT1-1", 5))
    loss["store_id"] = loss.store_id.astype("category")
    loss["product_id"] = loss.product_id.astype("category")
    sales = _sales(("V", "OPT1-1", 2))
    sales["store_id"] = sales.store_id.astype("category")
    result = measure.measure(moved, loss, sales)
    assert result.recovered == 2 and result.p_donor == 1.0


def test_p_ranges():
    moved = _moved(("V1", "A", "OPT1-1", 6), ("V2", "B", "OPT1-2", 4), ("V2", "A", "OPT1-3", 2))
    loss = _loss(("A", "OPT1-1", 2), ("B", "OPT1-2", 9), ("C", "OPT1-1", 7))
    sales = _sales(("V1", "OPT1-1", 3), ("V2", "OPT1-2", 100), ("V2", "OPT1-3", 0))
    s = measure.measure(moved, loss, sales)
    assert 0 <= s.p_receiver <= 1 and 0 <= s.p_donor <= 1 and 0 <= s.capture <= 1
    # by hand: recovered min(6,2)+min(4,9)+min(2,0)=6; denominator 18; moved 12
    assert s.recovered == 6 and s.denominator == 18 and s.units_moved == 12
    assert s.capture == pytest.approx(6 / 18) and s.p_receiver == pytest.approx(0.5)
    # p_donor: min(6,3)+min(4,100)+min(2,0)=7 → 7/12
    assert s.p_donor == pytest.approx(7 / 12)


def test_returns_do_not_push_donor_sales_below_zero():
    # net sales −2 (returns outweighed): the donor share is clipped to 0, no negative p_donor
    s = measure.measure(_moved(("V", "A", "OPT1-1", 4)), _loss(("A", "OPT1-1", 4)),
                        _sales(("V", "OPT1-1", -2)))
    assert s.p_donor == 0.0 and s.recovered == 4
    # a donor cell without sales (no row in the sales table) is 0 too
    s = measure.measure(_moved(("V", "A", "OPT1-1", 4)), _loss(("A", "OPT1-1", 4)), _sales())
    assert s.p_donor == 0.0


def test_empty_plan_zero():
    empty = pd.DataFrame(columns=["donor", "receiver", "option_id", "product_id", "units"])
    s = measure.measure(empty, _loss(("A", "OPT1-1", 5)), _sales(("V", "OPT1-1", 9)))
    assert s == Measurement(units_moved=0, recovered=0.0, denominator=5.0, capture=0.0,
                            p_receiver=0.0, p_donor=0.0)


def test_zero_denominator_zero_capture():
    s = measure.measure(_moved(("V", "A", "OPT1-1", 3)), _loss(), _sales(("V", "OPT1-1", 3)))
    assert s.denominator == 0 and s.capture == 0 and s.recovered == 0 and s.p_receiver == 0


def test_measurement_immutable():
    s = Measurement(1, 1.0, 2.0, 0.5, 1.0, 1.0)
    with pytest.raises(Exception):
        s.capture = 1.0


def test_moved_on_fixture(con):
    moves = pd.DataFrame(
        [("SA", "SC", "OPT1", 12, 1.0), ("SB", "SD", "OPT1", 5, 1.0)], columns=MOVE_COLUMNS)
    t = measure.moved(con, moves, DECISION)
    assert list(t.columns) == ["donor", "receiver", "option_id", "product_id", "units"]
    # SA-OPT1 on the decision day: 3, 2, 3, 2, 2 (=12); SB-OPT1: 2, 0, 0, 0, 3 (=5) → the zeros drop
    expected = {("SA", "SC", "OPT1-1"): 3, ("SA", "SC", "OPT1-2"): 2, ("SA", "SC", "OPT1-3"): 3,
                ("SA", "SC", "OPT1-4"): 2, ("SA", "SC", "OPT1-5"): 2,
                ("SB", "SD", "OPT1-1"): 2, ("SB", "SD", "OPT1-5"): 3}
    assert {(v, a, u): n for v, a, _, u, n in t.itertuples(index=False)} == expected
    assert t.units.sum() == moves.units.sum()
    assert (t.option_id == "OPT1").all()


def test_moved_decision_snapshot_only(con_later):
    # the snapshot after the decision (SB: 4 each) and earlier weeks do not count
    moves = pd.DataFrame([("SB", "SC", "OPT1", 5, 1.0)], columns=MOVE_COLUMNS)
    t = measure.moved(con_later, moves, DECISION)
    assert t.units.sum() == 5 and set(t.product_id) == {"OPT1-1", "OPT1-5"}


def test_moved_empty_moves(con):
    t = measure.moved(con, pd.DataFrame(columns=MOVE_COLUMNS), DECISION)
    assert len(t) == 0
    assert list(t.columns) == ["donor", "receiver", "option_id", "product_id", "units"]


def test_donor_sales_net_inside_window(con_later):
    con_later.execute("insert into sales values ('2026-01-06', 'SA', 'OPT1-3', -2)")    # a return, net drops
    con_later.execute("insert into sales values ('2026-03-01', 'SA', 'OPT1-3', 50)")    # outside the window
    s = measure.donor_sales(con_later, DECISION, 2)       # [29 December, 12 January)
    assert list(s.columns) == ["store_id", "product_id", "units"]
    values = {(m, u): n for m, u, n in s.itertuples(index=False)}
    assert values == {("SA", "OPT1-3"): 7, ("SB", "OPT1-3"): 9}
    # with a shorter window (1 week: 5 January not included) no row is left
    assert len(measure.donor_sales(con_later, DECISION, 1)) == 0


def test_donor_sales_no_store_outside_universe(con_later):
    s = measure.donor_sales(con_later, DECISION, 8)
    assert not set(s.store_id) & {"ONL", "SF", "SG", "SH"}
