"""A receipt record of three customers worked by hand: the first basket, day n, the remaining value, leakage."""

import duckdb
import pandas as pd
import pytest

from lifetime_value import data


def source(extra=()):
    con = duckdb.connect()
    receipts = [("R01", "2024-07-01", "C1", "store", "sale"), ("R02", "2024-07-01", "C1", "online", "sale"), ("R03", "2024-07-11", "C1", "store", "return"),
                ("R04", "2024-08-10", "C1", "store", "sale"), ("R05", "2024-07-09", "C2", "online", "sale"), ("R06", "2024-07-02", "C3", "store", "sale"),
                *[e[0] for e in extra]]
    lines = [("R01", "P1", 1, 500, 0), ("R01", "E1", 2, 200, 100), ("R02", "M1", 1, 300, 0), ("R03", "P1", -1, -500, 0), ("R04", "M1", 2, 600, 0),
             ("R05", "E1", 1, 100, 50), ("R06", "M1", 1, 300, 0), *[e[1] for e in extra]]
    receipts = pd.DataFrame(receipts, columns=["receipt_id", "date", "customer_id", "channel", "receipt_type"]).assign(store_id="S1")
    lines = pd.DataFrame(lines, columns=["receipt_id", "product_id", "units", "revenue", "discount_amount"])
    # C3 is an old member: the sign-up date is before the first receipt → not a new customer
    customers = pd.DataFrame([("C1", "2024-07-01"), ("C2", "2024-07-09"), ("C3", "2019-01-01")],
                             columns=["customer_id", "signup_date"]).assign(age_group="25-34", gender="Female")
    products = pd.DataFrame([("P1", "premium", 200), ("M1", "mid", 120), ("E1", "entry", 40)],
                            columns=["product_id", "price_segment", "cost_price"]).assign(category="Clothing", line="Basic")
    for name, d in (("receipt", receipts), ("receipt_line", lines), ("customer", customers), ("product", products)):
        con.register(name, d)
    data.build_tables(con)
    return con


WINDOW = ("2024-07-01", "2024-07-31")


def test_the_first_basket_and_what_remains():
    d = data.table(source(), WINDOW).set_index("no")
    assert list(d.index) == [1, 2]
    k = d.loc[1]
    # two receipts, one first day: 500 + 200 + 300; contribution 300 + 120 + 180
    assert (k.amount, k.contribution, k.pieces, k.products, k.dearest, k.segment, k.online) == (1000, 600, 4, 3, 500, "premium", 1)
    assert k.discount_share == pytest.approx(100 / 1100) and k.discounted
    # remaining: the return −300, the second purchase 600 − 240
    assert (k.remaining, k.remaining_revenue, k.remaining_visits, k.absent) == (60, 100, 1, 0)
    assert (d.loc[2].remaining, d.loc[2].absent, d.loc[2].segment) == (0, 1, "entry")


def test_day_n_divides_known_from_remaining():
    k = data.table(source(), WINDOW, n=30).set_index("no").loc[1]
    assert (k.visits_n, k.sales_n, k.contribution_n, k.last_n, k.remaining) == (0, 500, 300, 0, 360)
    k = data.table(source(), WINDOW, n=40).set_index("no").loc[1]
    assert (k.visits_n, k.sales_n, k.contribution_n, k.last_n, k.remaining) == (1, 1100, 660, 40, 0)


def test_the_future_does_not_change_a_feature():
    extra = [(("R09", "2024-09-20", "C1", "store", "sale"), ("R09", "P1", 3, 1500, 0))]
    a, b = (data.table(c, WINDOW, n=30) for c in (source(), source(extra)))
    pd.testing.assert_frame_equal(a[[*data.BASKET, *data.BEHAVIOUR]], b[[*data.BASKET, *data.BEHAVIOUR]])
    assert (a.remaining != b.remaining).any()


def test_nothing_after_the_horizon_is_counted():
    extra = [(("R09", "2025-07-01", "C1", "store", "sale"), ("R09", "P1", 1, 500, 0))]       # day 365
    assert data.table(source(extra), WINDOW).remaining.tolist() == data.table(source(), WINDOW).remaining.tolist()
    extra = [(("R09", "2025-06-30", "C1", "store", "sale"), ("R09", "P1", 1, 500, 0))]       # day 364
    assert data.table(source(extra), WINDOW).remaining.tolist() == [360, 0]
