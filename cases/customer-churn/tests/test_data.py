"""The customer table: an example worked by hand, and leakage from the future."""

import duckdb
import pandas as pd
import pytest

from customer_churn import data

RECEIPTS = [  # customer, date, channel, type, revenue, units
    ("C0000001", "2024-01-10", "store", "sale", 100, 1), ("C0000001", "2024-01-10", "online", "sale", 50, 1),
    ("C0000001", "2024-03-10", "store", "sale", 200, 2), ("C0000001", "2024-03-17", "store", "return", -80, -1),
    ("C0000001", "2025-02-01", "store", "sale", 300, 1), ("C0000001", "2025-02-08", "store", "return", -100, -1),
    ("C0000002", "2024-12-01", "online", "sale", 70, 1), ("C0000003", "2023-06-01", "store", "sale", 90, 1),
    (None, "2024-12-01", "store", "sale", 999, 1), ("C0000002", "2026-02-01", "online", "sale", 70, 1)]


def connect(receipts):
    con = duckdb.connect()
    f = pd.DataFrame(receipts, columns=["customer_id", "date", "channel", "receipt_type", "revenue", "units"])
    m = pd.DataFrame({"customer_id": ["C0000001", "C0000002", "C0000003"], "signup_date": ["2022-12-31", "2024-12-01", "2023-06-01"]})
    con.register("f_", f), con.register("m_", m)
    con.execute("CREATE TABLE receipt AS SELECT * FROM f_; CREATE TABLE customer AS SELECT * FROM m_")
    data.build_tables(con)
    return con


def test_the_example_by_hand():
    d = data.table(connect(RECEIPTS), "2024-12-31", 365).set_index("no")
    assert list(d.index) == [1, 2]                      # 3 did not come in the history; an anonymous receipt is not counted
    a = d.loc[1]
    assert (a.visits, a.silence, a.sales, a.returns, a.net, a.return_count) == (2, 296, 350, 80, 270, 1)
    assert (a.first_last, a.since_first, a.online, a.visits90, a.tenure) == (60, 356, 0.5, 0, 731)
    assert (a.later_visits, a.later_net, a.absent) == (1, 200, 0)
    assert (d.loc[2].absent, d.loc[2].later_net) == (1, 0)      # a visit beyond the horizon is not counted


def test_the_future_does_not_change_the_features():
    a = data.table(connect(RECEIPTS), "2024-12-31", 365)
    b = data.table(connect([*RECEIPTS, ("C0000002", "2025-01-01", "store", "sale", 1e6, 9), ("C0000002", "2025-01-05", "store", "return", -5, -1)]),
                   "2024-12-31", 365)
    pd.testing.assert_frame_equal(a[["no", *data.FEATURES, "net"]], b[["no", *data.FEATURES, "net"]])
    assert list(a.absent) == [0, 1] and list(b.absent) == [0, 0]


def test_the_median_gap():
    assert data.median_gap(connect(RECEIPTS), "2024-12-31") == pytest.approx(60)
