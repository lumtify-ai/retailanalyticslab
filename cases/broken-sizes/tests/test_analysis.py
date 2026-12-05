"""analysis.py: the reference Monday and the week number (with the toy calendar); marked `data`: on the
published v4 the eligibility funnel reproduces the design's discovery counts (§0 and K18) and the reference
Monday's snapshot gives the same brokenness as the decision-moment input.

Ported from the Turkish `vakalar/kiriklik/tests/test_analiz.py`: the same tests, numbers and assertions;
names, keys and labels in English (the hand-built stores are `S1`…`S3`, the products `P1-S`…)."""

from datetime import date

import pytest

import analysis
from broken_sizes import constants


def test_reference_and_week(con):
    """The reference Monday is the first Monday from markdown − 28 on; in a test season the decision day. The
    week is relative to the markdown day's week."""
    g = analysis.season_days(con, "AW24")
    assert g["reference"] == constants.DECISION["AW24"] == date(2024, 12, 9) and g["launch"] == date(2024, 8, 19)
    assert analysis.week_number(date(2024, 12, 30), g) == 0 and analysis.week_number(date(2024, 12, 9), g) == -3
    p = analysis.mondays(g)
    assert p[0] == date(2024, 8, 19) and p[-1] == date(2025, 2, 17) and all(d.weekday() == 0 for d in p)


@pytest.mark.data
def test_analysis_discovery_counts(data_con):
    """The design's §0 discovery facts and K18: AW24 4,051 stocked, 1,873 broken, 1,407 by the narrow definition,
    1,126 not in the DC, 819 eligible; SS25 4,258, 1,985, 931, 651. The weekly series' reference Monday gives the
    same brokenness as the decision input."""
    expected = {"AW24": (4051, 1873, 1126, 819, 819), "SS25": (4258, 1985, 931, 651, 651)}
    for z, b in expected.items():
        h = analysis.funnel(data_con, z)
        assert tuple(x["pairs"] for x in h["steps"]) == b
        assert h["reason"]["eligible"] == b[-1] and h["reason"]["store"] == 0
    h = analysis.funnel(data_con, "AW24")
    assert h["summary"]["narrow_broken_pairs"] == 1407 and round(100 * h["summary"]["net_rate"], 1) == 20.2
    assert (h["discovery"]["skus"], h["discovery"]["skus_in_dc"], h["discovery"]["options_without_dc"]) == (905, 392, 42)
    s = analysis.season_block(data_con, "AW24")
    assert {a: s["reference"]["all"][a] for a in analysis.SUMMARY_FIELDS} == {a: h["summary"][a] for a in analysis.SUMMARY_FIELDS}
    assert s["reference"]["week"] == -3 and len(s["weekly"]) == 27
    # R39: the pair's sales across all sizes; AW24 reference Monday: non-selling 47 / 993, slow (threshold 2)
    # 164 / 5,036, the slow-or-non-selling share broken 5.50%, full 4.96%; with the remaining sizes' sales only,
    # broken 11.37%
    w = next(x for x in s["weekly"] if x["week"] == -3)["slow"]
    x2 = w["pair"][f"x{constants.SLOW_THRESHOLD_OPTION}"]
    assert (x2["non_selling"]["n"], x2["non_selling"]["units"], x2["slow"]["n"], x2["slow"]["units"]) == (47, 993, 164, 5036)

    def share(k):
        return round(100 * (k["slow"]["n"] + k["non_selling"]["n"]) / (sum(c["n"] for c in k.values()) - k["new"]["n"]), 2)

    assert (share(w["broken_slow"]["broken"]), share(w["broken_slow"]["full"])) == (5.50, 4.96)
    assert (share(w["broken_slow_remaining"]["broken"]), share(w["broken_slow_remaining"]["full"])) == (11.37, 4.96)


def test_size_order_equals_the_summary():
    """The size-order table's totals equal the same snapshot's `measures.summary`; otherwise `ValueError` (one
    definition)."""
    import pandas as pd

    from broken_sizes import measures
    snap = pd.DataFrame([("S1", "O1", i + 1, a) for i, a in enumerate((1, 0, 0, 1, 1))]
                        + [("S2", "O1", i + 1, a) for i, a in enumerate((1, 1, 2, 1, 1))]
                        + [("S3", "O1", i + 1, 0) for i in range(5)],
                        columns=["store_id", "option_id", "size_order", "stock"])
    summ = measures.summary(measures.pair_table(snap))
    t = analysis.size_orders(snap, summ)
    assert [x["broken_pairs"] for x in t] == [0, 1, 1, 0, 0] and [x["missing_units"] for x in t] == [0, 3, 2, 0, 0]
    assert t[1]["share"] == 0.5
    with pytest.raises(ValueError, match="measures.summary"):
        analysis.size_orders(snap, summ | {"missing_units": summ["missing_units"] + 1})


# --------------------------------------------------------------------------- slow-moving stock (K2, Ruling R39)

T = date(2024, 12, 9)
OLD = date(2024, 10, 1)             # on the shelf longer than 28 days
NEW = date(2024, 12, 2)             # on the shelf shorter than 28 days


def _slow_toy():
    """Five pairs, snapshot `t`:

    S1/O1 broken: P1-S sold out (stock 0), sold 3 in the window; P1-M has 4 units, 0 sales.
    S1/O2 broken: P2-S sold out and has no row in the snapshot, sold 1 in the window; P2-M has 2 units, 0 sales.
    S1/O3 full: 0 sales. S1/O4 new: broken, 7 days on the shelf. S1/O5 without stock: every size 0, sold 9 in
    the window. Outside the window (t − 29, t): not counted."""
    import pandas as pd

    snap = pd.DataFrame([("S1", "P1-S", "O1", 0, 100.0), ("S1", "P1-M", "O1", 4, 100.0),
                         ("S1", "P2-M", "O2", 2, 50.0),
                         ("S1", "P3-S", "O3", 1, 10.0), ("S1", "P3-M", "O3", 1, 10.0),
                         ("S1", "P4-S", "O4", 0, 10.0), ("S1", "P4-M", "O4", 3, 10.0),
                         ("S1", "P5-S", "O5", 0, 10.0)],
                        columns=["store_id", "product_id", "option_id", "stock", "cost"])
    midweek = date(2024, 11, 25)
    sales = pd.DataFrame([(midweek, "S1", "P1-S", "O1", 3), (midweek, "S1", "P2-S", "O2", 1),
                          (midweek, "S1", "P5-S", "O5", 9), (midweek, "S1", "P4-S", "O4", 8),
                          (date(2024, 11, 4), "S1", "P1-M", "O1", 5), (T, "S1", "P1-M", "O1", 5)],
                         columns=["week", "store_id", "product_id", "option_id", "units"])
    first_pair = pd.Series({("S1", "O1"): OLD, ("S1", "O2"): OLD, ("S1", "O3"): OLD, ("S1", "O4"): NEW})
    first_cell = pd.Series({("S1", "P1-M"): OLD, ("S1", "P2-M"): OLD, ("S1", "P3-S"): OLD, ("S1", "P3-M"): OLD,
                            ("S1", "P4-M"): NEW})
    pair = pd.DataFrame([("S1", "O1", True), ("S1", "O2", True), ("S1", "O3", False), ("S1", "O4", True)],
                        columns=["store_id", "option_id", "broken"])
    return snap, sales, first_pair, first_cell, pair


def test_slow_pair_sales_across_all_sizes():
    """Ruling R39: a size that sold and sold out in the window stays in the pair's sales. A pair selling 0 in the
    remaining size and 3 in the sold-out size is `selling` (threshold 2), not `non_selling`; a size with no row
    left in the snapshot counts too. A pair with zero stock does not appear; units and value from the stocked
    cells; sales outside the window and a `new` pair are not counted."""
    snap, sales, first_pair, first_cell, pair = _slow_toy()
    r = analysis.slow_week(snap, sales, first_pair, first_cell, T, pair)
    x2 = r["pair"]["x2"]
    assert {c: x2[c]["n"] for c in x2} == {"non_selling": 1, "slow": 1, "selling": 1, "new": 1}
    assert (x2["selling"]["units"], x2["selling"]["cost_value"]) == (4, 400.0)    # O1: only the stocked P1-M
    assert (x2["slow"]["units"], x2["slow"]["cost_value"]) == (2, 100.0)          # O2: 1 sale, the stocked P2-M
    assert (x2["non_selling"]["units"], x2["new"]["units"]) == (2, 3)             # O3; O4
    assert r["pair"]["x1"]["slow"]["n"] == 1 and r["pair"]["x3"]["slow"]["n"] == 2      # O2; O2 and O1


def test_slow_intersection_two_measures():
    """`broken_slow` with the sales of every size; `broken_slow_remaining` with the stocked sizes' only (the
    size of the measurement trap; broken and full are not compared with it). In a full pair the two are the
    same: no size drops."""
    snap, sales, first_pair, first_cell, pair = _slow_toy()
    r = analysis.slow_week(snap, sales, first_pair, first_cell, T, pair)
    k, kk = r["broken_slow"], r["broken_slow_remaining"]
    assert {c: k["broken"][c]["n"] for c in k["broken"]} == {"non_selling": 0, "slow": 1, "selling": 1, "new": 1}
    assert {c: kk["broken"][c]["n"] for c in kk["broken"]} == {"non_selling": 2, "slow": 0, "selling": 0, "new": 1}
    assert k["full"] == kk["full"] and k["full"]["non_selling"]["n"] == 1


def test_slow_sku_level_with_its_own_sales():
    """The size level counts the cell's own sales: the sold-out cell drops out, the remaining P1-M is
    `non_selling`."""
    snap, sales, first_pair, first_cell, pair = _slow_toy()
    sku = analysis.slow_week(snap, sales, first_pair, first_cell, T, pair)["sku"]
    assert {c: sku[c]["n"] for c in sku} == {"non_selling": 4, "slow": 0, "selling": 0, "new": 1}
    assert sku["non_selling"]["units"] == 4 + 2 + 1 + 1 and sku["new"]["units"] == 3


def test_weekly_sales_carry_the_option(con):
    """For the pair's sales `weekly_sales` carries the option: a size with no row left in the snapshot is
    written to the pair too."""
    g = analysis.season_days(con, "AW24")
    df = analysis.weekly_sales(con, "AW24", g["launch"], g["exit"])
    assert list(df.columns) == ["week", "store_id", "product_id", "option_id", "units"]
