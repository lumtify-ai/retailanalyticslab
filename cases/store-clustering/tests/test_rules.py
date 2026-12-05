"""`store_clustering.rules`: K1 region, K2 sales volume grade, K3 region × grade, K4 location.

The threshold and merge tests work with small hand-built tables (`_scope`, `_sales`); the new-store and
decision-day tests use the 12-store fixture of `conftest`; the `data` test needs the published English v4
data.
"""

import pandas as pd
import pytest
from conftest import DECISION

from store_clustering import constants, ordering, rules, source


def _scope(rows, **column):
    """rows: (store_id, region, city[, clusterable]) → a scope-like table."""
    df = pd.DataFrame([(*s, True)[:4] for s in rows],
                      columns=["store_id", "region", "city", "clusterable"])
    df["new"] = ~df["clusterable"]
    df["history_weeks"] = 80
    df["metro"] = df["city"].isin(source.METRO)
    for k, v in column.items():
        df[k] = v
    return df


def _sales(revenue: dict[str, float], date="2024-09-02") -> pd.DataFrame:
    return pd.DataFrame({"date": pd.Timestamp(date), "store_id": list(revenue),
                         "revenue": [float(v) for v in revenue.values()]})


def _ten_stores():
    ids = [f"S{i:02d}" for i in range(1, 11)]
    return _scope([(i, "Marmara", "Bursa") for i in ids]), ids


# ------------------------------------------------------------------ K1


def test_region_published_region():
    k = _scope([("S1", "Marmara", "Bursa"), ("S2", "Aegean", "Denizli")])
    b = rules.region(k)
    assert b.index.name == "store_id" and list(b.index) == ["S1", "S2"]
    assert list(b) == ["Marmara", "Aegean"]


# ------------------------------------------------------------------ K2


def test_revenue_thresholds():
    """10 stores → 2 A / 3 B / 5 C; A the highest revenues."""
    k, ids = _ten_stores()
    revenue = {m: 100.0 * (i + 1) for i, m in enumerate(ids)}        # S10 the highest
    s = rules.volume_grade(_sales(revenue), k, DECISION)
    assert s.value_counts().to_dict() == {"C": 5, "B": 3, "A": 2}
    assert sorted(s.index[s == "A"]) == ["S09", "S10"]
    assert sorted(s.index[s == "B"]) == ["S06", "S07", "S08"]
    assert constants.GRADE_A == 0.20 and constants.GRADE_B == 0.30


def test_revenue_thresholds_67_stores():
    """The size of the decision day's scope: 13 / 20 / 34 (rounding half up)."""
    ids = [f"S{i:03d}" for i in range(1, 68)]
    k = _scope([(i, "Marmara", "Bursa") for i in ids])
    s = rules.volume_grade(_sales({m: float(i + 1) for i, m in enumerate(ids)}), k, DECISION)
    assert s.value_counts().to_dict() == {"C": 34, "B": 20, "A": 13}


def test_revenue_rounding_half_up():
    """15 stores: 0.3 · 15 = 4.5 → 5 (half up; Python `round` would give 4): 3 / 5 / 7."""
    ids = [f"S{i:02d}" for i in range(1, 16)]
    k = _scope([(i, "Marmara", "Bursa") for i in ids])
    s = rules.volume_grade(_sales({m: float(i + 1) for i, m in enumerate(ids)}), k, DECISION)
    assert s.value_counts().to_dict() == {"C": 7, "B": 5, "A": 3}


def test_net_revenue_identical_repeated_row_counted_once():
    """The real sales have identical rows: a repeated input gives the same result; two rows on the same day
    with the same amount but a different `product_id` are two sales."""
    k, ids = _ten_stores()
    revenue = {m: 100.0 * (i + 1) for i, m in enumerate(ids)}
    base = _sales(revenue)
    base["product_id"] = "U1"
    base["units"] = 1
    twice = pd.concat([base, base.iloc[[0, 9, 9]]], ignore_index=True)       # S01 once more, S10 twice more
    assert rules.net_revenue(twice, k, DECISION).equals(rules.net_revenue(base, k, DECISION))
    assert rules.volume_grade(twice, k, DECISION).equals(rules.volume_grade(base, k, DECISION))
    other = pd.concat([base, base.iloc[[9]].assign(product_id="U2")], ignore_index=True)
    assert rules.net_revenue(other, k, DECISION)["S10"] == 2000.0


@pytest.mark.parametrize("weeks, annual", [(51, True), (52, False), (constants.HISTORY_WEEKS_THRESHOLD, True)])
def test_annual_limit(weeks, annual):
    """At 52 weeks (a full year) the revenue is not scaled; at 51 weeks it is."""
    k, _ = _ten_stores()
    k.loc[0, "history_weeks"] = weeks
    s = _sales({"S01": 100.0})
    s = pd.concat([s, pd.DataFrame({"date": [DECISION - pd.Timedelta(days=7 * weeks)],
                                    "store_id": ["S01"], "revenue": [100.0]})], ignore_index=True)
    c = rules.net_revenue(s, k, DECISION)["S01"]
    if annual:
        assert c == pytest.approx(200.0 * 366 / (7 * weeks))
    else:
        assert c == 200.0


def test_net_revenue_new_store_annualised_but_c():
    """A new store's reported revenue is annualised; its grade is still C."""
    k, ids = _ten_stores()
    k.loc[k["store_id"] == "S10", ["clusterable", "new", "history_weeks"]] = [False, True, 19]
    revenue = {m: 100.0 * (i + 1) for i, m in enumerate(ids[:-1])}
    s = pd.concat([_sales(revenue), pd.DataFrame({"date": [DECISION - pd.Timedelta(days=133)],
                                                  "store_id": ["S10"], "revenue": [1000.0]})], ignore_index=True)
    assert rules.net_revenue(s, k, DECISION)["S10"] == pytest.approx(1000.0 * 366 / 133)
    assert rules.volume_grade(s, k, DECISION)["S10"] == "C"


def test_revenue_tie_by_store_id():
    k, ids = _ten_stores()
    s = rules.volume_grade(_sales({m: 500.0 for m in ids}), k, DECISION)        # all equal
    assert sorted(s.index[s == "A"]) == ["S01", "S02"]
    assert sorted(s.index[s == "B"]) == ["S03", "S04", "S05"]
    # the order is independent of the input
    reverse = rules.volume_grade(_sales({m: 500.0 for m in ids}), k.iloc[::-1].reset_index(drop=True), DECISION)
    assert reverse.sort_index().equals(s.sort_index())


def test_revenue_tie_canonical_store_order():
    """At equal revenue the stores rank in canonical id order (`ONL` after every `S…`, as `ONL` after `M…` in
    the Turkish edition), not as text."""
    ids = ["ONL", "S01", "S02", "S03", "S04"]
    k = _scope([(i, "Marmara", "Bursa") for i in ids])
    s = rules.volume_grade(_sales({m: 500.0 for m in ids}), k, DECISION)       # 5 stores: 1 A, 2 B (half up), 2 C
    assert list(s.index[s == "A"]) == ["S01"]
    assert s["ONL"] == "C"


def test_revenue_net_of_returns():
    """S10 gross the highest but its return drops it: the net revenue ranks."""
    k, ids = _ten_stores()
    revenue = {m: 100.0 * (i + 1) for i, m in enumerate(ids)}
    s = _sales(revenue)
    s = pd.concat([s, pd.DataFrame({"date": [pd.Timestamp("2024-10-01")], "store_id": ["S10"],
                                    "revenue": [-950.0]})], ignore_index=True)
    grade = rules.volume_grade(s, k, DECISION)
    assert rules.net_revenue(s, k, DECISION)["S10"] == pytest.approx(50.0)
    assert grade["S10"] == "C" and grade["S08"] == "A" and grade["S09"] == "A"


def test_volume_grade_before_decision():
    """Window [decision - 1 year, decision): sales before it and on / after the decision day do not change the
    grade."""
    k, ids = _ten_stores()
    revenue = {m: 100.0 * (i + 1) for i, m in enumerate(ids)}        # S10, S09 → A
    base = _sales(revenue)
    extra = pd.DataFrame({
        "date": pd.to_datetime(["2024-02-06", "2025-02-07", "2025-02-10", "2025-03-03"]),
        "store_id": ["S01", "S01", "S01", "S01"], "revenue": [1e6, 1e6, 1e6, 1e6]})
    s = pd.concat([base, extra], ignore_index=True)
    assert rules.net_revenue(s, k, DECISION).equals(rules.net_revenue(base, k, DECISION))
    assert rules.volume_grade(s, k, DECISION).equals(rules.volume_grade(base, k, DECISION))
    # the window's first day is inside
    inside = pd.concat([base, pd.DataFrame({
        "date": [pd.Timestamp("2024-02-07")], "store_id": ["S01"], "revenue": [1e6]})], ignore_index=True)
    assert rules.volume_grade(inside, k, DECISION)["S01"] == "A"


def test_store_without_sales_zero_revenue():
    k, ids = _ten_stores()
    s = _sales({m: 100.0 * (i + 1) for i, m in enumerate(ids[1:])})      # S01 without sales
    assert rules.net_revenue(s, k, DECISION)["S01"] == 0.0
    assert rules.volume_grade(s, k, DECISION)["S01"] == "C"


def test_short_history_annualised():
    """A store with 26 weeks (182 days) of history: the revenue is scaled by window / 182 and enters the
    ranking; with the raw revenue it would stay in C."""
    k, ids = _ten_stores()
    revenue = {m: 600.0 + 10 * i for i, m in enumerate(ids[:-1])}       # S01..S09: 600..680
    s = _sales(revenue)
    first = DECISION - pd.Timedelta(days=183)
    short = pd.DataFrame({"date": [first, DECISION - pd.Timedelta(days=1)], "store_id": ["S10", "S10"],
                          "revenue": [300.0, 250.0]})                     # raw 550 < all
    s = pd.concat([s, short], ignore_index=True)
    k.loc[k["store_id"] == "S10", "history_weeks"] = 26
    annual = rules.net_revenue(s, k, DECISION)
    assert annual["S10"] == pytest.approx(550.0 * 366 / 183)    # 2024 a leap year: the window 366 days
    assert annual["S01"] == 600.0                                 # full history: not scaled
    assert rules.volume_grade(s, k, DECISION)["S10"] == "A"
    k.loc[k["store_id"] == "S10", "history_weeks"] = 80           # if its history counted as full
    assert rules.volume_grade(s, k, DECISION)["S10"] == "C"


def test_revenue_new_store_not_in_ranking():
    """A new store gets C even with the highest revenue and does not move the thresholds (n = the clustered
    count)."""
    k, ids = _ten_stores()
    k.loc[k["store_id"] == "S10", ["clusterable", "new"]] = [False, True]
    revenue = {m: 100.0 * (i + 1) for i, m in enumerate(ids)}                # S10 the highest
    s = rules.volume_grade(_sales(revenue), k, DECISION)
    assert s["S10"] == "C"
    # 9 clustered: round(1.8)=2 A, round(2.7)=3 B, 4 C (+ the new S10)
    assert s.value_counts().to_dict() == {"C": 5, "B": 3, "A": 2}
    assert sorted(s.index[s == "A"]) == ["S08", "S09"]


# ------------------------------------------------------------------ K3


def test_k3_small_cell_merges():
    """Cell counts A,B,C → the group table; every branch of the rule."""
    b = rules._merge
    assert b({"A": 3, "B": 4, "C": 5}) == {"A": "A", "B": "B", "C": "C"}       # all enough
    assert b({"A": 2, "B": 4, "C": 5}) == {"A": "AB", "B": "AB", "C": "C"}     # an end → B
    assert b({"A": 4, "B": 4, "C": 2}) == {"A": "A", "B": "BC", "C": "BC"}
    assert b({"A": 2, "B": 4, "C": 1}) == {"A": "ABC", "B": "ABC", "C": "ABC"}  # both small: C(1) first
    assert b({"A": 4, "B": 1, "C": 5}) == {"A": "AB", "B": "AB", "C": "C"}     # the middle: the smaller neighbour A (4 < 5)
    assert b({"A": 5, "B": 1, "C": 4}) == {"A": "A", "B": "BC", "C": "BC"}     # ... C (4 < 5)
    assert b({"A": 4, "B": 1, "C": 4}) == {"A": "AB", "B": "AB", "C": "C"}     # on a tie A
    assert b({"A": 4, "B": 0, "C": 2}) == {"A": "AC", "C": "AC"}                # an empty B: A and C adjacent
    assert b({"A": 1, "B": 1, "C": 1}) == {"A": "ABC", "B": "ABC", "C": "ABC"}
    assert b({"A": 2, "B": 0, "C": 0}) == {"A": "A"}                            # no neighbour to merge with
    assert b({"A": 0, "B": 0, "C": 0}) == {}


def test_merge_properties():
    """Every combination of A/B/C counts 0..8: it ends; every grade with stores falls in a group; the groups
    are contiguous (no gap in the A-B-C row, an empty grade may be a bridge) and disjoint; if the whole region
    is below K3_MIN a single group, otherwise no group below K3_MIN."""
    row = "ABC"
    for a in range(9):
        for b in range(9):
            for c in range(9):
                count = {"A": a, "B": b, "C": c}
                h = rules._merge(count)
                filled = [x for x in row if count[x] > 0]
                assert set(h) == set(filled), count
                groups = {}
                for x in filled:
                    groups.setdefault(h[x], []).append(x)
                for name, members in groups.items():
                    assert name == "".join(members), count                      # label = the grades in A-B-C order
                    position = [row.index(x) for x in members]
                    between = [x for x in row[min(position):max(position) + 1] if count[x] > 0]
                    assert between == members, count                            # contiguous: no filled grade between left out
                    if a + b + c >= constants.K3_MIN:
                        assert sum(count[x] for x in members) >= constants.K3_MIN, count
                if a + b + c < constants.K3_MIN:
                    assert len(groups) <= 1, count


def test_k3_region_grade_labels():
    """Aegean: 2 A + 4 B + 3 C → A merges with B; Marmara all enough; Black Sea 2 stores a single group."""
    rows = ([(f"E{i}", "Aegean", "Denizli") for i in range(9)]
            + [(f"M{i}", "Marmara", "Bursa") for i in range(9)]
            + [("K1", "Black Sea", "Samsun"), ("K2", "Black Sea", "Trabzon")])
    k = _scope(rows)
    grade = {f"E{i}": s for i, s in enumerate("AABBBBCCC")}
    grade |= {f"M{i}": s for i, s in enumerate("AAABBBCCC")} | {"K1": "A", "K2": "C"}
    k3 = rules.region_grade(k, pd.Series(grade))
    assert list(k3.index) == list(k["store_id"])
    assert set(k3[[f"E{i}" for i in range(6)]]) == {"Aegean×AB"}
    assert set(k3[[f"E{i}" for i in range(6, 9)]]) == {"Aegean×C"}
    assert sorted(set(k3[[f"M{i}" for i in range(9)]])) == ["Marmara×A", "Marmara×B", "Marmara×C"]
    assert set(k3[["K1", "K2"]]) == {"Black Sea×AC"}
    # after the merge no group is below K3_MIN (except a small region's single group)
    count = k3[k3.str.startswith(("Aegean", "Marmara"))].value_counts()
    assert (count >= constants.K3_MIN).all()
    # the K3 labels sort by their region's Turkish name (Ege < Karadeniz < Marmara), then the grades
    assert ordering.label_sort(set(k3)) == ["Aegean×AB", "Aegean×C", "Black Sea×AC", "Marmara×A", "Marmara×B",
                                            "Marmara×C"]


# ------------------------------------------------------------------ K4


def test_location_rule(monkeypatch):
    k = _scope([("S1", "Marmara", "Istanbul"), ("S2", "Central Anatolia", "Ankara"),
                ("S3", "Aegean", "Izmir"), ("S4", "Aegean", "Bodrum"), ("S5", "Aegean", "Denizli"),
                ("S6", "Central Anatolia", "Konya"), ("S7", "Eastern Anatolia", "Erzurum"),
                ("S8", "Marmara", "Bursa")])
    s = rules.location(k)
    assert list(s) == ["metro", "metro", "metro", "warm_coast", "temperate", "continental",
                       "cold", "temperate"]
    # a resort is warm_coast even if the table puts it in another class
    monkeypatch.setitem(source.CITY_CLIMATE, "Bodrum", "continental")
    assert rules.location(k)["S4"] == "warm_coast"
    # the metro flag comes before the climate (Izmir is warm_coast in the table)
    assert source.CITY_CLIMATE["Izmir"] == "warm_coast" and s["S3"] == "metro"
    with pytest.raises(ValueError, match="Atlantis"):
        rules.location(_scope([("S9", "Aegean", "Atlantis")]))


# ------------------------------------------------------------------ fixture: new store, decision day


def _fixture_scope(tables):
    return source.scope(tables["store"], tables["store_event"], tables["sales"], DECISION)


def test_new_store_gets_labels(tables):
    """S09 (10 weeks) new: K1/K4 static, C in K2 and K3; everyone in scope labelled, nobody out of scope."""
    k = _fixture_scope(tables)
    assert list(k.loc[k["new"], "store_id"]) == ["S09"]
    k1, k2, k4 = rules.region(k), rules.volume_grade(tables["sales"], k, DECISION), rules.location(k)
    k3 = rules.region_grade(k, k2)
    for s in (k1, k2, k3, k4):
        assert list(s.index) == list(k["store_id"]) and not s.isna().any()
    assert (k1["S09"], k2["S09"], k4["S09"]) == ("Marmara", "C", "temperate")
    assert k3["S09"].startswith("Marmara×") and "C" in k3["S09"].split("×")[1]
    # 8 clustered: round(1.6)=2 A, round(2.4)=2 B, 4 C (+ the new S09)
    assert k2.value_counts().to_dict() == {"C": 5, "A": 2, "B": 2}
    assert k4["S08"] == "warm_coast" and k4["S01"] == "metro"


def test_revenue_fixture_sales_after_decision_no_effect(tables):
    """In the fixture every open store has a row after the decision day (2025-02-10)."""
    k = _fixture_scope(tables)
    before = tables["sales"][tables["sales"]["date"] < DECISION]
    assert rules.net_revenue(tables["sales"], k, DECISION).equals(rules.net_revenue(before, k, DECISION))


# ------------------------------------------------------------------ real data


@pytest.mark.data
def test_rule_groups_ss25():
    """The SS25 decision day: 69 in scope / 67 clustered / 2 new; grade and cell counts on record.

    K2 is given the **raw** window rows (duplicates included): `net_revenue` deduplicates itself. For the
    scope a daily total is enough (only the day and gross yes / no are read)."""
    decision = constants.DECISION_DAY
    con = source.connect()
    try:
        t = source.published_tables(con, ("store", "store_event"))
        daily = con.execute(
            "select date::date::timestamp as date, store_id::varchar as store_id, "
            "sum(case when units > 0 then 1 else 0 end) as units "
            "from (select distinct * from sales where date < ?) group by 1, 2", [decision]).df()
        raw = con.execute("select * from sales where date >= ? and date < ?",
                          [decision - pd.DateOffset(years=1), decision]).df()
        distinct = con.execute("select count(*) from (select distinct * from sales where date >= ? "
                               "and date < ?)", [decision - pd.DateOffset(years=1), decision]).fetchone()[0]
    finally:
        con.close()
    assert len(raw) > distinct                                            # the real data has repeated rows
    k = source.scope(t["store"], t["store_event"], daily, decision)
    assert len(k) == 69 and int(k["clusterable"].sum()) == 67 and int(k["new"].sum()) == 2
    k1 = rules.region(k)
    revenue = rules.net_revenue(raw, k, decision)
    k2 = rules.volume_grade(raw, k, decision)
    assert k2.equals(rules.volume_grade(raw.drop_duplicates(), k, decision))   # independent of the input's uniqueness
    k3 = rules.region_grade(k, k2)
    k4 = rules.location(k)
    cl = k.loc[k["clusterable"], "store_id"]
    new = k.loc[k["new"], "store_id"]
    assert k2[cl].value_counts().to_dict() == {"A": 13, "B": 20, "C": 34}
    assert k2[new].tolist() == ["C", "C"]
    ranked = revenue[cl].sort_values(ascending=False)
    threshold_a, threshold_b = ranked.iloc[12], ranked.iloc[32]                  # the 13th and 33rd store
    assert round(threshold_a) == 116_405_702 and round(threshold_b) == 53_363_214
    assert (revenue[k2[cl].index[k2[cl] == "A"]] >= threshold_a).all()
    # the new store's reported revenue is annualised (S041: 19 weeks), its grade C
    assert revenue["S041"] > 2 * 45_000_000 and k2["S041"] == "C"
    # K3: 12 groups; every region has >= K3_MIN stores, so no group is below K3_MIN
    assert k3.nunique() == 12 and not k3.isna().any() and not k4.isna().any()
    assert (k1.value_counts() >= constants.K3_MIN).all()
    assert (k3.value_counts() >= constants.K3_MIN).all()
    lines = ["", "K1 region:", k1.value_counts().to_string(), "K2 grade (67 clustered + 2 new):",
             k2.value_counts().to_string(),
             f"K2 threshold: A >= {threshold_a:,.0f}, B >= {threshold_b:,.0f}; S041 annualised {revenue['S041']:,.0f}",
             f"Window rows {len(raw)}, distinct {distinct}",
             "K3 cell:", k3.value_counts().sort_index().to_string(),
             "K4 location:", k4.value_counts().to_string()]
    print(chr(10).join(lines))
