"""The size curve (`curve`): raw share, censoring correction, shrinkage, profile, new store.

The toy tests use the 8-store fixture of `conftest` (stock is full all 7 days every week: the raw
and corrected shares are the same there). The `data` tests need the published English v4 data
and the referee.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import DECISION, NEW, PROFILE, SHARE, toy_connect

from size_and_pack import constants, curve, ordering, source

S = curve.COLUMNS


def _scope(tables, decision=DECISION):
    return source.scope(tables, decision)


def _to_one(df: pd.DataFrame) -> None:
    assert not df.isna().to_numpy().any()
    np.testing.assert_allclose(df.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    assert (df.to_numpy() >= 0).all()


# ---------------------------------------------------------------------------
# Raw and corrected shares
# ---------------------------------------------------------------------------


def test_shares_sum_to_one(tables):
    k = _scope(tables)
    h = curve.raw(tables, k, DECISION)
    d = curve.corrected(tables, k, DECISION)
    assert list(h.columns) == S and list(d.columns) == S
    assert list(h.index) == list(k["store_id"]) == list(d.index)
    _to_one(h)
    _to_one(d)
    z = curve.chain(tables, DECISION)
    assert z.shape == (5,) and z.sum() == pytest.approx(1.0)
    e = curve.store_curve(tables, k, DECISION)
    _to_one(e.store)
    assert list(e.store.index) == list(k["store_id"])


def test_raw_close_to_profile_share(tables):
    """In the toy, sales come from the profile share; the stock is always full, so the correction
    does not change the raw share."""
    k = _scope(tables)
    h = curve.raw(tables, k, DECISION)
    d = curve.corrected(tables, k, DECISION)
    pd.testing.assert_frame_equal(h, d, atol=1e-12)
    for m in k["store_id"]:
        np.testing.assert_allclose(h.loc[m].to_numpy(), SHARE[PROFILE[m]], atol=0.03)


def test_windows(tables):
    """Collection: `CURVE_WINDOW_WEEKS` weeks from the launch week; Basic/NOS: the whole history
    window; no option not launched by the decision day, and no one-size set."""
    p = curve.option_windows(tables["product"], DECISION).set_index("option_id")
    assert set(p.index) == {"OPT-SS24-A", "OPT-SS24-B", "OPT-BAS"}
    assert p.at["OPT-SS24-A", "start"] == pd.Timestamp("2024-02-12")
    assert p.at["OPT-SS24-A", "end"] == pd.Timestamp("2024-02-12") + pd.Timedelta(weeks=8)
    assert p.at["OPT-BAS", "start"] == pd.Timestamp("2023-02-06")       # 104 weeks before
    assert p.at["OPT-BAS", "end"] == pd.Timestamp("2025-02-03")         # the Monday of the decision week
    only = curve.option_windows(tables["product"], DECISION, lines=("Collection",))
    assert set(only["option_id"]) == {"OPT-SS24-A", "OPT-SS24-B"}


def test_windows_canonical_option_order():
    """The option rows come in the canonical order (the Turkish text order of the Turkish ids),
    which the cells and the float sums of the shares follow: black (BLK, Turkish SYH) after
    navy (NVY, Turkish LAC), not before."""
    ids = ["MDL0001-BLK", "MDL0001-NVY", "MDL0001-BGE"]
    u = pd.DataFrame({"product_id": [f"{o}-{s}" for o in ids for s in ("XS", "S", "M", "L", "XL")],
                      "option_id": [o for o in ids for _ in range(5)], "line": "Basic",
                      "launch_date": pd.Timestamp("2022-01-03"), "category": "Tops",
                      "size_set": "Women's Alpha", "size": [s for _ in ids for s in ("XS", "S", "M", "L", "XL")],
                      "size_order": [i for _ in ids for i in range(1, 6)]})
    w = curve.option_windows(u, DECISION)
    assert list(w["option_id"]) == ordering.sort_values(ids, "option_id") == [
        "MDL0001-BGE", "MDL0001-NVY", "MDL0001-BLK"]


def test_curve_does_not_see_after_the_decision(tables):
    k = _scope(tables)
    before = curve.store_curve(tables, k, DECISION)
    spoilt = {name: df.copy() for name, df in tables.items()}
    for name in ("sales", "stock"):
        t = spoilt[name]
        after = t["date"] >= DECISION
        assert after.any()
        t.loc[after, "units"] = t.loc[after, "units"] * 50 + 7
    t = spoilt["stock"]
    t.loc[t["date"] >= DECISION, "in_stock_days"] = 1
    extra = spoilt["sales"].iloc[:40].copy()          # new rows in the decision week, on the decision day and after
    extra["date"] = [pd.Timestamp("2025-02-04"), DECISION, pd.Timestamp("2025-03-03"), pd.Timestamp("2025-06-02")] * 10
    extra["units"] = 999
    spoilt["sales"] = pd.concat([spoilt["sales"], extra], ignore_index=True)
    after = curve.store_curve(spoilt, k, DECISION)
    pd.testing.assert_frame_equal(before.store, after.store)
    pd.testing.assert_series_equal(before.profile, after.profile)
    assert before.source == after.source and before.kappa == after.kappa
    np.testing.assert_array_equal(before.chain, after.chain)


def test_curve_does_not_read_shipment(tables):
    """Run-time check: the same result without a shipment table in the dict (the AST check is
    `test_leak.test_curve_does_not_need_shipment`)."""
    k = _scope(tables)
    before = curve.store_curve(tables, k, DECISION)
    t = {name: df for name, df in tables.items() if name != "shipment"}
    after = curve.store_curve(t, k, DECISION)
    pd.testing.assert_frame_equal(before.store, after.store)
    assert before.source == after.source and before.kappa == after.kappa


def _censor(tables, store: str, size_order: int, days: int, rate: float):
    """Cuts the in-stock days of all `size_order` SKUs of `store` to `days` and their sales to `rate`."""
    t = {name: df.copy() for name, df in tables.items()}
    sku = set(t["product"].loc[t["product"]["size_order"] == size_order, "product_id"].astype(str))
    s = t["sales"]
    m = (s["store_id"] == store) & s["product_id"].isin(sku)
    s.loc[m, "units"] = np.round(s.loc[m, "units"] * rate).astype("int32")
    st = t["stock"]
    st.loc[(st["store_id"] == store) & st["product_id"].isin(sku), "in_stock_days"] = days
    return t


def test_correction_undoes_censoring(tables):
    """In S06 (shifted to large), size 4 is in stock 2 days a week: the raw share drops, the
    in-stock-day rate stays close to the true share (0.30)."""
    t = _censor(tables, "S06", 4, 2, 2 / 7)
    k = _scope(t)
    h = curve.raw(t, k, DECISION).loc["S06", "s4"]
    d = curve.corrected(t, k, DECISION).loc["S06", "s4"]
    true = SHARE["large"][3]
    assert h < true - 0.12                       # censoring lowers the raw share markedly
    assert abs(d - true) < 0.03                  # the correction undoes it
    assert abs(d - true) < abs(h - true) / 5


def test_correction_fills_an_unstocked_size_with_the_chain(tables):
    """A size with zero in-stock days is filled at the chain rate: if S06's size 5 is never in
    stock, its corrected share is the chain share (raw share 0)."""
    t = _censor(tables, "S06", 5, 0, 0.0)
    k = _scope(t)
    z = curve.chain(t, DECISION)
    assert curve.raw(t, k, DECISION).loc["S06", "s5"] == 0
    assert curve.corrected(t, k, DECISION).loc["S06", "s5"] == pytest.approx(z[4], abs=1e-12)


def test_correction_takes_few_in_stock_days_as_they_are(tables):
    """The sales of a cell with 1–2 in-stock days in the window are taken as they are (a rate from
    too few days)."""
    cell = pd.DataFrame({"store_id": ["X"] * 5, "option_id": ["O"] * 5, "size_order": [1, 2, 3, 4, 5],
                         "s": [2, 4, 4, 2, 1], "f": [2, 14, 14, 14, 0], "L": [14] * 5})
    z = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    demand = curve.cell_demand(cell, z)
    np.testing.assert_allclose(demand[:4], [2, 4, 4, 2])
    assert demand[4] == pytest.approx(12 * 0.1 / 0.9)


# ---------------------------------------------------------------------------
# Shrinkage
# ---------------------------------------------------------------------------


def test_shrink_small_sample():
    e = pd.DataFrame([[0.5, 0.2, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.2, 0.5], [np.nan] * 5],
                     index=pd.Index(["A", "B", "C"], name="store_id"), columns=S)
    n = pd.Series([10.0, 1e6, 0.0], index=e.index)
    prior = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    d = curve.shrink(e, n, prior, kappa=100)
    _to_one(d)
    w = 10 / 110
    np.testing.assert_allclose(d.loc["A"], w * e.loc["A"] + (1 - w) * prior)    # a small sample stays near the prior
    np.testing.assert_allclose(d.loc["B"], e.loc["B"], atol=1e-3)                # a big sample stays itself
    np.testing.assert_allclose(d.loc["C"], prior)                                # no sample: the prior
    o = pd.DataFrame([prior, prior[::-1], prior], index=e.index, columns=S)      # a prior per store
    d2 = curve.shrink(e, n, o, kappa=0)
    np.testing.assert_allclose(d2.loc[["A", "B"]], e.loc[["A", "B"]])           # κ = 0: no shrinkage
    np.testing.assert_allclose(d2.loc["C"], prior)
    with pytest.raises(ValueError):
        curve.shrink(e, n, prior, kappa=-1)


def test_choose_kappa_without_referee(tables):
    """κ is learnt at the SS24 decision and chosen by its fit to SS24's realised first-week shares;
    the table carries every grid value, the chosen one has the smallest mean L1."""
    k, table = curve.choose_kappa(tables, DECISION)
    assert list(table["kappa"]) == list(curve.KAPPA_GRID)
    assert list(table.columns) == ["kappa", "l1", "stores"]
    assert k == table.loc[table["l1"].idxmin(), "kappa"]
    assert (table["stores"] == 7).all()                                          # S08 is not there in SS24
    with pytest.raises(ValueError):
        curve.choose_kappa(tables, constants.CALIBRATION_DECISION_DAY)           # the target is unknown at the decision


# ---------------------------------------------------------------------------
# Profile, new store
# ---------------------------------------------------------------------------


def test_profile_labels_ordered(tables):
    k = _scope(tables)
    d = curve.corrected(tables, k, DECISION)
    old = k.loc[~k["new"], "store_id"]
    p = curve.profiles(d.loc[old], k=3)
    assert p.to_dict() == {m: PROFILE[m] for m in old}
    mean = {g: (d.loc[p.index[p == g]].to_numpy() @ np.arange(1, 6)).mean() for g in curve.PROFILE_NAMES}
    assert mean["small"] < mean["medium"] < mean["large"]
    # independent of the row order
    p2 = curve.profiles(d.loc[old[::-1]], k=3)
    assert p2.loc[p.index].to_dict() == p.to_dict()
    p4 = curve.profiles(d.loc[old], k=2)
    assert set(p4) == {"P1", "P2"}


def test_profile_curves_tie_keeps_the_turkish_order():
    """Two profiles with the same mean size: the stable sort keeps the Turkish text order of their
    Turkish names (buyuk < kucuk < orta), that is large, small, medium."""
    c = pd.DataFrame([[0.2] * 5] * 3, index=["A", "B", "C"], columns=S)
    p = pd.Series(["medium", "small", "large"], index=["A", "B", "C"])
    assert list(curve.profile_curves(c, p).index) == ["large", "small", "medium"]


def _fallback(e, m):
    return e.profile_curve.loc[e.new_assignment[m]].to_numpy() if e.source[m] == "profile" else e.chain


def test_new_store_curve(tables):
    """Ruling R7: S08's five-size sales (151 units) are below `CURVE_MIN_UNITS` (500): its curve
    is unreadable and it takes the fallback curve as it is (w = 0, its own sales not mixed in)."""
    k = _scope(tables)
    e = curve.store_curve(tables, k, DECISION)
    assert 0 < e.n[NEW] < constants.CURVE_MIN_UNITS                    # 9 weeks of Basic history
    assert e.source[NEW] in ("profile", "chain")
    assert {m: v for m, v in e.source.items() if m != NEW} == {m: "store" for m in k["store_id"] if m != NEW}
    assert e.new_choice["choice"] == e.source[NEW]
    assert set(e.new_choice) >= {"choice", "l1_profile", "l1_chain", "hit_rate", "stores"}
    assert e.profile[NEW] in curve.PROFILE_NAMES
    np.testing.assert_allclose(e.store.loc[NEW].to_numpy(), _fallback(e, NEW), atol=1e-12)
    assert e.weight[NEW] == 0
    readable = [m for m in k["store_id"] if m != NEW]
    np.testing.assert_allclose(e.weight[readable], e.n[readable] / (e.n[readable] + e.kappa))
    _to_one(e.store)
    # a fallback curve too when there is no history at all
    t = {name: df.copy() for name, df in tables.items()}
    t["sales"] = t["sales"][(t["sales"]["store_id"] != NEW) | (t["sales"]["date"] >= DECISION)]
    t["stock"] = t["stock"][t["stock"]["store_id"] != NEW]
    e2 = curve.store_curve(t, _scope(t), DECISION)
    assert e2.n[NEW] == 0 and e2.source[NEW] in ("profile", "chain")
    np.testing.assert_allclose(e2.store.loc[NEW].to_numpy(), _fallback(e2, NEW), atol=1e-12)


def test_readable_new_store_gets_its_own_curve(tables):
    """A store new in the scope (under 26 weeks) but over the threshold is readable: source
    `store`, its curve its corrected curve shrunk to its profile with w = n/(n+κ)."""
    k = _scope(tables)
    assert k.set_index("store_id").at[NEW, "new"]
    e = curve.store_curve(tables, k, DECISION, kappa=100.0, min_units=100)
    assert e.source[NEW] == "store" and e.new_assignment == {}
    w = e.n[NEW] / (e.n[NEW] + 100.0)
    assert e.weight[NEW] == pytest.approx(w)
    expected = w * e.corrected.loc[NEW] + (1 - w) * e.profile_curve.loc[e.profile[NEW]]
    np.testing.assert_allclose(e.store.loc[NEW], expected / expected.sum(), atol=1e-12)
    assert e.new_choice["stores"] == 8


def test_readable_threshold():
    d = pd.DataFrame([[0.2] * 5, [0.2] * 5, [np.nan] * 5], index=["A", "B", "C"], columns=S)
    n = pd.Series({"A": 499.0, "B": 500.0, "C": 900.0})
    assert curve.readable(d, n).to_dict() == {"A": False, "B": True, "C": False}


def test_censoring_diagnosis(tables):
    """A cell with zero in-stock days but sales is counted (its sales drop out of the corrected demand)."""
    t = {name: df.copy() for name, df in tables.items()}
    st = t["stock"]
    st.loc[(st["store_id"] == "S06") & (st["product_id"] == "OPT-BAS-XL"), "in_stock_days"] = 0
    k = _scope(t)
    d = curve.censoring_diagnosis(t, k, DECISION)
    assert d["stockless_sold_cells"] == 1 and d["stockless_sold_units"] > 0
    assert set(d) == {"cells", "units", "stockless_sold_cells", "stockless_sold_units", "few_day_cells",
                      "sparse_cells", "sparse_demand_share", "largest_multiplier"}
    assert curve.censoring_diagnosis(tables, k, DECISION)["stockless_sold_cells"] == 0
    assert curve.store_curve(t, k, DECISION, kappa=0.0).censoring["stockless_sold_cells"] == 1


def test_new_choice_rule(tables):
    """The rule: in leave-one-out, profile if the statically assigned profile curve is closer to the
    store's own curve than the chain."""
    k = _scope(tables)
    e = curve.store_curve(tables, k, DECISION)
    s = e.new_choice
    assert s["stores"] == 7
    assert s["choice"] == ("profile" if s["l1_profile"] < s["l1_chain"] else "chain")


def test_curve_tables_toy(tables):
    """The DuckDB loader: weekly gross sales (Monday), five-size SKUs, before the decision; the same
    curve as from the DataFrames."""
    con = toy_connect(tables)
    t = curve.curve_tables(con, DECISION)
    assert set(t) == {"store", "store_event", "product", "sales", "stock"}
    assert (t["sales"]["date"] < DECISION).all() and (t["stock"]["date"] < DECISION).all()
    assert (t["sales"]["date"].dt.weekday == 0).all()
    for name in ("sales", "stock"):                  # ids as categoricals in canonical order
        cats = list(t[name]["store_id"].cat.categories)
        assert cats == ordering.sort_values(cats, "store_id")
    k = _scope(tables)
    pd.testing.assert_frame_equal(curve.corrected(t, k, DECISION), curve.corrected(tables, k, DECISION))
    pd.testing.assert_frame_equal(curve.raw(t, k, DECISION), curve.raw(tables, k, DECISION))


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ss25():
    if not source.DATABASE.exists():
        pytest.skip(f"no English v4 DuckDB at {source.DATABASE}")
    con = source.connect()
    k = source.scope(source.scope_tables(con, constants.DECISION_DAY), constants.DECISION_DAY)
    t = curve.curve_tables(con, constants.DECISION_DAY)
    return k, t, curve.store_curve(t, k, constants.DECISION_DAY)


@pytest.mark.data
def test_curve_ss25(ss25):
    k, t, e = ss25
    assert len(e.store) == 69 and list(e.store.index) == list(k["store_id"])
    _to_one(e.store)
    assert not e.profile.isna().any() and set(e.profile) <= set(curve.PROFILE_NAMES)
    assert {m for m, v in e.source.items() if v != "store"} == {"S027"}         # Ruling R7
    assert e.n["S027"] == 0 and e.n["S041"] >= constants.CURVE_MIN_UNITS
    assert e.weight["S027"] == 0 and 0 < e.weight["S041"] < 1
    # the loader's sales build the same scope (history_weeks from the weekly five-size sales)
    pd.testing.assert_frame_equal(source.scope(t, constants.DECISION_DAY), k)
    con = source.connect()                                   # the κ calibration's scope is the official one too
    cal = constants.CALIBRATION_DECISION_DAY
    pd.testing.assert_frame_equal(source.scope(t, cal), source.scope(source.scope_tables(con, cal), cal))
    print("\nprofile counts:", e.profile.value_counts().to_dict(), "κ =", e.kappa,
          "source:", {m: e.source[m] for m in ("S027", "S041")},
          "w:", e.weight[["S027", "S041"]].round(4).to_dict(), e.new_choice, "censoring:", e.censoring)


@pytest.mark.data
def test_curve_ss25_referee(ss25):
    """The refereed measure (measurement only): L1 to the true share (on the stores that are not
    new); the corrected and shrunk curves beat the chain; the profiles find the effective shift."""
    from size_and_pack import curve_metrics, referee

    k, t, e = ss25
    truth = referee.true_share()
    old = k.loc[~k["new"], "store_id"].tolist()
    d = {"raw": curve.raw(t, k, constants.DECISION_DAY), "corrected": e.corrected, "shrunk": e.store,
         "profile": pd.DataFrame(e.profile_curve.loc[e.profile.loc[old]].to_numpy(), index=old, columns=S),
         "chain": pd.DataFrame([e.chain] * len(old), index=old, columns=S)}
    l1 = {name: curve_metrics.distance(v.loc[old], truth).mean() for name, v in d.items()}
    new = curve_metrics.distance(e.store.loc[["S027", "S041"]], truth)
    ari = curve_metrics.ari(e.profile.loc[old], referee.shift())
    print("\nL1 (67 stores):", {a: round(v, 4) for a, v in l1.items()}, "new:", new.round(4).to_dict(),
          "ARI:", round(ari, 3))
    assert l1["shrunk"] < l1["chain"] and l1["corrected"] < l1["raw"]
    assert ari > 0.9
