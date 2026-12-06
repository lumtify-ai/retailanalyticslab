"""`sku_rationalisation.metrics`: contribution (spec §5), diagnosis, conservation, increase, cost, transfer error.

With the toy run records (`toy_run`; the hand working is there) and the SMALL world's run that cuts one option.

Ported from the Turkish `tests/test_olcutler.py`.
"""

import math

import pandas as pd
import pytest
from initial_allocation import engine
from toy_run import (C1_CUT_TRUTH, DC_ROWS, EXPECTED, ORDER_ROWS, PRICE_ROWS, SALES_ROWS, SHIPMENT_ROWS, STOCK_ROWS,
                     TRUTH_ROWS, _not_c1, cut_c1, lumoda, run)

from sku_rationalisation import demand_transfer, metrics, referee

CONSERVATIONS = {"cut_empty", "cut_not_marked_down", "contribution_parts_sum", "demand_balance",
                 "other_season_buys_same", "kept_buys_not_lower", "leftover_balance"}


def _close(a: dict, b: dict):
    for k, v in b.items():
        if isinstance(v, dict):
            _close(a[k], v)
        else:
            assert a[k] == pytest.approx(v), k


# ---------------------------------------------------------------------------
# Contribution
# ---------------------------------------------------------------------------


def test_contribution_formula():
    """Spec §5: Σ every option (sales revenue − units sold × cost) − Σ the game season's Collection (units left
    at the window's end × cost); sales outside the window, returns, goods in transit as worked out by hand."""
    k = metrics.contribution(lumoda(), "AW24")
    _close(k, EXPECTED)
    assert k["window"] == ["2024-08-19", "2025-05-19"]


def test_contribution_same_with_lazy_record(tmp_path):
    """A lazy record (`RunRecord`, only the needed columns from Parquet) measures the same as the run in
    memory."""
    lum = lumoda()
    folder = tmp_path / "toy"
    engine._write(folder, lum)
    lazy = engine._read_lazy(folder, lum.meta["key"])
    assert isinstance(lazy, engine.RunRecord)
    _close(metrics.contribution(lazy, "AW24"), EXPECTED)
    assert referee.true_demand(lazy, "AW24").equals(referee.true_demand(lum, "AW24"))
    assert metrics.conservation(lazy, lazy, set(), "AW24") == metrics.conservation(lum, lum, set(), "AW24")
    # A diagnosis with no cut (Lumoda and an arm that cuts nothing): on the lazy record no Parquet filter is built
    # from an empty SKU list
    for x in (lazy, lum):
        t = metrics.cut_table(x, set(), "AW24")
        assert t.empty and list(t.columns) == ["option_id", "demand", "own_sales", "substituted", "permanent_loss"]


def test_other_enters_at_gross_profit():
    """Basic stock replenished at the window's end (at the DC, in transit, in store; continuous order) does not
    lower the contribution; had the same stock been in the game season's Collection it would lower it by its
    cost."""
    base = metrics.contribution(lumoda(), "AW24")
    replenished = run(
        dc_=DC_ROWS + [("2025-05-19", "B1-M", 1000)],
        stock_=STOCK_ROWS + [("2025-05-19", "OUT1", "B1-M", 80)],
        shipment_=SHIPMENT_ROWS + [("2025-05-17", "2025-05-22", "DC", "M001", "B1-M", 200, "replenishment")],
        order_=ORDER_ROWS + [("S9", "continuous", "B1", "B1-M", "SUP01", "2025-04-14", "2025-05-12",
                              "2025-05-12", 1280)],
    )
    assert metrics.contribution(replenished, "AW24")["contribution"] == pytest.approx(base["contribution"])
    in_game = run(dc_=DC_ROWS + [("2025-05-19", "C2-M", 1000)])
    assert metrics.contribution(in_game, "AW24")["contribution"] == pytest.approx(base["contribution"] - 1000 * 80)


def test_contribution_other_by_line():
    o = metrics.contribution(lumoda(), "AW24")["other"]["line"]
    assert o == pytest.approx({"Basic": 1000 - 400, "Collection": 400 - 200, "Outlet": 200 - 120})


# ---------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------


@pytest.fixture
def worldless(monkeypatch):
    """The diagnosis's two parts that need the world (MOQ excess, markdown TRY) are fixed on the toy."""
    monkeypatch.setattr(referee, "moq_excess",
                        lambda lum, season, w: pd.Series({"C1": 7, "C2": 0, "C3": 0}, name="moq_excess"))
    monkeypatch.setattr(metrics, "markdown_try", lambda k, season, w: 123.0)


def test_diagnosis_toy(worldless):
    t = metrics.diagnosis(cut_c1(), lumoda(), {"C1"}, "AW24", w=object())
    assert t["cut_count"] == 1
    assert t["cut_plan_units"] == 100
    assert t["cut_true_demand"] == 19 and t["cut_true_demand_lumoda"] == 19
    assert t["substituted"] == 5 and t["permanent_loss"] == 14
    assert t["moq_excess"] == 7 and t["markdown_try"] == 123.0
    # Left: C2 230 × 80, C3 52 × 50 (C1 cut: it has no goods at all)
    assert t["leftover_cost"] == pytest.approx(18400 + 2600)
    # Availability: physical store (M001), L ≤ day < C; the cut C1's three days with demand are not available
    assert t["availability"] == 0.0 and t["availability_kept"] == 0.0
    assert metrics.diagnosis(lumoda(), lumoda(), set(), "AW24", w=object())["availability"] == \
        pytest.approx(100 * 2 / 3)


def test_loss_when_the_whole_group_is_cut(worldless):
    """Review Focus: when every stocked option of a (store, subcategory, price segment) group is cut (Coat/mid in
    M001 and OUT1: C1 and C2) substitution has nowhere to go, the demand is wholly permanent loss; the measure's
    conservation still holds."""
    def not_c12(rows, column=2):
        return [s for s in _not_c1(rows, column) if not str(s[column]).startswith("C2")]

    truth = not_c12(TRUTH_ROWS) + [(t, m, u, d, 0, 0) for t, m, u, d, _, _ in C1_CUT_TRUTH] + [
        ("2025-03-10", "OUT1", "C2-M", 7, 0, 0)]
    k = run(sales_=not_c12(SALES_ROWS), stock_=not_c12(STOCK_ROWS),
            dc_=not_c12(DC_ROWS, 1), shipment_=not_c12(SHIPMENT_ROWS, 4),
            order_=not_c12(ORDER_ROWS), truth_=truth,
            meta={"initial_buy_multiplier": "toy", "cut": ["C1", "C2"]})
    t = metrics.diagnosis(k, lumoda(), {"C1", "C2"}, "AW24", w=object())
    assert t["substituted"] == 0
    assert t["permanent_loss"] == t["cut_true_demand"] == 19 + 7
    assert metrics.conservation(k, lumoda(), {"C1", "C2"}, "AW24") == dict.fromkeys(CONSERVATIONS, True)


def test_cut_table():
    t = metrics.cut_table(cut_c1(), {"C1"}, "AW24")
    assert t.to_dict("records") == [{"option_id": "C1", "demand": 19, "own_sales": 0, "substituted": 5,
                                     "permanent_loss": 14}]


@pytest.mark.parametrize("cut", [{"X1"}, {"O1"}, {"B1"}, {"NONE"}])
def test_cut_out_of_scope_error(cut):
    with pytest.raises(ValueError):
        metrics.conservation(cut_c1(), lumoda(), cut, "AW24")
    with pytest.raises(ValueError):
        metrics.cut_table(cut_c1(), cut, "AW24")


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def test_conservation_clean():
    assert metrics.conservation(cut_c1(), lumoda(), {"C1"}, "AW24") == dict.fromkeys(CONSERVATIONS, True)
    assert metrics.conservation(lumoda(), lumoda(), set(), "AW24") == dict.fromkeys(CONSERVATIONS, True)


def _broken_contribution():
    k = metrics.contribution(cut_c1(), "AW24")
    k["other"] = {**k["other"], "contribution": k["other"]["contribution"] + 1.0}
    return k


# name → (the conservations expected False, the breakage); the other conservations stay True
BROKEN = {
    "shipment": ("cut_empty", dict(shipment_=_not_c1(SHIPMENT_ROWS, 4) + [
        ("2024-11-04", "2024-11-06", "M001", "OUT1", "C1-S", 2, "manual_transfer")])),
    "stock": ("cut_empty", dict(stock_=_not_c1(STOCK_ROWS) + [("2024-11-04", "M001", "C1-M", 1)])),
    "dc": ("cut_empty", dict(dc_=_not_c1(DC_ROWS, 1) + [("2024-11-04", "C1-M", 3)])),
    "sales": ("cut_empty leftover_balance", dict(sales_=_not_c1(SALES_ROWS) + [("2024-11-04", "ONL", "C1-S", 1, 250.0)])),
    "order": ("cut_empty leftover_balance", dict(order_=_not_c1(ORDER_ROWS, 2) + [
        ("S8", "repeat", "C1", "C1-S", "SUP01", "2024-10-07", "2024-11-04", "2024-11-04", 20)])),
    "own_sales": ("demand_balance", dict(truth_=_not_c1(TRUTH_ROWS) + C1_CUT_TRUTH + [
        ("2024-09-10", "M001", "C1-S", 2, 1, 0)])),
    "balance": ("demand_balance", "balance"),
    "other_season": ("other_season_buys_same", dict(order_=[
        s[:-1] + (71,) if s[2] == "X1" else s for s in _not_c1(ORDER_ROWS, 2)])),
    "other_line": ("other_season_buys_same", dict(order_=[
        s for s in _not_c1(ORDER_ROWS, 2) if s[2] != "O1"])),
    "kept_lower": ("kept_buys_not_lower leftover_balance", dict(order_=[
        s[:-1] + (190,) if s[2] == "C2" and s[1] == "initial" else s for s in _not_c1(ORDER_ROWS, 2)])),
    "contribution": ("contribution_parts_sum", "contribution"),
    # Ruling R16: no markdown is applied to a cut option (the price row stays, its rate 0)
    "markdown": ("cut_not_marked_down", dict(price_=PRICE_ROWS + [("2024-12-02", "C1", "mainline", 0.3)])),
    "markdown_online": ("cut_not_marked_down", dict(price_=PRICE_ROWS + [("2025-01-06", "C1", "online", 0.1)])),
    # If the recall of the outlet cell closing at the window's end is not read the leftover falls short (at FULL
    # nearly all of the leftover)
    "recall_unread": ("leftover_balance", dict(shipment_=[s for s in _not_c1(SHIPMENT_ROWS, 4) if s[-1] != "recall"])),
}


@pytest.mark.parametrize("name", list(BROKEN))
def test_conservation_caught_when_broken(name):
    expected, breakage = BROKEN[name]
    contribution_k = None
    if breakage == "contribution":
        k, contribution_k = cut_c1(), _broken_contribution()
    elif breakage == "balance":
        k = cut_c1()
        g = k.truth.copy()
        i = g.index[g["product_id"] == "C1-S"][0]
        g.loc[i, "permanent_loss"] -= 1                # demand ≠ substituted + permanent loss
        k.truth = g
    else:
        k = cut_c1(**breakage)
    result = metrics.conservation(k, lumoda(), {"C1"}, "AW24", contribution_k=contribution_k)
    assert result == {a: a not in expected.split() for a in CONSERVATIONS}, result


# ---------------------------------------------------------------------------
# Increase (requested ↔ given; Ruling R1, R3)
# ---------------------------------------------------------------------------


def test_increase_requested_and_given():
    """Lumoda's initial buy C2 200, C3 55. Multiplier C2 1.5 → 300 (+100), C3 1.3 → 71.5 → 80 (+25; the core's
    rounding up to 10). In the arm run the capacity clipped C2 at 260: given 60 + 25."""
    po = [s[:-1] + (260,) if s[2] == "C2" and s[1] == "initial" else
          s[:-1] + (80,) if s[2] == "C3" and s[1] == "initial" else s for s in _not_c1(ORDER_ROWS, 2)]
    a = metrics.increase(cut_c1(order_=po), lumoda(), {"C1": 0.0, "C2": 1.5, "C3": 1.3}, "AW24")
    assert a == {"options_increased": 2, "requested_extra_units": 125, "given_extra_units": 85, "options_clipped": 1}


def test_increase_arm_that_cuts_nothing():
    assert metrics.increase(lumoda(), lumoda(), {}, "AW24") == {
        "options_increased": 0, "requested_extra_units": 0, "given_extra_units": 0, "options_clipped": 0}


def test_increase_out_of_scope_error():
    with pytest.raises(ValueError):
        metrics.increase(lumoda(), lumoda(), {"X1": 1.2}, "AW24")


# ---------------------------------------------------------------------------
# Cost and transfer error
# ---------------------------------------------------------------------------


def test_cost_median_and_paths_ahead():
    b = metrics.cost({0: 10.0, 1: -5.0, 2: 3.0, 3: 0.0, 4: 7.5})
    assert b == {"median": 3.0, "paths_ahead": 3, "paths": 5}
    assert metrics.cost({0: -1.0, 1: -3.0}) == {"median": -2.0, "paths_ahead": 0, "paths": 2}
    with pytest.raises(ValueError):
        metrics.cost({})
    with pytest.raises(ValueError):
        metrics.cost({0: math.nan})


def test_transfer_error():
    estimate = pd.DataFrame({"subcategory": ["Coat", "Jumper"], "share": [0.10, 0.12],
                             "event_count": [250, 40], "source": ["subcategory", "chain"]})
    h = metrics.transfer_error(estimate, referee.true_share())
    assert list(h.columns) == ["subcategory", "estimate", "truth", "error", "source"]
    assert h["subcategory"].tolist() == ["Jumper", "Coat"]           # the canonical (Turkish) order
    assert h["truth"].tolist() == [0.25, 0.20]
    assert h["error"].tolist() == pytest.approx([0.12 - 0.25, 0.10 - 0.20])
    assert h["source"].tolist() == ["chain", "subcategory"]
    missing = estimate.assign(subcategory=["Coat", "None"])
    with pytest.raises(ValueError):
        metrics.transfer_error(missing, referee.true_share())
    assert set(demand_transfer.COLUMNS) <= set(estimate.columns)


# ---------------------------------------------------------------------------
# SMALL world: the run that cuts one option
# ---------------------------------------------------------------------------


def test_small_cut_metrics(cut_run, lumoda, cut_option, w):
    _, oid = cut_option
    cut = {oid}
    assert metrics.conservation(cut_run, lumoda, cut, "AW24") == dict.fromkeys(CONSERVATIONS, True)
    t = metrics.diagnosis(cut_run, lumoda, cut, "AW24", w=w)
    assert t["cut_count"] == 1 and t["cut_true_demand"] > 0
    assert t["substituted"] + t["permanent_loss"] == t["cut_true_demand"]
    assert t["substituted"] > 0
    assert t["cut_true_demand_lumoda"] == referee.true_demand(lumoda, "AW24")[oid]
    assert t["markdown_try"] >= 0 and 0 < t["availability"] < t["availability_kept"] <= 100
    kl, kc = metrics.contribution(lumoda, "AW24"), metrics.contribution(cut_run, "AW24")
    for x in (kl, kc):
        assert x["contribution"] == pytest.approx(x["game_season"]["contribution"] + x["other"]["contribution"])
        assert x["leftover_cost"] > 0
    assert metrics.increase(cut_run, lumoda, {oid: 0.0}, "AW24")["options_increased"] == 0
    print(f"\nSMALL AW24 single cut: contribution gap {kc['contribution'] - kl['contribution']:,.0f} TRY; "
          f"diagnosis {t}")
