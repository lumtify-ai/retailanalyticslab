"""`forecast`: the horizon demand (R9, Ruling R8). The fast tests use a hand-built `DecisionInput` and a
hand-built `Learnt` (learning takes minutes on the real data); the tests marked `data` run the learning on
the real v4 (SLOW: the first run ~10-15 min, cache `output/learning`).

Ported from the Turkish `vakalar/kiriklik/tests/test_tahmin.py`: the same tests, numbers and assertions;
names, columns and labels in English (the glossary's values; the hand-built stores are `S1`…`S4`, the
products `O1-1`…`O1-5`)."""

import ast
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import toy_connect, toy_tables
from markdown_calendar.learning import Learnt

from broken_sizes import constants, eligibility, forecast, ordering, source

DECISION, MARKDOWN, EXIT = date(2024, 12, 9), date(2025, 1, 2), date(2025, 2, 24)
PHASE1_DAYS, PHASE2_DAYS = 21, 53      # [12-12, 01-02), [01-02, 02-24)
SHARE = (1, 2, 2, 1, 1)                # the chain size share (divided by 7)
OUTPUT = Path(__file__).resolve().parents[1] / "output"


def _learnt(eps=0.0, weekday=None, special_day=None, transaction=0.0, returns=0.0, life_cycle=None, end=DECISION,
            season="AW24", size_share=None):
    if size_share is None:
        size_share = pd.DataFrame([("*", "O1", f"O1-{i + 1}", p / 7) for i, p in enumerate(SHARE)],
                                  columns=["store_id", "option_id", "product_id", "share"])
    if life_cycle is None:
        life_cycle = pd.DataFrame(columns=["season_type", "level", "group", "wave", "week", "multiplier", "source"])
    return Learnt(test_season=season, end=end, seasons=("AW23",), eps_promotion={"Tops": eps},
                  eps_markdown={}, eps_plain=0.0, life_cycle=life_cycle, weekday=weekday or {},
                  special_day=special_day or {}, size_share=size_share, salvage=0.1,
                  returns={"store": returns, "online": 0.0}, transaction_discount=transaction)


PROMOTION_COLUMNS = ["promotion_id", "type", "start_date", "end_date", "scope_category", "scope_line",
                     "scope_region", "discount_rate"]


def _input(stores, sales, in_stock, stocks=None, eligible=None, holidays=(), bf=(), promotions=(),
           regions=None) -> source.DecisionInput:
    """One option (`O1`, Tops, 5 sizes, list 100). `stores`: store ids; `stocks`: {store: 5 stock values}
    (a store not given is broken: the second size 0, the others 1); `sales`: (store, size order, days before
    the decision, units); `in_stock`: (store, size order, days before the decision, days in stock);
    `holidays`: holiday days; `bf`: Black Friday (start, end, rate), no scope; `promotions`: (type, start,
    end, category, line, region, rate); `regions`: {store: region} (a store not given `Y`)."""
    stocks = stocks or {}
    rows = []
    for m in stores:
        for i, s in enumerate(stocks.get(m, (1, 0, 1, 1, 1))):
            rows.append((m, f"O1-{i + 1}", "O1", i + 1, s, 0, 0, 100.0, 40.0))
    cells = pd.DataFrame(rows, columns=["store_id", "product_id", "option_id", "size_order", "stock", "dc_stock",
                                        "open_orders", "list_price", "cost_price"])
    decision = pd.Timestamp(DECISION)
    sold = pd.DataFrame([(m, f"O1-{i}", decision - timedelta(days=d), a, a * 100.0) for m, i, d, a in sales],
                        columns=["store_id", "product_id", "date", "units", "revenue"])
    stocked = pd.DataFrame([(m, f"O1-{i}", decision - timedelta(days=d), n) for m, i, d, n in in_stock],
                           columns=["store_id", "product_id", "date", "in_stock_days"])
    eligible, regions = eligible or {}, regions or {}
    st = pd.DataFrame({"store_id": list(stores), "name": list(stores), "city": "X",
                       "region": [regions.get(m, "Y") for m in stores],
                       "type": "Mall", "eligible": [eligible.get(m, True) for m in stores]})
    opt = pd.DataFrame([("O1", "T-shirt", "Tops", 1, pd.Timestamp("2024-08-19"), 100.0, 40.0)],
                       columns=["option_id", "subcategory", "category", "wave", "launch_date",
                                "list_price", "cost_price"])
    days = pd.date_range("2024-10-01", "2025-03-31")
    calendar = pd.DataFrame({"date": days, "is_holiday": days.isin([pd.Timestamp(t) for t in holidays])})
    rows = [("black_friday", b, e, "", "", "", o) for b, e, o in bf] + list(promotions)
    promo = pd.DataFrame([(f"K{i}", t, pd.Timestamp(b), pd.Timestamp(e), u, ln, bo, o)
                          for i, (t, b, e, u, ln, bo, o) in enumerate(rows)], columns=PROMOTION_COLUMNS)
    return source.DecisionInput(season="AW24", decision=DECISION, markdown=MARKDOWN, exit=EXIT, cells=cells,
                                sales=sold, in_stock=stocked, stores=st, options=opt, calendar=calendar,
                                promotions=promo)


def _snapshots(store, sizes, days=7, snapshots=(21, 14, 7, 0)):
    """The window's four Monday snapshots (decision − 21, −14, −7, decision): each `days` days in stock."""
    return [(store, i, f, days) for i in sizes for f in snapshots]


def _cell(df, store, order):
    s = df[(df.store_id == store) & (df.product_id == f"O1-{order}")]
    assert len(s) == 1
    return s.iloc[0]


# ---------------------------------------------------------------- base rate and broken size


def test_broken_size_demand_not_zero():
    """S1's second size has no stock (0 days in stock, 0 sales); its demand is still positive, by its size
    share."""
    sales = [("S1", i, 5, 4) for i in (1, 3, 4, 5)] + [("S2", i, 5, 2) for i in (1, 2, 3, 4, 5)]
    stock = _snapshots("S1", (1, 3, 4, 5)) + _snapshots("S2", (1, 2, 3, 4, 5)) + _snapshots("S1", (2,), days=0)
    g = _input(("S1", "S2"), sales, stock, stocks={"S2": (1, 1, 1, 1, 1)})
    t = forecast.horizon_demand(g, _learnt())
    assert len(t) == 10 and list(t.columns) == forecast.COLUMNS
    # S1: Σ sales 16; Σ days in stock × share = 28 × (1+2+1+1)/7 = 20 → r = 0.8
    r = 16 / (28 * 5 / 7)
    broken = _cell(t, "S1", 2)
    assert broken.mu_full == pytest.approx(r * 2 / 7 * PHASE1_DAYS) and broken.mu_full > 0
    assert broken.mu_markdown == pytest.approx(r * 2 / 7 * PHASE2_DAYS)      # eps 0: price multiplier 1
    assert _cell(t, "S1", 1).mu_full == pytest.approx(r * 1 / 7 * PHASE1_DAYS)
    # the broken cell carries the same option rate too: the sizes' total = r × (1 − 0 lost) × days
    assert t[t.store_id == "S1"].mu_full.sum() == pytest.approx(r * PHASE1_DAYS)


def test_in_stock_days_window_boundary():
    """The snapshot `decision − 28` (its previous 7 days fall before the window) does not enter the
    denominator; the `decision` snapshot does."""
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    stock = _snapshots("S1", range(1, 6)) + [("S1", i, 28, 7) for i in range(1, 6)]
    g = _input(("S1",), sales, stock)
    t = forecast.horizon_demand(g, _learnt())
    assert t.mu_full.sum() == pytest.approx(20 / 28 * PHASE1_DAYS)          # r = 20 / 28 (were it 35, 20 / 35)


def test_censoring_correction_raises_the_rate():
    """The same sales with half the days in stock give twice the rate."""
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    full = forecast.horizon_demand(_input(("S1",), sales, _snapshots("S1", range(1, 6))), _learnt())
    half = forecast.horizon_demand(
        _input(("S1",), sales, _snapshots("S1", range(1, 6), days=3.5)), _learnt())
    assert half.mu_full.sum() == pytest.approx(2 * full.mu_full.sum())


def test_thin_evidence_falls_back_to_the_chain_rate():
    """S3's denominator evidence < 7 (one size, one snapshot): the chain rate × (the store's share of the
    season's sales ÷ the share of the denominator-weighted average store)."""
    sales = [("S1", i, 5, 4) for i in range(1, 6)] + [("S2", i, 5, 2) for i in range(1, 6)] + [("S3", 1, 5, 1)] \
        + [("S1", 1, 40, 6)]                                              # S1's season share counts outside the window too
    stock = _snapshots("S1", range(1, 6)) + _snapshots("S2", range(1, 6)) + [("S3", 1, 7, 7)]
    t = forecast.horizon_demand(_input(("S1", "S2", "S3"), sales, stock), _learnt())
    # S3: denominator 7 × 1/7 = 1 < 7. Chain: Σ sales (20 + 10 + 1) ÷ Σ denominator (28 + 28 + 1); season shares
    # 26, 10, 1 (÷ 37); the denominator-weighted average share (28 × 26 + 28 × 10 + 1 × 1) ÷ 37 ÷ 57
    r_chain = 31 / 57
    mean_share = (28 * 26 + 28 * 10 + 1 * 1) / 37 / 57
    r_s3 = r_chain * (1 / 37) / mean_share
    assert t[t.store_id == "S3"].mu_full.sum() == pytest.approx(r_s3 * PHASE1_DAYS)
    # S1 on its own evidence: not 26 sales but 20 in the window (the sale 40 days before is outside the window)
    assert t[t.store_id == "S1"].mu_full.sum() == pytest.approx(20 / 28 * PHASE1_DAYS)


def test_no_season_sales_share_equal():
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    stock = _snapshots("S1", range(1, 6)) + [("S2", 1, 7, 7)]
    t = forecast.horizon_demand(_input(("S1", "S2"), sales, stock), _learnt())
    # S2 has no season sales: share 0 → demand 0 (a store that has not sold in the season)
    assert t[t.store_id == "S2"].mu_full.sum() == 0.0
    sales0 = []
    t0 = forecast.horizon_demand(_input(("S1", "S2"), sales0, stock), _learnt())
    assert (t0.mu_full == 0).all()                   # no sales at all: chain rate 0


# ---------------------------------------------------------------- day multipliers and price


def test_markdown_price_thirty_percent():
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    g = _input(("S1",), sales, _snapshots("S1", range(1, 6)))
    lt = _learnt(eps=1.5, transaction=0.02, returns=0.05)
    t = forecast.horizon_demand(g, lt)
    assert t.price_markdown.to_numpy() == pytest.approx(np.full(5, 100.0 * 0.70 * 0.95))
    assert t.price_full.to_numpy() == pytest.approx(np.full(5, 100.0 * 0.98 * 0.95))
    # eps 1.5: the markdown phase's demand scales by (1 − 0.30)^(−1.5); days 53 ÷ 21
    ratio = (t.mu_markdown / t.mu_full).to_numpy()
    assert ratio == pytest.approx(np.full(5, PHASE2_DAYS / PHASE1_DAYS * 0.7 ** -1.5))


def test_day_multipliers_day_by_day():
    """Weekday, life cycle, holiday, Black Friday (Friday, the days after, price) and markdown start, calendar
    day by calendar day."""
    wd = {("store", w): v for w, v in enumerate((0.9, 0.9, 0.9, 1.0, 1.2, 1.6, 1.4))}
    special = {"markdown_start_week": 1.3, "holiday": 0.7, "black_friday": 1.8, "black_friday_after": 1.1}
    life = pd.DataFrame({"season_type": "AW", "level": "subcategory", "group": "T-shirt", "wave": 1,
                         "week": np.arange(30), "multiplier": np.linspace(1.0, 0.4, 30), "source": "subcategory"})
    lt = _learnt(eps=1.0, weekday=wd, special_day=special, life_cycle=life)
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    # BF starts on a Friday (2024-11-29), in the window; holidays: the BF Friday and 2025-01-01 (in the
    # horizon, the last day of phase 1)
    g = _input(("S1",), sales, _snapshots("S1", range(1, 6)), holidays=("2024-11-29", "2025-01-01"),
               bf=(("2024-11-29", "2024-12-02", 0.3),))
    t = forecast.horizon_demand(g, lt)

    launch = pd.Timestamp("2024-08-19")
    curve = np.linspace(1.0, 0.4, 30)
    bf_days = pd.date_range("2024-11-29", "2024-12-02")

    def f(day: pd.Timestamp, markdown: bool = False) -> float:
        kind = (special["black_friday"] if day.weekday() == 4 else special["black_friday_after"]) if day in bf_days \
            else special["holiday"] if day == pd.Timestamp("2025-01-01") \
            else special["markdown_start_week"] if pd.Timestamp("2025-01-02") <= day < pd.Timestamp("2025-01-09") \
            else 1.0
        rate = max(0.3 if day in bf_days else 0.0, 0.30 if markdown else 0.0)
        return wd[("store", day.weekday())] * curve[min((day - launch).days // 7, 29)] * kind / (1 - rate)

    window = np.mean([f(pd.Timestamp(DECISION) - timedelta(days=k)) for k in range(1, 29)])
    s1 = sum(f(d) for d in pd.date_range("2024-12-12", "2025-01-01"))
    s2 = sum(f(d, True) for d in pd.date_range("2025-01-02", "2025-02-23"))
    r = 20 / 28
    assert t.mu_full.sum() == pytest.approx(r / window * s1)
    assert t.mu_markdown.sum() == pytest.approx(r / window * s2)


def test_black_friday_week_does_not_inflate_the_base():
    """The same sales give a lower base rate if Black Friday is in the window (when the calendar is known); without
    BF there is no difference."""
    lt = _learnt(eps=1.5, special_day={"black_friday": 1.8, "black_friday_after": 1.1})
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    stock = _snapshots("S1", range(1, 6))
    bf = (("2024-11-29", "2024-12-02", 0.3),)
    with_bf = forecast.horizon_demand(_input(("S1",), sales, stock, bf=bf), lt).mu_full.sum()
    without_bf = forecast.horizon_demand(_input(("S1",), sales, stock), lt).mu_full.sum()
    assert with_bf < without_bf
    # mean character: 24 days 1.0; the BF Friday 1.8 × 0.7^-1.5; the 3 days after 1.1 × 0.7^-1.5
    bf_f = 0.7 ** -1.5
    expected = (1.0 * 24 + 1.8 * bf_f + 3 * 1.1 * bf_f) / 28
    assert with_bf / without_bf == pytest.approx(1 / expected)


def _promotion(type_, start, end, category="", line="", region="", rate=0.0):
    return (type_, str(start), str(end), category, line, region, rate)


def test_promotion_does_not_inflate_the_base():
    """R33: a promotion in the window, if its scope (region, category, line) covers the pair, does not lift the
    pair's base above the counterfactual without the promotion; a promotion out of scope (another region,
    another category, the Basic/NOS line) is not cleaned out of that pair. S1 (region Y) sells twice as much on
    promotion days ((1 − 0.5)^(−1) = 2), S2 (region Z) always one each."""
    lt = _learnt(eps=1.0)
    days, promoted = range(1, 29), range(11, 21)                         # 10 promotion days: decision − 20 .. decision − 11
    sales = [("S1", i, d, 2 if d in promoted else 1) for i in range(1, 6) for d in days] \
        + [("S2", i, d, 1) for i in range(1, 6) for d in days]
    stock = _snapshots("S1", range(1, 6)) + _snapshots("S2", range(1, 6))
    start, end = DECISION - timedelta(days=20), DECISION - timedelta(days=11)

    def total(*promotions) -> pd.Series:
        g = _input(("S1", "S2"), sales, stock, promotions=promotions, regions={"S2": "Z"})
        return forecast.horizon_demand(g, lt).groupby("store_id").mu_full.sum()

    counterfactual = 5 * PHASE1_DAYS                                     # 1 unit a day × 5 sizes
    t = total(_promotion("category", start, end, "Tops,Outerwear", "Collection", "X,Y", 0.5))
    assert t["S1"] == pytest.approx(counterfactual) and t["S2"] == pytest.approx(counterfactual)
    t = total(_promotion("second_item", start, end, rate=0.5))           # no scope: cleans S2 too
    assert t["S1"] == pytest.approx(counterfactual) and t["S2"] == pytest.approx(counterfactual / (38 / 28))
    inflated = counterfactual * 38 / 28                                  # not cleaned: 18 × 1 + 10 × 2 units / 28 days
    for outside in (_promotion("category", start, end, "", "", "Z", 0.5),
                    _promotion("category", start, end, "Bottoms", "", "", 0.5),
                    _promotion("category", start, end, "", "Basic,NOS", "", 0.5)):
        assert total(outside)["S1"] == pytest.approx(inflated), outside
    assert total()["S1"] == pytest.approx(inflated)


def test_promotions_applied_in_the_horizon():
    """R33: the promotion calendar applies in the horizon. In phase 1 the day's rate is the promotion's (that day
    sells at the promotion price, no transaction discount); in phase 2 max(30%, promotion) (the engine's
    `oran_talep = max(md, promotion)`); prices weighted by the phase's daily demand. A promotion out of scope
    (another region) and, in phase 2, a promotion below 30% have no effect."""
    eps, transaction, returns = 1.5, 0.02, 0.05
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    promotions = (_promotion("category", "2024-12-15", "2024-12-18", "Tops", "Collection", "Y", 0.4),
                  _promotion("category", "2024-12-15", "2024-12-18", "", "", "Z", 0.6),
                  _promotion("second_item", "2025-01-10", "2025-01-14", rate=0.25),
                  _promotion("category", "2025-02-01", "2025-02-05", "Tops", "", "", 0.5))
    g = _input(("S1",), sales, _snapshots("S1", range(1, 6)), promotions=promotions)
    t = forecast.horizon_demand(g, _learnt(eps=eps, transaction=transaction, returns=returns))
    r = 20 / 28
    k1, k2, k3 = 0.6 ** -eps, 0.7 ** -eps, 0.5 ** -eps                   # 40%, 30% (markdown), 50%
    s1, s2 = 17 + 4 * k1, 48 * k2 + 5 * k3
    assert t.mu_full.sum() == pytest.approx(r * s1) and t.mu_markdown.sum() == pytest.approx(r * s2)
    price_full = 100.0 * (17 * (1 - transaction) + 4 * k1 * 0.6) / s1 * (1 - returns)
    price_markdown = 100.0 * (48 * k2 * 0.7 + 5 * k3 * 0.5) / s2 * (1 - returns)
    assert t.price_full.to_numpy() == pytest.approx(np.full(5, price_full))
    assert t.price_markdown.to_numpy() == pytest.approx(np.full(5, price_markdown))
    assert (t.price_markdown < t.price_full).all()


def test_promotion_rates_scope_rule():
    """An empty scope is every pair; a comma-separated list is membership; a region scope leaves Online out;
    equal day boundaries are included; overlapping promotions take the highest rate."""
    k = pd.DataFrame([("A", "category", "2025-01-02", "2025-01-03", "Tops", "Collection", "Y,Z", 0.3),
                      ("B", "second_item", "2025-01-03", "2025-01-04", "", "", "", 0.25),
                      ("C", "category", "2025-01-01", "2025-01-05", "", "Basic,NOS", "", 0.4)],
                     columns=PROMOTION_COLUMNS)
    k["start_date"], k["end_date"] = pd.to_datetime(k["start_date"]), pd.to_datetime(k["end_date"])
    days = np.arange(np.datetime64("2025-01-01"), np.datetime64("2025-01-06"))
    rate = forecast.promotion_rates(k, region=["Y", "Y", "W", "Y"], type=["Mall", "Online", "High Street", "High Street"],
                                    category=["Tops", "Tops", "Tops", "Bottoms"],
                                    line=["Collection", "Collection", "Collection", "NOS"], days=days)
    np.testing.assert_array_equal(rate, [[0, 0.3, 0.3, 0.25, 0],          # A and B (equal day boundaries included)
                                         [0, 0, 0.25, 0.25, 0],           # Online: no regional A
                                         [0, 0, 0.25, 0.25, 0],           # region W: no A
                                         [0.4, 0.4, 0.4, 0.4, 0.4]])      # NOS: C (the highest)


def test_calendar_not_covering_raises():
    g = _input(("S1",), [], [])
    short = source.DecisionInput(**{**g.__dict__, "calendar": g.calendar[g.calendar.date < "2025-01-15"]})
    with pytest.raises(ValueError, match="calendar"):
        forecast.horizon_demand(short, _learnt())


def test_only_eligible_options_and_stores():
    """An eligible store and an option with an eligible candidate; a store that is not eligible does not appear."""
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    stock = _snapshots("S1", range(1, 6))
    g = _input(("S1", "S2"), sales, stock, {"S1": (1,) * 5}, eligible={"S2": False})
    t = forecast.horizon_demand(g, _learnt())
    assert t.empty                                    # S1 a full set, S2 broken but the store not eligible: no candidate
    g = _input(("S1", "S2", "S3"), sales, stock, {"S1": (1,) * 5, "S3": (1,) * 5}, eligible={"S2": False})
    assert eligibility.candidates(g).eligible.sum() == 0
    g = _input(("S1", "S2", "S3"), sales, stock)
    t = forecast.horizon_demand(g, _learnt())
    assert set(t.store_id) == {"S1", "S2", "S3"} and len(t) == 15
    g = _input(("S1", "S2"), sales, stock, eligible={"S2": False})  # candidate S1; the ineligible S2's cells do not appear
    assert set(forecast.horizon_demand(g, _learnt()).store_id) == {"S1"}


def test_store_without_option_stock_is_not_a_cell():
    """A store with no stock of the option on the decision day (it can be neither receiver nor donor) does not
    appear; its evidence still enters the rate."""
    sales = [("S1", i, 5, 4) for i in range(1, 6)] + [("S4", i, 5, 4) for i in range(1, 6)] \
        + [("S2", 1, 40, 3)]                                             # S2: season sales, no evidence in the window
    stock = _snapshots("S1", range(1, 6)) + _snapshots("S4", range(1, 6))
    g = _input(("S1", "S2", "S4"), sales, stock, {"S2": (1,) * 5, "S4": (0,) * 5})
    t = forecast.horizon_demand(g, _learnt())
    assert set(t.store_id) == {"S1", "S2"} and len(t) == 10
    assert _cell(t, "S2", 1).mu_full > 0                                 # the stocked store gets demand at the fallback rate


def test_empty_output_schema():
    g = _input(("S1",), [], [], {"S1": (1,) * 5})                 # a full set: no broken pair
    t = forecast.horizon_demand(g, _learnt())
    assert t.empty and t.dtypes.astype(str).tolist() == ["object", "object"] + ["float64"] * 4
    assert t.empty and list(t.columns) == forecast.COLUMNS


def test_learning_that_saw_past_the_decision_rejected():
    g = _input(("S1", "S2"), [], [], {"S2": (1,) * 5})
    with pytest.raises(ValueError, match="seen past the decision day"):
        forecast.horizon_demand(g, _learnt(end=date(2024, 12, 10)))
    with pytest.raises(ValueError, match="season"):
        forecast.horizon_demand(g, _learnt(season="SS25"))


def test_other_season_not_learnt(con):
    with pytest.raises(ValueError, match="AW25"):
        forecast.learnt(con, "AW25")


def test_store_specific_size_share_before_the_chain():
    """A store-specific size-share row replaces the chain's; normalised to 1 within store × option."""
    ss = pd.DataFrame([("*", "O1", f"O1-{i + 1}", p / 7) for i, p in enumerate(SHARE)]
                      + [("S1", "O1", f"O1-{i + 1}", p) for i, p in enumerate((6, 0, 2, 1, 1))],
                      columns=["store_id", "option_id", "product_id", "share"])
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    g = _input(("S1", "S2"), sales, _snapshots("S1", range(1, 6)), {"S2": (1,) * 5})
    t = forecast.horizon_demand(g, _learnt(size_share=ss))
    total = t[t.store_id == "S1"].mu_full.sum()
    assert _cell(t, "S1", 1).mu_full == pytest.approx(total * 0.6)        # 6 / 10
    assert _cell(t, "S1", 2).mu_full == 0.0                               # the store's share is 0


# ---------------------------------------------------------------- the decision-moment lock (DuckDB)


def _candidate_connect(corrupt: bool = False):
    """The toy world + the S1 pair whose broken second size cannot be filled (DC stock and open orders 0),
    sales before the decision for S1 and S2. `corrupt`: the sales on and after the decision day, the stock and
    DC rows after the decision are corrupted with exaggerated values (the decision day's Monday snapshot is an
    input known at the decision moment, it is not corrupted)."""
    c = toy_connect(toy_tables())
    c.execute("update dc_stock set units = 0")
    c.execute("delete from purchase_order where option_id = 'AW24-a'")
    for m in ("S1", "S2"):
        for i in range(1, 6):
            for day in ("2024-11-14", "2024-11-26", "2024-12-04"):
                c.execute("insert into sales values (?, ?, ?, 2, 1000.0, 0.0, NULL)", [day, m, f"AW24-a-{i}"])
    if corrupt:
        c.execute("update sales set units = 999, revenue = 99900.0 where date >= ?", [DECISION])
        c.execute("insert into sales select date + interval 3 day, 'S2', 'AW24-a-2', units, revenue, 0.0, NULL "
                  "from sales where date = ?", [DECISION])
        c.execute("insert into stock select date + interval 14 day, store_id, product_id, 50, 0 "
                  "from stock where date > ?", [DECISION])
        c.execute("update stock set units = 50, in_stock_days = 0 where date > ?", [DECISION])
        c.execute("update dc_stock set units = 999 where date > ?", [DECISION])
    return c


def _learnt_toy():
    ss = pd.DataFrame([("*", "AW24-a", f"AW24-a-{i + 1}", p / 7) for i, p in enumerate(SHARE)],
                      columns=["store_id", "option_id", "product_id", "share"])
    lt = _learnt(eps=1.2, transaction=0.01, returns=0.04, size_share=ss)
    return lt


def test_toy_world_cells_and_demand():
    c = _candidate_connect()
    g = source.decision_input(c, "AW24")
    t = forecast.horizon_demand(g, _learnt_toy())
    c.close()
    assert set(t.store_id) == {"S1", "S2"} and len(t) == 10             # S6 eligible but holds no stock of the option
    assert (t.mu_full >= 0).all() and t[t.store_id == "S1"].mu_full.sum() > 0


def test_decision_moment_lock():
    """Corrupting the `sales` rows on and after the decision day and the `stock` and `dc_stock` rows after the
    decision does not change the output."""
    lt = _learnt_toy()
    outputs, sales_counts = [], []
    for corrupt in (False, True):
        c = _candidate_connect(corrupt)
        sales_counts.append(c.execute("select count(*) from sales where date >= ?", [DECISION]).fetchone()[0])
        outputs.append(forecast.horizon_demand(source.decision_input(c, "AW24"), lt))
        c.close()
    assert not outputs[0].empty and outputs[0].mu_full.sum() > 0        # the lock is meaningful: the output is not zero
    assert sales_counts[1] > sales_counts[0]                             # the corruption really added rows
    pd.testing.assert_frame_equal(outputs[0], outputs[1])


def test_decision_moment_lock_the_module_cuts_too():
    """Rows that get past `source`'s cut (a hand-built input) are held by the module's own window filter too."""
    sales = [("S1", i, 5, 4) for i in range(1, 6)]
    stock = _snapshots("S1", range(1, 6))
    g = _input(("S1",), sales, stock)
    clean = forecast.horizon_demand(g, _learnt())
    leaked = [("S1", i, -2, 500) for i in range(1, 6)]            # 2 days AFTER the decision (negative day offset)
    leaked_snapshot = [("S1", i, -7, 7) for i in range(1, 6)]
    g2 = _input(("S1",), sales + leaked, stock + leaked_snapshot)
    pd.testing.assert_frame_equal(clean, forecast.horizon_demand(g2, _learnt()))


# ---------------------------------------------------------------- AST lock


def test_decision_module_import_and_name_lock():
    tree = ast.parse(Path(forecast.__file__).read_text(encoding="utf-8"))
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            imported.add(n.module or "")
            imported |= {f"{n.module}.{a.name}" for a in n.names}
    forbidden = ("perakende_veri", "initial_allocation", "broken_sizes.referee", "broken_sizes.simulation",
                 "broken_sizes.metrics", "broken_sizes.game")
    assert not [a for a in imported if any(a == y or a.startswith(y + ".") for y in forbidden)]
    assert "markdown_calendar.learning" in imported               # Ruling R8: the multipliers come from here
    # the hidden truth's names appear neither as a name nor an attribute nor a text: the generator's own
    # (`lam`, `esneklik*`, `gercek*`, `gizli_*`, behind the engine's `native` door) and the English engine's
    # (`elasticity*`, `truth*`, `hidden_*`)
    pattern = ("lam", "esneklik", "gercek", "gizli_", "native", "elasticity", "truth", "hidden_")
    for d in ast.walk(tree):
        if isinstance(d, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(d):
            d.body = d.body[1:]
    names = [d.id for d in ast.walk(tree) if isinstance(d, ast.Name)] \
        + [d.attr for d in ast.walk(tree) if isinstance(d, ast.Attribute)] \
        + [d.value for d in ast.walk(tree) if isinstance(d, ast.Constant) and isinstance(d.value, str)]
    assert not [a for a in names if any(a == k or a.startswith(k) for k in pattern)]


# ---------------------------------------------------------------- real data (SLOW)


@pytest.fixture(scope="module")
def small_world():
    from initial_allocation import engine
    return engine.world("small")


# The generator's names of the promotion, store and option columns its `kampanya_orani` reads
# (glossary/columns.tsv); the values stay English: the rule only compares them
_TR_COLUMNS = {"promotion_id": "kampanya_id", "type": "tip", "start_date": "baslangic", "end_date": "bitis",
               "scope_category": "kapsam_ust_kategori", "scope_line": "kapsam_line", "scope_region": "kapsam_bolge",
               "discount_rate": "oran", "store_id": "magaza_id", "region": "bolge", "category": "ust_kategori"}


@pytest.mark.data
@pytest.mark.parametrize("season", constants.TEST_SEASONS)
def test_promotion_mapping_equals_v4(small_world, season):
    """R33: in the SMALL world the decision's (store, option, day) promotion rate (`forecast.promotion_rates`,
    from the published `promotion` table; `tables` publishes it as a copy of `world.promotions`) is the
    engine's: every store (Online included) × every option (every line) × [decision − 28, decision + 85) (the
    base window and the horizon). (1) the world's own calendar `kampanya_takvimi(d)`; (2) with promotions added
    for scope variety, the engine's `kampanya_orani` function."""
    from perakende_veri.v4.kampanya import kampanya_orani
    from perakende_veri.v4.takvim import gun_indisi as day_index
    w = small_world
    decision = constants.DECISION[season]
    days = np.arange(np.datetime64(decision - timedelta(days=28), "D"), np.datetime64(decision + timedelta(days=85), "D"))
    day_no = [day_index(pd.Timestamp(d).date()) for d in days]
    M, O = len(w.stores), len(w.options)
    mm, oo = (a.ravel() for a in np.meshgrid(np.arange(M), np.arange(O), indexing="ij"))
    pair = dict(region=w.stores["region"].astype(str).to_numpy()[mm], type=w.stores["type"].astype(str).to_numpy()[mm],
                category=w.options["category"].astype(str).to_numpy()[oo],
                line=w.options["line"].astype(str).to_numpy()[oo])

    ours = forecast.promotion_rates(w.promotions, days=days, **pair)
    engine_s = np.stack([w.native.kampanya_takvimi(d)[mm, oo] for d in day_no], axis=1)
    np.testing.assert_array_equal(ours, engine_s)
    assert (engine_s > 0).any()

    # the regions in the Turkish edition's order (`sorted` of the Turkish names): the same regions are picked
    regions = ordering.sort_values(w.stores.loc[w.stores.type != "Online", "region"].astype(str).unique(), "region")
    start = pd.Timestamp(decision)
    extra = pd.DataFrame({
        "promotion_id": ["E1", "E2", "E3"], "type": ["category", "category", "second_item"],
        "start_date": [start - pd.Timedelta(days=20), start + pd.Timedelta(days=5), start + pd.Timedelta(days=40)],
        "end_date": [start - pd.Timedelta(days=10), start + pd.Timedelta(days=12), start + pd.Timedelta(days=49)],
        "scope_category": ["Tops,Bottoms", "Outerwear", ""], "scope_line": ["Collection", "Basic,NOS", ""],
        "scope_region": [",".join(regions[:2]), regions[-1], ""], "discount_rate": [0.4, 0.3, 0.25]})
    k = pd.concat([w.promotions, extra], ignore_index=True)
    ours = forecast.promotion_rates(k, days=days, **pair)
    k_tr = k.rename(columns=_TR_COLUMNS)
    stores_tr, options_tr = w.stores.rename(columns=_TR_COLUMNS), w.options.rename(columns=_TR_COLUMNS)
    engine_s = np.stack([kampanya_orani(k_tr, d, stores_tr, options_tr)[mm, oo] for d in day_no], axis=1)
    np.testing.assert_array_equal(ours, engine_s)
    assert len(np.unique(engine_s)) >= 4 and (engine_s.min(axis=0) < engine_s.max(axis=0)).any()   # the pairs differ


@pytest.fixture(scope="module", params=constants.TEST_SEASONS)
def demand(request, data_con):
    """(input, learnt, horizon demand) for every test season; cache `output/learning` (outside git).
    First run: AW24 ~5 min, SS25 ~8 min; with the cache ~20 s."""
    g = source.decision_input(data_con, request.param)
    lt = forecast.learnt(data_con, request.param, cache=OUTPUT / "learning")
    return g, lt, forecast.horizon_demand(g, lt)


# `markdown_calendar.learning` (a read-only sibling case) gives the pandas 2.3 + numpy 2.5 "generic unit"
# warning; silenced only in these two learning tests, with a filter specific to that warning
WARNING = pytest.mark.filterwarnings("ignore:.*generic.*unit:DeprecationWarning")


@pytest.mark.data
@WARNING
def test_horizon_schema_and_signs(demand):
    g, lt, t = demand
    assert list(t.columns) == forecast.COLUMNS and len(t) > 0
    assert np.isfinite(t[["mu_full", "mu_markdown", "price_full", "price_markdown"]].to_numpy()).all()
    assert (t.mu_full >= 0).all() and (t.mu_markdown >= 0).all() and (t.price_markdown < t.price_full).all()
    assert lt.end == g.decision
    h = g.cells.merge(t[["store_id", "product_id", "mu_full"]], on=["store_id", "product_id"])
    assert len(h) == len(t)
    # R10: every (store, option) pair has option stock; broken-size cells carry positive demand
    assert (h.groupby(["store_id", "option_id"]).stock.transform("sum") > 0).all()
    assert len(h[(h.stock == 0) & (h.mu_full > 0)]) > 0


@pytest.mark.data
@WARNING
def test_horizon_total_reasonable(data_con, demand):
    """R9: over the stocked cells Σ min(mu_full, stock) ÷ the published gross physical sales [decision + 3,
    markdown) ∈ [0.75, 1.35] (R13: not an accuracy measurement but a sanity check; accuracy is measured later
    with the oracle). (Sales are constrained by stock; demand is not, so mu is clipped by stock to compare.)"""
    g, _, t = demand
    h = g.cells.merge(t[["store_id", "product_id", "mu_full"]], on=["store_id", "product_id"])
    h = h[h.stock > 0]
    data_con.register("_cells", h[["store_id", "product_id"]])
    actual = data_con.execute("""
        select coalesce(sum(units), 0) from (select distinct * from sales) s
        join _cells h using (store_id, product_id)
        where s.units > 0 and s.date >= ? and s.date < ?""",
                              [pd.Timestamp(g.decision) + timedelta(days=constants.ARRIVAL_DAYS),
                               pd.Timestamp(g.markdown)]).fetchone()[0]
    data_con.unregister("_cells")
    ratio = np.minimum(h.mu_full, h.stock).sum() / actual
    print(f"\n{g.season}: Σ min(mu_full, stock) = {np.minimum(h.mu_full, h.stock).sum():.1f}, "
          f"sales = {actual}, ratio = {ratio:.3f}; Σ mu_full = {h.mu_full.sum():.1f}")
    assert 0.75 <= ratio <= 1.35, f"{g.season}: ratio = {ratio:.3f}"
