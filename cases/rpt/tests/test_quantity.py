import ast
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_daily
from retail_analytics.multipliers import Multipliers

import repeat_order
from repeat_order import curve, quantity, source

NEUTRAL = Multipliers()


def _flat(n=10):
    return curve.Curve(shares={(1,): np.full(n, 1.0 / n)}, group=("wave",), method="x", target="x", seasons=())


def test_constants_equal_v4():
    """The decision modules cannot import the generator; Lumoda's constants are local
    copies here."""
    from perakende_veri.v4 import plan, sabitler

    assert quantity.STEP == sabitler.YUVARLAMA_ADET
    assert quantity.RETURN_RATE == sabitler.IADE_ORANI_MAGAZA
    assert quantity.RPT_QUANTITY_SHARE == sabitler.RPT_MIKTAR_ORANI
    assert quantity.RPT_STR_THRESHOLD == sabitler.RPT_STR_ESIGI
    assert (quantity.RPT_FIRST_WEEK, quantity.RPT_LAST_WEEK) == (sabitler.RPT_ILK_HAFTA, sabitler.RPT_SON_HAFTA)
    q = np.array([0, 1, 149.5, 150, 299, 300, 301, 1039.99, 1040, 1041, 2500.2])
    for moq in (100, 300, 500):
        assert [quantity.round_to_moq(x, moq) for x in q] == plan.moq_yuvarla(q, np.full(len(q), moq)).tolist()


def test_banu_and_frr():
    assert quantity.banu(2080, 300) == 1040
    assert quantity.banu(400, 300) == 300
    # (1 − 0.06) · 1000 / 0.25 − 2000 = 1760
    assert quantity.frr(1000, 0.25, 2000, 300) == 1760
    assert quantity.frr(1000, 0.5, 2000, 300) == 0         # the estimate is below the initial buy
    assert quantity.frr(560, 0.25, 2000, 300) == 0          # 105 < MOQ/2
    assert quantity.frr(600, 0.25, 2000, 300) == 300        # 256 ≥ MOQ/2 → at least the MOQ


def test_newsvendor_without_uncertainty_buys_the_shortfall():
    # Flat curve (10 weeks), D=200 at h=2 ⇒ season 1000; L=2 ⇒ arrival at h=4.
    # Demand before arrival 200, 100 on hand ⇒ 0 stock at arrival; full-price demand
    # after arrival 600. No markdown period (exit curve = markdown curve).
    e = _flat()
    nv = quantity.newsvendor(200, 2, 2, 10, e, e, 1, ip=100, p=100, c=40, p_md=30, mu=0.0, sigma=1e-6, moq=300)
    assert nv["q"] == 600
    assert nv["expected_fp"] == pytest.approx(600, abs=1)
    assert nv["expected_profit"] == pytest.approx(600 * 60, rel=1e-3)


def test_newsvendor_moq_gate():
    e = _flat()
    # Shortfall only 100 units, MOQ 300: cannot sell MOQ/2 at full price ⇒ no order
    nv = quantity.newsvendor(200, 2, 2, 10, e, e, 1, ip=700, p=100, c=40, p_md=30, mu=0.0, sigma=1e-6, moq=300)
    assert nv["q_free"] == 100
    assert nv["q"] == 0
    # Shortfall 200: the MOQ's expected profit 200·100 − 300·40 = 8,000 > 0 and 200 ≥ 150 ⇒ MOQ
    nv = quantity.newsvendor(200, 2, 2, 10, e, e, 1, ip=600, p=100, c=40, p_md=30, mu=0.0, sigma=1e-6, moq=300)
    assert nv["q"] == 300


def test_newsvendor_under_uncertainty_follows_the_critical_ratio():
    e = _flat()
    cheap = quantity.newsvendor(200, 2, 2, 10, e, e, 1, ip=100, p=100, c=10, p_md=0, mu=0, sigma=0.4, moq=10)
    dear = quantity.newsvendor(200, 2, 2, 10, e, e, 1, ip=100, p=100, c=90, p_md=0, mu=0, sigma=0.4, moq=10)
    assert cheap["q"] > 600 > dear["q"]


def test_profit_curve_by_hand():
    Q = np.array([0, 10, 20])
    fp, md, profit = quantity.profit_curve(Q, np.array([5.0]), np.array([12.0]), np.array([4.0]),
                                           ip=5, p=10, p_md=5, c=4)
    # C0 = 0 ⇒ full-price need 12, markdown 4
    assert fp.tolist() == [0, 10, 12]
    assert md.tolist() == [0, 0, 4]
    assert profit.tolist() == [0, 100 - 40, 120 + 20 - 80]


# ------------------------------------------------------------ markdown expectation


def _price_connection(game_rate=0.4):
    """SS24 (past: 2 options in wave 1, 1 option in wave 2 — its weeks run past the game
    start) and AW24 (game) options; a weekly `price`. SS24 wave 1's markdown starts in
    week 3 (launch + 21), wave 2's in week 8 (launch + 56)."""
    con = duckdb.connect()
    season = pd.DataFrame({"season_code": ["SS24", "SS24", "AW24"], "wave": [1, 2, 1],
                           "launch_date": pd.to_datetime(["2024-02-12", "2024-06-03", "2024-08-19"]),
                           "markdown_start": pd.to_datetime(["2024-03-04", "2024-07-29", "2024-09-09"]),
                           "exit_date": pd.to_datetime(["2024-03-18", "2024-09-02", "2024-09-23"])})
    product = pd.DataFrame({"product_id": ["A-S", "A-M", "B-S", "C-S", "G-S"],
                            "option_id": ["A", "A", "B", "C", "G"],
                            "season_code": ["SS24", "SS24", "SS24", "SS24", "AW24"], "wave": [1, 1, 1, 2, 1],
                            "line": "Collection",
                            "launch_date": pd.to_datetime(["2024-02-12"] * 3 + ["2024-06-03", "2024-08-19"]),
                            "exit_date": pd.to_datetime(["2024-03-18"] * 3 + ["2024-09-02", "2024-09-23"])})
    rows = []
    # C: weeks 8–10 at 30% (week 10 is 2024-08-12 and ends on the game's first launch
    # morning 2024-08-19: read); weeks 11 and 12 end after the game starts: must not be
    # read (90%)
    for oid, lan, rates in (("A", "2024-02-12", (0, 0, 0, 0.3, 0.5)),
                            ("B", "2024-02-12", (0, 0, 0.2, 0.3, 0.3)),
                            ("C", "2024-06-03", (0,) * 8 + (0.3, 0.3, 0.3, 0.9, 0.9)),
                            ("G", "2024-08-19", (0, 0, 0, game_rate, game_rate))):
        for w, r in enumerate(rates):
            for lane in ("mainline", "online"):
                rows.append((pd.Timestamp(lan) + pd.Timedelta(days=7 * w), oid, lane,
                             r if lane == "mainline" else 0.9))
    price = pd.DataFrame(rows, columns=["week_start", "option_id", "price_lane", "markdown_rate"])
    for name, df in (("season", season), ("product", product), ("price", price)):
        con.register(name, df)
    return con


def test_markdown_expectation_from_the_past():
    """The mean of the past seasons (wave, week relative to the markdown start); the same
    even if the game season's prices change; a week ending after the game start is not
    read."""
    a = quantity.markdown_expectation(_price_connection(0.4), "AW24")
    b = quantity.markdown_expectation(_price_connection(0.7), "AW24")
    assert a == b
    expected = {(1, -3): 0.0, (1, -2): 0.0, (1, -1): 0.1, (1, 0): 0.3, (1, 1): 0.4,
                **{(2, w): 0.0 for w in range(-8, 0)}, (2, 0): 0.3, (2, 1): 0.3, (2, 2): 0.3}
    assert a == pytest.approx(expected)
    assert (2, 3) not in a and (2, 4) not in a        # week_start + 7 > t0


def test_markdown_prices_weighted_by_the_curve():
    opt = pd.DataFrame({"option_id": ["G"], "wave": [1], "list_price": [100.0],
                        "launch_date": [pd.Timestamp("2024-08-19")],
                        "markdown_start": [pd.Timestamp("2024-09-02")],
                        "exit_date": [pd.Timestamp("2024-09-16")]})
    # keyed relative to the markdown start: the markdown weeks 2 and 3 after launch =
    # relative 0 and 1
    expectation = {(1, -2): 0.0, (1, -1): 0.0, (1, 0): 0.2, (1, 1): 0.5}
    # the curve's shares (weeks 2 and 3 after launch) 0.3 and 0.1 ⇒ (0.3·0.2 + 0.1·0.5) / 0.4
    e = curve.Curve(shares={(1,): np.array([0.3, 0.3, 0.3, 0.1])}, group=("wave",), method="d",
                    target="exit", seasons=())
    p = quantity.markdown_prices(opt, expectation, e)
    assert p["G"] == pytest.approx(100 * (1 - (0.3 * 0.2 + 0.1 * 0.5) / 0.4))
    # without a curve: equal weights; a missing week takes the nearest week
    assert quantity.markdown_prices(opt, {(1, -2): 0.0, (1, 0): 0.3}, None)["G"] == pytest.approx(70.0)


# ------------------------------------------------------------ calibration

LAUNCH = {"SS24": pd.Timestamp("2024-02-12"), "AW24": pd.Timestamp("2024-08-19")}


@pytest.fixture(scope="module")
def past_and_game():
    """Three options in SS24 (past; 14 weeks, markdown in week 12), one option in AW24
    (game)."""
    g, opt, _ = synthetic_daily([("P1", "SS24", LAUNCH["SS24"], 14, 1), ("P2", "SS24", LAUNCH["SS24"], 14, 1),
                                 ("P3", "SS24", LAUNCH["SS24"], 14, 1), ("G1", "AW24", LAUNCH["AW24"], 8, 1)],
                                n_stores=30)
    return g, opt


def _calibrate(g, opt):
    return quantity.calibration(g, opt, "AW24", lambda t: NEUTRAL, weeks=(2, 3, 4))


def test_calibration_from_the_past(past_and_game):
    g, opt = past_and_game
    b = _calibrate(g, opt)
    assert b.seasons == ("SS24",)
    assert set(b.mu) == {2, 3, 4} and all(b.n[h] == 3 for h in b.mu)
    assert all(np.isfinite(b.mu[h]) and b.sigma[h] > 0 for h in b.mu)
    assert b.get(2.4) == (b.mu[2], b.sigma[2]) and b.get(9) == (b.mu[4], b.sigma[4])


def test_calibration_does_not_see_the_future(past_and_game):
    """Rows after the game's first launch morning (the game season included) do not
    change μ, σ."""
    g, opt = past_and_game
    a = _calibrate(g, opt)
    broken = g.copy()
    after = broken["date"] >= LAUNCH["AW24"]
    broken.loc[after, "gross_sales"] = broken.loc[after, "gross_sales"] * 7 + 2
    broken.loc[after, "day_state"] = "out_of_stock"
    b = _calibrate(broken, opt)
    assert a == b
    # the test is not vacuous: SS24's last week (before the game) changes the target
    before = g.copy()
    last = (before["date"] >= LAUNCH["SS24"] + pd.Timedelta(days=70)) & (before["date"] < LAUNCH["AW24"])
    before.loc[last, "gross_sales"] += 3
    assert _calibrate(before, opt).mu != a.mu


def test_calibration_does_not_read_the_true_loss(past_and_game):
    """μ, σ are the same even if the true-demand / referee columns are corrupted; the
    modules do not name the hidden truth."""
    g, opt = past_and_game
    a = _calibrate(g, opt)
    poison = g.assign(true_demand=g["true_demand"] * 9 + 1, lost_sales=999.0, unmet_demand=777,
                      demand=5.0, permanent_loss=3)
    assert _calibrate(poison, opt) == a
    assert _calibrate(g.drop(columns="true_demand"), opt) == a


HIDDEN_NAMES = ("referee", "unmet_demand", "permanent_loss", "substituted", "lost_sales",
                "true_demand", "hidden")


@pytest.mark.parametrize("module", ["quantity", "candidate"])
def test_hidden_truth_not_named_ast(module):
    """The module does not import the referee, the generator, the glossary package or
    the engine; it does not name the hidden truth's column / table names (as a string,
    a name or an attribute) in its code (docstrings excepted)."""
    path = Path(repeat_order.__file__).parent / f"{module}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = set()
    for d in ast.walk(tree):
        if isinstance(d, (ast.FunctionDef, ast.ClassDef, ast.Module)) and d.body:
            first = d.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docs.add(id(first.value))
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names = [a.name for a in d.names]
        elif isinstance(d, ast.ImportFrom):
            names = [d.module or ""] + [a.name for a in d.names]
        else:
            names = []
        assert not [a for a in names if "referee" in a or a.startswith("perakende_veri")
                    or a.startswith("retail_lab_data") or a == "engine"]
        text = None
        if isinstance(d, ast.Constant) and isinstance(d.value, str) and id(d) not in docs:
            text = d.value
        elif isinstance(d, ast.Attribute):
            text = d.attr
        elif isinstance(d, ast.Name):
            text = d.id
        if text is not None:
            assert not any(y in text for y in HIDDEN_NAMES), f"{module}: {text!r}"


# ------------------------------------------------------------ real data


@pytest.mark.data
def test_markdown_expectation_real_data():
    if not source.DATABASE.exists():
        pytest.skip("no v4 data")
    with source.connect() as con:
        b = quantity.markdown_expectation(con, "SS25")
    assert {d for d, _ in b} == {1, 2, 3}
    assert all(0.0 <= v <= 0.7 for v in b.values())
    # four weeks and more before the markdown start almost full price; in the markdown
    # weeks (relative 0–5) at least 29% in every wave (SS and AW in the same week)
    assert all(v < 0.05 for (d, w), v in b.items() if w <= -4)
    assert all(b[(d, w)] >= 0.29 for d in (1, 2, 3) for w in range(0, 6))
