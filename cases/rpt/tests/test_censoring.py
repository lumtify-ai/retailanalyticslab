import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_daily
from retail_analytics.multipliers import Multipliers

import repeat_order
from repeat_order import censoring, curve, prepare, source

NEUTRAL = Multipliers()   # every multiplier 1 (the synthetic data has no day profile)
LAUNCH = pd.Timestamp("2025-02-10")


def _curve(share=(0.25, 0.25, 0.25, 0.25)):
    return curve.Curve(shares={(1,): np.array(share)}, group=("wave",), method="adjusted",
                       target="markdown", seasons=("SS24",))


@pytest.fixture(scope="module")
def synthetic():
    g, opt, _ = synthetic_daily([("O1", "SS25", LAUNCH, 12, 1), ("O2", "SS25", LAUNCH, 12, 1)],
                                n_stores=24)
    return g, opt


def _pool(opt, t):
    return censoring.decision_pool(opt, "SS25", t)


# --------------------------------------------------------------- estimate


def test_decision_demand_fills_out_of_stock_days(synthetic):
    g, opt = synthetic
    t = LAUNCH + pd.Timedelta(days=42)
    r = censoring.decision_demand(g, t, NEUTRAL, _pool(opt, t))
    assert r["date"].max() < t and r["date"].min() >= LAUNCH
    in_stock = r["day_state"] == "in_stock"
    assert (r.loc[in_stock, "lost_sales"] == 0).all() and r.loc[in_stock, "estimated_demand"].isna().all()
    assert (r.loc[r["day_state"] == "out_of_stock", "lost_sales"] > 0).all()
    sold_out = r["day_state"] == "sold_out"
    assert sold_out.any() and (r.loc[sold_out, "lost_sales"] > 0).all()
    np.testing.assert_allclose(r["demand"], r["gross_sales"] + r["lost_sales"])
    # the adjustment closes most of the censoring gap (the gap left: sold-out days do
    # not enter the pool, and the Mondays that stay in stock are the low-demand ones —
    # Simple's known bias)
    true = g[(g["date"] < t)]["true_demand"].sum()
    gap = true - r["gross_sales"].sum()
    assert gap > 0.2 * true
    assert abs(r["demand"].sum() - true) < 0.25 * gap


def test_decision_layers_do_not_see_the_future(synthetic):
    """Rows on and after t (sales, state, stock, new rows) do not change the layers."""
    g, opt = synthetic
    h = 5                                   # censoring starts in week 3
    t = LAUNCH + pd.Timedelta(days=7 * h)
    a = censoring.layers(t, h, g, opt, NEUTRAL, _curve((0.3, 0.2, 0.2, 0.1, 0.1, 0.1)),
                         _curve(np.full(8, 0.125)))
    broken = g.copy()
    after = broken["date"] >= t
    broken.loc[after, "gross_sales"] = broken.loc[after, "gross_sales"] * 5 + 3
    broken.loc[after, "stock_before_sales"] = 0
    broken.loc[after, "day_state"] = "out_of_stock"
    broken.loc[after, "discount_rate"] = np.float32(0.5)
    extra = g[g["date"] == g["date"].max()].assign(date=g["date"].max() + pd.Timedelta(days=30),
                                                   store_id="S99")
    broken = pd.concat([broken, extra], ignore_index=True)
    b = censoring.layers(t, h, broken, opt, NEUTRAL, _curve((0.3, 0.2, 0.2, 0.1, 0.1, 0.1)),
                         _curve(np.full(8, 0.125)))
    pd.testing.assert_frame_equal(a, b)
    assert (a["D"] > a["x"]).all()
    # the test is not vacuous: changing a day before t changes the layers
    before = g.copy()
    last_day = before["date"] == t - pd.Timedelta(days=1)
    before.loc[last_day, "gross_sales"] += 2
    c = censoring.layers(t, h, before, opt, NEUTRAL, _curve((0.3, 0.2, 0.2, 0.1, 0.1, 0.1)),
                         _curve(np.full(8, 0.125)))
    assert not np.allclose(a["d"], c["d"])


def test_lost_sales_not_read_behaviour(synthetic):
    """The estimate does not change even if true demand / lost sales / referee columns
    sit in the input."""
    g, opt = synthetic
    t = LAUNCH + pd.Timedelta(days=28)
    a = censoring.decision_demand(g.drop(columns="true_demand"), t, NEUTRAL, _pool(opt, t))
    poison = g.assign(lost_sales=999.0, unmet_demand=777, demand=g["true_demand"] * 3, permanent_loss=5)
    b = censoring.decision_demand(poison, t, NEUTRAL, _pool(opt, t))
    pd.testing.assert_frame_equal(a, b)


# The Turkish list: hakem, karsilanmayan, kalici_kayip, ikameye_giden, kayip_satis,
# gercek_talep, gizli. In English the hidden truth's names (glossary/hidden.tsv) and
# the referee. "true_demand" is the module's own accuracy function (it reads the truth
# only as an argument; see `censoring.true_demand`), so the bare "true_demand" is not
# in the list; its Turkish counterpart `gercek_talep` was a test-only column. The
# Turkish `kayip_satis` has no separate English name: "lost_sales" is also the shared
# Simple loss (the `retail_analytics.lost_sales` module and the estimate's column), so
# the hidden split's names stand for it.
LOSS_NAMES = ("referee", "unmet_demand", "permanent_loss", "substituted", "substitute_sales",
              "hidden")


@pytest.mark.parametrize("module", ["curve", "censoring", "snapshot"])
def test_lost_sales_not_read_ast(module):
    """The module does not import the referee / the truth and does not mention the
    column or table names of the hidden truth (as a string or attribute). `lost_sales`
    is the shared Simple loss (an input)."""
    path = Path(repeat_order.__file__).parent / f"{module}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names |= {a.name for a in d.names}
        elif isinstance(d, ast.ImportFrom):
            names |= {d.module or ""} | {f"{d.module}.{a.name}" for a in d.names}
    assert not [a for a in names if "referee" in a or a.startswith("perakende_veri")
                or a.startswith("retail_lab_data") or a.endswith("engine")]
    doc = ast.get_docstring(tree) or ""
    for d in ast.walk(tree):
        text = None
        if isinstance(d, ast.Constant) and isinstance(d.value, str) and d.value != doc:
            text = d.value
        elif isinstance(d, ast.Attribute):
            text = d.attr
        elif isinstance(d, ast.Name):
            text = d.id
        if text is None or (isinstance(d, ast.Constant) and _is_docstring(tree, d)):
            continue
        assert not any(y in text for y in LOSS_NAMES), f"{module}: {text!r}"


def _is_docstring(tree, node) -> bool:
    for d in ast.walk(tree):
        if isinstance(d, (ast.FunctionDef, ast.ClassDef, ast.Module)) and d.body:
            first = d.body[0]
            if isinstance(first, ast.Expr) and first.value is node:
                return True
    return False


def test_rows_outside_the_pool_do_not_matter(synthetic):
    g, opt = synthetic
    t = LAUNCH + pd.Timedelta(days=28)
    pool = _pool(opt, t)
    a = censoring.decision_demand(g, t, NEUTRAL, pool)
    foreign = g[g["option_id"] == "O1"].assign(option_id="X9", gross_sales=50)
    b = censoring.decision_demand(pd.concat([g, foreign], ignore_index=True), t, NEUTRAL, pool)
    pd.testing.assert_frame_equal(a, b)
    # a narrower pool changes the estimate (the pool's limit really applies)
    c = censoring.decision_demand(g, t, NEUTRAL, pool[pool["option_id"] == "O1"])
    assert set(c["option_id"].astype(str)) == {"O1"}


def test_cell_never_stocked_by_the_decision_date_drops(synthetic):
    g, opt = synthetic
    t = LAUNCH + pd.Timedelta(days=21)
    cell = (g["store_id"] == "S00") & (g["product_id"] == "O1-S")
    before = cell & (g["date"] < t)
    empty = g.copy()
    empty.loc[before, ["gross_sales", "net_sales", "stock_before_sales"]] = 0
    empty.loc[before, "day_state"] = "out_of_stock"
    r = censoring.decision_demand(empty, t, NEUTRAL, _pool(opt, t))
    assert not ((r["store_id"] == "S00") & (r["product_id"] == "O1-S")).any()
    # the result is the same if the shared table's "never stocked" rule drops the cell
    # up front
    r2 = censoring.decision_demand(empty[~cell], t, NEUTRAL, _pool(opt, t))
    pd.testing.assert_frame_equal(r, r2)


def test_summary_levels(synthetic):
    g, opt = synthetic
    t = LAUNCH + pd.Timedelta(days=14)
    r = censoring.decision_demand(g, t, NEUTRAL, _pool(opt, t))
    o = censoring.summary(r)
    ob = censoring.summary(r, ("option_id", "product_id"))
    assert list(o["option_id"]) == ["O1", "O2"]
    np.testing.assert_allclose(o["D"].sum(), ob["D"].sum())
    assert o["x"].sum() == r["gross_sales"].sum()
    assert ((o["in_stock_share"] > 0) & (o["in_stock_share"] <= 1)).all()


# --------------------------------------------------------------- layers


def test_estimate_layers_by_hand():
    summ = pd.DataFrame({"option_id": ["A"], "x": [45.0], "D": [56.0], "in_stock_share": [0.8],
                         "cell_days": [10.0]})
    opt = pd.DataFrame({"option_id": ["A", "B"], "wave": [1, 1], "category": ["Tops"] * 2,
                        "selling_weeks": [17 / 7] * 2, "season_plan": [50.0, 20.0]})
    k = censoring.compute_layers(summ, opt, 2, _curve((0.4, 0.3, 0.2, 0.1)), _curve()).set_index("option_id")
    W = 17 / 7
    a = k.loc["A"]
    assert a["a"] == 45
    assert a["b"] == pytest.approx(56 / 2 * W)
    assert a["c"] == pytest.approx(45 / 0.7)
    assert a["d"] == pytest.approx(56 / 0.5)
    assert a["a_rate"] == pytest.approx(45 / 2 * W)
    assert a["c_adj_curve"] == pytest.approx(45 / 0.5)
    assert a["plan"] == 50.0
    assert k.loc["B", "x"] == 0 and k.loc["B", "d"] == 0      # not in the summary: no sales


def test_layers_only_the_waves_options(synthetic):
    g, opt = synthetic
    opt2 = pd.concat([opt, opt.iloc[[0]].assign(option_id="O3", wave=2,
                                                launch_date=LAUNCH + pd.Timedelta(days=7))])
    with pytest.raises(ValueError):
        censoring.layers(LAUNCH + pd.Timedelta(days=15), 2, g, opt2, NEUTRAL, _curve(), _curve())
    k = censoring.layers(LAUNCH + pd.Timedelta(days=14), 2, g, opt2, NEUTRAL, _curve(), _curve())
    assert sorted(k["option_id"]) == ["O1", "O2"]


# --------------------------------------------------------------- accuracy


def test_error_metrics_by_hand():
    estimate = pd.Series([110.0, 50.0])
    truth = pd.Series([100.0, 100.0])
    m = censoring.error_metrics(estimate, truth)
    assert m["mape"] == pytest.approx((0.10 + 0.50) / 2)
    assert m["wape"] == pytest.approx(60 / 200)
    assert m["bias"] == pytest.approx(-40 / 200)
    assert m["n"] == 2


def test_true_demand_and_error_table_by_argument():
    opt = pd.DataFrame({"option_id": ["A", "B"], "launch_date": [LAUNCH] * 2,
                        "markdown_start": [LAUNCH + pd.Timedelta(days=17)] * 2,
                        "exit_date": [LAUNCH + pd.Timedelta(days=28)] * 2})
    td = pd.DataFrame({"date": [LAUNCH, LAUNCH + pd.Timedelta(days=20),
                                LAUNCH - pd.Timedelta(days=1), LAUNCH + pd.Timedelta(days=3)],
                       "option_id": ["A", "A", "A", "B"], "demand": [10, 5, 99, 40]})
    gt = censoring.true_demand(td, opt).set_index("option_id")
    assert gt.loc["A", "true_to_markdown"] == 10 and gt.loc["A", "true_to_exit"] == 15
    assert gt.loc["B", "true_to_markdown"] == 40
    lay = pd.DataFrame({"option_id": ["A", "B"], "h": [2, 2], "a": [5.0, 20.0], "b": [10.0, 40.0],
                        "c": [20.0, 60.0], "d": [12.0, 36.0], "season_plan": [5.0, 40.0]})
    t = censoring.error_table(lay, gt.reset_index(), layers_=censoring.LAYERS)
    all_ = t[t["slice"] == "all"].set_index("layer")
    assert all_.loc["a", "wape"] == pytest.approx(25 / 50)
    assert all_.loc["b", "wape"] == pytest.approx(0.0)
    assert all_.loc["d", "bias"] == pytest.approx(-2 / 50)
    assert set(t["slice"]) == {"all", "hit", "miss"}   # A is a hit (10/5 ≥ 1.5)


# --------------------------------------------------------------- real data


@pytest.fixture(scope="module")
def daily_v4():
    if not source.DATABASE.exists():
        pytest.skip("no v4 data")
    con = source.connect()
    try:
        path = prepare.daily_path(con=con)
    except RuntimeError as e:
        con.close()
        pytest.skip(str(e))
    yield con, path
    con.close()


@pytest.mark.data
def test_real_data_same_as_cut_table(data, daily_v4):
    """SS25 wave 1 h = 3: a read cut at t and a read longer than t give the same
    estimate."""
    con, path = daily_v4
    opt = data["opt"]
    t = pd.Timestamp("2025-02-10") + pd.Timedelta(days=21)
    pool = censoring.decision_pool(opt, "SS25", t)
    c = prepare.multipliers(con, path, t)
    short = prepare.pool_daily(path, con, pool, t)
    long = prepare.pool_daily(path, con, pool, t + pd.Timedelta(days=28))
    a = censoring.summary(censoring.decision_demand(short, t, c, pool))
    b = censoring.summary(censoring.decision_demand(long, t, c, pool))
    pd.testing.assert_frame_equal(a, b)
    assert (a["D"] >= a["x"]).all() and np.isfinite(a["D"]).all()
    assert sorted(a["option_id"]) == sorted(pool["option_id"])
