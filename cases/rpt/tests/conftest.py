"""Shared fixtures. Those that need the real English v4 data are marked `data` and are
loaded once per session."""

import warnings

import pandas as pd
import pytest

from repeat_order import source

# numpy 2.5 + pandas 2.3: a "generic unit" warning inside Timedelta (not ours)
warnings.filterwarnings("ignore", message=".*generic.*unit.*", category=DeprecationWarning)


@pytest.fixture(scope="session")
def data():
    """The real v4: clean tables, options, cell-week panel (once per session)."""
    if not source.DATABASE.exists():
        pytest.skip(f"no English v4 data at {source.DATABASE} (build it in data/)")
    t = source.load()
    opt = source.options(t)
    cw = source.cell_week(t, opt)
    return {"t": t, "opt": opt, "cw": cw}


def toy_tables():
    """A toy with the v4 schema: one option (OPT-A), two sizes, two stores + ONL; can be
    followed by hand.

    Launch 2025-02-10 (Mon), markdown 2025-02-27 (Thursday; 17 days), exit 2025-03-10
    (Mon, 4 weeks). S1 is in stock every day and sells every day (S 2, M 1); S2's
    size S sells 1 a day for the first 3 days, then is out of stock; S2's size M is in
    stock but never sells. ONL (online, no stock rows) sells 1 of S every day and 2 of M
    on day 5. The DC is written daily (S: 100 - day, M: 50). The initial allocation
    departs 2 days before launch and arrives on launch morning; a replenishment departs
    on day 6 and arrives on day 8 (week 1).
    """
    launch = pd.Timestamp("2025-02-10")
    day = lambda n: launch + pd.Timedelta(days=n)  # noqa: E731
    product = pd.DataFrame({
        "product_id": ["A-S", "A-M"], "option_id": ["OPT-A", "OPT-A"], "model_code": "MDLX",
        "model_name": "Toy", "colour": "Black", "gender": "Women", "category": "Tops",
        "subcategory": "T-shirt", "line": "Collection", "season_code": "SS25", "wave": 1,
        "launch_date": launch, "exit_date": day(28),
        "supplier_id": "SUP01", "cost_price": 100.0, "list_price": 250.0,
    })
    season = pd.DataFrame({"season_code": ["SS25"], "wave": [1], "launch_date": [launch],
                           "markdown_start": [pd.Timestamp("2025-02-27")],
                           "exit_date": [day(28)]})
    supplier = pd.DataFrame({"supplier_id": ["SUP01"], "name": ["Ege Tekstil"],
                             "country": ["Türkiye"], "origin": ["Domestic"],
                             "initial_order_weeks": [12], "repeat_order_weeks": [4],
                             "moq_per_option": [300], "specialism": ["wovens"]})
    sales = []
    for i in range(28):
        g = day(i)
        sales.append((g, "S1", "A-S", 2))
        sales.append((g, "S1", "A-M", 1))
        sales.append((g, "ONL", "A-S", 1))
        if i < 3:
            sales.append((g, "S2", "A-S", 1))
    sales.append((day(5), "ONL", "A-M", 2))
    sales = pd.DataFrame(sales, columns=["date", "store_id", "product_id", "units"])
    sales["revenue"], sales["discount_amount"], sales["promotion_id"] = 100.0, 0.0, None
    stock = []
    for h in range(5):
        mon = day(7 * h)
        for m, u in (("S1", "A-S"), ("S1", "A-M"), ("S2", "A-S"), ("S2", "A-M")):
            s2s = m == "S2" and u == "A-S"
            sd = 0 if h == 0 else (3 if (s2s and h == 1) else (0 if s2s else 7))
            # h = 0: on Monday morning the stores are still empty (the arrival is that
            # day's movement)
            stock.append((mon, m, u, 0 if (h == 0 or (s2s and h > 0)) else 5, sd))
    stock = pd.DataFrame(stock, columns=["date", "store_id", "product_id", "units", "in_stock_days"])
    shipment = pd.DataFrame({
        "date": [day(-2)] * 4 + [day(6), day(7), day(7), day(8), day(9)],
        "arrival_date": [day(0)] * 4 + [day(8), day(9), day(9), pd.NaT, day(10)],
        "source": ["DC"] * 4 + ["DC", "DC", "S1", "DC", "S1"],
        "destination": ["S1", "S1", "S2", "S2", "S1", "S2", "DC", "S1", "S2"],
        "product_id": ["A-S", "A-M", "A-S", "A-M", "A-S", "A-S", "A-S", "A-M", "A-M"],
        "units": [60, 30, 3, 10, 12, 5, 4, 7, 2],
        "type": ["initial_allocation"] * 4 + ["replenishment", "outlet_transfer", "recall",
                                             "replenishment", "manual_transfer"],
        "pack_id": None})
    dc = pd.DataFrame([(day(i), u, v) for i in range(28)
                       for u, v in (("A-S", 100 - i), ("A-M", 50))],
                      columns=["date", "product_id", "units"])
    po = pd.DataFrame({"order_id": ["PO1", "PO1"], "type": "initial", "option_id": "OPT-A",
                       "product_id": ["A-S", "A-M"], "supplier_id": "SUP01",
                       "order_date": pd.Timestamp("2024-11-18"),
                       "planned_delivery": pd.Timestamp("2025-02-03"),
                       "actual_delivery": pd.Timestamp("2025-02-03"), "units": [163, 90]})
    quality = pd.DataFrame({"order_id": ["PO1"], "delivery_date": [pd.Timestamp("2025-02-03")],
                            "sample_size": [20], "defective": [1]})
    store = pd.DataFrame({"store_id": ["S1", "S2", "ONL"], "name": ["One", "Two", "Online"],
                          "type": ["Mall", "High Street", "Online"]})
    return {"product": product, "season": season, "supplier": supplier, "sales": sales,
            "stock": stock, "shipment": shipment, "dc_stock": dc, "purchase_order": po,
            "quality_control": quality, "store": store, "calendar": pd.DataFrame()}


@pytest.fixture
def toy():
    t = toy_tables()
    opt = source.options(t)
    opt["season_plan"] = 50.0
    return t, opt


def synthetic_daily(options, n_stores=40, seed=3, censor_week=3, sizes=("S", "M")):
    """Synthetic cell-days in the shared daily table form (`stock.daily_store`) + the
    Simple estimator's feature columns + the true demand known to the test
    (`true_demand`).

    options: [(option_id, season_code, launch, n_weeks, wave)]. Daily demand ~
    Poisson(a_m · b_h · share_size), b_h = (h+1)·exp(−h/4). Stores with a level in the
    top quarter are in stock only one day a week (Monday) after `censor_week`: the other
    days are `out_of_stock` (sales 0); on Monday the shelf holds 4 units (`sold_out` if
    demand ≥ 4). The other cell-days are `in_stock` with plenty of stock.
    Returns: (daily, opt, b shares)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    a = rng.lognormal(0, 0.6, n_stores)
    high = a > np.quantile(a, 0.75)
    share = {"S": 0.4, "M": 0.6}
    rows = []
    opt = []
    for oid, season, launch, H, wave in options:
        launch = pd.Timestamp(launch)
        opt.append({"option_id": oid, "season_code": season, "line": "Collection", "wave": wave,
                    "category": "Tops", "launch_date": launch,
                    "markdown_start": launch + pd.Timedelta(days=7 * (H - 2)),
                    "exit_date": launch + pd.Timedelta(days=7 * H),
                    "selling_weeks": float(H - 2)})
        for m in range(n_stores):
            for sz in sizes:
                for d in range(7 * H):
                    w = d // 7
                    lam = a[m] * (w + 1) * np.exp(-w / 4.0) * share[sz]
                    demand = int(rng.poisson(lam))
                    if high[m] and w >= censor_week:
                        before = 4 if d % 7 == 0 else 0
                    else:
                        before = 1000
                    sold = min(demand, before)
                    state = "out_of_stock" if before <= 0 else ("sold_out" if sold >= before else "in_stock")
                    rows.append((launch + pd.Timedelta(days=d), f"S{m:02d}", f"{oid}-{sz}", oid,
                                 before, sold, sold, state, d, demand))
    g = pd.DataFrame(rows, columns=["date", "store_id", "product_id", "option_id",
                                    "stock_before_sales", "gross_sales", "net_sales", "day_state",
                                    "age_days", "true_demand"])
    g["day_state"] = pd.Categorical(g["day_state"], categories=["in_stock", "sold_out", "out_of_stock"])
    g["weekday"] = g["date"].dt.dayofweek.astype("int8")
    g["holiday"] = False
    g["black_friday"] = False
    g["markdown_start_week"] = False
    g["discount_rate"] = np.float32(0.0)
    g["line"] = "Collection"
    g["category"] = "Tops"
    g["subcategory"] = "T-shirt"
    g["channel"] = "store"
    b = np.array([(w + 1) * np.exp(-w / 4.0) for w in range(max(o[3] for o in options))])
    return g, pd.DataFrame(opt), b


# ---------------------------------------------------------------------------
# Arm / rule inputs for SMALL engine runs (Task 7)
# ---------------------------------------------------------------------------


def flat_curve(target: str, waves, method: str = "adjusted", weeks: int = 30):
    """The same hump curve for every wave (for tests; not learnt)."""
    import numpy as np

    from repeat_order import curve

    w = np.arange(weeks)
    share = (w + 1) * np.exp(-w / 6.0)
    share = share / share.sum()
    return curve.Curve(shares={(int(d),): share.copy() for d in waves}, group=("wave",), method=method,
                       target=target, seasons=())


class FixedModel:
    """Instead of `candidate.Models`: the same probability for every row."""

    def __init__(self, p: float):
        self.p = p

    def probability(self, rows, model):
        import numpy as np

        return np.full(len(rows), self.p)


def small_learnt(w, seasons=("AW24", "SS25"), p: float = 1.0):
    """`policy.Learnt` for the SMALL world: flat curves, neutral multipliers, a fixed
    model."""
    from retail_analytics.multipliers import Multipliers

    from repeat_order import engine, policy, quantity

    opt = engine.policy_view(w).options.copy()
    for k in ("launch_date", "exit_date", "markdown_start"):
        opt[k] = pd.to_datetime(opt[k])
    opt["selling_weeks"] = (opt["markdown_start"] - opt["launch_date"]).dt.days / 7.0
    waves = sorted(opt["wave"].dropna().astype(int).unique())
    curves = {s: {(m, h): flat_curve(h, waves, m) for m in ("raw", "adjusted") for h in ("markdown", "exit")}
              for s in seasons}
    unc = {s: quantity.Uncertainty(mu={h: 0.0 for h in range(2, 7)}, sigma={h: 0.3 for h in range(2, 7)},
                                   n={h: 1 for h in range(2, 7)}, seasons=()) for s in seasons}
    mult = {t: Multipliers() for s in seasons for t in policy.decision_dates(opt, s)}
    p_md = pd.Series(0.6 * opt["list_price"].to_numpy(float), index=opt["option_id"].astype(str))
    return policy.Learnt(options=opt, curves=curves, uncertainty=unc,
                         models={s: FixedModel(p) for s in seasons}, p_md=p_md,
                         multipliers=mult)
