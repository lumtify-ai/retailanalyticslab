"""`markdown_calendar.learning`: elasticity, life cycle, salvage, returns, transaction discount, plain ε,
cache.

**The learning toy** (specific to this file; `conftest`'s forecast toy cannot build the shared library's
daily table). Six physical stores (S1–S3 Marmara, S4 Aegean, S5 Mediterranean, S6 Black Sea), an outlet
(OUT1) and ONL. Five Collection seasons (SS23, AW23, SS24 closed; AW24, SS25 test), four options a season,
three sizes an option:

    a  Tops / T-shirt         wave 1   L(w) = 1 (w < 3), then 0.92^(w−2)                       500 TRY
    b  Bottoms / Trousers     wave 1   L(w) = 0.95^w; 20% 28 days before the markdown ("weak")  800 TRY
    c  Tops / Shirt           wave 1   sparse: only S1 × size S (no DC at ONL)                  600 TRY
    d  Tops / T-shirt         wave 2   L(w) = 0.9^w                                             400 TRY

Sales are deterministic: units = round(λ × L(w) × (1 − max(md, promotion))^(−ε)), ε = 1.8 everywhere,
λ = 20 × store multiplier × size multiplier (ONL 40 × size multiplier). Markdown 30% from the markdown to
the exit (the price panel weekly; the day's rate is its week's Monday row). Two regional promotions
(difference-in-differences): in SS24 Tops Marmara 20% (2024-04-08…14), in AW23 Bottoms Aegean +
Mediterranean 30% (2023-10-16…22). The shelf 1,000 units every Monday (stock never runs out), the DC 3,000
(a, b, d); after the exit 40 units a day at half price for 84 days at OUT1 (+1 return row; rows after day
84 outside the window). Returns: in a physical store on Monday, 6% of the previous week's sales; at ONL 27%.
Transaction discount: 30% on some full-price rows without a promotion (S2, day index divisible by 13).

Ported from the Turkish `tests/test_ogrenme.py`: the same toy and numbers, English tables, columns and
labels.
"""

import dataclasses
import json
import pickle
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from markdown_calendar import learning

_T = "datetime64[ns]"
EPS = 1.8
LAST_DAY = pd.Timestamp("2025-06-01")        # the data's last day (for the after-the-end tampering test)
DATA_START = pd.Timestamp("2023-01-01")

STORES = [   # store_id, region, type, multiplier
    ("S1", "Marmara", "Mall", 1.5), ("S2", "Marmara", "High Street", 1.0), ("S3", "Marmara", "Mall", 1.2),
    ("S4", "Aegean", "Mall", 0.8), ("S5", "Mediterranean", "Mall", 1.0), ("S6", "Black Sea", "High Street", 0.7),
    ("OUT1", "Marmara", "Outlet", 0.0), ("ONL", "Marmara", "Online", 0.0),
]
PHYSICAL = [m[0] for m in STORES if m[2] not in ("Outlet", "Online")]
SIZES = (("S", 0.9), ("M", 1.2), ("L", 0.9))
SEASONS = {   # season -> (wave 1 launch, markdown, exit); wave 2 = wave 1 + 35 days
    "SS23": ("2023-02-13", "2023-07-03", "2023-08-28"),
    "AW23": ("2023-08-21", "2024-01-02", "2024-02-26"),
    "SS24": ("2024-02-12", "2024-07-01", "2024-08-26"),
    "AW24": ("2024-08-19", "2025-01-02", "2025-02-24"),
    "SS25": ("2025-02-10", "2025-06-30", "2025-08-25"),
}
OPTIONS = {   # letter -> (category, subcategory, wave, list price)
    "a": ("Tops", "T-shirt", 1, 500.0),
    "b": ("Bottoms", "Trousers", 1, 800.0),
    "c": ("Tops", "Shirt", 1, 600.0),
    "d": ("Tops", "T-shirt", 2, 400.0),
}
PROMOTIONS = [   # id, type, start, end, category, line, region, rate
    ("KMP_A", "category", "2024-04-08", "2024-04-14", "Tops", "", "Marmara", 0.2),
    ("KMP_B", "category", "2023-10-16", "2023-10-22", "Bottoms", "", "Aegean,Mediterranean", 0.3),
]
OUTLET_DAILY, OUTLET_RETURN, SHELF, DC = 40, 10, 1000, 3000
RETURN_STORE, RETURN_ONLINE = 0.06, 0.27


def curve(letter: str, w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, float)
    if letter in "ac":
        return np.where(w < 3, 1.0, 0.92 ** (w - 2))
    if letter == "b":
        return 0.95 ** w
    return 0.9 ** w


def _launch(season: str, wave: int) -> pd.Timestamp:
    return pd.Timestamp(SEASONS[season][0]) + pd.Timedelta(days=35 * (wave - 1))


def _monday(t: pd.Timestamp) -> pd.Timestamp:
    return t - pd.Timedelta(days=t.dayofweek)


def _promotion_rate(store_region: str, kind: str, category: str, t: pd.Timestamp) -> float:
    if kind == "Online":
        return 0.0
    rate = 0.0
    for _k, _kind, start, end, k_category, _line, region, r in PROMOTIONS:
        if pd.Timestamp(start) <= t <= pd.Timestamp(end) and category == k_category and store_region in region.split(","):
            rate = max(rate, r)
    return rate


def toy() -> dict[str, pd.DataFrame]:
    product, price, sales, stock, dc = [], [], [], [], []
    for season, (_l, markdown, exit_) in SEASONS.items():
        markdown, exit_ = pd.Timestamp(markdown), pd.Timestamp(exit_)
        for letter, (category, subcategory, wave, list_price) in OPTIONS.items():
            o = f"{season}-{letter}"
            launch = _launch(season, wave)
            for i, (b, _f) in enumerate(SIZES):
                product.append((f"{o}-{b}", o, "Collection", season, wave, category, subcategory, b, i + 1, "mid",
                                0.4 * list_price, list_price, launch, exit_))
            # the price panel: weekly, from the launch week to the exit
            md_start = markdown - pd.Timedelta(days=28) if letter == "b" else markdown
            for p in pd.date_range(_monday(launch), exit_ - pd.Timedelta(days=1), freq="7D"):
                rate = 0.3 if p >= _monday(markdown) else (0.2 if p >= _monday(md_start) else 0.0)
                price += [(p, o, lane, rate) for lane in ("mainline", "online")]
            md = {p: r for p, _o, h, r in price if _o == o and h == "mainline"}
            days = pd.date_range(launch, min(exit_ - pd.Timedelta(days=1), LAST_DAY))
            w = ((days - launch).days // 7).to_numpy()
            L = curve(letter, w)
            for m, region, kind, multiplier in STORES:
                if kind == "Outlet":
                    continue
                for b, bf in SIZES:
                    if letter == "c" and (m != "S1" or b != "S"):
                        continue
                    u = f"{o}-{b}"
                    lam = (40.0 if kind == "Online" else 20.0 * multiplier) * bf
                    units = []
                    for t, l in zip(days, L):
                        r_md = md[_monday(t)]
                        r_k = _promotion_rate(region, kind, category, t)
                        r = max(r_md, r_k)
                        a = int(round(lam * l * (1 - r) ** (-EPS)))
                        units.append(a)
                        if a <= 0:
                            continue
                        gi = (t - pd.Timestamp("2022-07-04")).days
                        transaction = r == 0 and m == "S2" and gi % 13 == 0
                        label = 0.3 if transaction else r
                        sales.append((t, m, u, a, round(a * list_price * (1 - label), 2),
                                      round(a * list_price * label, 2), "KMP_A" if r_k > r_md and category == "Tops"
                                      else ("KMP_B" if r_k > r_md else None)))
                    # returns: on Monday (physical, the previous 7 days) / every 10 days (ONL, the previous 10 days)
                    units = np.array(units)
                    step, share = (10, RETURN_ONLINE) if kind == "Online" else (7, RETURN_STORE)
                    for j in range(step, len(days), step):
                        n = int(round(share * units[j - step:j].sum()))
                        if n:
                            sales.append((days[j], m, u, -n, -round(n * list_price * 0.9, 2),
                                          -round(n * list_price * 0.1, 2), None))
                    if kind == "Online":
                        continue
                    for p in pd.date_range(_monday(launch), min(exit_, LAST_DAY), freq="7D"):
                        if p >= launch - pd.Timedelta(days=6):
                            stock.append((p, m, u, SHELF, 7))
            if letter != "c":
                for b, _bf in SIZES:
                    u = f"{o}-{b}"
                    for t in pd.date_range(launch, min(exit_ + pd.Timedelta(days=90), LAST_DAY)):
                        dc.append((t, u, DC))
                    # the outlet window: 84 days from the exit + 6 days outside the window
                    for k in range(90):
                        t = exit_ + pd.Timedelta(days=k)
                        if t > LAST_DAY:
                            break
                        sales.append((t, "OUT1", u, OUTLET_DAILY, OUTLET_DAILY * list_price * 0.5,
                                      OUTLET_DAILY * list_price * 0.5, None))
                    t = exit_ + pd.Timedelta(days=30)
                    if t <= LAST_DAY:
                        sales.append((t, "OUT1", u, -OUTLET_RETURN, -OUTLET_RETURN * list_price * 0.5,
                                      -OUTLET_RETURN * list_price * 0.5, None))

    def df(rows, columns, dates=()):
        d = pd.DataFrame(rows, columns=columns)
        for s in dates:
            d[s] = pd.to_datetime(d[s]).astype(_T)
        return d

    sales_df = df(sales, ["date", "store_id", "product_id", "units", "revenue", "discount_amount",
                          "promotion_id"], ["date"])
    sales_df = sales_df[sales_df["date"] >= DATA_START].reset_index(drop=True)
    sales_df["units"] = sales_df["units"].astype("int32")
    stock_df = df(stock, ["date", "store_id", "product_id", "units", "in_stock_days"], ["date"])
    stock_df = stock_df[stock_df["date"] >= DATA_START].reset_index(drop=True)
    dc_df = df(dc, ["date", "product_id", "units"], ["date"])
    dc_df = dc_df[dc_df["date"] >= DATA_START].reset_index(drop=True)
    season = [(s, wv, _launch(s, wv), pd.Timestamp(v[1]), pd.Timestamp(v[2]))
              for s, v in SEASONS.items() for wv in (1, 2)]
    return {
        "store": df([(m, m, "Istanbul", b, kind, 500, pd.Timestamp("2020-01-01"), None)
                     for m, b, kind, _c in STORES],
                    ["store_id", "name", "city", "region", "type", "area_sqm", "opening_date",
                     "closing_date"], ["opening_date", "closing_date"]),
        "store_event": df([], ["store_id", "event", "decision_date", "event_date", "event_end_date"],
                          ["decision_date", "event_date", "event_end_date"]).astype(
                              {"store_id": "string", "event": "string"}),
        "product": df(product, ["product_id", "option_id", "line", "season_code", "wave", "category",
                                "subcategory", "size", "size_order", "price_segment", "cost_price",
                                "list_price", "launch_date", "exit_date"],
                      ["launch_date", "exit_date"]),
        "sales": sales_df,
        "stock": stock_df,
        "dc_stock": dc_df,
        "shipment": df([], ["date", "arrival_date", "source", "destination", "product_id", "units", "type"],
                       ["date", "arrival_date"]).astype(
                           {"source": "string", "destination": "string", "product_id": "string",
                            "units": "int32", "type": "string"}),
        "purchase_order": df([], ["order_id", "type", "option_id", "product_id", "order_date",
                                  "planned_delivery", "actual_delivery", "units"],
                             ["order_date", "planned_delivery", "actual_delivery"]).astype(
                                 {"order_id": "string", "type": "string", "option_id": "string",
                                  "product_id": "string", "units": "int32"}),
        "price": df(price, ["week_start", "option_id", "price_lane", "markdown_rate"],
                    ["week_start"]),
        "promotion": df([(k, kind, pd.Timestamp(b), pd.Timestamp(e), u, line, bl, r)
                         for k, kind, b, e, u, line, bl, r in PROMOTIONS],
                        ["promotion_id", "type", "start_date", "end_date", "scope_category",
                         "scope_line", "scope_region", "discount_rate"], ["start_date", "end_date"]),
        "season": df(season, ["season_code", "wave", "launch_date", "markdown_start",
                              "exit_date"], ["launch_date", "markdown_start", "exit_date"]),
        "calendar": df([(t, False) for t in pd.date_range("2022-07-04", "2025-12-31")],
                       ["date", "is_holiday"], ["date"]),
    }


def connect(t: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for name, d in t.items():
        con.register("_g", d)
        con.execute(f"create table {name} as select * from _g")
        con.unregister("_g")
    return con


END = {"SS25": date(2025, 5, 5), "AW24": date(2024, 11, 11)}


@pytest.fixture(scope="module")
def tables():
    return toy()


@pytest.fixture(scope="module")
def learnt(tables, tmp_path_factory):
    con = connect(tables)
    try:
        return learning.learn(con, "SS25", END["SS25"],
                              cache=tmp_path_factory.mktemp("cache"), source_identity="toy")
    finally:
        con.close()


@pytest.fixture(scope="module")
def learnt_aw(tables):
    con = connect(tables)
    try:
        return learning.learn(con, "AW24", END["AW24"])
    finally:
        con.close()


# ----------------------------------------------------------------- elasticity


def test_eps_promotion_toy(learnt):
    e = learnt.eps_promotion
    assert e["*"] == pytest.approx(EPS, rel=0.10)
    assert e["Tops"] == pytest.approx(EPS, rel=0.10)
    assert e["Bottoms"] == pytest.approx(EPS, rel=0.10)


def test_eps_markdown_biased(learnt):
    """Markdown comes at the fading end of the life cycle: the drop between the two weeks before and after
    the markdown step is written to the price effect, the markdown ε̂ is clearly smaller than the
    promotion's."""
    assert learnt.eps_markdown["*"] < learnt.eps_promotion["*"] - 0.2


def _eps_plain_independent(t: dict, end) -> float:
    """The published-data part of the generator's `tests/v4/test_ogrenilebilirlik.py::esneklik_saf` (the
    hidden ε excluded)."""
    b = pd.Timestamp(end)
    s = t["sales"][(t["sales"]["units"] > 0) & (t["sales"]["date"] < b)].copy()
    u = t["product"].drop_duplicates("option_id").set_index("option_id")
    s["option_id"] = t["product"].set_index("product_id")["option_id"].reindex(s["product_id"]).to_numpy()
    exit_ = pd.to_datetime(u["exit_date"]).reindex(s["option_id"]).to_numpy()
    s = s[~pd.isna(exit_) & (s["date"].to_numpy() < exit_)]
    m = t["store"]
    s = s[~s["store_id"].isin(m.loc[m["type"] == "Outlet", "store_id"])].copy()
    s["week"] = (s["date"] - pd.to_timedelta(s["date"].dt.dayofweek, unit="D")).dt.normalize()
    s["lane"] = np.where(s["store_id"] == "ONL", "online", "mainline")
    h = s.groupby(["week", "option_id", "store_id", "lane"])["units"].sum().reset_index()
    f = t["price"][(t["price"]["markdown_rate"] > 0) & (t["price"]["week_start"] < b)]
    f = f.rename(columns={"week_start": "week", "markdown_rate": "rate", "price_lane": "lane"})
    h = h.merge(f, on=["week", "option_id", "lane"], how="inner")
    return float(-np.polyfit(np.log(1.0 - h["rate"]), np.log(h["units"]), 1)[0])


def test_eps_plain_is_the_data_test_s_definition(learnt, tables):
    assert learnt.eps_plain == pytest.approx(_eps_plain_independent(tables, END["SS25"]), rel=1e-9)
    assert learnt.eps_plain < learnt.eps_promotion["*"]


# ------------------------------------------------------------------- life cycle


def test_life_cycle_adjusted_for_price_and_promotion(learnt):
    """T-shirt wave 1 (a, SS23 + SS24): the curve finds L(w)/L(0); in the markdown weeks the price
    multiplier is taken out with ε̂_promotion (raw sales jump ~1.9 times in the markdown)."""
    e = learnt.life_cycle_curve("T-shirt", "Tops", 1)
    y = learnt.life_cycle
    rows = y[(y["level"] == "subcategory") & (y["group"] == "T-shirt") & (y["wave"] == 1)]
    assert (rows["source"].iloc[1:] == "subcategory").all()
    w = np.arange(min(len(e), 28))
    assert e[0] == 1.0
    np.testing.assert_allclose(e[w], curve("a", w) / curve("a", 0), rtol=0.05)
    assert set(y["season_type"]) == {"SS"}


def test_life_cycle_fallback(learnt, learnt_aw):
    y = learnt.life_cycle
    # Shirt wave 1, a single cell: every link from the category (Tops wave 1)
    shirt = y[(y["level"] == "subcategory") & (y["group"] == "Shirt") & (y["wave"] == 1)]
    assert len(shirt) > 10 and (shirt["source"].iloc[1:] == "category").all()
    np.testing.assert_allclose(learnt.life_cycle_curve("Shirt", "Tops", 1),
                               learnt.life_cycle_curve("__none__", "Tops", 1))
    # a subcategory and category never seen: the line curve
    line = y[(y["level"] == "line") & (y["wave"] == 1)].sort_values("week")["multiplier"].to_numpy()
    np.testing.assert_allclose(learnt.life_cycle_curve("Skirt", "Dress", 1), line)
    # a wave never seen: a flat curve
    np.testing.assert_allclose(learnt.life_cycle_curve("T-shirt", "Tops", 9), [1.0])
    # AW24 only from AW23: T-shirt wave 1 below the threshold in one season, the category too; falls to the line
    aw = learnt_aw.life_cycle
    tee = aw[(aw["level"] == "subcategory") & (aw["group"] == "T-shirt") & (aw["wave"] == 1)]
    assert (tee["source"].iloc[1:] == "line").all()
    assert set(aw["season_type"]) == {"AW"} and learnt_aw.seasons == ("AW23",)
    assert learnt.seasons == ("SS23", "SS24")


def test_life_cycle_beyond_the_learnt_range_last_value(learnt):
    e = learnt.life_cycle_curve("T-shirt", "Tops", 1)
    assert learning.life_cycle_rate(e, np.array([len(e) - 1, len(e) + 5, 10**4])).tolist() == [e[-1]] * 3
    assert learning.life_cycle_rate(e, np.array([-3, 0]))[1] == 1.0


# ------------------------------------------------------- salvage, returns, transaction


def test_salvage_definition(learnt, tables):
    """The net revenue of the outlet window (exit, exit + 84) in the outlet stores ÷ (the store + DC stock
    7 days before the exit × list price), SS23 + SS24 together. By hand: per option in one season
    3 sizes × (84 × 40 − 10) × 0.5 × list ÷ (3 × (6 × 1,000 + 3,000) × list + c's 1,000 × 600)."""
    list_abd = sum(v[3] for k, v in OPTIONS.items() if k != "c")
    by_hand = 3 * (84 * OUTLET_DAILY - OUTLET_RETURN) * 0.5 * list_abd / (
        3 * (6 * SHELF + DC) * list_abd + SHELF * OPTIONS["c"][3])
    assert learnt.salvage == pytest.approx(by_hand, rel=1e-9)
    assert 0.15 < learnt.salvage < 0.25


def test_returns_per_channel(learnt, tables):
    s = tables["sales"]
    u = tables["product"].set_index("product_id")
    s = s[u["season_code"].reindex(s["product_id"]).isin(["SS23", "SS24"]).to_numpy() & (s["store_id"] != "OUT1")]
    for channel, mask in (("online", s["store_id"] == "ONL"), ("store", s["store_id"] != "ONL")):
        x = s[mask]["units"]
        assert learnt.returns[channel] == pytest.approx(-x[x < 0].sum() / x[x > 0].sum(), rel=1e-12)
    assert learnt.returns["store"] == pytest.approx(RETURN_STORE, rel=0.1)
    assert learnt.returns["online"] == pytest.approx(RETURN_ONLINE, rel=0.1)


def test_transaction_discount(learnt, tables):
    """The discount share on the sales rows without a promotion and without markdown (Σ discount ÷
    Σ (revenue + discount))."""
    s = tables["sales"]
    s = s[(s["date"] < pd.Timestamp(END["SS25"])) & (s["units"] > 0) & s["promotion_id"].isna()
          & (s["store_id"] != "OUT1")]
    u = tables["product"].set_index("product_id")
    s = s.assign(option_id=u["option_id"].reindex(s["product_id"]).to_numpy(),
                 exit=u["exit_date"].reindex(s["product_id"]).to_numpy(),
                 week=s["date"] - pd.to_timedelta(s["date"].dt.dayofweek, unit="D"),
                 price_lane=np.where(s["store_id"] == "ONL", "online", "mainline"))
    s = s[s["date"] < s["exit"]]
    f = tables["price"].rename(columns={"week_start": "week"})
    s = s.merge(f, on=["week", "option_id", "price_lane"], how="left")
    s = s[s["markdown_rate"].fillna(0) == 0]
    expected = s["discount_amount"].sum() / (s["revenue"] + s["discount_amount"]).sum()
    assert learnt.transaction_discount == pytest.approx(expected, rel=1e-9)
    assert 0 < learnt.transaction_discount < 0.3


def test_shared_multipliers_carried(learnt):
    assert set(learnt.weekday) == {(k, g) for k in ("store", "online") for g in range(7)}
    assert learnt.weekday[("store", 0)] == pytest.approx(1.0, abs=0.05)
    assert {"store_id", "option_id", "product_id", "share"} <= set(learnt.size_share.columns)
    # SS25's (the test season's) options are in the size share with their sales before the end
    assert (learnt.size_share["option_id"] == "SS25-a").any()


# ------------------------------------------------------------ leak, identity


def _tamper(t: dict[str, pd.DataFrame], end) -> dict[str, pd.DataFrame]:
    """Changes the observed rows on the end day and later (units, stock, DC, price)."""
    b = pd.Timestamp(end)
    t = {k: v.copy() for k, v in t.items()}
    for name, column in (("sales", "date"), ("stock", "date"), ("dc_stock", "date")):
        m = t[name][column] >= b
        assert m.any(), name
        t[name].loc[m, "units"] = (t[name].loc[m, "units"] * 3 + 7).astype(t[name]["units"].dtype)
    m = t["price"]["week_start"] >= b
    t["price"].loc[m, "markdown_rate"] = 0.7
    extra = t["sales"][t["sales"]["date"] >= b].head(50).copy()
    extra["units"] = 999
    t["sales"] = pd.concat([t["sales"], extra], ignore_index=True)
    return t


def test_learning_does_not_see_after_the_end(learnt, tables):
    con = connect(_tamper(tables, END["SS25"]))
    try:
        tampered = learning.learn(con, "SS25", END["SS25"])
    finally:
        con.close()
    assert tampered.identity() == learnt.identity()


def test_identity_content_digest(learnt):
    assert learnt.identity() == learnt.identity()
    copy_ = pickle.loads(pickle.dumps(learnt))
    assert copy_.identity() == learnt.identity()
    changed = dataclasses.replace(learnt, salvage=learnt.salvage + 1e-9)
    assert changed.identity() != learnt.identity()
    y = learnt.life_cycle.copy()
    y.loc[y.index[3], "multiplier"] *= 1.0000001
    assert dataclasses.replace(learnt, life_cycle=y).identity() != learnt.identity()


def test_cache_reused_and_keyed(tables, tmp_path, monkeypatch):
    con = connect(tables)
    try:
        first = learning.learn(con, "SS25", END["SS25"], cache=tmp_path, source_identity="k1")
        folders = sorted(p.name for p in tmp_path.iterdir())
        assert len(folders) == 1 and folders[0].endswith("_SS25")
        record = json.loads((tmp_path / folders[0] / "identity.json").read_text(encoding="utf-8"))
        assert record["source"] == "k1" and record["test_season"] == "SS25"

        def forbidden(*a, **k):
            raise AssertionError("with a cache the daily table must not be built again")

        monkeypatch.setattr(learning.prepare, "write_daily", forbidden)
        monkeypatch.setattr(learning.prepare, "write_multipliers", forbidden)
        second = learning.learn(con, "SS25", END["SS25"], cache=tmp_path, source_identity="k1")
        assert second.identity() == first.identity()
        with pytest.raises(AssertionError, match="again"):        # another source: a new key
            learning.learn(con, "SS25", END["SS25"], cache=tmp_path, source_identity="k2")
        with pytest.raises(ValueError, match="source_identity"):  # in memory, without an identity
            learning.learn(con, "SS25", END["SS25"], cache=tmp_path)
    finally:
        con.close()


def test_no_closed_season_of_the_same_type_raises(tables):
    con = connect(tables)
    try:
        with pytest.raises(ValueError, match="closed season"):
            learning.learn(con, "SS25", date(2023, 9, 1))
        with pytest.raises(ValueError, match="season"):
            learning.learn(con, "XX25", END["SS25"])
    finally:
        con.close()


# ------------------------------------------------------------ real data


@pytest.mark.data
def test_learn_ss25():
    """The published v4, SS25 (end 2025-05-05). The bands from exploration (R3): ε̂ promotion "*" 1.5–2.0,
    ε̂ markdown < ε̂ promotion, salvage 0.05–0.30. Cache `output/learning/`."""
    from pathlib import Path

    from markdown_calendar import constants, source
    con = source.connect()
    try:
        o = learning.learn(con, "SS25", date.fromisoformat(constants.LEARNING_END["SS25"]),
                           cache=Path(__file__).resolve().parents[1] / "output" / "learning")
    finally:
        con.close()
    print(f"\nε̂ promotion {o.eps_promotion}\nε̂ markdown {o.eps_markdown}\nε̂ plain {o.eps_plain:.4f}"
          f"\nsalvage {o.salvage:.4f} returns {o.returns} transaction {o.transaction_discount:.4f} "
          f"seasons {o.seasons}")
    assert 1.5 <= o.eps_promotion["*"] <= 2.0
    assert o.eps_markdown["*"] < o.eps_promotion["*"]
    assert 0.05 <= o.salvage <= 0.30
    assert o.seasons == ("SS23", "SS24")
    assert o.eps_plain < 1.0
    assert 0.03 < o.returns["store"] < 0.12 and 0.15 < o.returns["online"] < 0.40


def _shared_closure(root: str) -> set[str]:
    """The in-package transitive imports of `retail_analytics.<root>` (AST), itself included."""
    import ast
    from pathlib import Path

    import retail_analytics
    package = Path(retail_analytics.__file__).resolve().parent
    seen, todo = {root}, [root]
    while todo:
        tree = ast.parse((package / f"{todo.pop()}.py").read_text(encoding="utf-8"))
        for d in ast.walk(tree):
            names = []
            if isinstance(d, ast.ImportFrom) and d.module and d.module.split(".")[0] == "retail_analytics":
                names = [d.module.split(".")[1]] if "." in d.module else [a.name for a in d.names]
            elif isinstance(d, ast.Import):
                names = [a.name.split(".")[1] for a in d.names if a.name.startswith("retail_analytics.")]
            for name in names:
                if (package / f"{name}.py").exists() and name not in seen:
                    seen.add(name)
                    todo.append(name)
    return seen


def test_code_digest_scope():
    """Ruling R14: the cache key's code digest covers this module, `prepare`'s transitive imports, the case's
    `source`, `constants` and `ordering`."""
    from pathlib import Path

    import retail_analytics

    import markdown_calendar
    files = {p.resolve() for p in learning._code_files()}
    shared = Path(retail_analytics.__file__).resolve().parent
    case = Path(markdown_calendar.__file__).resolve().parent
    expected = {shared / f"{m}.py" for m in _shared_closure("prepare")}
    assert {"cause_tree", "lost_sales", "demand", "multipliers", "features", "stock", "source"} <= _shared_closure("prepare")
    expected |= {case / "learning.py", case / "source.py", case / "constants.py", case / "ordering.py"}
    assert expected <= files, expected - files


def test_code_digest_changes_with_content(tmp_path):
    """When any input's content changes the digest (and so the cache key) changes; a line-end change
    (CRLF / LF) does not."""
    copies = []
    for i, path in enumerate(learning._code_files()):
        k = tmp_path / f"{i}_{path.name}"
        k.write_bytes(path.read_bytes())
        copies.append(k)
    first = learning._code_digest(copies)
    assert first == learning._code_digest()
    for k in copies:
        old = k.read_bytes()
        k.write_bytes(old.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        assert learning._code_digest(copies) == first, k.name
        k.write_bytes(old + b"# changed\n")
        assert learning._code_digest(copies) != first, k.name
        k.write_bytes(old)
