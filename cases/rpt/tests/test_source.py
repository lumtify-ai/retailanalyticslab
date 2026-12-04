import pandas as pd
import pytest

from repeat_order import source


def test_toy_week_mapping(toy):
    t, opt = toy
    cw = source.cell_week(t, opt, ("SS25",))
    assert len(cw) == 4 * 4   # 4 cells × 4 weeks (exit on day 28)
    c = cw.set_index(["store_id", "product_id", "h"])
    # the in-stock days of week h come from the snapshot of Monday h+1
    assert c.loc[("S2", "A-S", 0), "in_stock_days"] == 3
    assert c.loc[("S2", "A-S", 1), "in_stock_days"] == 0
    assert c.loc[("S1", "A-S", 3), "in_stock_days"] == 7
    assert c.loc[("S2", "A-S", 0), "sales"] == 3 and c.loc[("S2", "A-S", 1), "sales"] == 0
    # Markdown on day 17 (the 3rd day of week 2): the split before the markdown
    assert c.loc[("S1", "A-S", 2), "open_full_price"] == 3
    assert c.loc[("S1", "A-S", 2), "sales_full_price"] == 6 and c.loc[("S1", "A-S", 2), "sales"] == 14
    assert c.loc[("S1", "A-S", 3), "open_full_price"] == 0
    assert (cw["open_days"] == 7).all()
    # In v4 the initial allocation comes from the arrived shipment's `destination`;
    # replenishment does not count
    assert c.loc[("S1", "A-S", 0), "initial_allocation"] == 60
    assert c.loc[("S2", "A-M", 2), "initial_allocation"] == 10


def test_no_lost_sales_column(toy):
    """v3's lost-sales columns are not in v4: the true demand comes only from the
    referee."""
    t, opt = toy
    assert "lost_sales" not in t
    cw = source.cell_week(t, opt, ("SS25",))
    p = source.option_panel(t, opt, cw, ("SS25",))
    for k in ("lost_sales", "lost_sales_full_price", "demand"):
        assert k not in cw.columns and k not in p.columns


def test_toy_option_panel(toy):
    t, opt = toy
    p = source.option_panel(t, opt, seasons=("SS25",)).set_index("h")
    # store sales 7×3 + 3; online 7 (S) + 2 (M, day 5)
    assert p.loc[0, "store_sales"] == 7 * 3 + 3
    assert p.loc[0, "online_sales"] == 7 + 2
    assert p.loc[0, "sales"] == 24 + 9
    assert p.loc[2, "sales_full_price"] == 9 + 3   # 3 days before the markdown: stores 6 + 3, online 3
    # store_arrivals = initial allocation + replenishment ARRIVING at stores; written to
    # the arrival week
    assert p.loc[0, "store_arrivals"] == 103
    assert p.loc[1, "store_arrivals"] == 12        # left on day 6, arrived on day 8; the one in transit (7) and
    assert p.loc[2, "store_arrivals"] == 0         # outlet / recall / manual transfers do not count
    assert p.loc[0, "dc_stock"] == 150
    assert p.loc[0, "store_stock"] == 0            # on Monday morning the stores are still empty
    assert p.loc[1, "in_stock_stores"] == 2 and p.loc[1, "carrying_stores"] == 2
    assert p["cum_sales"].iloc[-1] == p["sales"].sum()
    assert p["cum_store_arrivals"].iloc[-1] == 115


def test_online_in_str_not_in_allocation(toy):
    """Online sales enter the option panel's sales (the STR share); the cell universe
    (store allocation) has no ONL."""
    t, opt = toy
    cw = source.cell_week(t, opt, ("SS25",))
    assert "ONL" not in set(cw["store_id"])
    store_total = t["sales"].query("store_id != 'ONL'")["units"].sum()
    assert cw["sales"].sum() == store_total
    p = source.option_panel(t, opt, cw, ("SS25",))
    online_total = t["sales"].query("store_id == 'ONL'")["units"].sum()
    assert p["online_sales"].sum() == online_total == 28 + 2
    assert p["sales"].sum() == store_total + online_total
    assert p["carrying_stores"].max() == 2    # ONL is not a carrying store


def test_dc_stock_monday(toy):
    """Summed without filtering to Mondays, the daily dc_stock inflates ~7 times."""
    t, opt = toy
    assert len(t["dc_stock"]) == 28 * 2       # daily
    p = source.option_panel(t, opt, seasons=("SS25",)).set_index("h")
    # the snapshot of Monday h: S 100 - 7h, M 50
    assert [p.loc[h, "dc_stock"] for h in range(4)] == [150, 143, 136, 129]
    daily_total = t["dc_stock"]["units"].sum()
    assert p["dc_stock"].sum() < daily_total / 5


def test_clean_duplicate_and_phantom(toy):
    t, _ = toy
    t = dict(t)
    t["sales"] = pd.concat([t["sales"], t["sales"].iloc[[0]]], ignore_index=True)
    ret = t["sales"].iloc[[1]].assign(units=-1)
    t["sales"] = pd.concat([t["sales"], ret], ignore_index=True)
    phantom = pd.DataFrame({"date": [pd.Timestamp("2025-02-17")], "store_id": ["S9"],
                            "product_id": ["A-S"], "units": [2], "in_stock_days": [7]})
    t["stock"] = pd.concat([t["stock"], phantom], ignore_index=True)
    clean = source.clean(t)
    assert len(clean["sales"]) == len(t["sales"]) - 1          # the return row stays
    assert (clean["sales"]["units"] < 0).sum() == 1
    assert "ONL" in set(clean["sales"]["store_id"])            # online sales are kept
    assert "S9" not in set(clean["stock"]["store_id"])
    assert len(clean["stock"]) == len(t["stock"]) - 1
    # real cells (with arrivals, with sales) stay as they are
    assert len(clean["shipment"]) == len(t["shipment"]) and len(clean["dc_stock"]) == len(t["dc_stock"])


def test_before_date_includes_the_snapshot(toy):
    t, _ = toy
    limit = pd.Timestamp("2025-02-24")
    k = source.before_date(t, limit)
    assert k["sales"]["date"].max() < limit
    assert k["stock"]["date"].max() == limit
    assert k["dc_stock"]["date"].max() == limit


def test_before_date_hides_the_future(toy):
    """An arrival, delivery or quality result after the decision morning is not
    visible."""
    t, _ = toy
    t = dict(t)
    limit = pd.Timestamp("2025-02-17")   # day 7
    k = source.before_date(t, limit)
    # the replenishment leaving on day 6 arrives on day 8: the departure is known, the
    # arrival is not (in transit)
    r = k["shipment"].query("type == 'replenishment' and units == 12")
    assert len(r) == 1 and pd.isna(r["arrival_date"].iloc[0])
    assert k["shipment"]["date"].max() < limit
    assert (k["shipment"]["arrival_date"].dropna() < limit).all()
    assert t["shipment"]["arrival_date"].notna().sum() == 8    # the source is not changed
    # orders: none placed after the limit; one delivered after the limit is not yet
    # delivered
    first = t["purchase_order"].assign(order_date=pd.Timestamp("2025-02-01"),
                                       actual_delivery=pd.Timestamp("2025-02-20"))
    late = t["purchase_order"].assign(order_id="PO2", order_date=pd.Timestamp("2025-02-18"))
    t["purchase_order"] = pd.concat([first, late], ignore_index=True)
    k = source.before_date(t, limit)
    assert set(k["purchase_order"]["order_id"]) == {"PO1"}
    assert k["purchase_order"]["actual_delivery"].isna().all()
    assert k["purchase_order"]["planned_delivery"].notna().all()
    assert len(k["quality_control"]) == 1
    assert source.before_date(t, pd.Timestamp("2025-02-01"))["quality_control"].empty


def test_options_supplier_and_initial_buy(toy):
    t, opt = toy
    o = opt.set_index("option_id").loc["OPT-A"]
    # repeat_order_weeks, moq_per_option, origin (and specialism) from the supplier;
    # the initial buy from the orders
    assert (o["repeat_order_weeks"], o["moq_per_option"], o["origin"], o["specialism"]) == (
        4, 300, "Domestic", "wovens")
    assert o["supplier"] == "Ege Tekstil" and o["initial_order_weeks"] == 12
    assert o["initial_buy"] == 163 + 90
    assert o["selling_weeks"] == pytest.approx(17 / 7)


def test_past_seasons_v4():
    assert source.GAME_SEASONS == ("AW24", "SS25")
    assert source.past_seasons("AW24") == ("SS23", "AW23", "SS24")
    assert source.past_seasons("SS25") == ("SS23", "AW23", "SS24", "AW24")
    assert "AW22" not in source.FULL_SEASONS       # cut in half at the start of the window
    assert "AW25" not in source.FULL_SEASONS       # its markdown is outside the window
    with pytest.raises(ValueError):
        source.past_seasons("AW22")


def test_missing_data_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="lumoda-v4.duckdb"):
        source.load(tmp_path / "missing.duckdb")


@pytest.mark.data
def test_real_panel_sane(data):
    t, opt, cw = data["t"], data["opt"], data["cw"]
    assert (cw["in_stock_days"] <= cw["open_days"]).all()
    assert cw["open_days"].between(0, 7).all()
    assert (cw["sales_full_price"] <= cw["sales"]).all() and (cw["open_full_price"] <= cw["open_days"]).all()
    assert "ONL" not in set(cw["store_id"])
    p = source.option_panel(t, opt, cw)
    assert (p.loc[p["h"] == 0, "store_stock"] == 0).all()
    assert (p["dc_stock"] >= 0).all()
    assert (p["in_stock_stores"] <= p["carrying_stores"]).all()
    assert (p["online_sales"] > 0).any() and (p["sales"] == p["store_sales"] + p["online_sales"]).all()
    # The panel's sales (store + online) equal the launch→exit total of the clean sales
    # table
    o = opt[opt["season_code"].isin(source.FULL_SEASONS)]
    s = t["sales"][t["sales"]["units"] > 0].merge(t["product"][["product_id", "option_id"]]).merge(
        o[["option_id", "launch_date", "exit_date"]])
    s = s[(s["date"] >= s["launch_date"]) & (s["date"] < s["exit_date"])]
    assert p["sales"].sum() == s["units"].sum()
    assert p["online_sales"].sum() == s.loc[s["store_id"] == "ONL", "units"].sum()
    col = o[o["line"] == "Collection"]["option_id"]
    assert set(col) <= set(p["option_id"])


@pytest.mark.data
def test_real_dc_stock_monday(data):
    """The loaded DC stock and the panel come from the raw daily table's Monday
    snapshots."""
    t, opt = data["t"], data["opt"]
    with source.connect() as con:
        days = con.execute("select count(distinct date) from dc_stock").fetchone()[0]
    assert days == 1096                                           # the raw table is daily
    assert t["dc_stock"]["date"].dt.dayofweek.eq(0).all()         # loaded: Mondays only
    p = source.option_panel(t, opt)
    p0 = p[p["h"] == 0].set_index("option_id")["dc_stock"]
    # DC on launch morning = the option's total DC stock that day (not a daily total)
    d = t["dc_stock"].merge(t["product"][["product_id", "option_id", "launch_date"]], on="product_id")
    d = d[d["date"] == d["launch_date"]].groupby("option_id")["units"].sum()
    assert (p0 == d.reindex(p0.index).fillna(0).astype(int)).all()
    assert p0.sum() > 0


@pytest.mark.data
def test_real_initial_buy_and_supplier(data):
    """R2: the published initial buy is there and positive for every option; its
    relation to the plan (~93%) is tested against the engine's plan in Task 4."""
    opt = data["opt"]
    c = opt[opt["season_code"].isin(source.FULL_SEASONS)]
    assert len(c) > 0 and (c["initial_buy"] > 0).all()
    # supplier fields filled for every option (product.supplier_id → supplier)
    for k in ("repeat_order_weeks", "moq_per_option", "origin", "specialism", "initial_order_weeks"):
        assert c[k].notna().all(), k
    assert (c["moq_per_option"] > 0).all() and c["repeat_order_weeks"].between(1, 20).all()


@pytest.mark.data
def test_cleaning_real_data(data):
    shared = source.shared
    with source.connect() as con:
        raw = con.execute("select count(*) from sales").fetchone()[0]
        name = shared.clean_sales(con)
        clean = con.execute(f"select count(*) from {name}").fetchone()[0]
        assert raw - clean == 200                                 # v4 MUKERRER_KAYIT (duplicated rows)
        cells = shared.assortment_cells(con)
        stock_raw = con.execute("select count(*) from stock").fetchone()[0]
        stock_clean = con.execute(
            f"select count(*) from stock s join {cells} c using (store_id, product_id)").fetchone()[0]
        assert stock_raw - stock_clean == 150                     # v4 HAYALET_STOK_KAYDI (phantom stock)
        # the loaded scope, the same row counts as the clean views
        t = data["t"]
        scope = "(select product_id from product where season_code in ('SS23','AW23','SS24','AW24','SS25'))"
        assert len(t["sales"]) == con.execute(
            f"select count(*) from {name} where product_id in {scope}").fetchone()[0]
        assert len(t["stock"]) == con.execute(
            f"select count(*) from stock s join {cells} c using (store_id, product_id) "
            f"where s.product_id in {scope}").fetchone()[0]
