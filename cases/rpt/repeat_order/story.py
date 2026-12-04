"""The numbers of the story article (article 1) and of Lumoda's current RPT practice (v4).

    done_week     the first Monday a hit option is "done" in the chain
    store_table   store by store on a chosen Monday (sales, in-stock / out-of-stock days, stock)
    rpt_orders    the RPTs Lumoda (Banu's rule) placed: when ordered, when they arrived
    rpt_fate      the fate of those RPT units: did they leave before exit, stay in the DC
                  at exit, flow to the outlet, stay in the DC at the end of the window

The story's choice is in `story_select`; these build the numbers of the chosen scene.
It does not touch the hidden truth (lost sales, true demand): v4 publishes no
lost-sales table, the true demand comes only from the referee (task 10, the report).

"DONE" DEFINITION. In the chain's eyes: on Monday morning less than 2% of the initial
buy is left in the DC AND DC + store stock has fallen below 20% of the initial buy. The
few hundred units left in the stores are mostly broken sizes in slow stores; in the
customer's eyes the product is gone.

RPT FATE (the assignment rule). The DC tells SKUs apart but not batches. The fate of
the RPT units is assigned at option level by FIFO: the goods already in the DC leave
first, the RPT after them; the units in the DC on the exit Monday morning (at most the
RPT units) count as left over from the RPT. The DC serves not only the stores but also
the online customer (online sales are served from the DC); so an RPT unit that left the
DC before exit "left before exit", not "went to a store". In v4 three flows move the DC
after exit: `outlet_transfer` (DC to the outlet stores; the product's end-of-season
route), `recall` (back to the DC from the stores, joins the end of the queue) and the
end-of-window stock. The three buckets of the fate, in FIFO order (RPT = units entered,
i.e. order − quality rejection):

    rpt_to_exit     left the DC after arrival, before exit (store + online):
                    entered − in the DC at exit
    rpt_to_outlet   left the DC with the outlet transfer after exit
    rpt_dc_left     left in the DC at the end of the window
    (total = entered)

FIFO counts the RPT as the last goods out of the DC: the LOWER bound of the RPT that left
before exit. The store share of what left before exit is a range too: the lower bound
`rpt_to_stores_low` = left before exit − online net sales (0 if negative; what is left for
the stores if all online was served from the RPT), the upper bound `rpt_to_stores_high`
= the smaller of left before exit and the total DC-to-store shipments. The batch is
unknown, so it is an uncertainty range; the article says which one it states.

ORDER. Store ties break by name in canonical order, option rows come in canonical
order (`ordering`).
"""

import numpy as np
import pandas as pd

from . import ordering

DONE_DC_SHARE = 0.02
DONE_CHAIN_SHARE = 0.20
DC = "DC"
ONLINE = "ONL"
REPEAT = "repeat"
OUTLET_TRANSFER = "outlet_transfer"
RECALL = "recall"


def done_week(panel: pd.DataFrame, opt: pd.DataFrame) -> pd.Series:
    """Per option the first h (Monday) the "done" condition holds; otherwise NaN."""
    p = panel.merge(opt[["option_id", "initial_buy"]], on="option_id")
    p = p[p["h"] >= 1]
    done = (p["dc_stock"] <= DONE_DC_SHARE * p["initial_buy"]) & (
        p["dc_stock"] + p["store_stock"] <= DONE_CHAIN_SHARE * p["initial_buy"])
    return p[done].groupby("option_id")["h"].min().rename("done_h")


def store_table(t: dict, cw: pd.DataFrame, option_id: str, h: int) -> pd.DataFrame:
    """On the morning of Monday h, per store: sales since launch, in-stock days and
    out-of-stock days (the mean over sizes), in-stock sizes / carried sizes, the stock
    then.

    Store universe: the physical stores that received goods in the option's initial
    allocation (their cell's `initial_allocation` > 0); online (`ONL`) sales are not
    here, they are in the option panel. A store that received goods stays in the table
    even with zero sales. No true demand (referee).
    """
    c = cw[(cw["option_id"] == option_id) & (cw["h"] < h) & (cw["initial_allocation"] > 0)]
    m = c.groupby("store_id").agg(sales=("sales", "sum"))
    cell = c.groupby(["store_id", "product_id"]).agg(in_stock=("in_stock_days", "sum"),
                                                     open=("open_days", "sum"))
    cell = cell.groupby("store_id").mean()
    m["in_stock_days_mean"] = cell["in_stock"]
    m["open_days"] = cell["open"]
    m["out_of_stock_days_mean"] = m["open_days"] - m["in_stock_days_mean"]
    launch = pd.Timestamp(t["product"].loc[t["product"]["option_id"] == option_id, "launch_date"].iloc[0])
    day = launch + pd.Timedelta(days=7 * h)
    cells = c[["store_id", "product_id"]].drop_duplicates()
    st = t["stock"][t["stock"]["date"] == day].merge(cells, on=["store_id", "product_id"])
    m["stock"] = st.groupby("store_id")["units"].sum()
    m["in_stock_sizes"] = st.groupby("store_id")["units"].apply(lambda a: int((a > 0).sum()))
    m["sizes"] = st.groupby("store_id")["units"].size()
    cols = [k for k in ("name", "city", "region", "type") if k in t["store"].columns]
    m = m.join(t["store"].set_index("store_id")[cols])
    for k in ("stock", "in_stock_sizes", "sizes"):
        m[k] = m[k].fillna(0).astype(int)
    m = ordering.sort_index(m, {"store_id": "store_id"})
    return ordering.sort_frame(m, ["sales", ("name", "store_name")], ascending=[False, True]).reset_index()


def rpt_orders(t: dict, opt: pd.DataFrame) -> pd.DataFrame:
    """The RPT orders per option (SKU rows summed); `entered` the units not rejected in
    quality control that entered the DC (0 if not delivered)."""
    r = t["purchase_order"][t["purchase_order"]["type"] == REPEAT].groupby(
        ["order_id", "option_id", "order_date", "planned_delivery", "actual_delivery"],
        dropna=False)["units"].sum().reset_index()
    defective = t["quality_control"].groupby("order_id")["defective"].sum()
    r["rejected"] = r["order_id"].map(defective).fillna(0).astype(int)
    r["entered"] = np.where(r["actual_delivery"].notna(), r["units"] - r["rejected"], 0)
    r = r.merge(opt[["option_id", "season_code", "wave", "origin", "repeat_order_weeks", "launch_date",
                     "markdown_start", "exit_date", "initial_buy"]], on="option_id")
    r["order_h"] = (r["order_date"] - r["launch_date"]).dt.days / 7
    r["arrival_h"] = (r["actual_delivery"] - r["launch_date"]).dt.days / 7
    r["after_markdown"] = r["actual_delivery"] >= r["markdown_start"]
    r["days_before_markdown"] = (r["markdown_start"] - r["actual_delivery"]).dt.days
    r["weeks_before_markdown"] = r["days_before_markdown"] / 7
    return r


def rpt_fate(t: dict, opt: pd.DataFrame, season: str) -> pd.DataFrame:
    """The season's options with an RPT: ordered, entered and their fate in four buckets
    (module note).

    The inputs are v4 flows: `dc_stock` (the exit Monday morning and the window's last
    Monday; the loader reads only Mondays), `shipment` (every unit leaving the DC:
    replenishment, outlet transfer; after the RPT arrived), `recall` (back to the DC from
    the stores on the exit day). FIFO assignment (module note).

    Columns: option_id, rpt (ordered), rejected, rpt_in, arrival, exit_date, dc_at_exit,
    arrival_to_exit_out (DC to stores), online_arrival_to_exit (net online sales),
    out_after_exit (left the DC from the exit day on with the outlet transfer;
    `type == 'outlet_transfer'`: the rare goods leaving with another type after exit do
    not count as outlet, FIFO keeps them in the left-in-DC bucket), recall (back to the
    DC), dc_last (the DC stock on the window's last Monday), rpt_dc_at_exit, rpt_to_exit,
    rpt_to_stores_low, rpt_to_stores_high, rpt_to_outlet, rpt_dc_left.
    """
    r = rpt_orders(t, opt)
    r = r[r["season_code"] == season]
    o = r.groupby("option_id").agg(rpt=("units", "sum"), rejected=("rejected", "sum"), rpt_in=("entered", "sum"),
                                   orders=("order_id", "nunique"),
                                   after_markdown=("after_markdown", "any"),
                                   arrival=("actual_delivery", "min"))
    o = o.join(opt.set_index("option_id")[["exit_date", "initial_buy"]])
    product = t["product"][["product_id", "option_id"]]
    mapping = product[product["option_id"].isin(o.index)]

    dc = t["dc_stock"].merge(mapping, on="product_id")
    at_exit = dc.merge(o[["exit_date"]].reset_index(), on="option_id")
    at_exit = at_exit[at_exit["date"] == at_exit["exit_date"]]
    o["dc_at_exit"] = at_exit.groupby("option_id")["units"].sum().reindex(o.index).fillna(0).astype(int)
    last = dc[dc["date"] == dc["date"].max()]
    o["dc_last"] = last.groupby("option_id")["units"].sum().reindex(o.index).fillna(0).astype(int)

    sv = t["shipment"].merge(mapping, on="product_id").merge(o[["arrival", "exit_date"]].reset_index(),
                                                             on="option_id")
    source_ = sv["source"].astype(str)
    destination = sv["destination"].astype(str)
    from_dc = sv[(source_ == DC) & (destination != DC)]
    between = from_dc[(from_dc["date"] >= from_dc["arrival"]) & (from_dc["date"] < from_dc["exit_date"])]
    after = from_dc[(from_dc["date"] >= from_dc["exit_date"])
                    & (from_dc["type"].astype(str) == OUTLET_TRANSFER)]
    recall = sv[(sv["type"] == RECALL) & (destination == DC) & (sv["date"] >= sv["exit_date"])]
    onl = t["sales"][t["sales"]["store_id"].astype(str) == ONLINE].merge(mapping, on="product_id").merge(
        o[["arrival", "exit_date"]].reset_index(), on="option_id")
    onl = onl[(onl["date"] >= onl["arrival"]) & (onl["date"] < onl["exit_date"])]
    o["online_arrival_to_exit"] = onl.groupby("option_id")["units"].sum().reindex(o.index).fillna(0).astype(int)
    o["arrival_to_exit_out"] = between.groupby("option_id")["units"].sum().reindex(o.index).fillna(0).astype(int)
    o["out_after_exit"] = after.groupby("option_id")["units"].sum().reindex(o.index).fillna(0).astype(int)
    o["recall"] = recall.groupby("option_id")["units"].sum().reindex(o.index).fillna(0).astype(int)

    # FIFO: first the goods already there (P), then the RPT, then what returned to the DC at exit
    o["rpt_dc_at_exit"] = np.minimum(o["rpt_in"], o["dc_at_exit"])
    o["rpt_to_exit"] = o["rpt_in"] - o["rpt_dc_at_exit"]
    before = o["dc_at_exit"] - o["rpt_dc_at_exit"]
    o["rpt_to_outlet"] = np.clip(o["out_after_exit"] - before, 0, o["rpt_dc_at_exit"])
    o["rpt_dc_left"] = o["rpt_dc_at_exit"] - o["rpt_to_outlet"]
    # if the online net sales are negative (more returns than sales) no goods went from
    # the DC to online: counted as 0
    o["rpt_to_stores_low"] = np.maximum(o["rpt_to_exit"] - o["online_arrival_to_exit"].clip(lower=0), 0)
    o["rpt_to_stores_high"] = np.minimum(o["rpt_to_exit"], o["arrival_to_exit_out"])
    o = ordering.sort_index(o, {"option_id": "option_id"})
    return o.reset_index()
