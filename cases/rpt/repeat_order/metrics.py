"""The arm metrics (spec §4.4), from a run's tables and hidden truth, at option level. A
measurement module: it does not affect a run (`engine.RUN_EXCLUDED`); if its result
enters a policy (the allocation rule chosen in SS24) it goes through that policy's
`parameters`.

    o   = summary(run, "SS25")                      # per option, absolute
    o   = summary(run, "SS25", base=summary(none))  # + differences against the no-RPT arm
    sz  = season_summary(o, oracle=summary(oracle_run, "SS25", base=...))

`run` is an `engine.Run` or an `engine.RunRecord` (`table(name, columns, products)`:
only the season's SKUs are read).

VALUATION. Revenue = the run's realised sales value (`sales.revenue`: markdown,
promotion and transaction discounts included, returns deducted; outlet sales included;
up to the end of the window). Cost = cost price × units ENTERING the DC (initial buy +
RPT; delivered order units − rejected in quality control; rejected goods do not enter
the DC, they go back to the supplier). Stock left at the end of the window is worth 0
(v4 README: exited seasonal stock stays in the DC and never sells again): the profit is
a lower bound.

LOSS (from the hidden truth, `Run.truth`): unmet demand = demand − own sales; the
permanent loss (the customer bought nothing) and the substituted (bought another SKU)
apart. The `_fp` columns are the days before the markdown start (the full-price
period). The recovered loss is the fall in unmet demand against the base (the no-RPT
arm, the same seed).

RPT. `rpt` order units, `rpt_in` entering the DC; `left_at_end` the DC stock on the
window's last day + the shelf stock on the last Monday; `rpt_wasted` =
min(rpt_in, left_at_end): the RPT units left unsold (the RPT counts as the marginal
goods). False alarm: the full-price sales of an option with an RPT rose less than MOQ/2
against the base (the same threshold as the candidate model's label).

A warning on context (the lesson of the replenishment case): an arm may also look
"good" because it sent fewer goods; every summary also carries the units sent to the
stores (`to_stores`) and the in-stock day share of the full-price period
(`in_stock_share_fp`).

ORDER. The option rows come in canonical order (`ordering`): the season totals are
float sums in that order.
"""

import numpy as np
import pandas as pd

from . import ordering, source

DC = "DC"
SUMMARY_COLUMNS = (
    "option_id", "season_code", "wave", "origin", "moq", "cost_price", "markdown_start",
    "initial_buy", "initial_in", "rpt", "rpt_in", "rpt_order_date", "rpt_delivery",
    "sales_fp", "sales_md", "returns", "revenue", "cost", "profit", "to_stores", "in_stock_share_fp",
    "demand", "unmet_demand", "unmet_demand_fp", "substituted", "permanent_loss",
    "left_at_end", "rpt_wasted",
)
DIFF_COLUMNS = ("d_profit", "d_revenue", "d_sales_fp", "d_sales_md", "recovered", "recovered_fp",
                "recovered_permanent", "recovered_substituted", "false_alarm")
INTEGER = ("initial_buy", "initial_in", "rpt", "rpt_in", "sales_fp", "sales_md", "returns", "to_stores",
           "demand", "unmet_demand", "unmet_demand_fp", "substituted", "permanent_loss",
           "left_at_end", "rpt_wasted", "moq")


def _text(df: pd.DataFrame, columns) -> pd.DataFrame:
    return df.assign(**{c: df[c].astype(str) for c in columns if c in df.columns})


def summary(run, season: str, base: pd.DataFrame | None = None, line: str = "Collection") -> pd.DataFrame:
    """Per-option metrics for the season's `line` options (`SUMMARY_COLUMNS`; with
    `base` + `DIFF_COLUMNS`), in canonical option order. See the module note."""
    product = _text(run.table("product", ["product_id", "option_id", "season_code", "line", "wave",
                                          "cost_price", "supplier_id", "launch_date"]),
                    ("product_id", "option_id", "season_code", "line", "supplier_id"))
    u = product[(product["season_code"] == season) & (product["line"] == line)]
    if u.empty:
        raise ValueError(f"summary: no {season} {line} option")
    skus = sorted(u["product_id"])
    mapping = pd.Series(u["option_id"].to_numpy(), index=u["product_id"].to_numpy())
    o = ordering.sort_frame(u.drop_duplicates("option_id"), [("option_id", "option_id")])[
        ["option_id", "season_code", "wave", "cost_price", "supplier_id", "launch_date"]]
    sz = _text(run.table("season", ["season_code", "wave", "markdown_start"]), ("season_code",))
    o = o.merge(sz.drop_duplicates(["season_code", "wave"]), on=["season_code", "wave"], how="left")
    sup = _text(run.table("supplier", ["supplier_id", "origin", "moq_per_option"]), ("supplier_id", "origin"))
    o = o.merge(sup.rename(columns={"moq_per_option": "moq"}), on="supplier_id", how="left")
    o = o.set_index("option_id")
    ids = o.index
    md = pd.to_datetime(o["markdown_start"])
    lan = pd.to_datetime(o["launch_date"])

    def opt(df) -> np.ndarray:
        return df["product_id"].astype(str).map(mapping).to_numpy()

    def total(keys, values) -> np.ndarray:
        series = pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(keys)).sum()
        return series.reindex(ids).fillna(0.0).to_numpy()

    # Orders and quality: the units entering the DC
    po = _text(run.table("purchase_order", ["order_id", "type", "product_id", "order_date",
                                            "actual_delivery", "units"], products=skus),
               ("order_id", "type", "product_id"))
    po = po.assign(option_id=opt(po))
    qc = _text(run.table("quality_control", ["order_id", "defective"]), ("order_id",))
    defective = qc.groupby("order_id")["defective"].sum()
    s = po.groupby("order_id").agg(option_id=("option_id", "first"), type=("type", "first"),
                                   order_date=("order_date", "min"),
                                   delivery=("actual_delivery", "min"), units=("units", "sum"))
    s["entered"] = np.where(s["delivery"].notna(), s["units"] - defective.reindex(s.index).fillna(0), 0)
    result = pd.DataFrame(index=ids)
    initial, rpt = s[s["type"] == source.INITIAL], s[s["type"] == source.REPEAT]
    result["initial_buy"] = total(initial["option_id"], initial["units"])
    result["initial_in"] = total(initial["option_id"], initial["entered"])
    result["rpt"] = total(rpt["option_id"], rpt["units"])
    result["rpt_in"] = total(rpt["option_id"], rpt["entered"])
    r = rpt.groupby("option_id")
    result["rpt_order_date"] = r["order_date"].min().reindex(ids)
    result["rpt_delivery"] = r["delivery"].min().reindex(ids)

    # Sales
    sa = run.table("sales", ["date", "product_id", "units", "revenue"], products=skus)
    so = opt(sa)
    units = sa["units"].to_numpy(float)
    pos = units > 0
    fp = pd.to_datetime(sa["date"]).to_numpy() < md.reindex(so).to_numpy()
    result["sales_fp"] = total(so[pos & fp], units[pos & fp])
    result["sales_md"] = total(so[pos & ~fp], units[pos & ~fp])
    result["returns"] = -total(so[~pos], units[~pos])
    result["revenue"] = total(so, sa["revenue"].to_numpy(float))
    result["cost"] = o["cost_price"].to_numpy(float) * (result["initial_in"] + result["rpt_in"])
    result["profit"] = result["revenue"] - result["cost"]

    # Shipments and shelf
    sv = _text(run.table("shipment", ["source", "destination", "product_id", "units"], products=skus),
               ("source", "destination"))
    out = sv[(sv["source"] == DC) & (sv["destination"] != DC)]
    result["to_stores"] = total(opt(out), out["units"])
    st = run.table("stock", ["date", "product_id", "units", "in_stock_days"], products=skus)
    sto = opt(st)
    stt = pd.to_datetime(st["date"]).to_numpy()
    fph = (stt > lan.reindex(sto).to_numpy()) & (stt <= md.reindex(sto).to_numpy())
    n = total(sto[fph], np.ones(int(fph.sum())))
    result["in_stock_share_fp"] = np.divide(total(sto[fph], st["in_stock_days"].to_numpy(float)[fph]), 7.0 * n,
                                            out=np.full(len(ids), np.nan), where=n > 0)

    # Hidden truth
    g = run.table("truth", ["date", "product_id", "demand", "unmet_demand", "substituted", "permanent_loss"],
                  products=skus)
    go = opt(g)
    gfp = pd.to_datetime(g["date"]).to_numpy() < md.reindex(go).to_numpy()
    for c in ("demand", "unmet_demand", "substituted", "permanent_loss"):
        result[c] = total(go, g[c].to_numpy(float))
    result["unmet_demand_fp"] = total(go[gfp], g["unmet_demand"].to_numpy(float)[gfp])

    # Left at the end of the window
    calendar = pd.to_datetime(run.table("calendar", ["date"])["date"])
    last, last_mon = calendar.max(), calendar[calendar.dt.dayofweek == 0].max()
    ds = run.table("dc_stock", ["date", "product_id", "units"], products=skus)
    ds = ds[pd.to_datetime(ds["date"]).to_numpy() == last.to_datetime64()]
    rs = st[stt == last_mon.to_datetime64()]
    result["left_at_end"] = total(opt(ds), ds["units"]) + total(opt(rs), rs["units"])
    result["rpt_wasted"] = np.minimum(result["rpt_in"], result["left_at_end"])

    d = o.join(result).reset_index()
    for c in INTEGER:
        d[c] = d[c].astype(np.int64)
    d = d[list(SUMMARY_COLUMNS)]
    if base is not None:
        d = _differences(d, base)
    return d


def _differences(d: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    t = base.set_index("option_id").reindex(d["option_id"])
    if t["profit"].isna().any():
        raise ValueError("summary: an option not in the base")
    d = d.copy()

    def diff(c):
        return d[c].to_numpy(float) - t[c].to_numpy(float)

    d["d_profit"], d["d_revenue"] = diff("profit"), diff("revenue")
    d["d_sales_fp"], d["d_sales_md"] = diff("sales_fp"), diff("sales_md")
    d["recovered"] = -diff("unmet_demand")
    d["recovered_fp"] = -diff("unmet_demand_fp")
    d["recovered_permanent"] = -diff("permanent_loss")
    d["recovered_substituted"] = -diff("substituted")
    d["false_alarm"] = (d["rpt"] > 0) & (d["d_sales_fp"] < d["moq"] / 2)
    return d


SUMMED = ("initial_buy", "initial_in", "rpt", "rpt_in", "sales_fp", "sales_md", "returns", "revenue",
          "cost", "profit", "to_stores", "demand", "unmet_demand", "unmet_demand_fp", "substituted",
          "permanent_loss", "left_at_end", "rpt_wasted",
          "d_profit", "d_revenue", "d_sales_fp", "d_sales_md", "recovered", "recovered_fp",
          "recovered_permanent", "recovered_substituted")


def season_summary(o: pd.DataFrame, oracle: pd.DataFrame | None = None) -> dict:
    """The season totals of a `summary` table (those of `SUMMED` present) + counts.

    rpt_options   the number of options with an RPT
    false_alarm   (in a summary with a base) the number of false alarms
    rpt_extra_fp / rpt_extra_md / rpt_str
                  the extra sales of the options with an RPT against the base; extra
                  sales ÷ RPT units entered
    missed        with `oracle` (the oracle arm's summary with a base): the number of
                  options where the arm gave no RPT and the oracle gave one and raised
                  the profit against the base, and the oracle's profit rise on those
                  options (`missed_try`)"""
    k = o.set_index("option_id")
    sz = {c: float(k[c].sum()) for c in SUMMED if c in k.columns}
    sz["option_count"] = int(len(k))
    with_rpt = k["rpt"] > 0
    sz["rpt_options"] = int(with_rpt.sum())
    sz["in_stock_share_fp"] = float(k["in_stock_share_fp"].mean())
    if "false_alarm" in k.columns:
        sz["false_alarm"] = int(k["false_alarm"].sum())
        sz["rpt_extra_fp"] = float(k.loc[with_rpt, "d_sales_fp"].sum())
        sz["rpt_extra_md"] = float(k.loc[with_rpt, "d_sales_md"].sum())
        sz["rpt_str"] = ((sz["rpt_extra_fp"] + sz["rpt_extra_md"]) / sz["rpt_in"]
                         if sz["rpt_in"] > 0 else float("nan"))
    if oracle is not None:
        kh = oracle.set_index("option_id").reindex(k.index)
        gain = kh["d_profit"]
        missed = (~with_rpt) & (kh["rpt"] > 0) & (gain > 0)
        sz["missed"] = int(missed.sum())
        sz["missed_try"] = float(gain[missed].sum())
    return sz


def true_daily(sales: pd.DataFrame, unmet: pd.DataFrame, substitute: pd.DataFrame,
               product: pd.DataFrame, options=None) -> pd.DataFrame:
    """The cell-day true demand (measurement; never given to the estimators):
    `date, store_id, product_id, option_id, demand`, only the rows with positive demand.

        demand = positive sales − substitute received + unmet demand

    sales       the published CLEAN sales (`source.clean_sales`; return rows dropped)
    unmet       the referee table (`referee.read()["unmet_demand"]`; demand − own sales)
    substitute  the referee table (substitute sales in the receiving cell; already in sales)
    product     product_id → option_id
    options     if given, only these options (memory)

    The referee's own sales come from the raw sales; the clean sales differ from it only
    by the dirtying (the duplicated row drops in cleaning)."""
    u = product[["product_id", "option_id"]].drop_duplicates("product_id").astype({"product_id": str,
                                                                                  "option_id": str})
    if options is not None:
        u = u[u["option_id"].isin(set(map(str, options)))]
    chosen = set(u["product_id"])

    def _part(df, column, sign, positive=False):
        d = df[["date", "store_id", "product_id", column]]
        d = d[d["product_id"].astype(str).isin(chosen)]
        if positive:
            d = d[d[column] > 0]
        return pd.DataFrame({"date": pd.to_datetime(d["date"]).to_numpy("datetime64[ns]"),
                             "store_id": d["store_id"].astype(str).to_numpy(),
                             "product_id": d["product_id"].astype(str).to_numpy(),
                             "demand": sign * d[column].to_numpy(np.int64)})

    g = pd.concat([_part(sales, "units", 1, positive=True),
                   _part(substitute, "units", -1),
                   _part(unmet, "unmet_demand", 1)], ignore_index=True)
    g = g.groupby(["date", "store_id", "product_id"], sort=True)["demand"].sum().reset_index()
    g = ordering.sort_frame(g, ["date", ("store_id", "store_id"), ("product_id", "product_id")])
    if (g["demand"] < 0).any():
        raise ValueError(f"true_daily: on {int((g['demand'] < 0).sum())} cell-days the substitute "
                         "received exceeds the sales (are the sales the clean sales?)")
    g = g[g["demand"] > 0].merge(u, on="product_id")
    return g[["date", "store_id", "product_id", "option_id", "demand"]].reset_index(drop=True)
