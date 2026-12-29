"""Reads of the published tables. Every query cuts at the decision day `T`: `T` and after cannot be seen.

Rows come in the Turkish edition's order of ids and labels (`retail_analytics.order`): the sums further on run in the order of the rows.
"""

import numpy as np
import pandas as pd
from retail_analytics import order
from retail_analytics.source import clean_sales, connect

from demand_forecast import constants as c

__all__ = ["connect", "window_cells", "initial_buy", "daily_sales", "promotions", "stores", "option_info", "mfp"]

_OPT = """SELECT x.product_id::VARCHAR product_id, x.option_id::VARCHAR option_id, x.season_code::VARCHAR season, x.subcategory::VARCHAR subcategory,
                 x.category::VARCHAR category, x.size::VARCHAR size, x.launch_date::DATE launch, z.markdown_start::DATE markdown
          FROM product x JOIN season z ON z.season_code::VARCHAR = x.season_code::VARCHAR AND z.wave = x.wave"""


def closed_seasons(con, T: str) -> list[str]:
    """The seasons whose full-price period is wholly in the data and closed before `T`, oldest first."""
    return [r[0] for r in con.execute(f"""
        SELECT season_code::VARCHAR FROM season GROUP BY 1
        HAVING MAX(markdown_start) < DATE '{T}' AND MIN(launch_date) >= (SELECT MIN(date) FROM sales)
        ORDER BY MIN(launch_date)""").fetchall()]


def window_cells(con, seasons, T: str) -> pd.DataFrame:
    """Option × store × size × week: the days on the shelf in the full-price period (from launch to markdown), gross sales, returns.

    `days` is the number of days of the week that opened for trade with stock; for online, the days with stock in the DC. A row whose
    week is cut by the markdown is scaled down by the share of days before the markdown."""
    clean_sales(con)
    s = ",".join(f"'{x}'" for x in seasons)
    return con.execute(f"""
        WITH u AS ({_OPT} WHERE x.season_code::VARCHAR IN ({s})),
        g AS (SELECT s.store_id::VARCHAR store, s.product_id::VARCHAR product_id, s.date::DATE - 7 AS week, s.in_stock_days::DOUBLE AS days
              FROM stock s WHERE s.in_stock_days > 0 AND s.date < DATE '{T}'
              UNION ALL
              SELECT '{c.ONLINE}', product_id::VARCHAR, date_trunc('week', date)::DATE, COUNT(*)::DOUBLE
              FROM dc_stock WHERE units > 0 AND date < DATE '{T}' GROUP BY ALL),
        a AS (SELECT t.store_id::VARCHAR store, t.product_id::VARCHAR product_id, date_trunc('week', t.date)::DATE AS week,
                     SUM(CASE WHEN t.units > 0 THEN t.units ELSE 0 END)::DOUBLE sales, -SUM(CASE WHEN t.units < 0 THEN t.units ELSE 0 END)::DOUBLE returns
              FROM clean_sales t JOIN u ON u.product_id = t.product_id::VARCHAR
              WHERE t.date < DATE '{T}' AND t.date >= u.launch AND t.date < u.markdown GROUP BY ALL),
        b AS (SELECT COALESCE(g.store, a.store) store, COALESCE(g.product_id, a.product_id) product_id, COALESCE(g.week, a.week) AS week,
                     COALESCE(days, 0) AS days, COALESCE(sales, 0) sales, COALESCE(returns, 0) returns
              FROM g FULL JOIN a ON a.store = g.store AND a.product_id = g.product_id AND a.week = g.week)
        SELECT u.*, store, week, days * LEAST(7, date_diff('day', week, markdown)) / 7 AS days, sales, returns,
               date_diff('day', launch, week) // 7 age
        FROM b JOIN u USING (product_id) WHERE week >= launch AND week < markdown
        ORDER BY {order.sql("option_id", "option_id")}, {order.sql("product_id", "product_id")}, {order.sql("store_id", "store")}, week""").df()


def initial_buy(con, seasons) -> pd.DataFrame:
    """Lumoda's initial buy per option. The buy of the season being forecast is the proposal in front of Lumoda on the decision day."""
    s = ",".join(f"'{x}'" for x in seasons)
    return con.execute(f"""
        SELECT u.option_id, any_value(season) season, any_value(subcategory) subcategory, SUM(p.units)::DOUBLE initial
        FROM ({_OPT} WHERE x.season_code::VARCHAR IN ({s})) u JOIN purchase_order p ON p.product_id::VARCHAR = u.product_id AND p.type::VARCHAR = 'initial'
        GROUP BY 1 ORDER BY {order.sql("option_id", "u.option_id")}""").df()


def option_info(con, seasons) -> pd.DataFrame:
    s = ",".join(f"'{x}'" for x in seasons)
    return con.execute(f"""
        SELECT x.option_id::VARCHAR option_id, any_value(x.season_code)::VARCHAR season, any_value(subcategory)::VARCHAR subcategory, any_value(line)::VARCHAR line,
               any_value(price_segment)::VARCHAR segment, any_value(colour)::VARCHAR colour, any_value(fabric)::VARCHAR fabric, any_value(fit)::VARCHAR fit,
               any_value(pattern)::VARCHAR pattern, any_value(gender)::VARCHAR gender, any_value(x.wave)::INTEGER wave, any_value(list_price)::DOUBLE price,
               any_value(date_diff('day', x.launch_date, z.markdown_start))::INTEGER "window"
        FROM product x JOIN season z ON z.season_code::VARCHAR = x.season_code::VARCHAR AND z.wave = x.wave
        WHERE x.season_code::VARCHAR IN ({s}) GROUP BY 1 ORDER BY {order.sql("option_id", "x.option_id::VARCHAR")}""").df()


def daily_sales(con, T: str, gross: bool = False) -> pd.DataFrame:
    """Day × store × category × (continuity or not) net units sold; `gross`: before returns are taken off."""
    clean_sales(con)
    return con.execute(f"""
        SELECT * FROM (
            SELECT t.date::DATE AS date, t.store_id::VARCHAR store, u.category::VARCHAR category, u.season_code::VARCHAR = '{c.CONTINUITY}' continuity,
                   SUM({'GREATEST(t.units, 0)' if gross else 't.units'})::DOUBLE units
            FROM clean_sales t JOIN product u ON u.product_id::VARCHAR = t.product_id::VARCHAR WHERE t.date < DATE '{T}' GROUP BY ALL)
        ORDER BY date, {order.sql("store_id", "store")}, {order.sql("category", "category")}, continuity, units""").df()


def stores(con, T: str) -> pd.DataFrame:
    """The stores and the opening, closure and refurbishment dates decided by day `T`; later decisions cannot be seen."""
    m = con.execute(f"""SELECT store_id::VARCHAR store, type::VARCHAR type, region::VARCHAR region, area_sqm::DOUBLE sqm, opening_date::DATE opening
                        FROM store ORDER BY {order.sql("store_id", "store_id::VARCHAR")}""").df()
    o = con.execute(f"""SELECT store_id::VARCHAR store, event::VARCHAR event, event_date::DATE t, event_end_date::DATE b
                        FROM store_event WHERE decision_date < DATE '{T}'""").df()
    m["opening"] = pd.to_datetime(m["opening"])
    later = (m["opening"] >= pd.Timestamp(T)) & ~m["store"].isin(o.loc[o["event"] == "opening", "store"])
    m = m[~later].reset_index(drop=True)
    k, t = o[o["event"] == "closure"].set_index("store")["t"], o[o["event"] == "refurbishment"].set_index("store")
    m["closing"] = pd.to_datetime(m["store"].map(k))
    m["refit_start"], m["refit_end"] = pd.to_datetime(m["store"].map(t["t"])), pd.to_datetime(m["store"].map(t["b"]))
    return m


def promotions(con) -> pd.DataFrame:
    """The promotion calendar. The coming season's calendar counts as planned on the decision day (the article says so)."""
    k = con.execute(f"""SELECT promotion_id::VARCHAR promotion_id, type::VARCHAR type, start_date "start", end_date "end", scope_category::VARCHAR scope_category,
                               scope_line::VARCHAR scope_line, scope_region::VARCHAR scope_region, discount_rate::DOUBLE rate
                        FROM promotion ORDER BY start_date, {order.sql("promotion_id", "promotion_id::VARCHAR")}""").df()
    k["start"], k["end"] = pd.to_datetime(k["start"]), pd.to_datetime(k["end"])
    return k


def mfp(con) -> pd.DataFrame:
    return con.execute(f"""SELECT * FROM (SELECT month::VARCHAR AS month, CASE WHEN channel::VARCHAR = 'Online' THEN 1 ELSE 0 END channel,
                                                 category::VARCHAR category, SUM(units)::DOUBLE units FROM mfp_plan GROUP BY ALL)
                           ORDER BY month, channel, {order.sql("category", "category")}, units""").df()


def is_open(m: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    """[day, store] bool: open for trade on that day."""
    g = days.to_numpy()[:, None]
    a, k, b, s = (m[col].to_numpy()[None, :] for col in ("opening", "closing", "refit_start", "refit_end"))
    return (g >= a) & (np.isnat(k) | (g < k)) & ~((g >= b) & (g < s))
