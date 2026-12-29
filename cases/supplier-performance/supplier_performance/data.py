"""The records before the decision day (published tables only). Every query cuts at the decision day `T`."""

import pandas as pd
from retail_analytics import order
from retail_analytics.source import clean_sales, connect

from supplier_performance import constants as c

__all__ = ["connect", "deliveries", "models", "suppliers", "repeat_history", "cost_of_markdown"]


def suppliers(con) -> pd.DataFrame:
    return con.execute("SELECT * FROM supplier ORDER BY supplier_id").df()


def deliveries(con, T: str = c.DECISION_DATE) -> pd.DataFrame:
    """One row per order: the deliveries planned `LONGEST_DEVIATION` days or more before T. `defective` is the number of defective
    units in the whole delivery, not in the sample: the denominator is the units ordered."""
    return con.execute(f"""
        WITH p AS (SELECT order_id::VARCHAR order_id, any_value(type)::VARCHAR type, any_value(option_id)::VARCHAR option_id,
                          any_value(supplier_id)::VARCHAR supplier_id, SUM(units)::BIGINT units,
                          any_value(planned_delivery)::DATE planned, any_value(actual_delivery)::DATE actual
                   FROM purchase_order GROUP BY 1),
        u AS (SELECT option_id::VARCHAR option_id, any_value(subcategory)::VARCHAR subcategory FROM product GROUP BY 1)
        SELECT p.*, u.subcategory, date_diff('day', planned, actual)::INTEGER deviation, k.sample_size, k.defective
        FROM p JOIN u USING (option_id)
        JOIN (SELECT order_id::VARCHAR order_id, sample_size, defective FROM quality_control) k USING (order_id)
        WHERE planned <= DATE '{T}' - {c.LONGEST_DEVIATION} ORDER BY actual, order_id""").df()


def models(con, T: str = c.DECISION_DATE) -> pd.DataFrame:
    """What is known about cost prices: one row per (model, supplier) ordered before T. The colours of a model carry the same cost
    price and do not count as separate evidence."""
    d = con.execute(f"""
        WITH s AS (SELECT option_id::VARCHAR option_id, SUM(units)::BIGINT units FROM purchase_order WHERE order_date < DATE '{T}' GROUP BY 1)
        SELECT model_code::VARCHAR model, supplier_id::VARCHAR supplier_id, any_value(subcategory)::VARCHAR subcategory,
               any_value(fabric)::VARCHAR fabric, any_value(price_segment)::VARCHAR price_segment, any_value(cost_price)::DOUBLE cost,
               COUNT(DISTINCT cost_price) price_count, COUNT(DISTINCT s.option_id) option_count, SUM(s.units / size_count)::BIGINT units
        FROM (SELECT *, COUNT(*) OVER (PARTITION BY option_id) size_count FROM product) u JOIN s ON s.option_id = u.option_id::VARCHAR
        GROUP BY 1, 2 ORDER BY 1, 2""").df()
    if (d["price_count"] != 1).any():
        raise RuntimeError("the colours of one model carry different cost prices")
    return d.drop(columns="price_count")


def _closed_seasons(T: str) -> str:
    """The seasons whose whole life is in the data and that closed before T."""
    return f"""SELECT season_code::VARCHAR FROM season GROUP BY 1
               HAVING MAX(exit_date) < DATE '{T}' AND MIN(launch_date) >= (SELECT MIN(date) FROM sales)"""


def repeat_history(con, T: str = c.DECISION_DATE) -> pd.DataFrame:
    """The Collection options of the closed seasons: the initial buy, the repeat order and the sales it brought.

    `extra_units`: the part of net sales above the sound units of the initial buy (capped at the sound units of the repeat order).
    `extra_price`: the average net unit price after the repeat order arrived. Rows come in the Turkish edition's order of option ids."""
    clean_sales(con)
    return con.execute(f"""
        WITH o AS (SELECT option_id::VARCHAR option_id, any_value(season_code)::VARCHAR season, any_value(wave) wave,
                          any_value(supplier_id)::VARCHAR supplier_id, any_value(cost_price)::DOUBLE cost,
                          any_value(launch_date)::DATE launch FROM product
                   WHERE line::VARCHAR = 'Collection' AND season_code::VARCHAR IN ({_closed_seasons(T)}) GROUP BY 1),
        p AS (SELECT order_id::VARCHAR order_id, any_value(type)::VARCHAR type, any_value(option_id)::VARCHAR option_id,
                     SUM(units) units, any_value(actual_delivery)::DATE actual FROM purchase_order GROUP BY 1),
        k AS (SELECT p.*, units - defective sound FROM p JOIN (SELECT order_id::VARCHAR order_id, defective FROM quality_control) USING (order_id)),
        a AS (SELECT option_id, SUM(CASE WHEN type = 'initial' THEN units ELSE 0 END) initial, SUM(CASE WHEN type = 'initial' THEN sound ELSE 0 END) initial_sound,
                     SUM(CASE WHEN type = 'repeat' THEN units ELSE 0 END) repeat, SUM(CASE WHEN type = 'repeat' THEN sound ELSE 0 END) repeat_sound,
                     MIN(CASE WHEN type = 'repeat' THEN actual END) repeat_day FROM k GROUP BY 1),
        s AS (SELECT u.option_id::VARCHAR option_id, SUM(t.units) sold,
                     SUM(CASE WHEN t.date >= a.repeat_day THEN t.revenue END) / NULLIF(SUM(CASE WHEN t.date >= a.repeat_day THEN t.units END), 0) extra_price
              FROM clean_sales t JOIN product u ON u.product_id = t.product_id JOIN a ON a.option_id = u.option_id::VARCHAR
              WHERE t.date < DATE '{T}' GROUP BY 1)
        SELECT o.*, t.origin::VARCHAR origin, a.initial, a.repeat, s.sold,
               GREATEST(0, LEAST(s.sold - a.initial_sound, a.repeat_sound)) extra_units, COALESCE(s.extra_price, 0) extra_price
        FROM o JOIN a USING (option_id) JOIN s USING (option_id)
        JOIN supplier t ON t.supplier_id::VARCHAR = o.supplier_id ORDER BY {order.sql("option_id", "o.option_id")}""").df()


def cost_of_markdown(con, T: str = c.DECISION_DATE) -> dict:
    """The upper limit of arriving one day late: that day's sales move wholly into the end-of-season markdown.

    loss per day = share sold in the first 28 days ÷ 28 × (average net unit price before − after the markdown) ÷ cost price."""
    clean_sales(con)
    share, before, after, cost = con.execute(f"""
        WITH u AS (SELECT product_id, cost_price, product.launch_date::DATE launch, z.markdown_start::DATE markdown
                   FROM product JOIN season z ON z.season_code::VARCHAR = product.season_code::VARCHAR AND z.wave = product.wave
                   WHERE line::VARCHAR = 'Collection' AND product.season_code::VARCHAR IN ({_closed_seasons(T)}))
        SELECT SUM(CASE WHEN t.date < launch + 28 THEN t.units ELSE 0 END) / SUM(t.units),
               SUM(CASE WHEN t.date < markdown THEN t.revenue END) / SUM(CASE WHEN t.date < markdown THEN t.units END),
               SUM(CASE WHEN t.date >= markdown THEN t.revenue END) / SUM(CASE WHEN t.date >= markdown THEN t.units END),
               SUM(t.units * u.cost_price) / SUM(t.units)
        FROM clean_sales t JOIN u USING (product_id) WHERE t.date < DATE '{T}'""").fetchone()
    return {"first28_share": share, "price_before": before, "price_after": after, "cost": cost, "per_day": share / 28 * (before - after) / cost}
