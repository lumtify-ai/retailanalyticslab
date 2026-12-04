"""Synthetic cell-day frames: the shape of the `features.add` output, without DuckDB.

`frame(...)` builds the daily table's columns (date, store_id, product_id, option_id,
stock_before_sales, gross_sales, net_sales, day_state) and every `features.FEATURES`
column with the same types. A feature not given is neutral: no holiday, no promotion,
no markdown, a continuity product (age_days −1). Scalars spread over every row.
"""

import numpy as np
import pandas as pd

from retail_analytics import stock

_CATEGORICAL = ("store_id", "product_id", "option_id", "promotion_id", "line", "category",
                "subcategory", "price_segment", "store_type", "city", "channel")


def _spread(value, n: int) -> np.ndarray:
    a = np.asarray(value)
    return np.broadcast_to(a, (n,)).copy() if a.ndim == 0 else a


def frame(date, store_id, product_id, gross_sales, *, option_id=None, day_state="in_stock",
          **feature) -> pd.DataFrame:
    date = pd.to_datetime(pd.Series(np.asarray(date))).astype("datetime64[ns]").to_numpy()
    n = len(date)
    store = _spread(np.asarray(store_id, dtype=object), n)
    product = _spread(np.asarray(product_id, dtype=object), n)
    if option_id is None:
        option_id = np.array([u.rsplit("-", 1)[0] for u in product], dtype=object)
    sales = _spread(np.asarray(gross_sales), n).astype("int32")
    day = date.astype("datetime64[D]").astype(np.int64)
    onl = store == "ONL"

    v = {
        "date": date,
        "store_id": store,
        "product_id": product,
        "option_id": _spread(np.asarray(option_id, dtype=object), n),
        "stock_before_sales": np.where(
            _spread(np.asarray(day_state, dtype=object), n) == "out_of_stock", 0, sales + 5),
        "gross_sales": sales,
        "net_sales": sales,
        "day_state": _spread(np.asarray(day_state, dtype=object), n),
        "weekday": ((day + 3) % 7).astype(np.int8),
        "holiday": False, "black_friday": False, "markdown_start_week": False,
        "markdown_rate": 0.0, "promotion_rate": 0.0, "promotion_id": None,
        "age_days": -1, "line": "Basic", "category": "Tops", "subcategory": "Shirt",
        "price_segment": "mid", "size_order": 3, "store_type": np.where(onl, "Online", "Mall"),
        "city": "Istanbul", "area_sqm": 1000, "channel": np.where(onl, "online", "store"),
        "list_price": 500.0, "cost_price": 200.0,
    }
    v.update(feature)
    v = {k: _spread(np.asarray(x, dtype=object) if x is None else x, n) for k, x in v.items()}
    if "discount_rate" not in feature:
        v["discount_rate"] = np.maximum(v["markdown_rate"].astype(float),
                                        v["promotion_rate"].astype(float))

    df = pd.DataFrame({
        "date": v["date"],
        "store_id": v["store_id"], "product_id": v["product_id"], "option_id": v["option_id"],
        "stock_before_sales": v["stock_before_sales"].astype("int32"),
        "gross_sales": v["gross_sales"], "net_sales": v["net_sales"].astype("int32"),
        "day_state": pd.Categorical(v["day_state"], categories=stock.STATES),
        "weekday": v["weekday"].astype(np.int8),
        "holiday": v["holiday"].astype(bool), "black_friday": v["black_friday"].astype(bool),
        "markdown_start_week": v["markdown_start_week"].astype(bool),
        "markdown_rate": v["markdown_rate"].astype(np.float32),
        "promotion_rate": v["promotion_rate"].astype(np.float32),
        "promotion_id": v["promotion_id"],
        "discount_rate": v["discount_rate"].astype(np.float32),
        "age_days": v["age_days"].astype(np.int16),
        "line": v["line"], "category": v["category"], "subcategory": v["subcategory"],
        "price_segment": v["price_segment"], "size_order": v["size_order"].astype(np.int16),
        "store_type": v["store_type"], "city": v["city"],
        "area_sqm": v["area_sqm"].astype(np.int32), "channel": v["channel"],
        "list_price": v["list_price"].astype(np.float32),
        "cost_price": v["cost_price"].astype(np.float32),
    })
    for k in _CATEGORICAL:
        df[k] = df[k].astype("category")
    return df


def combine(*parts: pd.DataFrame) -> pd.DataFrame:
    """Stacks the parts; categorical columns stay categorical with the joint categories."""
    df = pd.concat(parts, ignore_index=True)
    for k in _CATEGORICAL + ("day_state",):
        if df[k].dtype != "category":
            df[k] = df[k].astype("category")
    df["day_state"] = df["day_state"].cat.set_categories(stock.STATES)
    return df
