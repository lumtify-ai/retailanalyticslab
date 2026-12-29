"""Rebuilding demand from sales.

    sales = the product's rate in that week × the store's strength × the size's share × the days on the shelf

The three factors are fitted in turn (the maximum-likelihood steps of the multiplicative model). Demand is the rate × every store and
size that carries the product being on the shelf that week. If the goods were on under 10% of the places that carry them, the rate
is not read; the product's level × the season's common curve is used.
"""

import numpy as np
import pandas as pd

from demand_forecast import constants as c
from demand_forecast import ordering


def _code(*s):
    k = pd.MultiIndex.from_arrays(s) if len(s) > 1 else pd.Index(s[0])
    return pd.factorize(k)


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros(np.shape(a), float), where=b > 0)


def factors(d: pd.DataFrame, rounds: int = c.ROUNDS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(week code, week rate, the row's weight = store strength × size share, the fraction of the week on the shelf)."""
    ow, owi = _code(d["option_id"], d["age"])
    mk, mki = _code(d["store"], d["category"])
    bk, bki = _code(d["season"], d["subcategory"], d["size"])
    s = d["sales"].to_numpy(float)
    e = np.maximum(d["days"].to_numpy(float), s > 0) / 7      # with a sale it was on the shelf at least one day
    fm, fb = np.ones(len(mki)), np.ones(len(bki))
    for _ in range(rounds):
        r = _ratio(np.bincount(ow, s), np.bincount(ow, e * fm[mk] * fb[bk]))
        fm = _ratio(np.bincount(mk, s, len(mki)), np.bincount(mk, r[ow] * e * fb[bk], len(mki)))
        fb = _ratio(np.bincount(bk, s, len(bki)), np.bincount(bk, r[ow] * e * fm[mk], len(bki)))
    f = fm[mk] * fb[bk]
    return ow, _ratio(np.bincount(ow, s), np.bincount(ow, e * f)), f, e


def rebuild(d: pd.DataFrame, is_open=None) -> pd.DataFrame:
    """Per option `sales`, `returns`, `demand` (all in units, in the full-price period). `is_open(store, week) -> bool array`: no
    demand is written for a week in which the store is closed."""
    d = d[(d["days"] > 0) | (d["sales"] > 0)].reset_index(drop=True)
    ow, rate, f, e = factors(d)
    d = d.assign(f=f, e=e, h=rate[ow])
    meta = d.groupby("option_id", sort=False).agg(season=("season", "first"), subcategory=("subcategory", "first"), launch=("launch", "first"),
                                                  markdown=("markdown", "first"), sales=("sales", "sum"), returns=("returns", "sum"))
    meta = meta.loc[ordering.sort("option_id", meta.index)]
    # Full shelf: the store × size cells in which the product was seen at least once in the period, in the weeks they were open
    cells = ordering.arrange(d.drop_duplicates(["option_id", "store", "size"]).groupby(["option_id", "store"], as_index=False, sort=False)["f"].sum(),
                             ["option_id", "store"]).reset_index(drop=True)
    days = (pd.to_datetime(meta["markdown"]) - pd.to_datetime(meta["launch"])).dt.days
    tr = pd.DataFrame({"option_id": np.repeat(meta.index, -(-days // 7)), "age": np.concatenate([np.arange(-(-g // 7)) for g in days])})
    tr["fraction"] = np.minimum(1.0, days.loc[tr["option_id"]].to_numpy() / 7 - tr["age"])
    if is_open is None:
        tr["full"] = tr["option_id"].map(cells.groupby("option_id", sort=False)["f"].sum())
    else:
        x = tr.merge(cells, on="option_id")
        week = pd.to_datetime(meta["launch"]).loc[x["option_id"]].to_numpy() + pd.to_timedelta(7 * x["age"].to_numpy(), unit="D")
        x["f"] = np.where(is_open(x["store"].to_numpy(), week), x["f"], 0.0)
        tr = tr.merge(x.groupby(["option_id", "age"], as_index=False, sort=False)["f"].sum().rename(columns={"f": "full"}), on=["option_id", "age"])
    tr["full"] *= tr.pop("fraction")
    h = d.assign(ef=d["e"] * d["f"]).groupby(["option_id", "age"], as_index=False, sort=False).agg(s=("sales", "sum"), ef=("ef", "sum"))
    tr = tr.merge(h, on=["option_id", "age"], how="left").fillna({"s": 0.0, "ef": 0.0})
    tr["season"] = tr["option_id"].map(meta["season"])
    read = tr["ef"] >= c.MIN_SHARE * tr["full"]
    # The common curve: season × age; the option's level against the curve
    o = tr[read].copy()
    level = _ratio_s(o.groupby("option_id", sort=False)["s"].sum(), o.groupby("option_id", sort=False)["ef"].sum())
    o["b"] = o["ef"] * o["option_id"].map(level)
    curve = _ratio_s(o.groupby(["season", "age"])["s"].sum(), o.groupby(["season", "age"])["b"].sum())
    tr["curve"] = curve.reindex(pd.MultiIndex.from_frame(tr[["season", "age"]])).fillna(1.0).to_numpy()
    o = tr[read]
    level = _ratio_s(o.groupby("option_id", sort=False)["s"].sum(), (o["ef"] * o["curve"]).groupby(o["option_id"], sort=False).sum())
    tr["rate"] = np.where(read, _ratio(tr["s"].to_numpy(), tr["ef"].to_numpy()), tr["curve"] * tr["option_id"].map(level).fillna(0.0))
    # The rebuilt demand cannot be under the week's sales
    tr["demand"] = np.maximum(tr["rate"] * tr["full"], tr["s"])
    meta["demand"] = tr.groupby("option_id", sort=False)["demand"].sum()
    meta["shelf_share"] = _ratio_s(tr.groupby("option_id", sort=False)["ef"].sum(), tr.groupby("option_id", sort=False)["full"].sum())
    return meta.reset_index()


def _ratio_s(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b > 0)).fillna(0.0)
