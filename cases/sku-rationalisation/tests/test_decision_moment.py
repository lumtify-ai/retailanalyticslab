"""The decision-moment rule: no sales or stock row on or after `t` (neither its value nor its presence) changes
the output of the five functions or of `model`'s decision-moment inputs (margin, demand ratio). In the toy world
`t` and after are corrupted every way and the output is checked to stay exactly the same. Only `candidates`'
planned units (the initial `purchase_order`) do not depend on the date (spec §4); it is the one table left
uncorrupted.

Ported from the Turkish `tests/test_karar_ani.py`."""

import pandas as pd
from toy import T, connect, tables

from sku_rationalisation import model, source

_SHARE = pd.DataFrame({"subcategory": ["Jumper", "Coat"], "share": [0.25, 0.20], "event_count": [0, 0],
                       "source": ["chain", "chain"]})


def _outputs(con):
    return {"candidates": source.candidates(con, "AW24"),
            "history": source.history(con, T),
            "events": source.stockout_events(con, T),
            "states": source.group_states(con, T),
            "sales": source.daily_sales(con, T),
            # model's decision-moment inputs (margin, demand ratio): from history, through the same gate
            "margin": model.build_inputs(con, "AW24", share=_SHARE).margin.reset_index(),
            "ratio": model.ratio_table(source.history(con, T), ["Jumper", "Coat"])}


def _corrupt(t: dict) -> dict:
    b = {k: v.copy() for k, v in t.items()}
    s, k = b["sales"], b["stock"]
    s_late = s["date"] >= T
    s.loc[s_late, "units"] = s.loc[s_late, "units"] * 7 + 3          # value
    s.loc[s_late, "revenue"] = s.loc[s_late, "revenue"] * 9
    b["sales"] = pd.concat([s[~(s_late & (s["product_id"] == "A2-M"))],     # a row deleted
                            s[s_late].iloc[:5].assign(units=99)],           # a row added (not a duplicate)
                           ignore_index=True)
    k_late = k["date"] >= T
    k.loc[k_late, "units"] = 0                                     # the snapshots on t and after
    b["stock"] = pd.concat([k[~(k_late & (k["store_id"] == "M002"))],
                            pd.DataFrame({"date": [T + pd.Timedelta(days=7)], "store_id": ["M001"],
                                          "product_id": ["B1-S"], "units": [50], "in_stock_days": [7]})
                            .astype(k.dtypes.to_dict())], ignore_index=True)
    v = b["shipment"]
    v["arrival_date"] = v["arrival_date"].where(v["arrival_date"] < T, pd.Timestamp("2099-01-01"))
    new = v.iloc[[0]].copy()
    new["date"] = T + pd.Timedelta(days=1)
    new["arrival_date"] = T + pd.Timedelta(days=2)
    new["units"] = 500
    b["shipment"] = pd.concat([v, new], ignore_index=True)
    return b


def test_after_the_decision_moment_changes_nothing():
    t = tables()
    corrupt = _corrupt(t)
    assert not t["sales"].equals(corrupt["sales"]) and not t["stock"].equals(corrupt["stock"])
    c0, c1 = connect(t), connect(corrupt)
    try:
        a, b = _outputs(c0), _outputs(c1)
    finally:
        c0.close(), c1.close()
    for name in a:
        assert len(a[name]) > 0, name
        pd.testing.assert_frame_equal(a[name], b[name], check_exact=True, obj=name)
        assert a[name].to_csv(index=False) == b[name].to_csv(index=False), name


def test_corrupting_a_row_before_t_changes_the_output():
    """The corrupting tool itself is sensitive: if a sale BEFORE `t` is corrupted the history changes (so the
    test cannot pass empty)."""
    t = tables()
    b = {k: v.copy() for k, v in t.items()}
    before = b["sales"]["date"] < T
    b["sales"].loc[before, "units"] = b["sales"].loc[before, "units"] + 1
    c0, c1 = connect(t), connect(b)
    try:
        assert not source.history(c0, T).equals(source.history(c1, T))
    finally:
        c0.close(), c1.close()


def test_history_does_not_see_an_order_after_t():
    """The past options' plan comes from orders placed before `t`; a record after `t` does not count."""
    t = tables()
    b = {k: v.copy() for k, v in t.items()}
    extra = b["purchase_order"][b["purchase_order"]["option_id"] == "B1"].iloc[[0]].copy()
    extra["order_id"], extra["order_date"], extra["units"] = "PO-X", T + pd.Timedelta(days=3), 999
    b["purchase_order"] = pd.concat([b["purchase_order"], extra], ignore_index=True)
    c0, c1 = connect(t), connect(b)
    try:
        assert source.history(c0, T).equals(source.history(c1, T))
    finally:
        c0.close(), c1.close()
