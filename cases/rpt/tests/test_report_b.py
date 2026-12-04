"""report_b.py's pure helpers: the FIFO fate from a run's tables (with the toy), names.
The end-to-end B sections need the real game cache (`report.py`, by hand)."""

import pandas as pd
from test_story import rpt_tables

import report
import report_b
from repeat_order import story


class FakeRun:
    """The `engine.RunRecord` interface: table(name, columns, products); with categorical
    columns (a run's Parquet comes back categorical)."""

    def __init__(self, t: dict):
        self.t = t

    def table(self, name, columns=None, products=None):
        df = self.t[name].copy()
        if products is not None:
            df = df[df["product_id"].astype(str).isin(set(map(str, products)))]
        if columns is not None:
            df = df[list(columns)]
        for c in ("product_id", "store_id", "source", "destination", "type"):
            if c in df.columns:
                df[c] = df[c].astype("category")
        return df.reset_index(drop=True)


def test_run_fate_same_as_published_loader():
    """The run's daily `dc_stock` is filtered to Mondays (as the published loader), sales
    online only, categorical ids go back to text: the result equals `story.rpt_fate`
    exactly."""
    t, opt = rpt_tables()
    expected_t = dict(t)
    d = t["dc_stock"]
    expected_t["dc_stock"] = d[pd.to_datetime(d["date"]).dt.dayofweek == 0].reset_index(drop=True)
    expected = story.rpt_fate(expected_t, opt, "SS25").set_index("option_id").sort_index()
    result = report_b.run_fate(FakeRun(t), opt, "SS25").set_index("option_id").sort_index()
    cols = ["rpt_in", "dc_at_exit", "rpt_dc_at_exit", "rpt_to_exit", "rpt_to_stores_low",
            "rpt_to_stores_high", "rpt_to_outlet", "rpt_dc_left", "dc_last"]
    pd.testing.assert_frame_equal(result[cols], expected[cols])
    assert all(ok for _, ok in report.fifo_checks(result.reset_index(), "toy"))


def test_readable_arm_name():
    assert report_b._name("current|b") == "Banu / b"
    assert report_b._name("recommend|b") == "recommend (LightGBM) / b"
    assert report_b._name("oracle|a") == "oracle / a"
