import numpy as np

from helpers import view_at
from opening_closing import analysis


def test_the_opening_and_the_closure_moment(w, base):
    view, m = view_at(w, "S037")
    r = analysis.opening_moment(base, view, m)
    assert r["from_dc_56"] <= r["need_56"] and r["shortfall"] == r["need_56"] - r["from_dc_56"]
    assert r["shortfall_surplus_elsewhere"] <= r["shortfall_in_other_stores"] <= r["shortfall"]
    view, m = view_at(w, "S006")
    r = analysis.closure_moment(view, m)
    assert r["stock_seasonal"] + r["stock_continuity"] == view.store_stock[w.cell_store == m].sum()


def test_wape_at_option_level():
    assert analysis._wape(np.array([1.0, 3.0]), np.array([3.0, 1.0]), np.array([0, 0])) == 0
    assert analysis._wape(np.array([1.0, 3.0]), np.array([3.0, 1.0]), np.array([0, 1])) == 1
