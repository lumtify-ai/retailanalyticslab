"""`sku_rationalisation.referee`: the measurement window, the oracles' inputs (toy run, SMALL world, `data`).

Ported from the Turkish `tests/test_hakem.py`."""

import numpy as np
import pandas as pd
import pytest
from toy_run import END, START, cut_c1, lumoda, run

from sku_rationalisation import demand_transfer, ordering, referee


def test_window_season_and_outlet_transfer():
    """[earliest launch, latest exit + 84 days): AW24's waves start on 2024-08-19, exit 2025-02-24."""
    assert referee.window(lumoda(), "AW24") == (START, END)


@pytest.mark.parametrize("season", ["AW23", "SS24", "AW25", "aw24"])
def test_window_needs_a_game_season(season):
    with pytest.raises(ValueError):
        referee.window(lumoda(), season)


def test_true_demand_window_and_total():
    """SKU → option total, only in the window: C1's day before the window and C2's day at the window's end
    are outside; a stock-out day's demand (unmet) is in."""
    t = referee.true_demand(lumoda(), "AW24")
    assert t.name == "demand" and t.index.name == "option_id"
    assert t.to_dict() == {"C1": 12 + 4 + 3, "C2": 7, "C3": 2}


def test_true_demand_option_without_rows_is_zero():
    g = [("2024-09-01", "M001", "C1-S", 5, 5, 0)]
    t = referee.true_demand(run(truth_=g), "AW24")
    assert t.to_dict() == {"C1": 5, "C2": 0, "C3": 0}


def test_true_demand_needs_the_lumoda_run():
    """The oracle's input comes from the path's Lumoda run (R-PF2): it is not read from a cutting run."""
    with pytest.raises(ValueError, match="Lumoda"):
        referee.true_demand(cut_c1(), "AW24")


def test_true_share_schema():
    p = referee.true_share()
    assert list(p.columns) == demand_transfer.COLUMNS
    assert p["subcategory"].tolist() == ordering.sort_values(p["subcategory"], "subcategory")
    assert (p["event_count"] == 0).all() and p["event_count"].dtype == np.int64
    assert (p["source"] == "truth").all()
    assert ((p["share"] > 0) & (p["share"] < 1)).all()


def test_moq_excess_small(w, lumoda):
    """The units the MOQ added to Lumoda's initial buy ≥ 0; if > 0 the order is at the supplier's MOQ."""
    f = referee.moq_excess(lumoda, "AW24", w)
    opt = w.options
    aw24 = opt[(opt["season_code"] == "AW24") & (opt["line"] == "Collection")]["option_id"].astype(str)
    assert sorted(f.index) == sorted(aw24)
    assert (f >= 0).all()
    po = lumoda.table("purchase_order", ["type", "option_id", "supplier_id", "units"])
    po = po[po["type"].astype(str) == "initial"]
    units = po.groupby(po["option_id"].astype(str))["units"].sum()
    first = po.drop_duplicates("option_id")
    sup = dict(zip(first["option_id"].astype(str), first["supplier_id"].astype(str)))
    moq = lumoda.table("supplier", ["supplier_id", "moq_per_option"]).set_index("supplier_id")["moq_per_option"]
    for o in f.index[f > 0]:
        assert units[o] == moq[sup[o]]
    print(f"\nSMALL AW24: {int((f > 0).sum())}/{len(f)} options at the MOQ, {int(f.sum())} units over")


@pytest.mark.data
def test_true_share_is_the_substitution_share():
    """`true_share` is the engine's own `IKAME_PAYI` (the substitution share; its subcategories through the
    glossary) and carries every subcategory of the published English v4."""
    from perakende_veri.v4 import sabitler as v4_constants
    from perakende_veri.v4.motor import satis as v4_sales
    from retail_analytics import source as shared_source
    from retail_lab_data import glossary

    if not shared_source.DEFAULT_PATH.exists():
        pytest.skip("no v4 data")
    assert v4_sales.sabitler.IKAME_PAYI is v4_constants.IKAME_PAYI
    g = glossary.load()
    p = referee.true_share()
    assert dict(zip(p["subcategory"], p["share"])) == {
        g.value("urun", "alt_kategori", k): v for k, v in v4_constants.IKAME_PAYI.items()}
    con = shared_source.connect()
    try:
        sub = set(con.execute("select distinct subcategory from product").df()["subcategory"].astype(str))
    finally:
        con.close()
    assert sub == set(p["subcategory"])
    assert isinstance(p, pd.DataFrame)
