"""The arms on a hand-made example; the forecast modules do not see the referee; what comes after the decision day does not change
a forecast."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from demand_forecast import constants as c
from demand_forecast import forecast


def info():
    g = pd.DataFrame({"option_id": list("abcd"), "season": ["SS23", "SS23", "AW23", "AW23"], "subcategory": ["Skirt", "Coat", "Skirt", "Coat"],
                      "sales": [80.0, 100, 90, 200], "returns": [10.0, 0, 5, 20], "demand": [120.0, 110, 100, 260], "initial": [93.0, 93, 93, 186]})
    return forecast.Info("AW24", "2024-01-15", g, pd.Series({"Skirt": 186.0, "Coat": 93.0}), pd.DataFrame(), 1.10, True)


def test_the_arms_by_hand():
    b = info()
    assert forecast.buy("lumoda", b).tolist() == pytest.approx([186, 93])
    assert forecast.buy("last_sales", b).tolist() == pytest.approx([85, 180])          # the same season of last year, net of returns
    assert forecast.buy("last_growth", b).tolist() == pytest.approx([93.5, 198])
    assert forecast.buy("rebuilt", b).tolist() == pytest.approx([0.93 * 110, 0.93 * 286])
    s = 590 / 500                                                                       # rebuilt demand ÷ what the plan implies
    assert forecast.buy("bias", b).tolist() == pytest.approx([186 * s, 93 * s])
    assert forecast.buy("bias_category", b).tolist() == pytest.approx([186 * 220 / 200, 93 * 370 / 300])
    assert forecast.buy("x110", b).tolist() == pytest.approx([204.6, 102.3])
    g = pd.Series({"Skirt": 200.0, "Coat": 200.0})
    assert forecast.buy("oracle", b, g).tolist() == pytest.approx([186, 186])
    assert forecast.buy("oracle_x120", b, g).tolist() == pytest.approx([223.2, 223.2])
    assert forecast.buy("oracle_total", b, g).sum() == pytest.approx(372)


def test_the_forecast_modules_see_neither_the_referee_nor_the_generator():
    code = ("import sys, demand_forecast.data, demand_forecast.demand, demand_forecast.monthly, demand_forecast.forecast;"
            "print([m for m in sys.modules if m in ('demand_forecast.referee', 'demand_forecast.engine') or m.startswith(('perakende_veri', 'initial_allocation'))])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


@pytest.mark.data
def test_a_record_after_the_decision_does_not_change_a_forecast():
    """The sales after the decision day grow tenfold, the stock and DC records after it are emptied; no arm moves."""
    from demand_forecast import data
    con = data.connect()
    T = c.DECISION["AW24"]
    before = forecast.learn(con, "AW24")
    con.execute(f"CREATE TEMP TABLE sales AS SELECT * REPLACE (CASE WHEN date >= DATE '{T}' THEN units * 10 ELSE units END AS units) FROM sales")
    con.execute(f"CREATE TEMP TABLE stock AS SELECT * REPLACE (CASE WHEN date >= DATE '{T}' THEN 0 ELSE in_stock_days END AS in_stock_days) FROM stock")
    con.execute(f"CREATE TEMP TABLE dc_stock AS SELECT * REPLACE (CASE WHEN date >= DATE '{T}' THEN 0 ELSE units END AS units) FROM dc_stock")
    after = forecast.learn(con, "AW24")
    assert con.execute(f"SELECT MAX(units) FROM sales WHERE date >= DATE '{T}'").fetchone()[0] >= 10
    for arm in forecast.METHODS:
        assert np.allclose(forecast.buy(arm, before), forecast.buy(arm, after)), arm


def test_with_a_multiplier_of_one_the_world_is_the_same():
    from perakende_veri.v4.dunya import dunya_kur
    from perakende_veri.v4.magaza import Olcek
    w = dunya_kur(Olcek.KUCUK)
    v = dunya_kur(Olcek.KUCUK, ilk_alim_carpani={o: 1.0 for o in w.optionlar["option_id"]})
    for a, b in zip(w.ilk_siparisler, v.ilk_siparisler):
        assert a["option"] == b["option"] and a["gerceklesen_gun"] == b["gerceklesen_gun"] and np.array_equal(a["adetler"], b["adetler"])
