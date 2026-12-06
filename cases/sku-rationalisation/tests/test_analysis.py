"""analysis.py: the pure calculations of DISCOVERY, ORACLES and TRANSFER on toy tables; it runs no measurement
(a missing run is `Missing`).

Ported from the Turkish `tests/test_analiz.py`.
"""

import json

import numpy as np
import pandas as pd
import pytest

import analysis
from sku_rationalisation import game


def test_oracle_mechanism():
    """D > q, D < q, ΣD, Σq; the oracle cuts only options with D < q (R14)."""
    D = pd.Series([100, 50, 30, 0], index=["a", "b", "c", "d"])
    q = pd.Series([40, 50, 40, 10], index=["a", "b", "c", "d"])
    d = pd.DataFrame({"option_id": ["a", "b", "c", "d"], "net": [5.0, 1.0, -2.0, 3.0], "cut": [False, False, True, False]})
    k = analysis.oracle_mechanism(D, q, d)
    assert (k["n"], k["d_above_q"], k["d_below_q"], k["total_d"], k["total_q"]) == (4, 1, 2, 180, 140)
    kt = k["oracle_demand"]
    assert kt["cut"] == 1 and kt["net_negative"] == 1 and kt["net_min"] == -2.0 and kt["net_min_option"] == "c"
    assert kt["cut_d_below_q"] is True and kt["net_min_d_below_q"] == -2.0
    d.loc[0, "cut"] = True                       # cutting a D > q option contradicts R14: the flag drops
    assert analysis.oracle_mechanism(D, q, d)["oracle_demand"]["cut_d_below_q"] is False
    assert "oracle_demand" not in analysis.oracle_mechanism(D, q, None)
    with pytest.raises(ValueError, match="option"):
        analysis.oracle_mechanism(D, q, d.iloc[:3])


def test_discovery_season():
    candidates = pd.DataFrame({"option_id": ["a", "b", "c"], "plan_units": [630, 1000, 2000]})
    history = pd.DataFrame({
        "option_id": list("wxyz"), "season_code": ["SS23", "SS23", "AW23", "AW22"],
        "plan_units": pd.array([100, 200, 300, pd.NA], dtype="Int64"), "sales_units_t": [150, 100, 10, 5],
        "closed": [True, True, False, True]})
    k = analysis.discovery_season(candidates, history, "2024-01-15", "2024-08-19")
    assert (k["candidates"], k["plan_total"], k["plan_min"], k["plan_max"]) == (3, 3630, 630, 2000)
    assert k["decision_launch_days"] == 217 and k["decision_day"] == "2024-01-15"
    assert (k["history_options"], k["history_closed"], k["history_open"], k["history_planned_closed"]) == (4, 3, 1, 2)
    assert k["history_seasons"] == {"AW22": {"options": 1, "closed": 1}, "AW23": {"options": 1, "closed": 0},
                                    "SS23": {"options": 2, "closed": 2}}
    assert k["ratio_demand"] == pytest.approx((1.5 + 0.5) / 2) and k["ratio_sales"] == pytest.approx((1.0 + 0.5) / 2)


def test_capacity_diagnosis():
    """The options the MOQ binds (forecast rounded up to 10 < MOQ), the capacity clipped, on a ≥ 99% full
    supplier."""
    opt = pd.DataFrame({"option_id": list("abcde"), "season_code": ["AW24"] * 4 + ["SS25"],
                        "line": ["Collection", "Collection", "Outlet", "Collection", "Collection"]})
    sup = np.array([0, 0, 0, 1, 1])
    capacity = np.array([1000, 5000])            # per supplier, the season capacity in units
    # the generator's diagnosis table keeps its own column names (analysis.capacity_diagnosis's note)
    t = pd.DataFrame({"talep_tahmini": [250.0, 300.0, 445.0, 900.0, 4000.0], "ilk_alim": [300, 300, 400, 900, 4000],
                      "kapasite_kirpildi": [False, False, True, False, False]})
    moq = np.array([300, 300, 300, 600, 600])
    k = analysis.capacity_diagnosis(t, opt, sup, capacity, [300, 300, 400, 900, 4000], "AW24", moq)
    # a: 250 → MOQ 300 binds; supplier 0's AW24 use is 1000/1000 (the Outlet line included) → full; its
    # Collection options are a, b
    assert k == {"initial_buy_same": True, "moq_options": 1, "capacity_clipped": 0, "suppliers": 2,
                 "full_suppliers": 1, "full_options": 2, "fullest": 1.0}
    assert analysis.capacity_diagnosis(t, opt, sup, capacity, [0] * 5, "AW24", moq)["initial_buy_same"] is False


def test_weighted_share():
    error = [{"subcategory": "A", "estimate": 0.1, "truth": 0.3}, {"subcategory": "B", "estimate": 0.2, "truth": 0.2}]
    a = analysis.weighted_share(error, pd.Series({"A": 3.0, "B": 1.0, "C": 9.0}))
    assert a["truth"] == pytest.approx(0.275) and a["estimate"] == pytest.approx(0.125)
    with pytest.raises(ValueError, match="weight"):
        analysis.weighted_share(error, pd.Series({"C": 1.0}))


class _Run:
    def __init__(self, product, truth):
        self._p, self.truth = product, truth

    def table(self, name, columns=None, products=None):
        assert name == "product"
        return self._p[columns]


def test_loss_weight_window_before_the_decision_day():
    product = pd.DataFrame({"product_id": ["1", "2", "3"], "subcategory": ["A", "A", "B"]})
    g = pd.DataFrame({"date": pd.to_datetime(["2023-01-14", "2023-01-15", "2024-01-14", "2024-01-15"]),
                      "product_id": ["1", "2", "3", "1"], "unmet_demand": [100, 5, 7, 1000]})
    w = analysis.loss_weight(_Run(product, g), "2024-01-15")
    assert w.to_dict() == {"A": 5.0, "B": 7.0}            # t − 365 included, t excluded


def test_measure_runs_nothing(tmp_path):
    """The analysis starts no simulation: with no game.json, or no Lumoda run in the cache, `Missing`."""
    setup = game.Setup(scale="small", cache=tmp_path / "runs", output=tmp_path / "output")
    with pytest.raises(analysis.Missing, match="game.json"):
        analysis.measure(setup, discovery=False, transfer=False)
    setup.output.mkdir(parents=True)
    setup.game_path.write_text(json.dumps({"scale": "small", "runs": {"lumoda": {"key": "f" * 64}}}),
                               encoding="utf-8")
    with pytest.raises(analysis.Missing, match="not in the cache: lumoda_ffff"):
        analysis.measure(setup, discovery=False, transfer=False)
    assert not (tmp_path / "runs").exists()


def test_code_digest_stable():
    assert analysis.code_digest() == analysis.code_digest() and len(analysis.code_digest()) == 64
