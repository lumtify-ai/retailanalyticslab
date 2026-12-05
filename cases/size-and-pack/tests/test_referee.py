"""The referee (the hidden `size_shift` and the true size share) and the curve metrics
(`curve_metrics`).

A toy world carries the generator's own (Turkish) hidden store table, as the native world does:
the referee translates its store ids through the glossary (`M001` → `S001`).
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from perakende_veri.v4 import sabitler as v4_constants

from size_and_pack import curve_metrics, referee

S = ["s1", "s2", "s3", "s4", "s5"]


def _world(shift: dict) -> SimpleNamespace:
    """A native-like world: the generator's hidden store table under its own names."""
    return SimpleNamespace(gizli_magaza=pd.DataFrame({"magaza_id": list(shift), "segment": "x",
                                                      "beden_kayma": list(shift.values())}))


def test_shift_and_true_share():
    w = _world({"M002": 1, "M001": 0, "M003": -1, "M004": 2})
    k = referee.shift(w)
    assert list(k.index) == ["S001", "S002", "S003", "S004"]
    assert k.name == "size_shift" and k.index.name == "store_id"
    assert k.to_dict() == {"S001": 0, "S002": 1, "S003": -1, "S004": 1}      # +2 is clipped to +1 in demand
    assert referee.shift(w, clip=False)["S004"] == 2
    g = referee.true_share(w)
    assert list(g.columns) == S and list(g.index) == ["S001", "S002", "S003", "S004"]
    np.testing.assert_allclose(g.loc["S004"], g.loc["S002"])
    np.testing.assert_allclose(g.sum(axis=1), 1.0)
    np.testing.assert_allclose(g.loc["S001"], v4_constants.BEDEN_PAYLARI_ZINCIR, atol=1e-12)   # shift 0 = chain
    mean = g.to_numpy()[:3] @ np.arange(1, 6)
    assert mean[2] < mean[0] < mean[1]                                   # small < medium < large


def test_shift_canonical_store_order():
    """The Turkish edition sorts the store ids as text (M… before ONL); the English ids keep that
    order (ONL last, not before S…)."""
    k = referee.shift(_world({"ONL": 0, "M010": 1, "M002": -1}))
    assert list(k.index) == ["S002", "S010", "ONL"]


def test_shift_world_with_native():
    """A case's English world keeps the generator's world as `native`."""
    w = SimpleNamespace(native=_world({"M001": -1}))
    assert referee.shift(w).to_dict() == {"S001": -1}


def test_true_share_accepts_a_table():
    t = pd.DataFrame({"store_id": ["A", "B"], "size_shift": [1, 1]})
    g = referee.true_share(t)
    np.testing.assert_allclose(g.loc["A"], g.loc["B"])
    with pytest.raises(KeyError):
        referee.shift(pd.DataFrame({"store_id": ["A"]}))


def test_l1_distance():
    idx = pd.Index(["A", "B"], name="store_id")
    t = pd.DataFrame([[0.2] * 5, [0.1, 0.2, 0.4, 0.2, 0.1]], index=idx, columns=S)
    g = pd.DataFrame([[0.1, 0.2, 0.4, 0.2, 0.1]] * 3, index=["A", "B", "C"], columns=S)
    u = curve_metrics.distance(t, g)
    assert list(u.index) == ["A", "B"]
    assert u["A"] == pytest.approx(0.1 + 0 + 0.2 + 0 + 0.1) and u["B"] == pytest.approx(0)
    with pytest.raises(KeyError):
        curve_metrics.distance(g, t)                                  # C has no truth


def test_stability_common_stores():
    a = pd.DataFrame([[0.2] * 5, [0.2] * 5], index=["A", "B"], columns=S)
    b = pd.DataFrame([[0.2] * 5, [0.1, 0.2, 0.4, 0.2, 0.1]], index=["C", "B"], columns=S)
    k = curve_metrics.stability(a, b)
    assert list(k.index) == ["B"] and k["B"] == pytest.approx(0.4)


def test_ari():
    p = pd.Series(["small", "small", "large", "medium"], index=["A", "B", "C", "D"])
    k = pd.Series([-1, -1, 1, 0, 0], index=["A", "B", "C", "D", "E"])
    assert curve_metrics.ari(p, k) == pytest.approx(1.0)
    assert curve_metrics.ari(p, pd.Series([0, 1, 0, 1], index=["A", "B", "C", "D"])) < 0.5
