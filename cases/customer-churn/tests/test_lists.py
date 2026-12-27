import numpy as np
import pandas as pd
import pytest

from customer_churn import lists as L, methods
from customer_churn.reasons import held_gap
from customer_churn.referee import absence

D = pd.DataFrame({"no": [1, 2, 3, 4], "silence": [200, 300, 10, 190], "net": [100., 50., 1000., 100.], "absent": [1, 0, 0, 1],
                  "later_net": [0., 40., 900., 0.], "visits": [2, 1, 9, 3], "first_last": [60, 0, 160, 4],
                  "tree": [.9, .8, .1, .5]})


def test_the_rules_of_choice():
    assert list(L.pick(D, "rule_longest", 2)) == [1, 0]
    assert list(L.pick(D, "rule_spend", 5)) == [0, 3, 1]         # on a tie the smaller number; ten days of silence cannot get in
    assert list(L.pick(D, "threshold120_spend", 5)) == [0, 3, 1] and list(L.pick(D, "threshold90_spend", 1)) == [0]
    assert list(L.pick(D, "silence_x", 2)) == [0, 3]
    assert list(L.pick(D, "tree_x", 1)) == [2]
    assert set(L.pick(D, "knowing_x", 2)) == {0, 3}


def test_the_measure():
    o = L.measure(D, np.array([0, 1, 3]))
    assert (o["absentees"], o["absentees_net"], o["came_back"], o["came_back_later"], o["came_back_mean"]) == (2, 200, 1, 40, 40)


def test_break_even_by_hand():
    # 60 would not come, 40 come back; one who comes back spends TRY 1,000 net, half of it margin; voucher 100: 40·100 / (60·400)
    assert L.break_even(60, 40, 1000, .5, 100) == pytest.approx(4000 / 24000)
    assert L.break_even(60, 40, 100, .5, 100) == float("inf")


def test_a_control_group_is_around_zero_when_the_effect_is_zero():
    k = L.control(np.r_[np.ones(6000), np.zeros(4000)], 1000, 500, 1)
    assert k["share"] == .4 and k["low"] < 0 < k["high"] and k["high"] < .04


def test_rhythm_by_hand():
    r = methods.rhythm(D, 38)
    assert r == pytest.approx([200 / 60, 300 / 38, 10 / 20, 190 / 7])


def test_the_hidden_absence():
    assert absence(np.array([0.]), np.array([12.]), np.array([1.]), np.array([0.]), 365)[0] == pytest.approx(np.exp(-12))
    assert absence(np.array([1.]), np.array([12.]), np.array([1.]), np.array([0.]), 365)[0] == pytest.approx(1)


def test_the_held_gap_in_a_simpson_case():
    """Looked at raw the arm is better; inside each group it is worse."""
    d = pd.DataFrame({"z": [1] * 110 + [2] * 110, "k": [True] * 10 + [False] * 100 + [True] * 100 + [False] * 10,
                      "s": [1] * 9 + [0] + [1] * 80 + [0] * 20 + [1] * 30 + [0] * 70 + [1] * 2 + [0] * 8})
    raw = d[d.k].s.mean() - d[~d.k].s.mean()
    assert raw < 0 and held_gap(d, ["z"], "k", "s") == pytest.approx(.1)
