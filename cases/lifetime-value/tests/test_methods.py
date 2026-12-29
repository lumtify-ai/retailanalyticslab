"""The weekly pick, the table, ties, leakage."""

import subprocess
import sys

import numpy as np
import pandas as pd

from lifetime_value import methods
from lifetime_value.data import BASKET, BEHAVIOUR


def test_the_methods_do_not_see_the_referee():
    code = ("import sys, lifetime_value.data, lifetime_value.pareto, lifetime_value.methods; "
            "print([m for m in sys.modules if 'referee' in m or m.startswith('perakende_veri')])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
    assert not {o for o in (*BASKET, *BEHAVIOUR) if "remaining" in o or o in ("absent", "no", "first_day")}


def test_the_pick_is_made_within_the_week():
    week = pd.Series(["a"] * 5 + ["b"] * 11)
    score = np.r_[[5, 9, 1, 2, 3], np.arange(11)]
    s = methods.pick(score, week)
    assert np.flatnonzero(s).tolist() == [1, 14, 15]
    score[5:] = -score[5:]                                    # next week may change; this week's pick stays
    assert methods.pick(score, week)[:5].tolist() == s[:5].tolist()


def test_the_table_is_the_learning_periods_mean():
    o = pd.DataFrame({"segment": ["entry", "entry", "premium"], "discounted": [True, True, False], "remaining": [10.0, 30.0, 100.0]})
    d = pd.DataFrame({"segment": ["premium", "entry", "mid"], "discounted": [False, True, False]})
    assert methods.cell_value(o, d).tolist() == [100.0, 20.0, 140 / 3]


def test_on_a_tie_the_amount_decides():
    o = pd.DataFrame({"segment": ["premium", "entry"], "discounted": [False, False], "remaining": [100.0, 10.0]})
    d = pd.DataFrame({"segment": ["entry", "premium", "premium", "entry"], "discounted": [False] * 4, "amount": [900.0, 200.0, 300.0, 100.0],
                      "contribution": [1.0] * 4, "pieces": [1] * 4, "dearest": [50.0, 50.0, 40.0, 60.0]})
    p = methods.scores(o, d, with_tree=False)
    order = {k: np.argsort(-p[k]).tolist() for k in ("dearest", "premium", "table")}
    assert order == {"dearest": [3, 0, 1, 2], "premium": [2, 1, 0, 3], "table": [2, 1, 0, 3]}
