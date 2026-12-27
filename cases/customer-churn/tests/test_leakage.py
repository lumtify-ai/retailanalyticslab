"""The method and list modules do not import the referee; they work with no referee file either."""

import subprocess
import sys


def test_the_methods_do_not_see_the_referee():
    code = ("import sys, customer_churn.data, customer_churn.pareto, customer_churn.methods, customer_churn.lists;"
            "print([m for m in sys.modules if 'referee' in m or m.startswith('perakende_veri')])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_the_features_carry_no_outcome():
    from customer_churn.data import FEATURES
    from customer_churn.methods import SIMPLE
    assert not {o for o in (*FEATURES, *SIMPLE) if "later" in o or o in ("absent", "no", "churned")}
