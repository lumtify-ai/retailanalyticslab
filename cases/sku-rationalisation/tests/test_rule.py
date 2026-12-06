"""`sku_rationalisation.rule`: the bottom ⌊n × depth⌋ options by planned units are cut (multiplier 0), ties by
`option_id` order; the others do not enter the map.

Ported from the Turkish `tests/test_kural.py`."""

import pandas as pd
import pytest

from sku_rationalisation import rule
from sku_rationalisation.constants import DEPTH_SWEEP, RULE_DEPTH


def _candidates(plans: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame({"option_id": list(plans), "subcategory": "Jumper", "price_segment": "mid",
                         "plan_units": list(plans.values())})


def test_rule_depth_and_ties():
    # plan order: O7 (10), O2 = O5 (20, tied), O9 (30), ...; depth 0.3 × 10 = 3 → O7, O2, O5
    a = _candidates({"O9": 30, "O5": 20, "O1": 90, "O2": 20, "O7": 10, "O3": 40, "O4": 50, "O6": 60,
                     "O8": 70, "O0": 80})
    assert rule.cut(a, 0.3) == {"O7": 0.0, "O2": 0.0, "O5": 0.0}
    # the other side of the tie: depth 0.2 → two options; O2 and O5 are tied, option_id order picks O2
    assert rule.cut(a, 0.2) == {"O7": 0.0, "O2": 0.0}
    # the row order does not change the result
    assert rule.cut(a.sample(frac=1, random_state=3), 0.2) == {"O7": 0.0, "O2": 0.0}
    assert rule.cut(a, 0.05) == {}                     # ⌊10 × 0.05⌋ = 0
    assert all(isinstance(k, str) and v == 0.0 for k, v in rule.cut(a, 0.5).items())


def test_rule_10_percent_of_210_is_21():
    a = _candidates({f"O{i:03d}": 1000 - i for i in range(210)})
    cut = rule.cut(a)
    assert RULE_DEPTH == 0.10 and len(cut) == 21
    assert set(cut) == {f"O{i:03d}" for i in range(189, 210)}      # the 21 smallest plans
    assert [len(rule.cut(a, d)) for d in DEPTH_SWEEP] == [10, 21, 42]


def test_rule_depth_range():
    a = _candidates({"O1": 1, "O2": 2})
    for d in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            rule.cut(a, d)
