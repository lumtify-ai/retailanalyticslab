"""`constants`: the spec's values exactly (Global Constraints).

Ported from the Turkish `tests/test_sabitler.py`. Added for the English edition: `constants.day_index` (the
world's day axis, which the decision modules cannot take from the generator) is checked against the
generator's own `perakende_veri.v4.takvim.gun_indisi`, the function the Turkish tests use for the same day
numbers (`test_simulasyon.py`, `test_tahmin.py`).
"""

import dataclasses
from datetime import date

import pandas as pd
import pytest
from perakende_veri.v4 import sabitler as v4_constants
from perakende_veri.v4.takvim import gun_indisi

from broken_sizes import constants


def test_values():
    assert constants.TEST_SEASONS == ("AW24", "SS25")
    assert constants.DECISION == {"AW24": date(2024, 12, 9), "SS25": date(2025, 6, 2)}
    assert all(d.weekday() == 0 for d in constants.DECISION.values())      # the decision day is a Monday
    assert constants.SIZE_RATIO == (1, 2, 2, 1, 1) and sum(constants.SIZE_RATIO) == 7
    assert constants.PHYSICAL_TYPES == ("Mall", "High Street")
    assert (constants.SLOW_WINDOW_DAYS, constants.SLOW_THRESHOLD_OPTION, constants.SLOW_THRESHOLD_SKU) == (28, 2, 1)
    assert constants.SLOW_SENSITIVITY == (1, 2, 3)
    assert constants.ARRIVAL_DAYS == 3
    assert constants.GAP_REL == 0.005 and constants.NODE_LIMIT == 200_000
    assert constants.CBC_OPTIONS == ("passC 1", "proximity on", "rins on", "dins on")


def test_cost_packages():
    p = {name: (v.picking_unit_try, v.carriage_route_try, v.wear_rate)
         for name, v in constants.COST_PACKAGES.items()}
    assert p == {"low": (5.0, 300.0, 0.03), "medium": (10.0, 500.0, 0.05), "high": (20.0, 900.0, 0.08)}
    assert all(isinstance(v, constants.CostPackage) for v in constants.COST_PACKAGES.values())
    assert constants.DECISION_PACKAGE == "medium" and constants.DECISION_PACKAGE in constants.COST_PACKAGES


def test_package_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        constants.COST_PACKAGES["medium"].carriage_route_try = 1.0


# ------------------------------------------------------------------ the world's day axis (English edition)


def test_day_zero_is_the_generator_warmup_start():
    assert constants.DAY_ZERO == pd.Timestamp(v4_constants.ISINMA_BASLANGIC).date()
    assert constants.DAY_ZERO.weekday() == 0
    assert constants.day_index(constants.DAY_ZERO) == 0 == gun_indisi(constants.DAY_ZERO)


@pytest.mark.parametrize("season", constants.TEST_SEASONS)
def test_day_index_of_the_decision_day_equals_the_generator(season):
    d = constants.DECISION[season]
    assert constants.day_index(d) == gun_indisi(d)
    assert constants.day_index(constants.DECISION["SS25"]) > constants.day_index(constants.DECISION["AW24"])


@pytest.mark.parametrize("d", ["2022-07-04", "2022-07-03", "2024-02-29", "2024-12-09", "2025-01-02", "2025-02-24",
                               "2025-06-02", "2025-12-29"])
def test_day_index_equals_the_generator_for_every_input_type(d):
    """A `date`, a `Timestamp` and ISO text give the generator's index (a day before day 0 is negative)."""
    expected = gun_indisi(pd.Timestamp(d))
    assert constants.day_index(date.fromisoformat(d)) == expected
    assert constants.day_index(pd.Timestamp(d)) == expected
    assert constants.day_index(d) == expected
    assert isinstance(constants.day_index(d), int)
