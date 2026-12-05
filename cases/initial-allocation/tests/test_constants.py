"""`initial_allocation.constants`: the values of the Global Constraints, consistent with the
v4 generator's share."""

from perakende_veri.v4 import sabitler as v4

from initial_allocation import constants


def test_lumoda_initial_share_equals_v4():
    assert v4.ILK_DAGITIM_PAYI == constants.LUMODA_INITIAL_SHARE == 0.70


def test_season_and_line():
    assert (constants.GAME_SEASON, constants.CALIBRATION_SEASON, constants.LINE) == ("SS25", "SS24", "Collection")


def test_hold_levels_and_demo():
    assert constants.HOLD_LEVELS == (0.0, 0.15, 0.30, 0.45)
    assert constants.DEMO_HOLD == (0.0, 0.15, 0.30)
    assert set(constants.DEMO_HOLD) <= set(constants.HOLD_LEVELS)


def test_window_and_rate_constants():
    assert constants.EARLY_DAYS == 42
    assert (constants.ROS_HISTORY_DAYS, constants.ROS_TARGET_DAYS) == (14, 28)
    assert constants.UNCERTAINTY_TBAR == 0.30 and constants.CAP_COVERAGE == 1.0


def test_paths_and_seed():
    assert constants.PATH_COUNT == 5 and constants.DEMAND_SEED_BASE == 20261019
