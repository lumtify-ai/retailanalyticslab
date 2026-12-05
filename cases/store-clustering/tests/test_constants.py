"""`store_clustering.constants`: the values of the Global Constraints."""

import pandas as pd
import pytest

from store_clustering import constants


def test_decision_days():
    assert constants.DECISION_DAY == pd.Timestamp("2025-02-07")
    assert constants.CALIBRATION_DECISION_DAY == pd.Timestamp("2024-02-09")
    # both Fridays: the launch the following Monday
    assert constants.DECISION_DAY.weekday() == constants.CALIBRATION_DECISION_DAY.weekday() == 4


def test_thresholds_and_volume_grade():
    assert constants.HISTORY_WEEKS_THRESHOLD == 26
    assert constants.FULL_YEAR_WEEKS == 52
    assert constants.FEATURE_WEEKS == 104
    assert (constants.GRADE_A, constants.GRADE_B) == (0.20, 0.30)
    assert constants.GRADE_A + constants.GRADE_B < 1          # C the rest
    assert constants.K3_MIN == 3


def test_cluster_constants():
    assert list(constants.K_RANGE) == [3, 4, 5, 6, 7, 8, 9, 10]
    assert constants.SMALLEST_CLUSTER == 3 and constants.KMEANS_N_INIT == 50


def test_seed_and_paths():
    assert constants.SEED == 20261020 and constants.PATH_COUNT == 5


@pytest.mark.data
def test_decision_days_fit_the_published_launch():
    """The decision day is 3 days before the launch of the season's first Collection wave (Friday → Monday)."""
    from store_clustering import source
    con = source.connect()
    try:
        first = con.execute("select season_code, min(launch_date) as l from product "
                            "where line = 'Collection' and season_code in ('SS24', 'SS25') "
                            "group by 1").df().set_index("season_code")["l"]
    finally:
        con.close()
    assert first["SS25"] == constants.DECISION_DAY + pd.Timedelta(days=3)
    assert first["SS24"] == constants.CALIBRATION_DECISION_DAY + pd.Timedelta(days=3)
