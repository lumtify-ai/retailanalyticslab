"""The case's constants (spec 2026-10-22-beden-paket-design, Global Constraints).

Values may change after measurement; a change is written to the ruling log. This module is
neutral: it knows neither the generator (`perakende_veri`) nor the hidden truth.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

# Decision days: the Friday before a season's first Collection wave launches. The curve and
# the pack are built only from the data published up to that day.
DECISION_DAY = pd.Timestamp("2025-02-07")              # SS25 (the game season; the same day as Initial allocation and Store clustering)
CALIBRATION_DECISION_DAY = pd.Timestamp("2024-02-09")  # SS24 (the calibration season)

SIZE_COUNT = 5                  # sizes per ordered size set (size_order 1..5); one-size sets are left out
PACK_UNITS = 7                  # the total units of a pack
LUMODA_PACK = (1, 2, 2, 1, 1)   # Lumoda's single pack type (the published `pack` table)
CORE_SIZES = (2, 3, 4)          # size_order; at least 1 in every pack
K_LIST = (1, 2, 3, 4)           # number of shared pack patterns

CURVE_WINDOW_WEEKS = 8          # curve: the first weeks after the option's launch
HISTORY_WINDOW_WEEKS = 104      # curve: the last completed weeks before the decision day
CURVE_MIN_UNITS = 500           # readable curve: five-size gross sales in the window of at least this
                                # many units (Ruling R7; set before the results were seen: at 500
                                # units the sampling error of a size share is ~0.02); a store below
                                # it takes the fallback curve as it is

SEED = 20261022
PATH_COUNT = 5                  # as in Initial allocation: demand-seed paths
