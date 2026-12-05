"""The case's constants (spec 2026-10-20-magaza-kumeleme-design, Global Constraints).

Values may change with measurement; a change is written to the register as a Ruling.
This module is neutral: it knows neither `perakende_veri` nor the hidden truth.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

# Decision days: the Friday before the launch of a season's first Collection wave. The
# clusters are built only from the data published up to that day.
DECISION_DAY = pd.Timestamp("2025-02-07")              # SS25 (the game season; the same day as Initial Allocation)
CALIBRATION_DECISION_DAY = pd.Timestamp("2024-02-09")  # SS24 (the calibration season)

HISTORY_WEEKS_THRESHOLD = 26   # a store with fewer selling weeks before the decision day is "new"
FULL_YEAR_WEEKS = 52           # a 12-month revenue from fewer weeks of history is annualised (`rules.net_revenue`)
FEATURE_WEEKS = 104            # feature window: the number of completed weeks before the decision day

GRADE_A = 0.20                 # sales volume grade: the first 20% A, the next 30% B, the rest C (narrative assumption)
GRADE_B = 0.30
K3_MIN = 3                     # a region × grade cell smaller than this merges into the neighbouring grade

K_RANGE = range(3, 11)         # the numbers of clusters tried for the machine-learning clusters
SMALLEST_CLUSTER = 3           # the lower bound of the smallest cluster in choosing k
KMEANS_N_INIT = 50

SEED = 20261020
PATH_COUNT = 5                 # as in Initial Allocation: the demand-seed paths
