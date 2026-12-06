"""The case's constants (spec §0, Global Constraints). A decision module: it does not import
`perakende_veri`.

Values may change with measurement through a Ruling; the task that changes one changes it here and
writes the Ruling into the decision log.
"""

# Test and calibration seasons (spec §0/5, §4.3): every run is a single test season.
TEST_SEASONS = ("AW24", "SS25")
CALIBRATION_SEASONS = ("AW23", "SS24")
LINE = "Collection"

# Lumoda's markdown ladder (spec §0/8): a rate is never taken back.
STEPS = (0.0, 0.20, 0.30, 0.40, 0.50, 0.70)

# Decision window (spec §0/7): the earliest day is max(markdown_day - EARLY_DAYS, launch_day + RPT_LAST_DAY).
EARLY_DAYS = 56          # the earliest before the markdown (8 weeks)
RPT_LAST_DAY = 42        # launch + 42 = the last day of the option's RPT window

CALENDAR_FLOOR = 0.30    # the arm tied to the calendar: at least this rate from the markdown day on

RATE_DAYS = 14           # rate of sale windows (days)
RATE_DAYS_LONG = 28
PATH_COUNT = 5           # game paths (one per demand seed)
DEMAND_SEED_BASE = 20261019    # Initial allocation's
STOCK_BUCKETS = 48       # the DP state: number of stock buckets

# Learning uses the rows before the test season's earliest decision Monday, once (spec §3.1).
# The values equal the minimum of `source.decision_window("free")` (checked by a test).
LEARNING_END = {"AW24": "2024-11-11", "SS25": "2025-05-05"}

# The world's day axis: day 0 = the start of the warm-up (v4 `takvim.gun_indisi`; a Monday). The
# published tables start on 2023-01-01, but the day index counts from this date. The decision
# modules do not import the world, so the constant lives here; `test_source.py` checks it against
# the days of the world's `options`.
DAY_ZERO = "2022-07-04"
