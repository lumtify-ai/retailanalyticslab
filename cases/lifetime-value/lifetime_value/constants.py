"""The case's constants: paths, measurement windows, the share of the list."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get("LUMODA_LTV_OUTPUT") or ROOT / "output")
_EN = ROOT.parents[1] / "data" / "output" / "en"
DATA = Path(os.environ.get("LUMODA_CRM") or _EN / "crm")
CORE = Path(os.environ.get("LUMODA_RETAIL") or _EN / "retail")
#: The hidden record is extracted by the Customer Churn case (`customer_churn.referee_build`); this case only reads it.
REFEREE = Path(os.environ.get("LUMODA_LTV_REFEREE") or ROOT.parent / "customer-churn" / "output" / "referee")

#: Day 0 = the start of the generator's warm-up (the referee's days become dates with it).
DAY0 = "2022-07-04"

LEARNING = ("2023-01-01", "2023-06-30")
MEASUREMENT = ("2024-07-01", "2024-12-31")
TWO_YEARS = ("2023-01-01", "2023-12-31")
QUARTERS = {"1": ("2024-04-01", "2024-06-30"), "2": ("2024-07-01", "2024-09-30"), "3": ("2024-10-01", "2024-12-31")}

#: The last day: the 364th day after the first purchase. The first day is day 0; the two together make 365 days.
HORIZON = 364
#: Each week Ece picks this share of the newcomers.
SHARE = 0.20
#: A basket is discounted if its discount is more than this share of its undiscounted amount.
DISCOUNT_THRESHOLD = 0.05
WAITS = (0, 7, 30, 60, 90)

SEGMENTS = ("entry", "mid", "premium")
COSTS = (1_500, 2_000, 2_500, 3_000, 3_500, 4_000)          # an assumption: what is paid per customer
GIFTS = (100, 200, 300)                                     # an assumption: what the gift costs
SEED = 20261229
