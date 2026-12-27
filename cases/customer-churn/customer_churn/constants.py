"""The case's constants: paths, measurement dates, thresholds."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
REFEREE = OUTPUT / "referee"
_EN = ROOT.parents[1] / "data" / "output" / "en"
DATA = Path(os.environ.get("LUMODA_CRM") or _EN / "crm")
CORE = Path(os.environ.get("LUMODA_RETAIL") or _EN / "retail")

#: Day 0 = the start of the generator's warm-up (a constant of `perakende_veri`; the referee's days become dates with it).
DAY0 = "2022-07-04"

#: Learning at the end of the year before, measurement at the start of the year after: both look back 365 days and wait 365 days.
LEARNING = "2023-12-31"
MEASUREMENT = "2024-12-31"
HISTORY = 365
HORIZON = 365

#: The common rule: a customer who has not come for this many days counts as gone. Lumoda's data has no churn rule; this one is ours.
RULE_DAYS = 180

#: The length of the calling list (customers).
LIST = 50_000
LISTS = (10_000, 20_000, 50_000, 100_000)

SEED = 20261227
