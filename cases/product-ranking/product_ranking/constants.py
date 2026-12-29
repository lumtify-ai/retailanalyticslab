"""The case's constants: paths, windows, arms."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get("LUMODA_PR_OUTPUT") or ROOT / "output")
_EN = ROOT.parents[1] / "data" / "output" / "en"
CRM = Path(os.environ.get("LUMODA_CRM") or _EN / "crm")
CORE = Path(os.environ.get("LUMODA_RETAIL") or _EN / "retail")

#: Day 0 = the start of the generator's warm-up.
DAY0 = "2022-07-04"

#: The shared history (the published record) and the measurement window.
HISTORY_START = "2023-01-01"
START = "2024-01-01"
END = "2025-12-31"

#: The number of click streams; stream 0 is the seed of the published data.
STREAMS = 5

ARMS = ["lumoda", "random", "clicks", "rate", "corrected", "exploration", "tree", "reserved", "lumoda_sized",
        "corrected_sized", "zip", "zip_clicks", "zip_sized", "multiplied", "oracle", "oracle_sized"]
BASELINE, HEADLINE = "lumoda", "corrected"

#: The lists whose order a method sets (the published `list_name` starts with one of these); `new_in` and `sale` keep their own.
CATEGORY, SEARCH, NEW_IN = "category", "search", "new_in"
#: The line of the seasonal collection.
COLLECTION = "Collection"
