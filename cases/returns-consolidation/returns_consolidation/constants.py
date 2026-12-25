"""The constants of the case: the windows, the grid of settings, the time assumptions and the lists of the leakage lock.

The cartons, the walking speed, the time to close a carton, the volume of the cart and the hours the carrier comes are the published constants of the
layer (`engine` holds them under English names); they are not written again here, the module that needs one takes it from there.
"""

from .engine import PATHS  # noqa: F401  (0–4; path 0 is the published world)

# --- Scope ----------------------------------------------------------------
# Both ends included. Calibration is on path 0 only; the four weeks before it are read by the density arm alone. The headline is on every path.
CAL = ("2023-02-13", "2023-12-31")
HEADLINE = ("2024-01-01", "2025-12-29")

# --- Number of zones ---------------------------------------------------------
# Written before the first calibration run and not changed since. The sensitivity values do not enter the choice.
K_GRID = (2, 4, 8, 12, 16)
K_SENSITIVITY = (24, 32)
K_S2 = 16  # the number of occupied aisles in the slotting of the Warehouse Slotting case: there R4 is also measured with this many (information)
DENSITY_DAYS = 28  # the borders of the density arm come from the returns of this many days before

# --- Time assumptions (sec) ------------------------------------------------------
# Both are EXTRA times and neither is a measurement: how much longer it takes, per unit, to put an item into the right one of two or more open cartons at
# the desk than into a single open carton, and to find an item at the shelf in several open cartons than in a single one.
SORTING_SEC = 10.0
SEARCHING_SEC = 10.0
# Sensitivities: sorting that grows with the open cartons (fixed, per carton), closing a carton that goes straight from the desk to the shelf (no tape and
# no reserve label), time per stop at a slot.
GROWING_SORTING = (3.0, 0.5)
DIRECT_CLOSING_SEC = 15.0
STOP_SEC = 10.0
# If the gap between the best two of R2, R3 and R4 is less than this share of the total hours, the report writes "tie".
TIE_SHARE = 0.02

# --- Names shared with the engine ---------------------------------------------------
RETURNS_POINT = "P-RETURNS"  # the returns desk
PLAN_COLUMNS = ("date", "carton_no", "carton_type", "return_id", "units", "target_location_id")
EPS = 1e-6  # tolerance in dm³ and kg at the limits of a carton

# --- The leakage lock (tests/test_leakage.py) ---------------------------------------
# The side that builds the arms (locked) and the side that measures. Every module of the package is in exactly one of them.
ARM_MODULES = ("constants", "inputs", "filling", "zoning", "walking", "arms")
MEASURE_MODULES = ("engine", "measure", "selection", "jobs", "runner", "slotting_s2", "story")
