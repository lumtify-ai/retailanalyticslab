"""Constants of the case: windows, picking methods, the assumption on moving, and the lists of the leakage lock."""

from warehouse_picking.setting import Setting

# --- Scope ----------------------------------------------------------------
# Both ends included; every day in a window is measured. History is only read; calibration uses path 0 only, the headline every path.
HISTORY = ("2023-01-02", "2023-08-20")
CAL = ("2023-08-21", "2023-12-31")
HEADLINE = ("2024-01-01", "2025-12-29")
PATHS = (0, 1, 2, 3, 4)

# --- Picking methods (the Warehouse Picking case, unchanged) --------------
# O: one by one, Lumoda's rule today. F: full cart, plain cutoff priority; its setting is the one that case chose for K5.
METHODS = ("O", "F")
F_SETTING = Setting(wave_min=60, last_min=60, evening_wave_min=120, defer_evening=False, local_rounds=10)
# The headline hours that case published (median of the five paths); the picking hours of S0 must give them exactly.
PUBLISHED_HOURS = {"O": 136365, "F": 85765}

# --- Moving ---------------------------------------------------------------
# Minutes per product; the walk between the two slots is counted separately. An assumption, not a measurement: the grid
# prices the same plans again at other values.
MOVE_MIN = 2.0
MOVE_GRID = (0, 1, 2, 3, 5, 10)
# The stores' initial allocation is picked this many days before the launch: that day the goods are in the warehouse, and
# the profile of a new product starts.
STOCK_LEAD_DAYS = 3

# --- Arms -----------------------------------------------------------------
ARM_ORDER = ("S0", "S1", "S2", "S3", "S4", "S5")
COMPARISON = ("no_moves", "level_only", "foresight")  # not candidates for the headline
# Calibration grids: written before the first calibration run and not changed after it.
ALPHA_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
P_GRID = (1, 2, 4, 8)    # weeks
H_GRID = (14, 28, 56, 0)  # days; 0 is until the end of the period
MAX_SWAPS = 300  # S5: most swaps in one night

# --- Leakage lock (tests/test_leakage.py) ---------------------------------
# The side that builds the slotting (locked) and the side that measures. Every module of the package is in exactly one, except
# `engine`, from which the locked side imports only constants.
SLOTTING_MODULES = ("constants", "slotting", "distance", "moving", "history", "search", "expected", "cost", "arms",
                    "worthwhile", "together")
MEASURE_MODULES = ("chunk", "side", "measure", "calibration", "runner", "story")
