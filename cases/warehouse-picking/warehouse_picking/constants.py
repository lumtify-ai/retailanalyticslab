"""Constants of the case: scope, arms, measurement assumptions and the leakage lock."""

# --- Scope ----------------------------------------------------------------
# Every day in the window is measured (both ends included). Calibration uses path 0 only; the headline, paths 0–4.
CAL = ("2023-01-02", "2023-12-31")
HEADLINE = ("2024-01-01", "2025-12-29")
PATHS = (0, 1, 2, 3, 4)

ARM_ORDER = ("K0", "K1", "K2", "K3", "K4", "K5")

# --- Measurement assumptions ------------------------------------------------
# Time to sort a line to its order (sec per line) on a tour that picks several orders. It is an assumption of
# the case, not of the data; the sensitivity block measures the same plans again at every value of the grid.
SORTING_SEC = 10.0
SORTING_GRID = (0, 5, 10, 15, 20, 30, 40, 50, 60)
# Most online orders on one tour: in a larger batch a fixed sorting time per line is no longer believable.
MAX_ORDERS = 20
# The margin calibration looks for: both late counts are at most this multiple of Lumoda's.
LATE_MARGIN = 0.80
# When calibration picks the setting with the fewest hours, an hour of the tours that start after the last shift
# has ended counts this much. An assumption: overtime is paid at a 50% premium. The headline measure is raw hours.
OVERTIME_FACTOR = 1.5

# A late online order was released at most this many minutes before its cutoff (the report's bands).
LATE_MIN_EDGES = (1, 2, 3, 5, 10, 15, 30, 60, 120, 240)

# --- Planning assumptions ---------------------------------------------------
# The speed (m/sec) at which a batching arm turns walking into time. It is the planner's round assumption, not a
# measured speed: all it sets is the weight of walking against sorting time.
PLAN_SPEED_M_SEC = 1.0
# Time per line on a tour other than walking (sec): finding the slot, picking, and a share of congestion. It is
# the estimate behind queue priority. It is not hidden truth but a number the warehouse knows from its own records:
# over the tours actually picked in 2023, (total duration − total walking / PLAN_SPEED_M_SEC) / number of lines
# = 37.3, rounded to the nearest 5. The arm code does not read those records.
PLAN_LINE_SEC = 35
# A pool with more orders than this is split in aisle order (a limit on time and memory). It is large enough not to
# split any day's overnight pool: those of the calibration window are below 2,000 and a few days of the headline
# window are close to 2,300; with a limit in between, the two periods would be batched by different methods.
# In the setting that leaves the evening to the next morning (`defer_evening`) the morning pool exceeds this on
# busy days and is split.
POOL_MAX = 3000
# Most rounds of K5's local search. The search stops by itself after a round without a move; every pool of two
# weeks of 2023 finished within 9 rounds.
LOCAL_ROUNDS = 10

# --- Grids ------------------------------------------------------------------
# Written before the calibration run and not changed after the result. K5 has no grid of its own: it takes the
# setting chosen for K4, with `LOCAL_ROUNDS`.
N_GRID = (2, 3, 5, 8, 10, 15, 20)    # K2: batch size
WAVE_GRID_K3 = (15, 30, 60, 120)    # K3: wave interval (min)
WAVE_GRID_K4 = (15, 30, 60)         # K4: wave interval before the cutoff (min)
LAST_GRID = (15, 30, 45, 60)          # K4: how long before the cutoff the last wave closes (min)
EVENING_GRID = (120, 360)              # K4: wave interval after the cutoff (min)
DEFER_GRID = (False, True)          # K4: does an order released after the cutoff stay until the next morning
# The effect of the limit on orders per tour; it selects neither a setting nor the headline.
LIMIT_GRID = (5, 10, 15, 20)
# Samples for the optimality gap (`exact.samples`), from the headline window.
EXACT_SAMPLES = 200
EXACT_SEED = 20261223

# --- Tables the arms see ----------------------------------------------------
TABLES_READ = ("pick_order", "pick_line", "dc_location", "product_dimensions", "shift",
               "picker")

# --- Leakage lock (tests/test_leakage.py) -----------------------------------
# Arm modules use none of these names, whether as a name, an attribute or a string: the actuals tables, the returns
# tables, the hidden truth and the columns that exist only in a measurement. This assignment is the lock's only exception.
FORBIDDEN_NAMES: frozenset[str] = frozenset({
    "picking_actual", "return_arrival", "returns_processing_actual", "hidden_truth",
    "walk_m", "is_overtime", "active_tours", "finish_min", "missed_cutoff",
    "picker_hours", "missed_cutoff_store", "missed_cutoff_online",
})
# The side that builds plans (locked) and the side that measures. Every module of the package is in exactly one.
ARM_MODULES = ("constants", "setting", "inputs", "plan", "arms", "walking", "sequence", "batching",
               "proximity", "cutoff", "local_search", "exact")
MEASURE_MODULES = ("measure", "chunk", "calibration", "runner", "story")
