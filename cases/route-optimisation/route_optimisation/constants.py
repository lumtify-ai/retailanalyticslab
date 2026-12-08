"""The case's constants: scope, arms, the leak lock and the builder's parameters.

The builder's parameters (those spec §7 leaves open) are named here and printed in the report's PARAMETERS
section; a change of value is a Ruling in the log.
"""

# --- Scope ----------------------------------------------------------------
# Calibration: the 2023 Mondays, path 0 only. Headline: the 2024–2025 Mondays, paths 0–4.
CALIBRATION_YEAR = 2023
HEADLINE_YEARS = (2024, 2025)
PATHS = (0, 1, 2, 3, 4)
MONDAY = 0  # pd.Timestamp.dayofweek

ARM_ORDER = ("K0", "K1", "K2", "K3", "K4", "K5")

# --- The plan's vocabulary (the engine's `DEPO` and `parsiyel` through the glossary: codes.tsv location
# DEPO → DC, values.tsv vehicle_type parsiyel → part_load; `engine` translates them back) ----------------
DC = "DC"                # the Gebze node: the one source of routes and of part load
PART_LOAD = "part_load"  # the vehicle_type of a row that is not routed
EPS = 1e-6               # minutes, shares and capacity comparisons

# --- The tables the arms see (spec §4.3) --------------------------------------
# The eight tables the route measurement core reads (the engine's `rota.TABLO_ADLARI` through the
# glossary; an arm module cannot import the engine).
ROUTE_TABLES = ("delivery", "node", "distance", "store_receiving", "vehicle_type", "fleet",
                "driver_rules", "part_load_tariff")
# The fields of ArmInput in this order: the core's tables and Lumoda's plan.
READ_TABLES = ("delivery", "distance", "vehicle_type", "fleet", "store_receiving", "driver_rules",
               "part_load_tariff", "node", "lumoda_route")

# --- Leak lock (rule R4; the Turkish edition's tests/test_sizinti.py) -------------------------------
# The arm modules do not use these names as a name, an attribute or text: the actual tables, the actual
# columns and the hidden truth. This assignment is the lock's one exception. `actual_arrival_date` is the
# Turkish lock's `varis_gunu` (the measured delivery day of lumoda_rota_durak).
FORBIDDEN_NAMES: frozenset[str] = frozenset({
    "lumoda_route_stop", "lumoda_route_cost", "picking_actual", "returns_processing_actual",
    "actual_arrival_date", "actual_arrival_min", "handover_min", "wait_min", "on_time",
    "window_breach", "day_slip", "hidden_truth",
})
# The planning side (locked) and the measuring side. Every module of the package is in exactly one.
ARM_MODULES = ("constants", "settings", "ordering", "inputs", "timing", "plan_check", "arms", "sequence", "window",
               "consolidation", "vehicle", "local_search", "exact")
MEASUREMENT_MODULES = ("engine", "measure", "calibration", "runner", "story")

# --- The builder's parameters: the defaults of Settings ------------------------------
# The margin (min) left before the window closes in the plan. 0: the arm takes the window the engine
# documents as it is; the grid searches the margin in calibration.
MARGIN_MIN = 0
# Planned driving × (1 + margin) ≤ the weekly driving limit. 0: the limit as it is.
DRIVING_MARGIN = 0.0
# The largest stop count for which every order within a trip is enumerated (8! = 40,320); above it, 2-opt.
FULL_ENUMERATION_LIMIT = 8
# The weight of the a-b leg in the savings method (Clarke-Wright's own is 1).
SAVINGS_LAMBDA = 1.0
# The most rounds of the local search.
LOCAL_ROUNDS = 20
# The step of the latest-departure search (min).
DEPARTURE_STEP_MIN = 15

# --- The builder's parameters: grids ---------------------------------------------
# K2 (and Task 8's curve) search the safety margin over these values (min). Lumoda reaches the first stop at
# 06:00, store windows are open 6–8 hours; the grid covers that gap in half-hour steps over the first two
# hours, then in hourly steps up to 6 hours. Fixed before the calibration run.
GRID_MARGIN_MIN = (0, 30, 60, 90, 120, 180, 240, 300, 360)
# The arms are calibrated on the safety margin only (Ruling R30): the driving margin and the savings λ take one
# value, their defaults. R16 already keeps the plan at the driving limit; λ is a shape knob not to be tuned to
# the measurement.
GRID_DRIVING_MARGIN = (DRIVING_MARGIN,)
GRID_SAVINGS_LAMBDA = (SAVINGS_LAMBDA,)

# --- The builder's parameters: report (Task 8; fixed before the run) ---------------------
# The story scene (`story.scene`): cities whose planned driving from the DC to their stores
# (`distance.planned_min`, multiplier 1; the median of the city's stores) is at most this many minutes from
# the daily driving limit (9 hours).
SCENE_NEAR_MIN = 60
# The distant city of the story whose part-load bill is large (spec §5.2).
SCENE_FAR_CITY = "Erzurum"
# The demo Monday (spec §5.4, path 0): the headline Monday on which Lumoda's path-0 TRY is the median (the 53rd
# of 105 days; an ordinary Monday). The report checks the rule again.
DEMO_MONDAY = "2024-07-01"

# --- The builder's parameters: distance to optimum (Task 7, `exact`) ----------------------
# The samples are the (Monday, region) sets of the 2024–2025 Mondays: the sets whose deliveries going by own
# vehicle in K5's full-day plan number MIN..MAX are ordered by (date, region), shuffled with PULP_SEED, and the
# first PULP_SAMPLES are taken (Ruling R26).
PULP_MIN_DELIVERIES = 6
PULP_MAX_DELIVERIES = 12
PULP_SAMPLES = 20
PULP_SEED = 7
# CBC's time limit per sample (s); when it runs out the lower bound is printed.
PULP_TIME_LIMIT_S = 120
