"""The case's constants: windows, the settings grid, assumptions, sensitivities.

Tariffs, vehicles, facilities and Lumoda's 830 km limit are the published constants of the layer (`engine`); they are not
written again here.
"""

from .engine import CROSS_DOCK

# --- Scope ----------------------------------------------------------------
# Both ends included, full weeks. The limit, the assignment and the headline network are chosen in CAL and on path 0 only;
# HEADLINE is only measured.
CAL = ("2023-01-02", "2023-12-31")
HEADLINE = ("2024-01-01", "2025-12-28")
# The headline's paths. On one path the sales difference swings by about TRY 1 million (demand shifts the decisions); ten paths
# instead of five.
PATHS = tuple(range(10))

# --- Rules of choice ----------------------------------------------------------
# The grid was written before the first run and does not change afterwards. The choice is the largest limit (km) within
# LIMIT_SHARE of the cheapest.
LIMIT_GRID = (150, 250, 350, 450, 500, 600, 700, 830)
LIMIT_SHARE = 0.02
# There is no winner if the net difference between two networks is less than this share of the corrected cost of Gebze alone.
TIE_SHARE = 0.02
# A store that is late in the unannounced delay: more than this share of its deliveries moved from Lumoda's truck to part load
# (CAL, A2).
LATE_SHARE = 0.5
# The distance limit (km) of the route methods: for each method the cheapest on CAL's Mondays, on a tie the larger.
MONDAY_GRID = (350, 500, 600, 700, 830)
# If an arm ships a number of units further from today's than this, its transport cost is corrected in proportion to the units.
DISPATCH_THRESHOLD = 0.01
# An arm that changes the mean delivery day by less than this counts as gaining no day; the price of a day is not worked out.
DAY_THRESHOLD = 0.005

# --- Ankara as a cross-dock: the case's assumption --------------------------------
# In the data Ankara is a DC with stock. This is the Izmir cross-dock put up in Ankara: the same size, staff, capacity and
# opening cost; only the rent differs (1,000 m² × TRY 150 × 12 months; in Izmir TRY 170).
ANKARA_CROSS_DOCK = {"facility_type": CROSS_DOCK, "annual_fixed_cost_try": 3_960_000.0, "opening_cost_try": 2_800_000.0,
                     "capacity_pallets_per_week": 350.0, "handling_cost_per_pallet_try": 150.0}

# --- Sensitivities and sales -------------------------------------------------------
TARIFF_FACTORS = (1, 1.25, 1.5, 1.75, 2, 2.5, 3)
VOLUME_FACTORS = (1, 2, 3, 5)
DEMAND_SEED_BASE = 20261019  # in sales path 0: None, path p: base + p (the rule of the earlier cases)
