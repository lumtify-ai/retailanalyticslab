"""The case's constants (spec 2026-10-10-depodan-magazaya-v4, Global Constraints).

The levels and multiples (`BUY_LEVELS`, `CAP_MULTIPLES`) may change with measurement during
execution; a change is written to the log as a Ruling.
"""

from datetime import date
from math import inf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

# Game window: AW25's 18 replenishment Mondays
GAME_START, GAME_END = date(2025, 9, 1), date(2025, 12, 31)
# Calibration window: the previous autumn (one year before the game)
CAL_START, CAL_END = date(2024, 9, 2), date(2024, 12, 31)
# The last day of learning: before the AW25 launch; independent of the buy level
TRAINING_END = date(2025, 8, 17)

# Loose stock share per line when shipping loose (from opened cartons)
LOOSE_SHARE = {"Collection": 0.20, "Outlet": 0.20, "NOS": 0.40, "Basic": 0.40}
LOOSE_TRY_PER_UNIT = 10    # picking cost of a loose unit (TRY / unit)
CARTON_TRY = 20            # picking cost of a carton (TRY / carton)
CAP_RATIO = 0.25           # weekly loose picking cap (a share of weekly sales)

# Scarcity axis: the initial buy level (a fraction of plan) and multiples of the loose
# picking cap
BUY_LEVELS = (0.4, 0.7, 1.0)
CAP_MULTIPLES = (0.4, 0.6, 1.0, 1.6, inf)
# The cap positions of the demo dial
DEMO_CAPS = {"unconstrained": inf, "loose": 1.6, "tight": 0.6}

# Demand paths: path p > 0 has the seed DEMAND_SEED_BASE + p; path 0 is the published
# world (demand seed None)
N_PATHS = 5
DEMAND_SEED_BASE = 20261010
