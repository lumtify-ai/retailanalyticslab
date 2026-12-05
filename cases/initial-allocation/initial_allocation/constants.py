"""The case's constants (spec 2026-10-19-ilk-sevkiyat-design, Global Constraints).

Values may change with measurement; a change is written to the decision log as a Ruling.
`LUMODA_INITIAL_SHARE` must equal the v4 generator's `ILK_DAGITIM_PAYI` (checked in a test;
the case code does not import `perakende_veri`).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

GAME_SEASON = "SS25"          # the season whose initial allocation we redistribute
CALIBRATION_SEASON = "SS24"   # the calibration season (closed, from the published data)
LINE = "Collection"           # the game allocates only this line's options

LUMODA_INITIAL_SHARE = 0.70   # Lumoda allocates this share of the initial buy to the stores; the rest stays in the DC

EARLY_DAYS = 42               # early demand window: 6 weeks from launch
EARLY_CUTOFF_DAYS = 29        # early window cutoff = the season's markdown_start - 29 days

HOLD_LEVELS = (0.0, 0.15, 0.30, 0.45)   # share held back in the DC (grid)
DEMO_HOLD = (0.0, 0.15, 0.30)           # levels shown on the demo dial

UNCERTAINTY_TBAR = 0.30       # the turning point of the uncertainty curve
CAP_COVERAGE = 1.0            # cap: a multiple of the forecast early demand

ROS_HISTORY_DAYS = 14         # the in-stock-day rate of the last 14 days
ROS_TARGET_DAYS = 28          # x 28 days

PATH_COUNT = 5                # demand seed paths (path 0 = the published seed, `None`)
DEMAND_SEED_BASE = 20261019
