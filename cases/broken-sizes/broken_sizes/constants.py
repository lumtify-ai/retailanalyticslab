"""The case's constants (spec §0, Global Constraints). A decision module: it does not import the
generator (`perakende_veri`).

A ruling after measurement may change a value; the task that changes it changes the constant here and
writes the ruling to the log.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

# The test seasons and the single decision moment (spec §0/5): per season, the first Monday of the last
# ~4 weeks before the markdown. Any other season is a `ValueError` (the published data ends on
# 2025-12-29; AW25's markdown is not in the data).
TEST_SEASONS = ("AW24", "SS25")
DECISION = {"AW24": date(2024, 12, 9), "SS25": date(2025, 6, 2)}
LINE = "Collection"

# The world's day axis: day 0 = the start of the warm-up (v4 `takvim.gun_indisi`; a Monday). The decision
# modules do not import the world, so the constant lives here; `tests/test_constants.py` checks `day_index`
# against the generator's `gun_indisi`.
DAY_ZERO = date(2022, 7, 4)


def day_index(d) -> int:
    """The world's day index of a date (a `date`, a `Timestamp` or ISO text)."""
    return (date.fromisoformat(str(d)[:10]) - DAY_ZERO).days

# Size ratio: the single standard pack of every five-size set (the `pack` table). Sizes from smallest
# to largest. One Size (accessories) has one size: a broken size set is not defined for it and it is
# out of scope.
SIZE_RATIO = (1, 2, 2, 1, 1)
STANDARD_SIZE_SET = "One Size"

# The physical store types (Outlet and Online are out of scope).
PHYSICAL_TYPES = ("Mall", "High Street")

# Slow-moving stock (spec §0/2): a 28-day window; the pair or the cell must have been on the shelf for at
# least 28 days (the same condition as Lumoda's manual transfer rule). Non-selling = no sale in the window;
# slow = between 1 and x. x depends on the retailer: 2 at option × store level, 1 at SKU level; the report
# prints the sensitivity for x ∈ SLOW_SENSITIVITY.
SLOW_WINDOW_DAYS = 28
SLOW_THRESHOLD_OPTION = 2
SLOW_THRESHOLD_SKU = 1
SLOW_SENSITIVITY = (1, 2, 3)


@dataclass(frozen=True)
class CostPackage:
    """A transfer's unit costs.

    Picking and carriage are assumptions (no counterpart in the data; the reader picks them on the
    dial). The wear rate is a share of the cost value. A copy of Block transfer's `profit.COST_PACKAGES`
    (that case is read-only here; a test checks the values are equal).
    """
    picking_unit_try: float     # per unit
    carriage_route_try: float   # per route; a route = a distinct (donor, receiver) store pair, over all options
    wear_rate: float            # share of the cost value


COST_PACKAGES = {
    "low": CostPackage(5.0, 300.0, 0.03),
    "medium": CostPackage(10.0, 500.0, 0.05),
    "high": CostPackage(20.0, 900.0, 0.08),
}
DECISION_PACKAGE = "medium"   # the `opt` family decides with this package; the measurement prints all three

# The forecast's arrival assumption (days): a transfer reaches the receiver this many days after the
# decision day.
ARRIVAL_DAYS = 3

# The programs (spec §0/19, Ruling R16): the program narrowed to the routes open in the LP relaxation
# stops at gapRel (0.5%); the node limit is only a safeguard, there is no time limit. CBC options (Task 7
# measurement): one root cut pass, the feasible-solution heuristics (proximity, RINS, DINS) on.
GAP_REL = 0.005
NODE_LIMIT = 200_000
CBC_OPTIONS = ("passC 1", "proximity on", "rins on", "dins on")
