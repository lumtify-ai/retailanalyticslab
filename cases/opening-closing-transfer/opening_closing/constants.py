"""The case's constants. The thresholds were written before the runs; they are not tuned to the result."""

from dataclasses import dataclass

PATHS = (0, 1, 2, 3, 4)           # path 0 is the published world
DEMAND_SEED_BASE = 20261019       # Initial allocation's base: the same paths

# Forecast
RATE_WINDOW = 28                  # the rate of sale comes from the last 28 days
MIN_AGE_DAYS = 14                 # an option younger than this: the plan in place of the rate
MIN_EXPOSURE_DAYS = 7.0           # least days on the shelf (weighted by size share)
SIMILAR_MIN_OPEN_DAYS = 180
SIMILAR_AREA = 0.25

# Decision
CONTINUITY_HORIZON = 28           # continuity products: Lumoda's target (the DC tops up every week)
HORIZON = 56                      # seasonal: the need horizon of the new store and of a receiver, a donor's protection
ROUTE_THRESHOLD = 50              # least units between one pair of stores
REMNANT_OUTLET_DAYS = 56          # with this many days or fewer to the exit, the remnant goes to an outlet

# Sensitivity (path 0 only)
HORIZONS = (28, 56, 84)
ROUTE_THRESHOLDS = (25, 50, 100)

# Lumoda's published markdown policy (a planner knows it): the season's markdown is at least 30%, the outlet starts at 50%
MARKDOWN_RATE = 0.30
OUTLET_RATE = 0.50
OUTLET_DAYS = 84


@dataclass(frozen=True)
class CostPackage:
    """The unit costs of moving goods (the same as Block Transfer's cost packages)."""

    picking_unit_try: float
    carriage_route_try: float
    wear_rate: float              # share of the cost price, each time goods leave a store


PACKAGES = {"low": CostPackage(5.0, 300.0, 0.03), "medium": CostPackage(10.0, 500.0, 0.05), "high": CostPackage(20.0, 900.0, 0.08)}

OPENING, CLOSURE = "opening", "closure"


@dataclass(frozen=True)
class Event:
    """A measured event. Window: [decision day, exit of `season` + OUTLET_DAYS), limited by the end of the data."""

    store: str
    name: str
    kind: str                     # "opening" | "closure"
    season: str
    mid_season: bool = True


EVENTS = {e.store: e for e in (
    Event("S033", "Bursa 2", OPENING, "SS23"),
    Event("S037", "Antalya 1", OPENING, "SS24"),
    Event("S041", "Kocaeli 1", OPENING, "AW24"),
    Event("S044", "Adana 1", OPENING, "AW25"),
    Event("S021", "Ankara 3", OPENING, "AW23", mid_season=False),
    Event("S027", "Izmir 2", OPENING, "SS25", mid_season=False),
    Event("S004", "Istanbul 4", CLOSURE, "AW23"),
    Event("S077", "Kars 1", CLOSURE, "SS24"),
    Event("S006", "Istanbul 6", CLOSURE, "SS24"),
    Event("S005", "Istanbul 5", CLOSURE, "AW24"),
)}
