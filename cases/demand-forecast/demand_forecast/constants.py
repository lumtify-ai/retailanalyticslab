"""The constants of the case. Written before the runs (design §2–§4); they are not tuned to the result."""

# The season forecast → its decision day: the day the season's initial order is placed
DECISION = {"SS24": "2023-07-10", "AW24": "2024-01-15", "SS25": "2024-07-08", "AW25": "2025-01-13"}
PREVIOUS = {"SS24": "SS23", "AW24": "AW23", "SS25": "SS24", "AW25": "AW24"}   # the same season of last year
MEASURED_SEASONS = ("SS24", "AW24", "SS25")   # the seasons completed in the data (headline)
OPEN_SEASON = "AW25"                          # does not close before the data ends: a line of its own, outside the verdict
CONTINUITY = "CONTINUITY"                     # the season code of the products sold all year round
ONLINE = "ONL"                                # the store id of the online channel

# Monthly budget: the months whose last-year counterpart is wholly known on the decision day
MONTHS = {"SS24": ("2024-02", 5), "AW24": ("2024-08", 5), "SS25": ("2025-02", 5), "AW25": ("2025-08", 5)}

PATHS = (0, 1, 2, 3, 4)
DEMAND_SEED_BASE = 20261019       # the customer streams of the other cases

BUY_RATIO = 0.93                  # Lumoda's house rule: initial buy = 93% of the expected demand
TARGET_GROWTH = 1.06              # Lumoda's yearly growth target; used when growth cannot be measured

# Rebuilding demand
MIN_SHARE = 0.10                  # if the goods are on under 10% of the places that carry them, the week's rate is not read
ROUNDS = 5                        # how many times the rate, the store strength and the size share are fitted in turn

# Growth and promotions
LAG = 364                         # the same weekday of the same week of last year
MIN_DAYS = 91                     # with fewer days that have a counterpart a year earlier, growth is not measured
NEIGHBOUR_DAYS = 14               # the neighbouring days a promotion day is compared with (on either side)
