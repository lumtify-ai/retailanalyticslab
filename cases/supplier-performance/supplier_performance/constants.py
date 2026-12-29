"""The case's constants. Written before the runs (the Turkish edition's design, sections 3 and 4); not tuned after seeing a result."""

DECISION_DATE = "2024-01-01"          # the scorecard sees the records before this day
MEASURED_SEASONS = ("AW24", "SS25")   # the seasons that open after the decision and finish inside the data (the headline)
OPEN_SEASON = "AW25"                  # not finished when the data ends: its own row, no part in the verdict

PATHS = (0, 1, 2, 3, 4)
DEMAND_SEED_BASE = 20261019           # the paths of the other cases
DELIVERY_SEED = 20261227

# Scorecard
LONGEST_DEVIATION = 28                # a delivery planned closer to the decision day than this is left out (a late one would not show yet)
DELIVERY_LEAD = 7                     # an initial order is planned for 7 days before launch (the published calendar)
SCORE_WEIGHTS = {"price": 0.40, "quality": 0.30, "delay": 0.30}   # the 100-point scorecard; a common example, our choice

# Candidate suppliers
MIN_MODELS = 3                        # "proven" in a subcategory = has made at least this many models in it

# The subcategories each value of the published `supplier.specialism` covers
SPECIALISM = {
    "knits": ("T-shirt", "Sweatshirt", "Jumper"), "denim": ("Jeans",), "outerwear": ("Coat", "Jacket", "Trench Coat"),
    "wovens": ("Shirt", "Blouse", "Trousers", "Skirt", "Shorts", "Dress", "Jumpsuit"), "accessories": ("Bag", "Scarf", "Belt"),
}
FIELD = {subcategory: field for field, subcategories in SPECIALISM.items() for subcategory in subcategories}
