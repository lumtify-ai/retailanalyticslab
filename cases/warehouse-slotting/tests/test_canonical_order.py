"""Where a tie is broken by product code, the order is the Turkish edition's. The toy warehouse cannot show it: all its products have one colour and one size."""

import pandas as pd

from warehouse_slotting import arms, moving
from warehouse_slotting.slotting import product_order

# in the Turkish edition BEJ < BRD < SYH and L < M < S; as English text BGE < BLK < BUR and L < M < S < XS
TURKISH_ORDER = ["MDL0001-BGE-L", "MDL0001-BGE-S", "MDL0001-BUR-M", "MDL0001-BLK-M", "MDL0002-BGE-M"]


def test_products_sort_as_in_the_turkish_edition():
    assert sorted(TURKISH_ORDER) != TURKISH_ORDER
    shuffled = TURKISH_ORDER[::-1]
    assert [shuffled[i] for i in product_order(shuffled)] == TURKISH_ORDER


def test_ties_in_expected_lines_go_by_it():
    lines = pd.Series([2.0, 2.0, 2.0, 5.0, 2.0], index=TURKISH_ORDER[::-1])
    assert list(arms.most_first(lines)) == ["MDL0001-BGE-S", "MDL0001-BGE-L", "MDL0001-BUR-M", "MDL0001-BLK-M", "MDL0002-BGE-M"]


def test_lumodas_order_and_the_slotting_of_a_day_go_by_it():
    product = pd.DataFrame({"product_id": TURKISH_ORDER[::-1], "subcategory": ["T-shirt", "Belt", "Skirt", "Belt", "Skirt"]})
    # Skirt (Etek) comes before Belt (Kemer) in Turkish, after it in English
    assert list(arms.lumoda_order(product, TURKISH_ORDER)) == ["MDL0001-BGE-L", "MDL0001-BUR-M", "MDL0001-BGE-S", "MDL0001-BLK-M", "MDL0002-BGE-M"]
    day = pd.Timestamp("2024-01-01")
    d = pd.DataFrame({"product_id": TURKISH_ORDER[::-1], "valid_from": day, "valid_to": day, "location_id": list("abcde")})
    assert list(moving._of_day(d, day).index) == TURKISH_ORDER
