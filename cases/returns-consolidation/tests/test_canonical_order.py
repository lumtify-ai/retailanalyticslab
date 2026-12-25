"""Where a tie is broken by a return id or a category, the order is the Turkish edition's. The toy warehouse cannot show it: all its products have one colour
and one size."""

import numpy as np
from retail_analytics import order as canonical

from returns_consolidation.inputs import return_rank

# in the Turkish edition BEJ < BRD < SYH and L < M < S; as English text BGE < BLK < BUR and L < M < S < XS
TURKISH_ORDER = ["MDL0001-BGE-L", "MDL0001-BGE-S", "MDL0001-BUR-M", "MDL0001-BLK-M", "MDL0002-BGE-M"]
# K-M001-… sorts before K-M002-…, by date within a store, then by product; K- before O- in Turkish, CS- before O- in English
IDS = [f"CS-S001-20240103-{p}" for p in TURKISH_ORDER] + ["CS-S001-20240104-MDL0001-BGE-L", "CS-S002-20240102-MDL0001-BGE-L", "O-RL000007", "O-RL000012"]


def test_return_ids_sort_as_in_the_turkish_edition():
    assert sorted(IDS) != IDS
    shuffled = [IDS[i] for i in np.random.default_rng(1).permutation(len(IDS))]
    assert [shuffled[i] for i in np.argsort(return_rank(shuffled))] == IDS


def test_the_same_id_gets_the_same_rank():
    assert return_rank(["O-RL000012", IDS[0], "O-RL000012"]).tolist() == [1, 0, 1]


def test_subcategories_with_the_same_units_stand_in_the_turkish_order():
    # Skirt (Etek) comes before Belt (Kemer) in Turkish, after it in English
    assert canonical.sort("subcategory", ["Belt", "Skirt"]) == ["Skirt", "Belt"]
