"""What this case needs from the generator and from the published layers, under English names.

The measurement itself goes through the picking case's adapter (`warehouse_picking.engine`). Here are only the constants of the
generator's logistics layer (`perakende_veri.lojistik.sabitler`) that adapter does not have, and the paths of the two published
tables only this case reads: `slotting` (logistics) and `product` (retail). The slotting side of the case
(`constants.SLOTTING_MODULES`) imports constants from here and nothing else.
"""

from __future__ import annotations

import os
from pathlib import Path

from perakende_veri.lojistik import sabitler as _rules
from warehouse_picking.engine import AISLE_LENGTH_M, DISPATCH_POINT, EN_LAYER, WALK_SPEED

PICK_SLOT_DM3 = _rules.TOPLAMA_GOZ_DM3                        # volume of a pick slot
SLOTTING_PERIOD_STARTS = tuple(_rules.YERLESIM_ARALIK_BASLARI)  # the first days of Lumoda's slotting periods

SLOTTING_FILE = EN_LAYER / "slotting.parquet"
PICKING_ACTUAL_FILE = EN_LAYER / "picking_actual.parquet"
# the English product table of the retail layer; `LUMODA_RETAIL` overrides the folder
PRODUCT_FILE = Path(os.environ.get("LUMODA_RETAIL") or EN_LAYER.parent / "retail") / "product.parquet"

__all__ = ["AISLE_LENGTH_M", "DISPATCH_POINT", "EN_LAYER", "PICKING_ACTUAL_FILE", "PICK_SLOT_DM3", "PRODUCT_FILE", "SLOTTING_FILE",
           "SLOTTING_PERIOD_STARTS", "WALK_SPEED"]
