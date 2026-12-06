"""The `rule` arm (spec §4): the trade's "cut the tail" practice.

    cut(source.candidates(con, "AW24"))       # {option_id: 0.0}: the bottom 10% by planned units

The season's Collection options are ranked by planned units (Lumoda's initial order units), smallest
first; the bottom ⌊n × depth⌋ options are cut (multiplier 0: they stay in the range but buy no goods;
spec §2). Equal planned units are broken by `option_id` (canonical order, `ordering`; the result does not
depend on the row order). A candidate with 0 planned units raises (cutting it changes nothing; there is
none in the real data). The others' buys do not change: they do not enter the map. The default depth is
`RULE_DEPTH` (21 of 210 options); the report prints `DEPTH_SWEEP` separately.

A decision module: it imports neither `perakende_veri` nor the measurement modules and does not touch the
hidden truth. Pure: it looks only at the table it is given.
"""

import math

import pandas as pd

from sku_rationalisation import ordering
from sku_rationalisation.constants import RULE_DEPTH


def cut(candidates: pd.DataFrame, depth: float = RULE_DEPTH) -> dict[str, float]:
    """The bottom ⌊n × depth⌋ options by planned units → 0.0 (`n` = the number of candidates); ties by
    `option_id`."""
    depth = float(depth)
    if not 0.0 <= depth <= 1.0:        # NaN drops here too
        raise ValueError(f"the depth must be in [0, 1]: {depth!r}")
    if not (candidates["plan_units"] > 0).all():
        raise ValueError("a candidate with 0 planned units (cutting it changes nothing)")
    k = math.floor(len(candidates) * depth + 1e-9)      # against floating point such as 210 × 0.10 = 21.000000000000004
    ranked = candidates.assign(option_id=candidates["option_id"].astype(str))
    ranked = ranked.assign(_o=ordering.rank("option_id", ranked["option_id"])).sort_values(
        ["plan_units", "_o"], kind="mergesort")
    return {o: 0.0 for o in ranked["option_id"].iloc[:k]}
