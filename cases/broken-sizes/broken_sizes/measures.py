"""Broken-size and slow-moving stock measures (spec §0, R1 and R2). Plain pandas/numpy; both the
decision and the measurement side import it.

**Broken size:** a size in the size ratio with zero stock in the store. **Net broken-size rate** = broken
sizes ÷ number of sizes; a (store, option) pair above zero is a **broken pair**. **Gross broken-size rate**
= Σ max(0, ratio − stock) ÷ Σ ratio (missing units; a size below its ratio but not at zero enters the gross
rate, not the net). **Narrow broken** is Block transfer's definition: one of the middle sizes (order 2–4)
is at zero.

Aggregate rates are taken over the stocked pairs (Σ numerator ÷ Σ denominator, not the mean of the pair
rates); a pair with zero stock enters no denominator.

**Slow-moving stock:** by the window's (28 days) sales `non_selling` (0), `slow` (1 to the threshold),
`selling`; a pair on the shelf for less than the window counts as `new`, neither slow nor non-selling.
"""

import numpy as np
import pandas as pd

from broken_sizes import constants, ordering

_SIZE_ORDERS = (1, 2, 3, 4, 5)
_MIDDLE_ORDERS = (2, 3, 4)   # Block transfer's narrow definition


def pair_table(cells: pd.DataFrame, size_ratio: tuple[int, ...] = constants.SIZE_RATIO) -> pd.DataFrame:
    """Broken-size measures per stocked (store, option) pair.

    `cells` [store_id, option_id, size_order, stock] (extra columns ignored); sizes 1–5, a missing size
    row is zero stock. Output [store_id, option_id, stock, sizes, broken_sizes, missing_units,
    ratio_units, net, gross, broken, narrow_broken], pairs in canonical (store_id, option_id) order;
    `stock` is the pair's total units, a pair with zero stock is left out.
    """
    if len(size_ratio) != len(_SIZE_ORDERS):
        raise ValueError(f"the size ratio has {len(_SIZE_ORDERS)} sizes: {size_ratio}")
    if len(cells) and not cells.size_order.isin(_SIZE_ORDERS).all():
        raise ValueError("size_order can only be 1–5")
    wide = (cells.pivot_table(index=["store_id", "option_id"], columns="size_order", values="stock",
                              aggfunc="sum", fill_value=0)
            .reindex(columns=list(_SIZE_ORDERS), fill_value=0))
    wide = ordering.sort_index(wide, {"store_id": "store_id", "option_id": "option_id"})
    st = wide.to_numpy(dtype=np.int64)
    a = np.asarray(size_ratio, dtype=np.int64)
    middle = np.isin(_SIZE_ORDERS, _MIDDLE_ORDERS)
    total = st.sum(axis=1)
    broken_sizes = (st == 0).sum(axis=1)
    missing = np.maximum(0, a - st).sum(axis=1)
    pair = wide.index.to_frame(index=False)
    pair["stock"] = total
    pair["sizes"] = len(_SIZE_ORDERS)
    pair["broken_sizes"] = broken_sizes
    pair["missing_units"] = missing
    pair["ratio_units"] = int(a.sum())
    pair["net"] = broken_sizes / len(_SIZE_ORDERS)
    pair["gross"] = missing / int(a.sum())
    pair["broken"] = broken_sizes > 0
    pair["narrow_broken"] = (st[:, middle] == 0).any(axis=1)
    return pair[total > 0].reset_index(drop=True)


def summary(pair: pd.DataFrame) -> dict:
    """The aggregate measures of a `pair_table` output (rates 0–1; 0.0 if the denominator is zero).

    The absolute counts (`broken_pairs`, `broken_sizes`, `missing_units`) stay beside the rates:
    emptying a donor can take the pair out of the denominator and improve the rate artificially.
    """
    n = len(pair)
    sizes, ratio = int(pair.sizes.sum()), int(pair.ratio_units.sum())
    broken_sizes, missing = int(pair.broken_sizes.sum()), int(pair.missing_units.sum())
    broken_pairs = int(pair.broken.sum())
    return {
        "stocked_pairs": n, "broken_pairs": broken_pairs, "narrow_broken_pairs": int(pair.narrow_broken.sum()),
        "broken_sizes": broken_sizes, "sizes": sizes, "missing_units": missing, "ratio_units": ratio,
        "net_rate": broken_sizes / sizes if sizes else 0.0,
        "gross_rate": missing / ratio if ratio else 0.0,
        "broken_pair_rate": broken_pairs / n if n else 0.0,
    }


def slow_class(sales_28: np.ndarray, shelf_28: np.ndarray, threshold: int) -> np.ndarray:
    """The class by the window's sales: `non_selling` (no sale), `slow` (1 ≤ sales ≤ `threshold`),
    `selling` (> threshold); `new` if on the shelf for less than `SLOW_WINDOW_DAYS` (whatever it sold)."""
    sales = np.asarray(sales_28)
    cls = np.where(sales <= 0, "non_selling", np.where(sales <= threshold, "slow", "selling"))
    return np.where(np.asarray(shelf_28) < constants.SLOW_WINDOW_DAYS, "new", cls)
