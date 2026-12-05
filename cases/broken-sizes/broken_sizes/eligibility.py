"""Receiver eligibility and the receiver's size-ratio need (spec §0, R4 and R18). A decision module:
plain pandas/numpy.

**Unfillable size (R18).** A SKU whose DC stock and open orders due before the markdown are both zero at
the decision moment; replenishment cannot close it, but a transfer can. A size with goods in the DC or on
order is replenishment's job (Lumoda's rule runs every Monday): even if broken, it is not a transfer
candidate.

**Eligible receiver candidate (R4).** A broken (store, option) pair is a candidate if the store is
`eligible` (open, no closure decided, not being refurbished) and all its broken sizes are unfillable. A
pair left out carries a single reason label; priority: `store`, then `in_dc`, then `open_order`.

**Need.** At the receiver, the `ratio − stock` gap of the unfillable sizes; a size below its ratio but
not at zero enters too, but a size with DC stock or an open order (even if broken) does not.

`dc_stock` and `open_orders` are at SKU level (every store row repeats the same value); this module reads
the SKU value once per (option, size), so a SKU's DC stock is known even if a store lacks that size's row.
"""

import numpy as np
import pandas as pd

from broken_sizes import constants, measures, ordering
from broken_sizes.source import DecisionInput

_ORDERS = (1, 2, 3, 4, 5)
REASONS = ("eligible", "in_dc", "open_order", "store")


def unfillable(cells: pd.DataFrame) -> pd.Series:
    """Per SKU row: replenishment cannot close this size (`dc_stock == 0 and open_orders == 0`; R18).
    The index is `cells`'."""
    return (cells.dc_stock == 0) & (cells.open_orders == 0)


def _sku_state(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(option × size_order 1–5) `dc_stock` and `unfillable` frames (SKU level; a size with no row has DC
    stock 0 and is unfillable). The R18 condition is written only in `unfillable`; `candidates`, `need` and
    `need_table` read it from here."""
    sku = cells.groupby(["option_id", "size_order"])[["dc_stock", "open_orders"]].max()
    dc = sku.dc_stock.unstack(fill_value=0).reindex(columns=list(_ORDERS), fill_value=0)
    unf = (unfillable(sku).unstack(fill_value=True).reindex(columns=list(_ORDERS), fill_value=True)
           .astype(bool))
    return dc, unf


def candidates(g: DecisionInput) -> pd.DataFrame:
    """Per broken (store, option) pair [store_id, option_id, broken_sizes, missing_units, net, gross,
    eligible, reason]; `reason` ∈ {"eligible", "in_dc", "open_order", "store"} (priority: store, in_dc,
    open_order). A pair that is not broken or has no stock is left out. Pairs in canonical (store, option)
    order (`measures.pair_table`)."""
    pair = measures.pair_table(g.cells)
    pair = pair[pair.broken].reset_index(drop=True)
    out = pair[["store_id", "option_id", "broken_sizes", "missing_units", "net", "gross"]].copy()
    if pair.empty:
        out["eligible"] = pd.Series(dtype=bool)
        out["reason"] = pd.Series(dtype=object)
        return out
    stock = (g.cells.pivot_table(index=["store_id", "option_id"], columns="size_order", values="stock",
                                 aggfunc="sum", fill_value=0)
             .reindex(columns=list(_ORDERS), fill_value=0))
    broken = stock.reindex(pd.MultiIndex.from_frame(pair[["store_id", "option_id"]])).to_numpy() == 0
    dc, unf = _sku_state(g.cells)
    opt = pair.option_id
    excluded = (broken & ~unf.reindex(opt).to_numpy()).any(axis=1)       # R18: one broken size is fillable
    in_dc = (broken & (dc.reindex(opt).to_numpy() > 0)).any(axis=1)      # the reason label: DC first
    store_ok = pair.store_id.isin(g.stores.loc[g.stores.eligible.astype(bool), "store_id"]).to_numpy()
    reason = np.select([~store_ok, excluded & in_dc, excluded], ["store", "in_dc", "open_order"], "eligible")
    out["eligible"] = reason == "eligible"
    out["reason"] = reason
    return out


def _need_matrix(stock: np.ndarray, unf: np.ndarray) -> np.ndarray:
    """Per row the 5-size `ratio − stock` gap; only unfillable sizes with a positive gap, else 0."""
    gap = np.asarray(constants.SIZE_RATIO) - stock
    return np.where(unf & (gap > 0), gap, 0)


def need(g: DecisionInput, store_id: str, option_id: str) -> dict[int, int]:
    """The receiver (store, option) pair's size_order → `ratio − stock` need (only `unfillable` sizes, only
    a positive gap; a broken size at least 1). Sizes from smallest to largest. Meaningful even if the pair
    is not broken or not a candidate; `{}` for a pair with no cells. `need_table` computes many pairs in
    one pass."""
    h = g.cells[g.cells.option_id == option_id]
    row = h[h.store_id == store_id]
    if row.empty:
        return {}
    stock = row.groupby("size_order").stock.sum().reindex(list(_ORDERS), fill_value=0)
    _, unf = _sku_state(h)
    need_ = _need_matrix(stock.to_numpy(), unf.loc[option_id].to_numpy())
    return {s: int(a) for s, a in zip(_ORDERS, need_) if a > 0}


def need_table(g: DecisionInput) -> pd.DataFrame:
    """The need of every (store, option) pair in one pass: [store_id, option_id, size_order, need] (only
    rows with need > 0; the same meaning as `need`). Order: canonical (store_id, option_id, size_order)."""
    columns = ["store_id", "option_id", "size_order", "need"]
    if g.cells.empty:
        return pd.DataFrame({"store_id": pd.Series(dtype=object), "option_id": pd.Series(dtype=object),
                             "size_order": pd.Series(dtype="int64"), "need": pd.Series(dtype="int64")})
    stock = (g.cells.pivot_table(index=["store_id", "option_id"], columns="size_order", values="stock",
                                 aggfunc="sum", fill_value=0)
             .reindex(columns=list(_ORDERS), fill_value=0))
    stock = ordering.sort_index(stock, {"store_id": "store_id", "option_id": "option_id"})
    _, unf = _sku_state(g.cells)
    nd = _need_matrix(stock.to_numpy(dtype=np.int64),
                      unf.reindex(stock.index.get_level_values("option_id")).to_numpy())
    row, col = np.nonzero(nd)
    pair = stock.index.to_frame(index=False).iloc[row].reset_index(drop=True)
    pair["size_order"] = np.asarray(_ORDERS, dtype=np.int64)[col]
    pair["need"] = nd[row, col].astype(np.int64)
    return pair[columns]
