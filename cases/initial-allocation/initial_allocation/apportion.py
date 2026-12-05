"""The apportioning core: pack content, the shippable upper bound `U`, the candidate mask,
apportioning.

Every policy arm (`equal`, `lookalike`, `forecast`, `oracle`) turns store shares into packs with
these functions. All are pure functions (no randomness, the input is not changed).

Rule: this module does not touch the hidden truth (`perakende_veri`), the engine
(`initial_allocation.engine`) or the referee; it reads only the `View` (`dc_stock`,
`closing_decided`, `store_open`, `world`) and the world's public fields.

**Shippable upper bound** (spec §0/9):

    U = min( ⌊initial_buy × LUMODA_INITIAL_SHARE ÷ pack_units⌋ ,  min_b ⌊dc_b ÷ content_b⌋ )

The first term is the very expression of Lumoda's `lumoda_ilk_dagitim`, in floating point
(`int(initial_buy * 0.70 // pack_units)`), on purpose: the total of the t = 0 arm must equal
Lumoda's actual total one for one (Ruling R11), so it inherits Lumoda's rounding too. When
`initial_buy × 0.70` divides exactly by the pack units, floating point gives one less
(700 × 0.70 // 7 -> 69, the exact value 70); in the real v4 this holds for 36 options of the
SS25 Collection. The value computed in integer arithmetic would be 1 pack larger for those
options.

**Candidate set**: the same as `lumoda_ilk_dagitim`'s (copied logic; compared in a test).

**Apportioning** (`apportion`): the largest remainder method; on a tie the smaller store index
wins. Two shared constraints (spec §3.3):

    cap_packs         At most this many packs per store. A store above its cap is fixed at
                      the cap, and the packs left over are apportioned again to the others in
                      proportion to their shares (water filling: repeated until no new store
                      binds). If every store is at its cap the remaining packs are not
                      allocated. `None` = no cap in any store; in an array `UNCAPPED` (the
                      largest int64) marks a store without a cap (a store without a forecast).
                      A negative cap is an error.
    min_display       A store with a positive share below 1 pack (target < 1) gets either 1
                      pack or none: in the largest-remainder order these stores, however small
                      their fraction, go ahead of the fractions of the stores that have a
                      whole-pack part (the remaining packs go to them first, among themselves by
                      the largest target). No store loses from its whole-pack part; the total is
                      not exceeded. Off: the plain largest remainder.

If the shares sum to 0 (no candidate with a positive share) no store gets a pack: an arm that
gives no share chooses its own fallback (equal apportioning or nothing).

Ported from the Turkish `allocation/paylastir.py`. Every axis here is an integer index; the
only label compared is a size set, by equality.
"""


import numpy as np
import pandas as pd

from initial_allocation import constants

UNCAPPED = int(np.iinfo(np.int64).max)    # in a `cap_packs` array: this store has no cap

_FRACTION_DECIMALS = 9    # the rounding that removes floating-point noise from the fraction comparison


# ---------------------------------------------------------------------------
# Pack content and upper bound
# ---------------------------------------------------------------------------


def _pack_rows(w, o: int):
    """(size_order [B], units [B]): the pack of the option's size set (the first pack of the set
    seen; the same choice as v4's `paket_tablosu`), in size order; a size with content 0 drops."""
    p = w.packs
    ss = w.options["size_set"].iloc[o]
    set_rows = p[p["size_set"] == ss]
    if set_rows.empty:
        raise KeyError(f"no pack for the size set {ss!r} (option {o})")
    set_rows = set_rows[set_rows["pack_id"] == set_rows["pack_id"].iloc[0]]
    set_rows = set_rows.sort_values("size_order")
    units = set_rows["units"].to_numpy().astype(np.int64)
    order = set_rows["size_order"].to_numpy().astype(np.int64)
    filled = units > 0
    return order[filled], units[filled]


def pack_content(w, o: int) -> np.ndarray:
    """[B] the content (units) of the option's size-set pack in size order (filled sizes)."""
    return _pack_rows(w, o)[1]


def pack_units(w, o: int) -> int:
    """The total units in the pack."""
    return int(pack_content(w, o).sum())


def upper_bound(view, o: int, cmap) -> int:
    """The shippable upper bound `U` (packs) for option `o`; see the module note."""
    w = view.world
    order, content = _pack_rows(w, o)
    # bit for bit Lumoda's expression (floating point; see the module note): np.int64 * float // int
    u = int(w.initial_buy[o] * constants.LUMODA_INITIAL_SHARE // int(content.sum()))
    skus = np.flatnonzero(cmap.sku_option == o)
    sku_size = dict(zip(cmap.sku_size_order[skus].tolist(), skus.tolist()))
    for b, c in zip(order.tolist(), content.tolist()):
        if b not in sku_size:
            raise ValueError(f"option {o}: no SKU for size {b} in the pack")
        u = min(u, int(view.dc_stock[sku_size[b]]) // c)
    return max(u, 0)


# ---------------------------------------------------------------------------
# Candidate mask
# ---------------------------------------------------------------------------


def candidate_mask(view, o: int, cmap) -> np.ndarray:
    """[M] bool: the candidate definition of `lumoda_ilk_dagitim`, from public fields only.

    A store with a physical (not ONL), non-outlet-transfer cell of the option; no closing
    decision; open today or opening by launch (`opening_date` <= launch); not closing before
    launch (`closing_date` empty or > launch)."""
    w = view.world
    stores = w.stores
    launch = w.options["launch_date"].iloc[o]
    cell = (cmap.cell_option == o) & ~cmap.cell_online & ~np.asarray(w.cell_outlet_transfer)
    candidate = np.zeros(len(stores), dtype=bool)
    candidate[cmap.cell_store[cell]] = True
    candidate &= ~np.asarray(view.closing_decided)
    opening = pd.to_datetime(stores["opening_date"])
    closing = pd.to_datetime(stores["closing_date"])
    candidate &= np.asarray(view.store_open) | (opening <= launch).to_numpy()
    candidate &= ~(closing.notna() & (closing <= launch)).to_numpy()
    return candidate


# ---------------------------------------------------------------------------
# Apportioning
# ---------------------------------------------------------------------------


def _water_fill(remaining: int, share: np.ndarray, cap: np.ndarray, eligible: np.ndarray):
    """The stores fixed at their cap, and the packs to share once those are taken off.

    Among the `eligible` stores target = remaining × share / Σshare; a store whose target
    reaches its cap is fixed at the cap and its packs are taken off; repeated until no store is
    fixed. Returns (fixed [M] bool, the packs left for the free stores to share)."""
    fixed = np.zeros(len(share), dtype=bool)
    while True:
        free = eligible & ~fixed
        if remaining <= 0 or not free.any():
            return fixed, max(remaining, 0)
        target = remaining * share[free] / share[free].sum()
        bound = target >= cap[free]
        if not bound.any():
            return fixed, remaining
        index = np.flatnonzero(free)[bound]
        fixed[index] = True
        remaining -= int(cap[index].sum())


def apportion(total: int, share: np.ndarray, candidate: np.ndarray, *,
              cap_packs: np.ndarray | None = None, min_display: bool = True) -> np.ndarray:
    """Splits `total` packs among the candidate stores in proportion to `share` -> [M] int64
    pack counts.

    A store that is not a candidate or whose share is 0 gets 0. The returned total is <=
    `total`; without a cap (or a cap that does not bind) and with a candidate with a positive
    share it is = `total`. See the module note for the rules."""
    share = np.asarray(share, dtype=float)
    candidate = np.asarray(candidate, dtype=bool)
    M = len(share)
    if share.ndim != 1 or not np.isfinite(share).all() or (share < 0).any():
        raise ValueError("share: must be a finite, non-negative [M] array")
    if candidate.shape != (M,):
        raise ValueError(f"candidate: must be a [{M}] bool array, shape {candidate.shape}")
    if cap_packs is None:
        cap = np.full(M, UNCAPPED, dtype=np.int64)
    else:
        cap = np.asarray(cap_packs)
        if cap.shape != (M,) or not np.issubdtype(cap.dtype, np.integer) or (cap < 0).any():
            raise ValueError(f"cap_packs: must be a [{M}] non-negative int array (no cap: UNCAPPED)")
        cap = cap.astype(np.int64)

    result = np.zeros(M, dtype=np.int64)
    total = int(total)
    eligible = candidate & (share > 0) & (cap > 0)
    if total <= 0 or not eligible.any():
        return result

    fixed, remaining = _water_fill(total, share, cap, eligible)
    result[fixed] = cap[fixed]
    free = eligible & ~fixed
    if not free.any() or remaining <= 0:
        return result

    target = remaining * share[free] / share[free].sum()
    base = np.floor(target).astype(np.int64)
    extra = min(max(remaining - int(base.sum()), 0), len(target))
    fraction = np.round(target - base, _FRACTION_DECIMALS)
    small = (target < 1) if min_display else np.zeros(len(target), dtype=bool)
    # order: the small (target < 1) stores first, then by decreasing fraction; on a tie the smaller index
    order = np.lexsort((np.arange(len(target)), -fraction, ~small))
    base[order[:extra]] += 1
    result[free] = base
    return result
