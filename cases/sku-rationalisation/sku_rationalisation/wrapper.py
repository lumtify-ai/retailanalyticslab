"""The cut wrapper (spec §2, §6): no hook sends goods to a cut option, and no markdown is applied to it.

A cut option stays in the range but receives no goods: its initial buy is 0 (the generator's world with
`ilk_alim_carpani`, multiplier 0) and this wrapper drops its SKUs from every hook's decision. So an option
with an initial buy of 0 gets goods neither from the DC nor from another store nor by an RPT order; its
demand is not met and the engine's own substitution step moves its share to the group's options in stock.

`Cut(base, cut)` wraps any v4 policy through Initial allocation's engine (`initial_allocation.engine`: the
policy is called with the English `View`, a transfer request is `engine.Transfers`): it calls `base`
unchanged and drops the cut options according to the type of its output:

    [M] array, (view, o)       initial_allocation: an array of zeros for a cut `o`
    [C] array, (view,)         replenishment: 0 in the cut options' cells
    {option: units | array}    rpt: the cut options' keys drop
    Transfers                  opening, closing, manual_transfer, outlet_transfer: the rows of the cut
                               options' SKUs drop
    [O, 3] array               markdown: the cut options' row (three lanes) 0; the price stays at the
                               list price (Ruling R16)

**Markdown (Ruling R16).** Lumoda's markdown would mark down a cut option with no sales (an option not on
the shelf); the markdown inflates its demand (λ × the price multiplier) and the inflated demand moves to the
neighbours as substitute sales: a free gain for cutting. An option not carried is not marked down: its
rate is 0 on every lane (the engine writes the first row at launch from the rate of the moment, then only
the changes; a cut option never changes). The promotion rate (chain-wide, not markdown) works by the
engine's own rule unchanged.

`pack_choice(view, o)` also returns an [M] array but moves no goods (`initial_allocation` gives the pack
count); it is not wrapped (`simulation.CUT_HOOKS`). The kept options' decisions do not change; an empty set
changes nothing (the same object comes back). An unknown output type raises `TypeError`.

The rest (`needs_history`, `attach`, `log_table`, …) is delegated to `base`. `parameters()` carries the cut
set (`initial_allocation.engine.policy_identity` reads it and `base`'s identity). The cut options are the
world's option indexes (`cell_option`, `sku_option` of the view's world).

Not a decision module, but it does not import `perakende_veri`: it rebuilds a transfer request with the
output's own class (dataclass `replace`).
"""

import dataclasses

import numpy as np


class Cut:
    """Wraps a v4 policy so that it drops the cut options (module note)."""

    def __init__(self, base, cut):
        self.base = base
        self.cut = frozenset(int(o) for o in cut)
        self._array = np.array(sorted(self.cut), dtype=np.int64)
        self._masks: dict[int, tuple[object, np.ndarray, np.ndarray]] = {}

    def __getattr__(self, name):
        # Only attributes that are not defined fall here; it does not recurse if `base` does not exist yet
        # (copying, pickle).
        if name.startswith("__") or name in ("base", "cut", "_array", "_masks"):
            raise AttributeError(name)
        return getattr(self.base, name)

    def parameters(self) -> dict:
        return {"cut": self._array.tolist()}

    def _mask(self, w) -> tuple[np.ndarray, np.ndarray]:
        """(cell mask [C], SKU mask [S]): True for a cut option's (once per world)."""
        k = self._masks.get(id(w))
        if k is None or k[0] is not w:
            cell = np.isin(np.asarray(w.cell_option), self._array)
            sku = np.isin(np.asarray(w.sku_option), self._array)
            k = (w, cell, sku)
            self._masks = {id(w): k}
        return k[1], k[2]

    def __call__(self, view, *args):
        out = self.base(view, *args)
        if not self.cut:
            return out
        if isinstance(out, dict):
            return {o: v for o, v in out.items() if int(o) not in self.cut}
        if dataclasses.is_dataclass(out) and not isinstance(out, type):
            sku = np.asarray(out.sku, dtype=np.int64)
            if sku.size == 0:
                return out
            keep = ~self._mask(view.world)[1][sku]
            if keep.all():
                return out
            return dataclasses.replace(out, **{f.name: np.asarray(getattr(out, f.name))[keep]
                                               for f in dataclasses.fields(out)})
        if isinstance(out, np.ndarray) or np.ndim(out) > 0:
            a = np.asarray(out)
            if a.ndim == 2:                                   # markdown [O, 3] (R16)
                if a.shape[0] <= int(self._array.max()):
                    raise TypeError(f"Cut: [O, 3] expected, {a.shape}")
                if not a[self._array].any():
                    return out
                b = a.copy()
                b[self._array] = 0
                return b
            if a.ndim == 1 and len(args) == 1 and np.ndim(args[0]) == 0:   # initial_allocation (view, o)
                return np.zeros_like(a) if int(args[0]) in self.cut else out
            if a.ndim == 1 and not args:                      # replenishment [C]
                cell = self._mask(view.world)[0]
                if a.shape != cell.shape:
                    raise TypeError(f"Cut: [C] expected, {a.shape}")
                if not a[cell].any():
                    return out
                return np.where(cell, 0, a).astype(a.dtype, copy=False)
        raise TypeError(f"Cut: an unrecognised policy output {type(out).__name__} "
                        f"({len(args)} arguments)")
