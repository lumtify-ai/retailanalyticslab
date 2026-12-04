"""The shadow ledger: the DC stock split into closed cartons and loose units (spec §3.4).

The engine keeps the DC as units per SKU; the carton constraint lives inside the policy.
The ledger tracks the number of closed cartons per option (`closed` [O]) and the loose
units per SKU (`loose` [S]). An invariant, checked at the end of every `reconcile`:

    closed_units() + loose == View.dc_stock   (per SKU; none negative)

**Carton.** The standard pack of the option's size set (the world's public `packs` table;
standard 7 units [1, 2, 2, 1, 1], accessories 6): `carton_contents`. A carton is never
opened for a store shipment (the user's decision); the ledger itself "opens" a carton only
to cover the outflows outside the policy (online picking, outlet, unexplained shortfall),
because those goods have already left the DC.

**Split (`split`).** An incoming batch: the full cartons that can be made per option
`k = min_b ⌊units_b / content_b⌋`; closed `⌊k × (1 − loose share)⌋` cartons, the
remaining units loose. The loose share by line (`constants.LOOSE_SHARE`).

**Reconciliation (Ruling R8).** On Monday the flows since the last reconciliation (or
`start`) are tracked gross; in this order:

  1. Own shipment: the arm's `allocate` has already taken it with `take_loose` /
     `take_cartons` (the previous view's DC − the ledger total; it only enters the log).
  2. Delivery: every order in the previous view's `open_orders` and not in today's (gross
     `units`) enters as a batch of its own through `split`.
  3. Difference = today's DC − (ledger + delivery − online sales); online sales from the
     ONL cells of `sales_history` (the previous Monday … yesterday). The plus of the
     difference (returns, closure returns, recall …) goes to loose; then online sales are
     taken first from loose, from closed if that is not enough.
  4. The minus of the difference first from the initial-allocation pool with closed
     cartons: the log is the policy's decision, not what the engine shipped (the engine
     trims to the candidate mask and the DC, and may postpone the shipment), so it is an
     **upper bound**. Packs matched per option = min(pool, `min_b ⌊shortfall_b /
     content_b⌋`) (a pack whose every size shows in the shortfall); from cartons as far as
     closed cartons go, the rest from loose. An unmatched log entry carries to the next
     Mondays and drops when the option's last possible shipment day `max(launch_day,
     decision day)` has passed.
  5. The remaining shortfall up to the DC-outbound rows of the outlet-transfer log (an
     upper bound; applied the same day, not carried) first from loose, then from closed.
  6. The remaining shortfall is the unexplained item: first from loose, then from closed.

Every item enters the `Reconciliation` record (`log_table`).

This module does not import `perakende_veri`, `warehouse_to_store.engine` or the referee
(`tests/test_leak.py`); the recorder logs come as plain lists (`Recorder.log`, Ruling R3:
`{"day", "args", "output"}`) and only the world's public fields are read (`packs`,
`options`, `products`, `stores`, `sku_option`, `cell_online`, `cell_sku`).
"""

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

_LARGE = np.iinfo(np.int64).max
_EPS = 1e-9   # a floating-point margin in ⌊k × (1 − p)⌋ (e.g. 5 × 0.6 = 2.999…)


# ---------------------------------------------------------------------------
# Carton definition
# ---------------------------------------------------------------------------


def size_skus(w) -> np.ndarray:
    """[O, B_max] the option's SKU indexes in size order (`products.size_order`); −1
    where missing. The columns of `carton_contents` are in this order."""
    so = np.asarray(w.sku_option, dtype=np.int64)
    size_order = w.products["size_order"].to_numpy()
    O = len(w.options)
    order = np.lexsort((size_order, so))
    count = np.bincount(so, minlength=O)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    pos = np.arange(len(so)) - start[so[order]]
    out = np.full((O, max(int(count.max()), 1) if O else 1), -1, dtype=np.int64)
    out[so[order], pos] = order
    return out


def carton_contents(w) -> tuple[np.ndarray, np.ndarray]:
    """(`contents` [O, B_max], `carton_units` [O]).

    `contents[o, j]`: the units of the option's j-th size in the carton; column j's SKU is
    `size_skus(w)[o, j]` (0 where that is −1). The carton is the standard pack of the
    option's size set: the first `pack_id` seen for that set in `packs` (the generator's
    `paket_tablosu` rule). `carton_units` is the pack's total units (standard 7,
    accessories 6)."""
    pk = w.packs
    standard: dict[str, str] = {}
    for ss, pid in zip(pk["size_set"], pk["pack_id"]):
        standard.setdefault(ss, pid)
    units = {(p, int(b)): int(a) for p, b, a in zip(pk["pack_id"], pk["size_order"], pk["units"])}
    total = pk.groupby("pack_id", sort=False)["units"].sum().to_dict()

    skus = size_skus(w)
    size_order = w.products["size_order"].to_numpy()
    sets = w.options["size_set"].to_numpy()
    contents = np.zeros(skus.shape, dtype=np.int64)
    carton_units = np.zeros(len(sets), dtype=np.int64)
    for o, ss in enumerate(sets):
        if ss not in standard:
            raise KeyError(f"option {o}: no pack for size set {ss!r}")
        p = standard[ss]
        carton_units[o] = int(total[p])
        for j, s in enumerate(skus[o]):
            if s >= 0:
                contents[o, j] = units.get((p, int(size_order[s])), 0)
    return contents, carton_units


class _CartonSpec:
    """Carton indexes built once from the world (for the ledger and `split`)."""

    def __init__(self, w, loose_share: dict):
        self.skus = size_skus(w)
        self.contents, self.carton_units = carton_contents(w)
        self.sku_option = np.asarray(w.sku_option, dtype=np.int64)
        self.S, self.O = len(self.sku_option), len(self.carton_units)
        self.content_sku = np.zeros(self.S, dtype=np.int64)
        has = self.skus >= 0
        self.content_sku[self.skus[has]] = self.contents[has]
        line = w.options["line"].to_numpy()
        missing = sorted(set(line) - set(loose_share))
        if missing:
            raise KeyError(f"loose share not defined for line: {missing}")
        self.share = np.array([float(loose_share[x]) for x in line], dtype=float)

    def full_cartons(self, units_sku: np.ndarray) -> np.ndarray:
        """[O] full cartons that can be made: min_b ⌊units_b / content_b⌋ (sizes with
        content > 0)."""
        a = units_sku[np.maximum(self.skus, 0)]
        ratio = np.where(self.contents > 0, a // np.maximum(self.contents, 1), _LARGE)
        k = ratio.min(axis=1)
        return np.where(k == _LARGE, 0, k)

    def split(self, units_sku) -> tuple[np.ndarray, np.ndarray]:
        a = _sku_array(units_sku, self.S, "units")
        k = self.full_cartons(a)
        closed = np.floor(k * (1.0 - self.share) + _EPS).astype(np.int64)
        return closed, a - closed[self.sku_option] * self.content_sku


def _sku_array(x, n: int, name: str) -> np.ndarray:
    a = np.asarray(x)
    if a.shape != (n,):
        raise ValueError(f"{name}: shape {a.shape}, expected ({n},)")
    if a.dtype.kind == "f" and not np.array_equal(a, np.round(a)):
        raise ValueError(f"{name}: must be integers")
    a = a.astype(np.int64)
    if (a < 0).any():
        raise ValueError(f"{name}: a negative element")
    return a


def split(units_sku: np.ndarray, w, loose_share: dict) -> tuple[np.ndarray, np.ndarray]:
    """Splits an incoming batch: (`cartons` [O] closed cartons, `loose` [S] loose units).

    Full cartons per option `k = min_b ⌊units_b / content_b⌋`; closed
    `⌊k × (1 − loose share[line])⌋` cartons; the remaining units (including the excess of
    sizes no carton can be made of) loose. `closed[sku_option] × content + loose = units`."""
    return _CartonSpec(w, loose_share).split(units_sku)


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reconciliation:
    """The reconciliation items of a Monday (units; those ending in `_cartons` are cartons).

    day, previous_day             this and the previous reconciliation (or start) day
    start                         the `start` record (flow items 0)
    own_shipped_units             what the arm took in the previous Monday's `allocate`
    delivery_count,               the number of delivered orders and their gross units
      delivered_units
    delivered_closed_cartons,     the part of the delivery `split` put closed and loose
      delivered_loose_units
    online_units                  gross sales of the ONL cells (first from loose)
    initial_allocation_logged_cartons
                                  initial-allocation packs logged in the interval (decision)
    initial_allocation_closed_cartons,
      initial_allocation_closed_units
                                  the part of the matched packs taken from closed cartons
    initial_allocation_loose_units
                                  matched but taken from loose because no closed carton
                                  was left
    initial_allocation_dropped_cartons
                                  unmatched log past its last shipment day (the engine trimmed)
    initial_allocation_pending_cartons
                                  log carried to the next Monday
    outlet_logged_units           the DC-outbound rows of the outlet log (upper bound)
    outlet_units                  matched outlet outflow (first from loose)
    unexplained_plus_units        the plus difference put to loose (returns, closures, recall …)
    unexplained_minus_units       the remaining minus difference (quality rejection …; first
                                  from loose)
    opened_cartons                cartons the ledger opened for outflows outside the policy
    closed_cartons, closed_units, the state after the reconciliation
      loose_units
    """

    day: int
    previous_day: int
    start: bool = False
    own_shipped_units: int = 0
    delivery_count: int = 0
    delivered_units: int = 0
    delivered_closed_cartons: int = 0
    delivered_loose_units: int = 0
    online_units: int = 0
    initial_allocation_logged_cartons: int = 0
    initial_allocation_closed_cartons: int = 0
    initial_allocation_closed_units: int = 0
    initial_allocation_loose_units: int = 0
    initial_allocation_dropped_cartons: int = 0
    initial_allocation_pending_cartons: int = 0
    outlet_logged_units: int = 0
    outlet_units: int = 0
    unexplained_plus_units: int = 0
    unexplained_minus_units: int = 0
    opened_cartons: int = 0
    closed_cartons: int = 0
    closed_units: int = 0
    loose_units: int = 0


def _order_key(s: dict) -> tuple:
    """An open order's identity (the view has no order number): every field."""
    return (str(s["kind"]), int(s["option"]), int(s["order_day"]), int(s["planned_day"]),
            int(s["supplier"]), tuple(np.asarray(s["skus"]).tolist()),
            tuple(np.asarray(s["units"]).tolist()))


class ShadowLedger:
    """The closed-carton [O] and loose-unit [S] ledger (see the module docstring).

    Use (inside an arm): on the window's first Monday `start(view)`; on every later Monday
    `reconcile(view, initial_allocation_log, outlet_log)`, then `allocate` takes what it
    ships with `take_loose` / `take_cartons`. The logs are the recorders' live `log` lists
    (the same list on every call; the ledger keeps where it has read up to).
    """

    def __init__(self, w, loose_share: dict):
        self._k = _CartonSpec(w, loose_share)
        S, O = self._k.S, self._k.O
        self.closed = np.zeros(O, dtype=np.int64)
        self.loose = np.zeros(S, dtype=np.int64)
        onl = np.asarray(w.cell_online, dtype=bool)
        self._onl_cell = np.flatnonzero(onl)
        self._onl_sku = np.asarray(w.cell_sku, dtype=np.int64)[self._onl_cell]
        self._online_store = np.flatnonzero((w.stores["type"] == "Online").to_numpy())
        self._launch = w.options["launch_day"].to_numpy().astype(np.int64)
        # The initial-allocation pool: unmatched packs per option and the last possible
        # shipment day
        self._pool = np.zeros(O, dtype=np.int64)
        self._pool_end = np.full(O, -1, dtype=np.int64)
        self._initial_read = 0
        self._outlet_read = 0
        self._day: int | None = None
        self._dc: np.ndarray | None = None
        self._orders: list[tuple] = []
        self._records: list[Reconciliation] = []

    # --- State -----------------------------------------------------------
    @property
    def content_sku(self) -> np.ndarray:
        """[S] the SKU's units in its option's carton."""
        return self._k.content_sku

    def closed_units(self) -> np.ndarray:
        """[S] units in closed cartons."""
        return self.closed[self._k.sku_option] * self._k.content_sku

    def log_table(self) -> list[dict]:
        """The `Reconciliation` items of the start and of every Monday (dicts)."""
        return [asdict(u) for u in self._records]

    # --- The arm's own shipment ------------------------------------------
    def take_loose(self, sku_units) -> None:
        a = _sku_array(sku_units, self._k.S, "sku_units")
        if (a > self.loose).any():
            raise ValueError("taking more than the loose stock")
        self.loose -= a

    def take_cartons(self, option_cartons) -> None:
        a = _sku_array(option_cartons, self._k.O, "option_cartons")
        if (a > self.closed).any():
            raise ValueError("taking more than the closed cartons")
        self.closed -= a

    # --- Start and reconciliation ----------------------------------------
    def start(self, view) -> Reconciliation:
        """The game's first Monday: the DC stock is split with `split`."""
        dc = np.array(view.dc_stock, dtype=np.int64)       # a read-only view: copy
        self.closed, self.loose = self._k.split(dc)
        self._dc, self._day = dc, int(view.day)
        self._orders = [_order_key(s) for s in view.open_orders]
        self._invariant(dc)
        return self._record(Reconciliation(day=self._day, previous_day=self._day, start=True))

    def reconcile(self, view, initial_allocation_log: list, outlet_log: list) -> Reconciliation:
        """Processes the flows since the last reconciliation (see the module docstring,
        steps 1–6)."""
        if self._day is None:
            raise RuntimeError("start(view) first")
        d, previous = int(view.day), self._day
        if d <= previous:
            raise ValueError(f"reconciliation day {d} must come after the last day ({previous})")
        k = self._k
        so, ct = k.sku_option, k.content_sku
        dc = np.array(view.dc_stock, dtype=np.int64)       # a read-only view: copy

        # 1) Own shipment (taken in allocate)
        ledger = self.closed_units() + self.loose
        own = int((self._dc - ledger).sum())

        # 2) Delivery: the orders that dropped out, batch by batch
        deliveries = self._dropped_orders(view.open_orders)
        incoming = np.zeros(k.S, dtype=np.int64)
        delivered_cartons = delivered_loose = 0
        for sk, un in deliveries:
            v = np.zeros(k.S, dtype=np.int64)
            np.add.at(v, sk, un)
            cartons, loose = k.split(v)
            self.closed += cartons
            self.loose += loose
            incoming += v
            delivered_cartons += int(cartons.sum())
            delivered_loose += int(loose.sum())

        # 3) Difference; its plus to loose, then online sales
        online = self._online_sales(view, previous, d)
        diff = dc - (ledger + incoming - online)
        plus = np.maximum(diff, 0)
        self.loose += plus
        opened = self._take_out(online)
        shortfall = np.maximum(-diff, 0)

        # 4) The initial-allocation pool (upper bound) → from closed cartons
        logged_cartons = self._take_initial_logs(initial_allocation_log, previous, d)
        ratio = np.where(ct > 0, shortfall // np.maximum(ct, 1), _LARGE)
        possible = np.full(k.O, _LARGE, dtype=np.int64)
        np.minimum.at(possible, so, ratio)
        possible = np.where(possible == _LARGE, 0, possible)
        matched = np.minimum(self._pool, possible)
        from_closed = np.minimum(matched, self.closed)
        self.closed -= from_closed
        from_loose = (matched - from_closed)[so] * ct
        shortfall -= from_closed[so] * ct
        opened += self._take_out(from_loose)
        shortfall -= from_loose
        self._pool -= matched
        expired = self._pool_end <= d
        dropped = int(self._pool[expired].sum())
        self._pool[expired] = 0
        self._pool_end[self._pool == 0] = -1

        # 5) Outlet transfer (upper bound, the same day) → loose first
        bound = self._outlet_upper_bound(outlet_log, previous, d)
        outlet = np.minimum(bound, shortfall)
        opened += self._take_out(outlet)
        shortfall -= outlet

        # 6) Unexplained shortfall → loose first
        opened += self._take_out(shortfall)

        self._dc, self._day = dc, d
        self._orders = [_order_key(s) for s in view.open_orders]
        self._invariant(dc)
        return self._record(Reconciliation(
            day=d, previous_day=previous, own_shipped_units=own,
            delivery_count=len(deliveries), delivered_units=int(incoming.sum()),
            delivered_closed_cartons=delivered_cartons, delivered_loose_units=delivered_loose,
            online_units=int(online.sum()),
            initial_allocation_logged_cartons=logged_cartons,
            initial_allocation_closed_cartons=int(from_closed.sum()),
            initial_allocation_closed_units=int((from_closed * k.contents.sum(axis=1)).sum()),
            initial_allocation_loose_units=int(from_loose.sum()),
            initial_allocation_dropped_cartons=dropped,
            initial_allocation_pending_cartons=int(self._pool.sum()),
            outlet_logged_units=int(bound.sum()), outlet_units=int(outlet.sum()),
            unexplained_plus_units=int(plus.sum()), unexplained_minus_units=int(shortfall.sum()),
            opened_cartons=opened,
        ))

    # --- Internal steps ----------------------------------------------------
    def _record(self, u: Reconciliation) -> Reconciliation:
        u = Reconciliation(**{**asdict(u), "closed_cartons": int(self.closed.sum()),
                              "closed_units": int(self.closed_units().sum()),
                              "loose_units": int(self.loose.sum())})
        self._records.append(u)
        return u

    def _invariant(self, dc: np.ndarray) -> None:
        if (self.closed < 0).any() or (self.loose < 0).any():
            raise AssertionError("the shadow ledger is negative")
        diff = np.flatnonzero(self.closed_units() + self.loose != dc)
        if diff.size:
            raise AssertionError(f"the shadow ledger does not match the DC: {diff.size} SKUs "
                                 f"(first {diff[:5].tolist()})")

    def _take_out(self, units: np.ndarray) -> int:
        """An outflow outside the policy: from loose first; for a SKU where that is not
        enough the option's cartons are opened as far as needed (their content goes to
        loose). Returns the number of cartons opened."""
        k = self._k
        ct = k.content_sku
        short = np.maximum(units - self.loose, 0)
        if (short[ct == 0] > 0).any():
            raise AssertionError("an outflow beyond loose stock on a SKU not in a carton")
        need = -(-short // np.maximum(ct, 1))
        cartons = np.zeros(k.O, dtype=np.int64)
        np.maximum.at(cartons, k.sku_option, need)
        if (cartons > self.closed).any():
            raise AssertionError("the outflow exceeds the stock in the ledger")
        self.closed -= cartons
        self.loose += cartons[k.sku_option] * ct - units
        return int(cartons.sum())

    def _dropped_orders(self, open_orders) -> list[tuple[np.ndarray, np.ndarray]]:
        """Orders in the previous view and not in today's: (skus, units). An order placed
        and delivered inside the interval cannot be seen; in v4 orders are placed only on
        Mondays and the shortest delivery takes 26 days."""
        now = Counter(_order_key(s) for s in open_orders)
        dropped = []
        for a in self._orders:
            if now[a] > 0:
                now[a] -= 1
            else:
                dropped.append((np.asarray(a[5], dtype=np.int64), np.asarray(a[6], dtype=np.int64)))
        return dropped

    def _online_sales(self, view, previous: int, d: int) -> np.ndarray:
        """[S] gross sales of the ONL cells on days [previous, d)."""
        sales = np.asarray(view.sales_history[previous:d][:, self._onl_cell]).sum(axis=0, dtype=np.int64)
        return np.bincount(self._onl_sku, sales, minlength=self._k.S).astype(np.int64)

    def _take_initial_logs(self, log: list, previous: int, d: int) -> int:
        """Adds new initial-allocation log entries (decision day ≤ d) to the pool; returns
        the number of packs logged in the interval (previous, d]. An entry whose last
        possible shipment day is before `previous` (finished before the start) is not
        added."""
        new = 0
        while self._initial_read < len(log) and int(log[self._initial_read]["day"]) <= d:
            e = log[self._initial_read]
            self._initial_read += 1
            day, o = int(e["day"]), int(e["args"][0])
            packs = int(np.maximum(np.asarray(e["output"], dtype=np.int64), 0).sum())
            end = max(int(self._launch[o]), day)
            if day > previous:
                new += packs
            if end <= previous or packs == 0:
                continue
            self._pool[o] += packs
            self._pool_end[o] = max(self._pool_end[o], end)
        return new

    def _outlet_upper_bound(self, log: list, previous: int, d: int) -> np.ndarray:
        """[S] the DC-to-store rows of the outlet log entries in (previous, d] (the engine
        trims to the source's stock; it drops a row whose destination is the DC or ONL)."""
        bound = np.zeros(self._k.S, dtype=np.int64)
        while self._outlet_read < len(log) and int(log[self._outlet_read]["day"]) <= d:
            e = log[self._outlet_read]
            self._outlet_read += 1
            if int(e["day"]) <= previous:
                continue
            tr = e["output"]
            source, destination = np.asarray(tr.source).ravel(), np.asarray(tr.destination).ravel()
            sku, units = np.asarray(tr.sku).ravel(), np.asarray(tr.units).ravel()
            m = (source < 0) & (destination >= 0) & ~np.isin(destination, self._online_store) & (units > 0)
            np.add.at(bound, sku[m].astype(np.int64), units[m].astype(np.int64))
        return bound
