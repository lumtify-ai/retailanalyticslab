"""The broken-size transfer's engine hook: the policy that puts the plan's rows into the
`manual_transfer` hook on the decision day.

    plan = simulation.transfer_plan(p, w)                        # Plan → engine row indexes
    arm  = BrokenTransfer(engine.lumoda("manual_transfer"), plan, decision_day)
    hooks manual_transfer=arm, ...

`BrokenTransfer(base, plan, decision_day)`: the engine's manual transfer step (step 11 of the daily loop)
calls `manual_transfer(view)` every Monday. On the decision day (`view.day == decision_day`) the arm
returns the plan's rows **followed by** the rows of `base(view)` (Lumoda's area managers' transfers) as one
`Transfers`; on other days only `base(view)`. The order matters: the engine cuts several rows from the
same source against the source's stock in turn (`transfer_uygula`), so the plan takes stock before
Lumoda's manual transfer. The plan is built on the morning of the decision day from the stock snapshot of
the path's Lumoda run (spec §0/7), so its rows are normally not cut; a cut row invalidates the run
(Task 9 checks it).

Rule: this module takes the hook's type (`Transfers`) from Initial allocation's English engine
(`initial_allocation.engine`, the English face of the generator's `Transferler`) and nothing else
(`tests/test_leak.py`). It touches neither the hidden truth, nor the engine's run, nor the referee.

**Identity.** `parameters()` = `{"plan": identity, "decision_day": day}`; `base`'s type enters the key by
itself through `engine.policy_identity`. The plan's identity is the plan's content (`Plan.identity`); the
row indexes derive from it (`simulation.transfer_plan`), so they do not enter the key separately.
"""

from dataclasses import dataclass

import numpy as np
from initial_allocation.engine import Transfers


def _read_only(a) -> np.ndarray:
    a = np.array(a, dtype=np.int64).ravel()          # a copy
    a.flags.writeable = False
    return a


@dataclass(frozen=True, eq=False)
class TransferPlan:
    """A plan's engine rows: `source`, `destination` store row index (`w.stores`), `sku` SKU row index
    (`w.products`), `units`; all int64, of the same length, read-only copies. `identity` is the source
    `Plan.identity` (it enters the key); `season` and `arm` are the source plan's (`simulation.prepare`
    compares them with the run's `parameters`). The row order is the order the engine applies."""

    source: np.ndarray
    destination: np.ndarray
    sku: np.ndarray
    units: np.ndarray
    identity: str
    season: str
    arm: str

    def __post_init__(self):
        for name in ("source", "destination", "sku", "units"):
            object.__setattr__(self, name, _read_only(getattr(self, name)))
        n = {len(getattr(self, name)) for name in ("source", "destination", "sku", "units")}
        if len(n) != 1:
            raise ValueError(f"source, destination, sku, units must have the same length: {sorted(n)}")
        if not isinstance(self.identity, str) or not self.identity:
            raise ValueError("identity must be a non-empty text (the source `Plan.identity`)")
        for name in ("season", "arm"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty text (the source `Plan.{name}`)")

    def __len__(self) -> int:
        return len(self.source)

    def transfers(self) -> Transfers:
        """The plan's rows (writeable copies; the engine takes its own copy)."""
        return Transfers(self.source.copy(), self.destination.copy(), self.sku.copy(), self.units.copy())


class BrokenTransfer:
    """The `manual_transfer` hook: on the decision day the plan first, then `base`; on other days only
    `base` (module note)."""

    def __init__(self, base, plan: TransferPlan, decision_day: int):
        self.base = base
        self.plan = plan
        self.decision_day = int(decision_day)

    def parameters(self) -> dict:
        return {"plan": self.plan.identity, "decision_day": self.decision_day}

    def __call__(self, view) -> Transfers:
        base = self.base(view)
        if int(view.day) != self.decision_day or len(self.plan) == 0:
            return base
        p = self.plan
        return Transfers(*(np.concatenate([a, np.asarray(b, dtype=np.int64)]).astype(np.int64)
                           for a, b in ((p.source, base.source), (p.destination, base.destination),
                                        (p.sku, base.sku), (p.units, base.units))))
