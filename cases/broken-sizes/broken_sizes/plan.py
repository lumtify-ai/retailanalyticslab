"""The transfer plan: the move list an arm produces and its identity (spec §0, R7). A decision module:
plain pandas.

The plan is produced on the decision day, injected into the `manual_transfer` hook (the simulation door),
measured, and enters the grid's run key through its identity. An arm (rule, model) produces only this
structure; the plan knows neither the engine, nor the referee, nor the hidden truth.
"""

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from broken_sizes import ordering

COLUMNS = ["option_id", "product_id", "size_order", "donor", "receiver", "units"]
# The canonical row order of the moves: the identity's CSV and the order of the engine rows
# (`simulation.transfer_plan`) both come from this one constant.
ORDER = ["option_id", "receiver", "donor", "size_order"]
# The canonical keys of the ordered columns (the Turkish edition sorts the ids as text)
ORDER_KINDS = [("option_id", "option_id"), ("receiver", "store_id"), ("donor", "store_id"), "size_order"]


def _empty_moves() -> pd.DataFrame:
    return pd.DataFrame({"option_id": pd.Series(dtype=object), "product_id": pd.Series(dtype=object),
                         "size_order": pd.Series(dtype="int64"), "donor": pd.Series(dtype=object),
                         "receiver": pd.Series(dtype=object), "units": pd.Series(dtype="int64")})


def sort_moves(moves: pd.DataFrame) -> pd.DataFrame:
    """The moves in the canonical row order (`ORDER`, stable)."""
    return ordering.sort_frame(moves, ORDER_KINDS)


@dataclass(frozen=True, eq=False)
class Plan:
    """An arm's transfer plan for one season.

    `moves` [option_id, product_id, size_order, donor, receiver, units]: with store_ids, the rows in
    (option_id, receiver, donor, size_order) order, units > 0 and integer-valued (the order is not
    enforced: `identity` does not depend on it); the (option_id, receiver, donor, size_order) key is
    unique. `info` is the arm's own record (scores, solve status, gap, input source); it does not enter
    the identity.
    """
    arm: str
    season: str
    moves: pd.DataFrame
    info: dict = field(default_factory=dict)
    _identity: str = field(init=False, repr=False)

    def __post_init__(self):
        h = self.moves
        if list(h.columns) != COLUMNS:
            raise ValueError(f"the moves' columns must be {COLUMNS}: {list(h.columns)}")
        if (h.units <= 0).any():
            raise ValueError("a move's units must be positive")
        if (h.units.to_numpy(dtype=float) != np.round(h.units.to_numpy(dtype=float))).any():
            raise ValueError("a move's units must be integer-valued")
        if h.duplicated(ORDER).any():
            raise ValueError(f"the move key {ORDER} must be unique")
        h = h[COLUMNS].astype({"size_order": "int64", "units": "int64"})      # a defensive copy
        object.__setattr__(self, "moves", h)
        csv = sort_moves(h).to_csv(index=False, lineterminator="\n")
        object.__setattr__(self, "_identity",
                           hashlib.sha256(f"{self.arm}\n{self.season}\n{csv}".encode()).hexdigest())

    @property
    def identity(self) -> str:
        """sha256: arm + season + the canonical CSV of `moves` (rows in (option_id, receiver, donor,
        size_order) order, fixed column order, integer units). Independent of the input row order.
        Computed once when built (the plan is taken as immutable)."""
        return self._identity


def empty(arm: str, season: str, info: dict) -> Plan:
    """A plan without moves (its identity from the arm and the season only)."""
    return Plan(arm=arm, season=season, moves=_empty_moves(), info=dict(info))


def routes(moves: pd.DataFrame) -> pd.DataFrame:
    """Distinct (donor, receiver) store pairs over all options: [donor, receiver, units, option_count].
    Carriage is paid once per pair (R19)."""
    if moves.empty:
        return pd.DataFrame({"donor": pd.Series(dtype=object), "receiver": pd.Series(dtype=object),
                             "units": pd.Series(dtype="int64"), "option_count": pd.Series(dtype="int64")})
    r = (moves.groupby(["donor", "receiver"], sort=False)
         .agg(units=("units", "sum"), option_count=("option_id", "nunique")).reset_index())
    r = ordering.sort_frame(r, [("donor", "store_id"), ("receiver", "store_id")]).reset_index(drop=True)
    return r.astype({"units": "int64", "option_count": "int64"})
