"""An arm's setting: the values calibration searches over and the run key contains.

The defaults mean "no extra decision" (batching, deferral and local search are off); K0 and K1 run with
`Setting()`. Which arm reads which field is documented in the arm's own module.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

from . import constants as s


@dataclass(frozen=True)
class Setting:
    n: int = 1                      # K2: a batch closes at this many orders
    wave_min: int = 60              # K3–K5: wave interval (from K4 on, before the cutoff)
    evening_wave_min: int = 60        # K4, K5: wave interval after the cutoff
    last_min: int = 0                 # K4, K5: an order released in these last minutes before the cutoff does not wait
    defer_evening: bool = False      # K4, K5: an order released after the cutoff stays until the next morning
    local_rounds: int = 0              # K5: most rounds of local search
    max_orders: int = s.MAX_ORDERS  # K2–K5: most orders on one tour
    sorting_sec: float = s.SORTING_SEC  # the sorting time the planner knows (sec/line)

    def __post_init__(self):
        object.__setattr__(self, "sorting_sec", float(self.sorting_sec))  # 10 and 10.0 are the same identity
        if not 1 <= self.max_orders <= s.MAX_ORDERS:
            raise ValueError(f"max_orders must be 1..{s.MAX_ORDERS}: {self.max_orders}")

    @property
    def identity(self) -> str:
        """First 12 characters of the sha256 of the `field=value` text, sorted by field name."""
        text = ";".join(f"{f.name}={getattr(self, f.name)!r}"
                        for f in sorted(dataclasses.fields(self), key=lambda f: f.name))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
