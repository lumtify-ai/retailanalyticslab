"""An arm's settings: the values calibration searches and that enter the run key."""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

from . import constants as c


@dataclass(frozen=True)
class Settings:
    margin_min: int = c.MARGIN_MIN                              # margin left in the plan before the window closes
    driving_margin: float = c.DRIVING_MARGIN                    # planned driving × (1 + margin) ≤ weekly limit
    full_enumeration_limit: int = c.FULL_ENUMERATION_LIMIT      # every order is enumerated up to this many stops
    savings_lambda: float = c.SAVINGS_LAMBDA
    local_rounds: int = c.LOCAL_ROUNDS
    departure_step_min: int = c.DEPARTURE_STEP_MIN

    @property
    def identity(self) -> str:
        """The first 12 characters of the sha256 of the `field=value` text ordered by field name. (The
        English field names differ from the Turkish ones, so the identity differs from the Turkish edition's;
        it names cache files and is not a number of the report.)"""
        text = ";".join(f"{f.name}={getattr(self, f.name)!r}"
                        for f in sorted(dataclasses.fields(self), key=lambda f: f.name))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
