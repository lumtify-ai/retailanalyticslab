"""The job of a sales run. A run takes close to three minutes: its key is its own, a change in the code of the network measurement
does not make it stale."""

from __future__ import annotations

import gc
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from . import sales, sales_engine
from .infrastructure import write_json


@dataclass(frozen=True)
class Vector:
    """Delivery day and unannounced delay per store. A `sales.Scenario` known before the world is built: the same days, the same
    `identity`, a single run. It is not built with days that cannot be run (`sales.check`)."""

    days: tuple[tuple[str, int], ...]
    late: tuple[tuple[str, int], ...] = ()

    @classmethod
    def build(cls, days: Mapping[str, int], late: Mapping[str, int] | None = None) -> Vector:
        sales.check(days.values(), (late or {}).values())
        return cls(tuple(sorted((m, int(g)) for m, g in days.items())), tuple(sorted((m, int(g)) for m, g in (late or {}).items() if g)))

    @property
    def identity(self) -> str:
        return hashlib.sha256(repr((self.days, self.late)).encode()).hexdigest()[:12]


def full_run(v: Vector, last_day: str, path: int, scale: str = sales_engine.FULL) -> dict:
    world = sales_engine.world(scale)
    return sales.run(sales.scenario(v.identity, world, dict(v.days), dict(v.late)), world, last_day, path)


def sales_job(run: Callable[[Vector, str, int], dict], v: Vector, last_day: str, path: int, target: Path) -> None:
    write_json(run(v, last_day, path), target)
    gc.collect()
