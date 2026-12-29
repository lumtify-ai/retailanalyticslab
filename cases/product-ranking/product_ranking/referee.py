"""The referee: the perfect ranking, which knows the hidden interest (the ceiling). The methods do not see this module."""

from __future__ import annotations

import numpy as np

from .engine import World
from .methods import Method


class Oracle(Method):
    name = "oracle"

    def __init__(self, world: World, in_stock: np.ndarray | None = None):
        self.world, self.in_stock = world, in_stock
        if in_stock is not None:
            self.name = "oracle_sized"

    def score(self, d, g, k):
        interest = self.world.lumoda(d).interest
        return interest if self.in_stock is None else interest * self.in_stock[d]
