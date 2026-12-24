"""Three rules for K5's queue priority. The tours are the same in all three; only the plan's `priority` column changes.

A picker who becomes free takes the ready chain with the smallest priority. The rule says what comes first:

- **`current`**: earliest cutoff − planned duration of the chain (`cutoff.prioritised`): the latest start. It is the rule
  of K4 and K5; the plan built under this name is K5's plan itself.
- **`night_first`**: the overnight pool, i.e. the online tours already released when the day's first shift opens, comes
  before all the day's other work. Within each of the two groups the order is the current one.
- **`plain_cutoff`**: the earliest cutoff on the tour itself. Online work has its cutoff at 16:00 and a store order at
  18:00: online work whose cutoff is the same day comes before stores, and online work released in the evening after them,
  because its cutoff is the next day. On equal cutoffs the order is the plan's tour number (order of release).

A rule looks only at its own tour and the shift calendar; an order released later does not change another tour's priority.

This module was written after the long run and is not part of the arm key (`runner.keys`); K4 and K5 do not use it.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from .setting import Setting
from .inputs import ArmInput
from .batching import plan_batches
from .cutoff import Waves, cutoff_waves, prioritised
from .arms import FunctionArm
from .proximity import Batcher, wave_batches, day_ends
from .local_search import batch_and_improve

# Priorities are minutes, a few days at most; a tour pulled back by this much is certain to come first.
MOVE_AHEAD_MIN = 1e6


def _current(g: ArmInput, listing: pd.DataFrame, d: Waves) -> np.ndarray:
    return listing.priority.to_numpy()


def _night_first(g: ArmInput, listing: pd.DataFrame, d: Waves) -> np.ndarray:
    ends = day_ends(g.shift)
    opening = pd.DatetimeIndex(listing.workday).dayofweek.map({day: start for day, (start, _) in ends.items()}).to_numpy()
    online = g.order.online.to_numpy()[pd.Index(g.order.pick_order_id).get_indexer(listing.pick_order_id)]
    return listing.priority.to_numpy() - MOVE_AHEAD_MIN * (online & (listing.not_before_min.to_numpy() <= opening))


def _plain_cutoff(g: ArmInput, listing: pd.DataFrame, d: Waves) -> np.ndarray:
    cutoff = pd.Series(d.cutoff[pd.Index(g.order.pick_order_id).get_indexer(listing.pick_order_id)], index=listing.index)
    return cutoff.groupby(listing.batch).transform("min").to_numpy(np.float64)


def _plan(rule, g: ArmInput, setting: Setting, batcher: Batcher | None = None) -> pd.DataFrame:
    d = cutoff_waves(g, setting)
    listing = prioritised(g, wave_batches(g, d.release_at, d.single, setting, d.day, batcher or batch_and_improve), d, setting)
    return plan_batches(g, listing.assign(priority=rule(g, listing, d)))


RULES = {name: FunctionArm(name, partial(_plan, rule))
         for name, rule in (("current", _current), ("night_first", _night_first), ("plain_cutoff", _plain_cutoff))}
