"""The coverage rule's decomposition arms (Ruling R24; spec §4.6 QUESTION 2: where does the rule's gain
come from?).

A decision module: the same import restrictions as `policy` (no `perakende_veri`, referee, simulation or
metrics; the world's hidden fields are not read; `tests/test_leak.py` `ABLATION_MODULES`). The two arms
are subclasses of `policy.Rule` and change one thing each:

- `RuleCalendar(base, test_idx, alpha)`: the decision window is the markdown day (the calendar window),
  no floor. The value of the rule starting early = `rule − rule_calendar` ("when"); conservation mode
  `no_early`.
- `RuleNoDc(base, test_idx, alpha)`: the sellable stock is only the physical shelf + in transit (no DC,
  no open orders; an approximation of Lumoda measuring STR by what went to the stores, that is of not
  seeing the DC and the late RPT). The value of seeing the DC = `rule − rule_no_dc`; conservation mode
  `free`. The rate is `Rule`'s (ONL included): ONL's sales count in the rate, its stock (the DC) does
  not.

**Key.** This module is not in `simulation.SIMULATION_MODULES` (the case's code digest, and so the cache
of the running grid, does not change). Instead every arm's `parameters()` carries `code`: the content
digest of this file and of the `policy.py`, `model.py`, `forecast.py` it is built on (line ends LF);
when their code changes the run key of these two arms changes (tested).
"""

import hashlib
from pathlib import Path

import numpy as np

from markdown_calendar.policy import _K, _MARGIN, Rule

CODE_FILES = ("policy_ablation.py", "policy.py", "model.py", "forecast.py")


def code_digest(root: Path | None = None) -> str:
    """The name + content sha256 of `CODE_FILES` (LF), the first 16 hex digits. `root`: the package
    folder (for tests)."""
    root = Path(__file__).resolve().parent if root is None else Path(root)
    h = hashlib.sha256()
    for name in CODE_FILES:
        h.update(name.encode("utf-8") + b"\0" + (root / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


CODE = code_digest()


class RuleCalendar(Rule):
    """The coverage rule with the markdown day as its decision window (module note)."""

    name = "rule_calendar"

    def __init__(self, base, test_idx, alpha: float):
        super().__init__(base, test_idx, alpha)
        self.window = "calendar"

    def parameters(self) -> dict:
        return {**super().parameters(), "code": CODE}


def shelf_in_transit(arm, view) -> np.ndarray:
    """[len(test_idx)] physical shelf + in transit (no DC and no open orders; ONL has no shelf)."""
    c, position, online, _s, _sp = arm._cell_structure(view.world)
    shelf = np.where(online, 0.0, np.maximum(np.asarray(view.store_stock, float)[c], 0)
                     + np.maximum(np.asarray(view.in_transit, float)[c], 0))
    return np.bincount(position, shelf, minlength=len(arm.test_idx))


class RuleNoDc(Rule):
    """The coverage rule with the sellable stock only shelf + in transit (module note). The decision is
    `Rule._decide`'s, apart from the stock."""

    name = "rule_no_dc"

    def _decide(self, view, oo, rate):
        j = np.searchsorted(self.test_idx, oo)
        X = shelf_in_transit(self, view)[j]
        v = self.sales_rate(view)[j]
        left = (self._exit[j] - int(view.day)).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            coverage = np.where(v > 0, X / v, np.where(X > 0, np.inf, 0.0))
        deeper = coverage > self.alpha * left
        next_step = _K[np.minimum(np.searchsorted(_K, rate + _MARGIN, side="left"), len(_K) - 1)]
        forecast = np.minimum(X, v * left)
        return np.where(deeper, next_step, rate), {"forecast_sales": forecast, "sellable": X,
                                                   "expected_left": X - forecast}

    def parameters(self) -> dict:
        return {**super().parameters(), "stock": "shelf_in_transit", "code": CODE}


ARMS = {"rule_calendar": RuleCalendar, "rule_no_dc": RuleNoDc}
