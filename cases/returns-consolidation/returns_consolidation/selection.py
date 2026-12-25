"""The rules of the choice, and the tie.

In calibration `choose_k` chooses K and `choose_arm` the headline arm; both take a dictionary of total hours, so they do not care under which assumption it was
counted. `tie` looks at R2, R3 and R4 in the headline window: if the gap between the best two is less than `TIE_SHARE` of the better one's total, or if a
sensitivity changes **the order of the three**, no winner is declared.
"""

from __future__ import annotations

from collections.abc import Mapping

from . import constants as s
from .measure import CANDIDATES, Measurement, total

ARM_CANDIDATES = ("R1", *CANDIDATES)  # in the order of the ladder
SHARE_REASON = f"gap under {s.TIE_SHARE * 100:g}%"
GROWING, CLOSING, STOPS = "growing sorting", f"closing {s.DIRECT_CLOSING_SEC:g} sec", f"stop at a slot {s.STOP_SEC:g} sec"


def _least(table: Mapping, candidates):
    """The candidate with the lowest total, the first one if equal. A candidate without a total is a `KeyError`."""
    return min(candidates, key=lambda a: round(table[a], 9))


def choose_k(table: Mapping[int, float]) -> int:
    """`table`: K -> total hours. Only from the grid; the smaller K if equal."""
    return _least(table, sorted(s.K_GRID))


def choose_arm(table: Mapping[str, float]) -> str:
    """`table`: arm -> total hours. From R1–R4; the one that comes first on the ladder if equal."""
    return _least(table, ARM_CANDIDATES)


def growing_sorting_sec(o: Measurement) -> float:
    """The sorting time that grows with the open cartons, at the mean number of open cartons a unit sees (the zones opened, not K)."""
    fixed, per_carton = s.GROWING_SORTING
    return fixed + per_carton * o.open_cartons_unit_mean


def sensitivities(measurements: Mapping[str, Measurement]) -> dict[str, dict[str, float]]:
    """Name of the sensitivity -> arm -> total hours (path 0). Each row changes one thing in the headline assumption."""
    return {GROWING: {name: total(o, sorting_sec=growing_sorting_sec(o)) for name, o in measurements.items()},
            CLOSING: {name: total(o, closing_sec=s.DIRECT_CLOSING_SEC) for name, o in measurements.items()},
            STOPS: {name: total(o, stop_sec=s.STOP_SEC) for name, o in measurements.items()}}


def tie(measurements: Mapping[str, Measurement]) -> tuple[bool, list[str]]:
    """(is it a tie, the reasons). A reason is `SHARE_REASON` or the name of the sensitivity that changes the order."""
    def order(t: Mapping[str, float]) -> list[str]:
        return sorted(CANDIDATES, key=lambda name: round(t[name], 9))

    candidates = {name: measurements[name] for name in CANDIDATES}
    t = {name: total(o) for name, o in candidates.items()}
    first, second = (t[name] for name in order(t)[:2])
    reasons = [SHARE_REASON] if second - first < s.TIE_SHARE * first - 1e-9 else []
    reasons += [name for name, d in sensitivities(candidates).items() if order(d) != order(t)]
    return bool(reasons), reasons
