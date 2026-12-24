"""The shortest picking tour: the shortest walk that leaves the dispatch point, visits the tour's slots and returns.

The pick zone is a set of parallel aisles with two cross aisles: the aisles are joined by the front (y = 0) and back
(y = L) cross aisles, and the dispatch point is joined to the front cross aisle by a short spur. Walking is the shortest
path in this network, the same metric as the measurement engine's. In such a network the shortest tour can be solved
exactly without getting harder as slots are added (Ratliff and Rosenthal, 1983).

The dynamic program builds the network from left to right, column by column; the columns are the 16 aisles and the
point where the dispatch spur meets the front cross aisle. Only the two ends of the walk chosen so far matter; the
state is the degree of the last column's front and back ends (odd, even, zero) and the number of disconnected parts
(`STATES`). Every aisle has six options: end to end once (S), in and out from the front (F), in and out from the back
(B), in from both ends skipping the largest gap (G), end to end and back (D), and not entering (N, only in an aisle
without slots). Between two columns each cross aisle is walked 0, 1 or 2 times.

The program loops over aisles, not over tours: all tours advance together in numpy. Lengths are integer decimetres
(warehouse dimensions are whole decimetres), so sums and comparisons are not rounded. A tour whose slots are all in one
aisle needs no program: walking to the slot furthest from the dispatch point and back is a lower bound and also passes
the other slots.
"""

from __future__ import annotations

import numpy as np

from .engine import AISLE_LENGTH_M, AISLE_PITCH_M, BAY_WIDTH_M, DISPATCH_POINT, PICK_AISLES, PICK_BAYS, PICK_ZONE_X

CHUNK_TOURS = 16_384  # tours advancing together (cache and memory)
INFINITE = 10_000_000  # impossible state (dm); fits int32 even accumulated over 33 steps


def _dm(metres) -> np.ndarray:
    d = np.rint(np.asarray(metres, float) * 10)
    if np.abs(d / 10 - metres).max() > 1e-9:
        raise ValueError(f"a warehouse dimension is not a whole decimetre: {metres}")
    return d.astype(np.int32)


# --- Network -------------------------------------------------------------------------
_DISPATCH_X, _DISPATCH_Y = DISPATCH_POINT
AISLE_DM = _dm(PICK_ZONE_X + (np.arange(PICK_AISLES) + 0.5) * AISLE_PITCH_M)
BAY_DM = _dm((np.arange(PICK_BAYS) + 0.5) * BAY_WIDTH_M)
DISPATCH_DM = int(_dm(_DISPATCH_X))
SPUR_DM = int(_dm(abs(_DISPATCH_Y)))
LENGTH_DM = int(_dm(AISLE_LENGTH_M))
# Columns: the point where the dispatch spur meets the front cross aisle goes in among the aisles.
DISPATCH_COLUMN = int(np.searchsorted(AISLE_DM, DISPATCH_DM))
COLUMN_DM = np.insert(AISLE_DM, DISPATCH_COLUMN, DISPATCH_DM)
COLUMNS = len(COLUMN_DM)
COLUMN_NO = np.delete(np.arange(COLUMNS), DISPATCH_COLUMN)  # aisle -> column
# Sortable line key: tour | aisle | bay
_BAY_BITS = int(PICK_BAYS - 1).bit_length()
_AISLE_BITS = int(PICK_AISLES - 1).bit_length()

# --- States and transitions -------------------------------------------------------------
# Degree of the column's (front, back) end: T odd, C even, 0 zero; for C C the number of parts. DONE: the tour is closed.
STATES = TT, C0, OC, CC1, CC2, EMPTY, DONE = range(7)
OPTIONS = S, F, B, G, D, N = range(6)
# The transition tables serve the back-tracking; `_forward` computes the same transitions with shared
# subexpressions. If the two diverge, the back-tracking cannot find the length and raises an error.
# Aisle: new state -> (previous state, option). Adding D to TT or CC1 never pays (G or N is there).
VERTICAL = {
    TT: ((TT, F), (TT, B), (TT, G), (TT, N), (C0, S), (OC, S), (CC1, S), (CC2, S), (EMPTY, S)),
    C0: ((C0, F), (C0, N), (EMPTY, F)),
    OC: ((OC, B), (OC, N), (EMPTY, B)),
    CC1: ((CC1, F), (CC1, B), (CC1, G), (CC1, N), (TT, S), (C0, D), (OC, D), (CC2, D), (EMPTY, D)),
    CC2: ((CC2, F), (CC2, B), (CC2, G), (CC2, N), (C0, B), (C0, G), (OC, F), (OC, G), (EMPTY, G)),
    EMPTY: ((EMPTY, N),),
    DONE: ((DONE, N),),
}
# Dispatch column: the front end is on the tour (spur out and back); there is no aisle, so no way to the back.
DISPATCH_MOVES = {TT: (TT,), C0: (C0, EMPTY), OC: (), CC1: (CC1,), CC2: (CC2, OC), EMPTY: (), DONE: ()}
# Between two columns: new state -> (previous state, front crossings, back crossings)
HORIZONTAL = {
    TT: ((TT, 1, 1),),
    C0: ((C0, 2, 0), (CC1, 2, 0)),
    OC: ((OC, 0, 2), (CC1, 0, 2)),
    CC1: ((CC1, 2, 2),),
    CC2: ((CC2, 2, 2),),
    EMPTY: ((EMPTY, 0, 0),),
    DONE: ((DONE, 0, 0), (C0, 0, 0), (OC, 0, 0), (CC1, 0, 0)),
}
FINAL_STATES = (C0, OC, CC1, DONE)


# ---------------------------------------------------------------------------
# Aisle summaries from lines
# ---------------------------------------------------------------------------


def _key(tour: np.ndarray, x: np.ndarray, y: np.ndarray, n_tours: int) -> np.ndarray:
    """The integer that sorts lines by (tour, aisle, bay)."""
    tour = np.asarray(tour)
    if len(tour) and (tour.min() < 0 or tour.max() >= n_tours):
        raise ValueError(f"tour must be 0..{n_tours - 1}")
    k = np.rint((np.asarray(x, float) - PICK_ZONE_X) / AISLE_PITCH_M - 0.5)
    r = np.rint(np.asarray(y, float) / BAY_WIDTH_M - 0.5)
    okay = ((k >= 0) & (k < PICK_AISLES) & (r >= 0) & (r < PICK_BAYS)
            & (np.abs(PICK_ZONE_X + (k + 0.5) * AISLE_PITCH_M - x) < 1e-6)
            & (np.abs((r + 0.5) * BAY_WIDTH_M - y) < 1e-6))
    if not okay.all():
        i = np.flatnonzero(~okay)[0]
        raise ValueError(f"a point that is not a pick slot: ({x[i]}, {y[i]})")
    return (((tour.astype(np.int64) << _AISLE_BITS) | k.astype(np.int64)) << _BAY_BITS) | r.astype(np.int64)


class _Aisles:
    """From sorted keys, per (tour, aisle): first bay, last bay, and the largest gap between two consecutive
    bays (in bays)."""

    def __init__(self, key: np.ndarray):
        self.bay = bay = key & ((1 << _BAY_BITS) - 1)
        aisle_run = key >> _BAY_BITS
        new = np.ones(len(aisle_run), bool)
        new[1:] = aisle_run[1:] != aisle_run[:-1]
        self.new, self.start = new, np.flatnonzero(new)
        aisle_run = aisle_run[self.start]
        self.tour, self.aisle = aisle_run >> _AISLE_BITS, aisle_run & ((1 << _AISLE_BITS) - 1)
        self.first, self.last = bay[self.start], bay[np.append(self.start[1:], len(bay)) - 1]
        self.gap = np.zeros(len(bay), np.int64)
        self.gap[1:] = bay[1:] - bay[:-1]
        self.gap[self.start] = 0
        self.gap_bays = np.maximum.reduceat(self.gap, self.start) if len(bay) else self.gap

    def before_gap(self) -> np.ndarray:
        """The bay in front of the largest gap (the front one on ties)."""
        g = np.cumsum(self.new) - 1
        i = np.flatnonzero(self.gap == self.gap_bays[g])
        _, first = np.unique(g[i], return_index=True)
        return self.bay[i[first]] - self.gap_bays


def _cost(aisle: np.ndarray, t: np.ndarray, first: np.ndarray, last: np.ndarray, gap_bays: np.ndarray,
          n: int) -> list:
    """Option -> (aisle, tour) table of lengths (dm); S and D are constant."""
    place = aisle * n + t

    def table(empty: int, value) -> np.ndarray:
        a = np.full(PICK_AISLES * n, empty, np.int32)
        a[place] = value
        return a.reshape(PICK_AISLES, n)

    bay_dm = int(BAY_DM[1] - BAY_DM[0])
    fixed = np.full((PICK_AISLES, n), LENGTH_DM, np.int32)
    return [fixed, table(INFINITE, 2 * BAY_DM[last]), table(INFINITE, 2 * (LENGTH_DM - BAY_DM[first])),
            table(INFINITE, np.where(gap_bays > 0, 2 * (LENGTH_DM - bay_dm * gap_bays), INFINITE)), 2 * fixed,
            table(0, INFINITE)]


# ---------------------------------------------------------------------------
# Dynamic program
# ---------------------------------------------------------------------------


def _forward(costs: list, n: int, keep: bool) -> tuple[np.ndarray, list]:
    """Lengths of the final states (`STATES` × tour, dm; without the dispatch spur) and, with `keep`, the (entry,
    exit) states of every column."""

    _, f, b, g, _, absent = costs
    fn, bn, fg, bg = np.minimum(f, absent), np.minimum(b, absent), np.minimum(f, g), np.minimum(b, g)
    cal = np.minimum(fn, bg)  # cheapest in an aisle with both ends on the tour
    best = np.minimum
    tt, c0, oc, cc1, cc2, done = (np.full(n, INFINITE, np.int32) for _ in range(6))
    empty = np.zeros(n, np.int32)
    traces = []
    for c in range(COLUMNS):
        if c:
            w = 2 * int(COLUMN_DM[c] - COLUMN_DM[c - 1])  # out and back
            done = best(best(done, cc1), best(c0, oc))
            tt, c0, oc, cc1, cc2 = tt + w, best(c0, cc1) + w, best(oc, cc1) + w, cc1 + 2 * w, cc2 + 2 * w
        if keep:
            entry = np.stack([tt, c0, oc, cc1, cc2, empty, done])
        if c == DISPATCH_COLUMN:
            c0, cc2 = best(c0, empty), best(cc2, oc)
            oc, empty, done = (np.full(n, INFINITE, np.int32) for _ in range(3))
        else:
            k = c - (c > DISPATCH_COLUMN)
            separate = best(best(c0, oc), best(cc2, empty))
            tt, c0, oc, cc1, cc2, empty, done = (
                best(tt + cal[k], best(separate, cc1) + LENGTH_DM),
                best(c0 + fn[k], empty + f[k]),
                best(oc + bn[k], empty + b[k]),
                best(best(cc1 + cal[k], tt + LENGTH_DM), separate + 2 * LENGTH_DM),
                best(best(cc2 + cal[k], empty + g[k]), best(c0 + bg[k], oc + fg[k])),
                empty + absent[k],
                done + absent[k])
        if keep:
            traces.append((entry, np.stack([tt, c0, oc, cc1, cc2, empty, done])))
    return np.stack([tt, c0, oc, cc1, cc2, empty, done]), traces


def _choose(state: np.ndarray, value: np.ndarray, crossing: dict, length) -> tuple[np.ndarray, np.ndarray]:
    """Back-tracking: per tour, the previous state of the first transition that gives `value`, and its position in
    the table. `length(candidate, i)`: the candidate's total length in tours `i`."""

    previous, chosen = np.full(len(state), -1), np.full(len(state), -1)
    for h, candidates in crossing.items():
        i = np.flatnonzero(state == h)
        for j, candidate in enumerate(candidates):
            if not len(i):
                break
            valid = length(candidate, i) == value[i]
            previous[i[valid]], chosen[i[valid]] = candidate[0], j
            i = i[~valid]
    if (previous < 0).any():
        raise RuntimeError("the back-tracking of the shortest tour broke")
    return previous, chosen


def _backward(last: np.ndarray, traces: list, costs: list) -> tuple[np.ndarray, np.ndarray]:
    """The pieces of the shortest tour: `vertical` (column × tour) the aisle option; `horizontal` (column × 2 ×
    tour) the number of crossings of the front and back cross aisle to the left of the column."""

    n = last.shape[1]
    every = np.arange(n)
    state = np.array(FINAL_STATES)[np.argmin(last[list(FINAL_STATES)], axis=0)]
    vertical = np.full((COLUMNS, n), N, np.int8)
    horizontal = np.zeros((COLUMNS + 1, 2, n), np.int8)
    vertical_option = {h: np.array([s for _, s in a]) for h, a in VERTICAL.items()}
    for c in range(COLUMNS - 1, -1, -1):
        entry, exit_ = traces[c]
        value = exit_[state, every]
        if c == DISPATCH_COLUMN:
            state, _ = _choose(state, value, {h: tuple((o,) for o in a) for h, a in DISPATCH_MOVES.items()},
                               lambda a, i: entry[a[0], i])
        else:
            k = c - (c > DISPATCH_COLUMN)
            old = state
            state, j = _choose(old, value, VERTICAL,
                               lambda a, i: entry[a[0], i] + costs[a[1]][k, i])
            for h, s in vertical_option.items():
                i = old == h
                vertical[c, i] = s[j[i]]
        if c:
            w = int(COLUMN_DM[c] - COLUMN_DM[c - 1])
            previous_exit = traces[c - 1][1]
            old = state
            state, _ = _choose(old, entry[old, every], HORIZONTAL,
                               lambda a, i: previous_exit[a[0], i] + w * (a[1] + a[2]))
            # the number of crossings depends on the new state (in HORIZONTAL all candidates of a state carry the same one)
            for h, candidates in HORIZONTAL.items():
                horizontal[c][:, old == h] = np.array(candidates[0][1:], np.int8)[:, None]
    return vertical, horizontal


def _walk(vertical: np.ndarray, horizontal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arranges the chosen pieces into a single closed walk from the dispatch point.

    At an end it takes first a double crossing not walked yet, then a single crossing, and last the return of a
    double crossing: the return is the only step that can cut off what is left behind. Returns: the step at which an end
    is first seen (column × 2 × tour), the step at which the aisle is first walked end to end (column × tour) and from
    which end (0 front, 1 back)."""

    n = vertical.shape[1]
    # crossings left: 3 both of a double, 2 a single, 1 the return of a double, 0 none (order of preference)
    code = np.array([0, 2, 3], np.int8)
    left_h = np.zeros((COLUMNS + 1, 2, n), np.int8)
    left_h[:] = code[horizontal]
    left_v = np.select([vertical == S, vertical == D], [2, 3], 0).astype(np.int8)
    after_pass = np.array([0, 0, 0, 1], np.int8)
    first = np.full((COLUMNS, 2, n), -1, np.int32)
    crossing, entry_end = np.full((COLUMNS, n), -1, np.int32), np.zeros((COLUMNS, n), np.int8)
    a = np.arange(n)
    c, u = np.full(n, DISPATCH_COLUMN), np.zeros(n, np.int64)
    step = 0
    while len(a):
        seen = first[c, u, a]
        first[c, u, a] = np.where(seen < 0, step, seen)
        left, right, minutes = left_h[c, u, a], left_h[c + 1, u, a], left_v[c, a]
        best = np.maximum(np.maximum(left, right), minutes)
        if (best == 0).any():
            going = best > 0
            if ((c != DISPATCH_COLUMN) | (u != 0))[~going].any():
                raise RuntimeError("the walk did not end at the dispatch point")
            a, c, u, left, right, minutes, best = (z[going] for z in (a, c, u, left, right, minutes, best))
        go_left = left == best
        go_right = ~go_left & (right == best)
        go_vertical = ~go_left & ~go_right
        i = np.flatnonzero(go_left)
        left_h[c[i], u[i], a[i]] = after_pass[best[i]]
        i = np.flatnonzero(go_right)
        left_h[c[i] + 1, u[i], a[i]] = after_pass[best[i]]
        i = np.flatnonzero(go_vertical)
        left_v[c[i], a[i]] = after_pass[best[i]]
        i = i[best[i] > 1]  # not the return: the slots are picked on this crossing
        crossing[c[i], a[i]], entry_end[c[i], a[i]] = step, u[i]
        c = c - go_left + go_right
        u = np.where(go_vertical, 1 - u, u)
        step += 1
    if left_h.any() or left_v.any():
        raise RuntimeError("the walk did not cover all the pieces")
    return first, crossing, entry_end


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def _solve(key: np.ndarray, n_tours: int, sort_lines: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Tour lengths (m) from sorted keys and, with `sort_lines`, a visiting key per key (ascending within a tour;
    front to back on a single-aisle tour)."""

    k = _Aisles(key)
    counts = np.bincount(k.tour, minlength=n_tours)
    dm = np.zeros(n_tours, np.int64)
    single = counts[k.tour] == 1
    dm[k.tour[single]] = 2 * (SPUR_DM + np.abs(AISLE_DM[k.aisle[single]] - DISPATCH_DM) + BAY_DM[k.last[single]])
    visit = k.bay.copy() if sort_lines else None

    many = np.flatnonzero(counts > 1)
    if not len(many):
        return dm / 10, visit
    # aisles of the multi-aisle tours, one after another; `no` is the tour's place in `many`
    i = np.flatnonzero(~single)
    aisle, first, last, gap_bays = k.aisle[i], k.first[i], k.last[i], k.gap_bays[i]
    cuts = np.append(np.searchsorted(k.tour[i], many), len(i))
    no = np.repeat(np.arange(len(many)), np.diff(cuts))
    if sort_lines:
        before = k.before_gap()[i]
        line_cuts = np.append(k.start, len(key))  # lines of the aisle
    for p in range(0, len(many), CHUNK_TOURS):
        q = min(p + CHUNK_TOURS, len(many))
        inside, n = slice(cuts[p], cuts[q]), q - p
        t = no[inside] - p
        costs = _cost(aisle[inside], t, first[inside], last[inside], gap_bays[inside], n)
        length, traces = _forward(costs, n, sort_lines)
        dm[many[p:q]] = length[list(FINAL_STATES)].min(axis=0) + 2 * SPUR_DM
        if not sort_lines:
            continue
        vertical, horizontal = _backward(length, traces, costs)
        first_seen, crossing, direction = _walk(vertical, horizontal)
        # per aisle: when and in which direction the front and back parts are picked; last bay of the front part
        c = COLUMN_NO[aisle[inside]]
        s = vertical[c, t]
        end_to_end = (s == S) | (s == D)
        front_moment = np.where(end_to_end, 2 * crossing[c, t] + 1, 2 * first_seen[c, 0, t])
        rear_moment = np.where(end_to_end, front_moment, 2 * first_seen[c, 1, t])
        front_reversed = end_to_end & (direction[c, t] == 1)
        limit = np.select([s == B, s == G], [-1, before[inside]], PICK_BAYS)
        # lines
        a, b = line_cuts[i[inside]], line_cuts[i[inside] + 1]
        g = np.repeat(np.arange(len(t)), b - a)
        lines = np.arange(len(g)) + np.repeat(a - np.append(0, np.cumsum(b - a)[:-1]), b - a)
        bay = k.bay[lines]
        front = bay <= limit[g]
        moment, reversed_ = np.where(front, front_moment[g], rear_moment[g]), np.where(front, front_reversed[g], True)
        if (moment < 0).any():
            raise RuntimeError("the walk did not pass a slot")
        visit[lines] = (moment.astype(np.int64) << _BAY_BITS) | np.where(reversed_, PICK_BAYS - 1 - bay, bay)
    return dm / 10, visit


def shortest_m(tour: np.ndarray, x: np.ndarray, y: np.ndarray, n_tours: int) -> np.ndarray:
    """Shortest walk per tour (m), including leaving and returning to the dispatch point; 0 for a tour without lines.

    `tour` is the line's tour number (0..`n_tours` − 1, in any order), `x`, `y` the coordinates of its slot."""

    a = _key(tour, x, y, n_tours)
    if len(a) == 0:
        return np.zeros(n_tours)
    return _solve(np.sort(a), n_tours, False)[0]


def shortest(tour: np.ndarray, x: np.ndarray, y: np.ndarray, n_tours: int) -> tuple[np.ndarray, np.ndarray]:
    """`shortest_m`, and the line's position on that walk within its tour (from 1). Lines at the same bay keep
    their input order."""

    a = _key(tour, x, y, n_tours)
    if len(a) == 0:
        return np.zeros(n_tours), np.zeros(0, np.int64)
    o = np.argsort(a, kind="stable")
    a = a[o]
    m, visit = _solve(a, n_tours, True)
    t = a >> (_AISLE_BITS + _BAY_BITS)
    o = o[np.lexsort((visit, t))]
    new = np.ones(len(t), bool)
    new[1:] = t[1:] != t[:-1]
    i = np.arange(len(t))
    sequence = np.empty(len(t), np.int64)
    sequence[o] = i - np.maximum.accumulate(np.where(new, i, 0)) + 1
    return m, sequence
