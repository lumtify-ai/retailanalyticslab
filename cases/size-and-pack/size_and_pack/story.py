"""Story choice: the scene of article 1, from the data (spec §6, the ladder).

Rule: this is a decision module; it reads only the published tables and the curve at the decision
(`curve.Curve`) and touches neither the referee nor the measurement modules (AST lock,
`tests/test_leak.py`). The hidden size shift reaches this module only as the `choose(..., shift=)`
argument, a `Series`; the module never reads it itself. The measurement side gives the argument
(`story_run`; `python -m size_and_pack.story_run`). The scene is built only from rows before the
decision day; the initial-allocation rows of the published `shipment` table may be read here (the
curve does not read them: spec §0/13; this is the story, not the curve).

**The scene.** Two stores that receive the same pack, and one Collection option:

- The **large** store: profile `large` (its curve readable: `Curve.source` "store"), in Anatolia
  (outside Istanbul; Veli's). In the option, sizes 4 and 5 see a day off the shelf (sell out) in the
  first `EARLY_WEEKS` (2) full weeks after arrival, and sell out before every other size (the other
  sizes sell out later or never); size 1 is never off the shelf for `WINDOW_WEEKS` (8) weeks and
  there is stock on the shelf at the end of the window.
- The **small** store: profile `small`, in Istanbul (Ali's); the other way round: sizes 1 and 2
  sell out in the first weeks, size 5 stays.
- The initial allocation pack both receive is the same and is Lumoda's standard pack
  (`LUMODA_PACK`; from the `initial_allocation` rows of the published `shipment` and the `pack`
  table: packs = units of a size ÷ the pack's content in that size, the same in every size).

**Weeks.** `start` is the first Monday after the arrival at the store (`arrival_date`); week k =
[start + 7(k−1), start + 7k), its snapshot is the Monday start + 7k (`in_stock_days` describes the
seven days before). Days off the shelf = 7 − `in_stock_days`. The sell-out week: the first week with
a day off the shelf. A size that stays: every snapshot of the window is there, none has a day off
the shelf, and the last snapshot has units > 0. Sales: the weekly sales (`date` the Monday of the
week) in [start, start + 7 × `WINDOW_WEEKS`). The window must end before the decision day.

**Scene order.** First the roles that fit the cast (large in Anatolia, small in Istanbul), then the
number of target sizes sold out (more is better), then the sum of the sell-out weeks (earlier is
better), then the units of the staying sizes in the last snapshot (more is better), then the option
and store ids (in canonical order: `ordering`).

**Relaxation** (`STEPS`, `LADDER`; each step adds to the one before, the relaxed condition is written
to `relaxed`): (1) the early window is 3 weeks, (2) 4 weeks; (3) instead of the same option, options
of the same season and size set (similar options) for the two stores; (4) the option comes not from
the calibration season (the season of the first launch after `CALIBRATION_DECISION_DAY`; SS24) but
from any Collection season before the decision; (5) the roles are free: if the data's split of
regions and profiles is the other way round, the store shifted to large sizes may be in Istanbul and
the one shifted to small sizes in Anatolia (the story follows the data, whose store it is changes,
the lesson stays the same; the pair that fits the cast comes first); (6) the condition that the
target sizes sell out before the other sizes is dropped (it was not in the first version; it was
added after a weak scene was seen in the real data, `choose(..., first=False)` gives the choice
without it and the report prints both); (7) one of the target sizes sells out, not both (size 4 or
5 in the large store, size 1 or 2 in the small one). The lesson relaxes last. If no step has a scene,
an error.

**Referee.** If `shift` is given (store → the effective hidden shift, −1 / 0 / +1), the first
**confirmed** scene in scene order is chosen: the large store's shift is +1, the small one's −1.
The number of scenes skipped is in `rejected`. If no scene is confirmed, an error.

**Alternative.** The second scene found by the same ladder with the first scene's two stores left
out (`alternative`); otherwise `None`.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from size_and_pack import constants, ordering, source

EARLY_WEEKS = 2
WINDOW_WEEKS = constants.CURVE_WINDOW_WEEKS
TARGET = {"large": (4, 5), "small": (1, 2)}        # the sizes that sell out in the first weeks
LEFT = {"large": 1, "small": 5}                    # the size that stays on the shelf through the window
SEASONAL = "Collection"
INITIAL_ALLOCATION = "initial_allocation"          # the shipment type (glossary values.tsv: ilk_dagitim)
_DAY = pd.Timedelta(days=1)
_WEEK = pd.Timedelta(weeks=1)


@dataclass(frozen=True)
class Step:
    """One step of the ladder: the conditions searched and the record of what has relaxed so far."""
    early: int          # the target sizes sell out in the first `early` full weeks after arrival
    same_option: bool   # the two stores in the same option (False: the same season and size set)
    season: str         # "calibration": the calibration season | "all": every Collection season before the decision
    roles: str          # "cast": large in Anatolia, small in Istanbul | "free": one in Istanbul, one in Anatolia
    two_sizes: bool     # both target sizes sell out (False: one of them)
    first: bool         # the target sizes that sell out early sell out before every other size
    relaxed: tuple[str, ...]


STEPS = (
    ("early", 3, "early window: the target sizes sell out in the first 3 weeks (instead of 2)"),
    ("early", 4, "early window: the target sizes sell out in the first 4 weeks"),
    ("same_option", False, "option: instead of the same option, the two stores get options of the same "
                           "season and the same size set"),
    ("season", "all", "season: every Collection season before the decision instead of the calibration "
                      "season"),
    ("roles", "free", "roles free: the store shifted to large sizes may be in Istanbul and the one shifted "
                      "to small sizes in Anatolia (the story follows the data; the pair that fits the cast "
                      "first)"),
    ("first", False, "order: the condition that the target sizes sell out before the other sizes is "
                     "dropped (another size may sell out in the same week or later)"),
    ("two_sizes", False, "lesson: one of the target sizes sells out, not both (size 4 or 5 in the large "
                         "store, size 1 or 2 in the small one)"),
)


def _ladder() -> tuple[Step, ...]:
    k = Step(EARLY_WEEKS, True, "calibration", "cast", True, True, ())
    result = [k]
    for name, value, text in STEPS:
        k = replace(k, **{name: value}, relaxed=k.relaxed + (text,))
        result.append(k)
    return tuple(result)


LADDER = _ladder()


@dataclass(frozen=True)
class Story:
    """The chosen scene.

    large, small   the store record: store, istanbul, profile, curve [5], option, season, size_set,
                   arrival, start (the Monday of the first full week), pattern, packs, sales, sizes
                   [{size_order, size, received, sales, sold_out_week, empty_days, left}]
    step           which step of the ladder (0 the strict one)
    relaxed        the record of the relaxed conditions (empty: the strict ladder)
    roles          "cast" (large in Anatolia, small in Istanbul) | "reversed"
    chain          [5] the chain curve (for comparison)
    rejected       the scenes skipped because the referee did not confirm them
    check          None or {"shift": {m: k}, "large": bool, "small": bool}
    alternative    the second scene (outside the first scene's stores) or None"""
    large: dict
    small: dict
    step: int
    relaxed: list
    roles: str
    chain: list
    rejected: int = 0
    check: dict | None = None
    alternative: "Story | None" = field(default=None)

    def as_dict(self) -> dict:
        """The form that can be written to JSON (`output/story.json`)."""
        return {"large": self.large, "small": self.small, "step": int(self.step),
                "relaxed": list(self.relaxed), "roles": self.roles, "chain": list(self.chain),
                "rejected": int(self.rejected), "check": self.check,
                "window_weeks": WINDOW_WEEKS,
                "alternative": None if self.alternative is None else self.alternative.as_dict()}


# ---------------------------------------------------------------------------
# Cells: store × option
# ---------------------------------------------------------------------------


def _next_monday(t: pd.Series) -> pd.Series:
    """The first Monday on or after the date."""
    t = pd.to_datetime(t).dt.normalize()
    return t + pd.to_timedelta((7 - t.dt.weekday) % 7, unit="D")


def _calibration_season(products: pd.DataFrame) -> set[str]:
    """The calibration season: the season of the first Collection launch after
    `CALIBRATION_DECISION_DAY`."""
    c = products[products["line"].astype(str) == SEASONAL]
    launch = pd.to_datetime(c["launch_date"])
    after = launch[launch > constants.CALIBRATION_DECISION_DAY]
    if after.empty:
        return set()
    return set(c.loc[launch == after.min(), "season_code"].astype(str))


def _pack_contents(pack: pd.DataFrame) -> dict[str, tuple[int, ...]]:
    """pack_id → the five-size content (size order 1..5)."""
    p = pack.assign(pack_id=pack["pack_id"].astype(str))
    t = p.pivot_table(index="pack_id", columns="size_order", values="units", aggfunc="sum", fill_value=0)
    t = t.reindex(columns=range(1, constants.SIZE_COUNT + 1), fill_value=0)
    return {pid: tuple(int(x) for x in r) for pid, r in zip(t.index, t.to_numpy())}


_KEY = ["store_id", "option_id"]
_CANONICAL = [("store_id", "store_id"), ("option_id", "option_id")]


def cells(tables: dict, candidates: list[str], decision_day) -> pd.DataFrame:
    """The candidate stores' Collection initial allocations before the decision (store × option) and
    their window measures (module note). One row: store_id, option_id, season, size_set, arrival,
    start, pattern, packs and for size order b = 1..5: received_b, sales_b, sold_out_b (week or NaN),
    empty_b (days off the shelf), left_b (units in the last snapshot), full_b (are all the window's
    snapshots there), size_b (the size's name). Rows in (store_id, option_id) canonical order."""
    decision = pd.Timestamp(decision_day).normalize()
    u = source.five_size(tables["product"])
    u = u[(u["line"].astype(str) == SEASONAL) & (pd.to_datetime(u["launch_date"]) < decision)]
    u = pd.DataFrame({"product_id": u["product_id"].astype(str).to_numpy(),
                      "option_id": u["option_id"].astype(str).to_numpy(),
                      "season": u["season_code"].astype(str).to_numpy(),
                      "size_set": u["size_set"].astype(str).to_numpy(),
                      "size": u["size"].astype(str).to_numpy(), "b": u["size_order"].to_numpy(dtype=np.int64)})
    cand = set(candidates)
    sv = tables["shipment"]
    sv = sv[(sv["type"].astype(str) == INITIAL_ALLOCATION).to_numpy()
            & (pd.to_datetime(sv["date"]) < decision).to_numpy()
            & sv["destination"].astype(str).isin(cand).to_numpy()]
    sv = pd.DataFrame({"store_id": sv["destination"].astype(str).to_numpy(),
                       "product_id": sv["product_id"].astype(str).to_numpy(),
                       "arrival": pd.to_datetime(sv["arrival_date"]).to_numpy(),
                       "units": sv["units"].to_numpy(dtype=np.int64),
                       "pack_id": sv["pack_id"].astype(str).to_numpy()}).merge(u, on="product_id", how="inner")
    if sv.empty:
        return pd.DataFrame()
    contents = _pack_contents(tables["pack"])
    # the groups' order does not change a value (first / min / a set per group); the rows are put in
    # canonical (store, option) order right away, which the Turkish edition's sorted groupby gives
    g = sv.groupby(_KEY, sort=True)
    h = g.agg(season=("season", "first"), size_set=("size_set", "first"), arrival=("arrival", "min"),
              # only a single pack id is used (`pack_ids[0]` when there is one): the order of
              # several does not matter; the standard ids (PK01 …) sort as the Turkish PKT01 … anyway
              pack_ids=("pack_id", lambda s: tuple(sorted(set(s))))).reset_index()
    h = ordering.sort_frame(h, _CANONICAL).reset_index(drop=True)
    h["start"] = _next_monday(h["arrival"])
    h = h[h["start"] + WINDOW_WEEKS * _WEEK <= decision].reset_index(drop=True)
    if h.empty:
        return h
    received = sv.pivot_table(index=_KEY, columns="b", values="units", aggfunc="sum",
                              fill_value=0).reindex(columns=range(1, 6), fill_value=0)
    h = h.join(received.rename(columns=lambda b: f"received_{b}"), on=_KEY)
    patterns, packs = [], []
    for pids, *units_b in zip(h["pack_ids"], *(h[f"received_{b}"] for b in range(1, 6))):
        d = contents.get(pids[0]) if len(pids) == 1 else None
        n = None
        if d is not None and all(x >= 0 for x in d) and sum(d) > 0:
            ratios = {a // x for a, x in zip(units_b, d) if x > 0}
            if len(ratios) == 1 and all(a == next(iter(ratios)) * x for a, x in zip(units_b, d)):
                n = next(iter(ratios))
        patterns.append("-".join(map(str, d)) if d is not None and n is not None else None)
        packs.append(n)
    h["pattern"], h["packs"] = patterns, packs
    h = h.drop(columns=["pack_ids"])

    names = u.drop_duplicates(["option_id", "b"]).pivot(index="option_id", columns="b", values="size")
    sku = u.set_index("product_id")
    chosen = set(h["option_id"])
    st = tables["stock"]
    st = st[st["store_id"].astype(str).isin(cand).to_numpy() & st["product_id"].astype(str).isin(
        set(u.loc[u["option_id"].isin(chosen), "product_id"])).to_numpy()
        & (pd.to_datetime(st["date"]) < decision).to_numpy()]
    st = pd.DataFrame({"store_id": st["store_id"].astype(str).to_numpy(),
                       "product_id": st["product_id"].astype(str).to_numpy(),
                       "date": pd.to_datetime(st["date"]).to_numpy(), "units": st["units"].to_numpy(dtype=np.int64),
                       "in_stock": st["in_stock_days"].to_numpy(dtype=np.int64)})
    st["option_id"] = st["product_id"].map(sku["option_id"])
    st["b"] = st["product_id"].map(sku["b"]).astype(np.int64)
    st = st.merge(h[["store_id", "option_id", "start"]], on=_KEY, how="inner")
    k = (st["date"] - st["start"]) / _WEEK
    st = st[(k >= 1) & (k <= WINDOW_WEEKS) & (k == np.floor(k))].assign(k=k.astype(np.int64))
    st["empty"] = (7 - st["in_stock"]).clip(lower=0)

    sa = tables["sales"]
    sa = sa[sa["store_id"].astype(str).isin(cand).to_numpy() & (pd.to_datetime(sa["date"]) < decision).to_numpy()
            & (sa["units"].to_numpy() > 0)]
    sa = pd.DataFrame({"store_id": sa["store_id"].astype(str).to_numpy(),
                       "product_id": sa["product_id"].astype(str).to_numpy(),
                       "date": pd.to_datetime(sa["date"]).to_numpy(), "units": sa["units"].to_numpy(dtype=np.int64)})
    sa = sa[sa["product_id"].isin(sku.index)]
    sa["option_id"] = sa["product_id"].map(sku["option_id"])
    sa["b"] = sa["product_id"].map(sku["b"]).astype(np.int64)
    sa = sa.merge(h[["store_id", "option_id", "start"]], on=_KEY, how="inner")
    sa = sa[(sa["date"] >= sa["start"]) & (sa["date"] < sa["start"] + WINDOW_WEEKS * _WEEK)]
    sales = sa.pivot_table(index=_KEY, columns="b", values="units", aggfunc="sum",
                           fill_value=0).reindex(columns=range(1, 6), fill_value=0)
    h = h.join(sales.rename(columns=lambda b: f"sales_{b}"), on=_KEY)

    key = ["store_id", "option_id", "b"]
    sold_out = st[st["empty"] > 0].groupby(key)["k"].min().rename("sold_out")
    empty = st.groupby(key)["empty"].sum().rename("empty")
    snapshots = st.groupby(key)["k"].nunique().rename("snapshots")
    last = st[st["k"] == WINDOW_WEEKS].groupby(key)["units"].sum().rename("left")
    measures = pd.concat([sold_out, empty, snapshots, last], axis=1).reset_index()
    for name, default in (("sold_out", np.nan), ("empty", 0), ("snapshots", 0), ("left", 0)):
        p = measures.pivot_table(index=_KEY, columns="b", values=name, aggfunc="first")
        p = p.reindex(columns=range(1, 6))
        h = h.join(p.rename(columns=lambda b, a=name: f"{a}_{b}"), on=_KEY)
        for b in range(1, 6):
            if name != "sold_out":
                h[f"{name}_{b}"] = h[f"{name}_{b}"].fillna(default).astype(np.int64)
    for b in range(1, 6):
        h[f"sales_{b}"] = h[f"sales_{b}"].fillna(0).astype(np.int64)
        h[f"full_{b}"] = h[f"snapshots_{b}"] == WINDOW_WEEKS
        h[f"size_{b}"] = h["option_id"].map(names[b]) if b in names.columns else None
    return ordering.sort_frame(h, _CANONICAL).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Candidates and order
# ---------------------------------------------------------------------------


def _eligible(h: pd.DataFrame, role: str, step: Step, calibration_season: set) -> pd.DataFrame:
    """The cells that meet the step's condition for `role` ("large" | "small"); extra columns:
    n_sold_out (target sizes sold out early), early (the sum of their weeks), left (the staying
    size's last units)."""
    target, stay = TARGET[role], LEFT[role]
    other = [b for b in range(1, constants.SIZE_COUNT + 1) if b not in target]
    H = np.column_stack([h[f"sold_out_{b}"].to_numpy(dtype="float64") for b in target])
    early = H <= step.early
    n = early.sum(axis=1)
    condition = (n == len(target)) if step.two_sizes else (n >= 1)
    last_target = np.where(early, H, -np.inf).max(axis=1)
    first_other = np.fmin.reduce(np.column_stack([h[f"sold_out_{b}"].to_numpy(dtype="float64") for b in other]),
                                 axis=1, initial=np.inf)
    first = (last_target < first_other) if step.first else np.ones(len(h), dtype=bool)
    stays = h[f"full_{stay}"].to_numpy() & (h[f"empty_{stay}"].to_numpy() == 0) & (h[f"left_{stay}"].to_numpy() > 0)
    lumoda = (h["pattern"] == "-".join(map(str, constants.LUMODA_PACK))).to_numpy()
    season = np.ones(len(h), dtype=bool) if step.season == "all" else h["season"].isin(calibration_season).to_numpy()
    pick = condition & first & stays & lumoda & season
    d = h.loc[pick].copy()
    d["n_sold_out"] = n[pick]
    d["early"] = np.where(early[pick], H[pick], 0).sum(axis=1)
    d["left"] = d[f"left_{stay}"]
    return d


def _scenes(h: pd.DataFrame, world: dict, step: Step, excluded: frozenset) -> list[tuple]:
    """The step's candidate scenes in scene order: (large row, small row, reversed or not)."""
    ist = world["istanbul"]
    scenes = []
    for reversed_ in ((False,) if step.roles == "cast" else (False, True)):
        rl = h[h["store_id"].map(lambda m: world["profile"].get(m) == "large" and ist[m] == reversed_)]
        rs = h[h["store_id"].map(lambda m: world["profile"].get(m) == "small" and ist[m] != reversed_)]
        rl = _eligible(rl[~rl["store_id"].isin(excluded)], "large", step, world["calibration_season"])
        rs = _eligible(rs[~rs["store_id"].isin(excluded)], "small", step, world["calibration_season"])
        if rl.empty or rs.empty:
            continue
        on = ["option_id"] if step.same_option else ["season", "size_set"]
        c = rl.merge(rs, on=on, suffixes=("_l", "_s"))
        if c.empty:
            continue
        for _, r in c.iterrows():
            ol = r["option_id"] if step.same_option else r["option_id_l"]
            os_ = r["option_id"] if step.same_option else r["option_id_s"]
            # the ids break ties in the Turkish text order: canonical keys
            key = (int(reversed_), -(r["n_sold_out_l"] + r["n_sold_out_s"]), r["early_l"] + r["early_s"],
                   -(r["left_l"] + r["left_s"]), ordering.key("option_id", ol), ordering.key("option_id", os_),
                   ordering.key("store_id", r["store_id_l"]), ordering.key("store_id", r["store_id_s"]))
            scenes.append((key, (r["store_id_l"], ol), (r["store_id_s"], os_), reversed_))
    scenes.sort(key=lambda x: x[0])
    return [(l_, s_, t) for _, l_, s_, t in scenes]


def _scene_record(h: pd.DataFrame, world: dict, cell: tuple[str, str]) -> dict:
    m, o = cell
    r = h[(h["store_id"] == m) & (h["option_id"] == o)].iloc[0]
    sizes = []
    for b in range(1, 6):
        sold_out = r[f"sold_out_{b}"]
        sizes.append({"size_order": b, "size": None if r[f"size_{b}"] is None else str(r[f"size_{b}"]),
                      "received": int(r[f"received_{b}"]), "sales": int(r[f"sales_{b}"]),
                      "sold_out_week": None if pd.isna(sold_out) else int(sold_out),
                      "empty_days": int(r[f"empty_{b}"]), "left": int(r[f"left_{b}"])})
    return {"store": m, "istanbul": bool(world["istanbul"][m]), "profile": world["profile"][m],
            "curve": [float(x) for x in world["curve"].loc[m]], "option": o, "season": str(r["season"]),
            "size_set": str(r["size_set"]), "arrival": pd.Timestamp(r["arrival"]).date().isoformat(),
            "start": pd.Timestamp(r["start"]).date().isoformat(), "pattern": r["pattern"],
            "packs": int(r["packs"]), "sales": int(sum(x["sales"] for x in sizes)), "sizes": sizes}


def _find(h: pd.DataFrame, world: dict, shift, excluded: frozenset, ladder=LADDER) -> Story:
    rejected = 0
    for i, step in enumerate(ladder):
        for lg, sm, reversed_ in _scenes(h, world, step, excluded):
            check = None
            if shift is not None:
                kl, ks = int(shift[lg[0]]), int(shift[sm[0]])
                check = {"shift": {lg[0]: kl, sm[0]: ks}, "large": kl == 1, "small": ks == -1}
                if not (check["large"] and check["small"]):
                    rejected += 1
                    continue
            return Story(large=_scene_record(h, world, lg), small=_scene_record(h, world, sm), step=i,
                         relaxed=list(step.relaxed), roles="reversed" if reversed_ else "cast",
                         chain=[float(x) for x in world["chain"]], rejected=rejected, check=check)
    if rejected:
        raise ValueError(f"no story scene found: the referee did not confirm {rejected} candidate scenes "
                         "(the large store's shift is not +1 or the small store's not −1)")
    raise ValueError("no suitable story scene: no step of the ladder has a scene")


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------


def choose(tables: dict, curve, decision_day, *, shift: pd.Series | None = None, first: bool = True) -> Story:
    """Chooses the scene (module note).

    tables   published: store, store_event, product, sales (at least date, store_id, product_id,
             units; daily or weekly), stock (Monday snapshots), shipment, pack
    curve    the `curve.Curve` at the decision (profile, source, store curve, chain)
    shift    store → the effective hidden shift (optional; only the check, the measurement side
             gives it)
    first    False: the condition "the target sizes sell out first" is searched on no step (it was
             added after the results were seen; the report prints the choice without it too). The
             step indexes stay the same."""
    k = source.scope(tables, decision_day).set_index("store_id")
    candidates = [m for m in curve.store.index if curve.source.get(m) == "store" and m in k.index
                  and curve.profile.get(m) in TARGET]
    world = {"istanbul": k["istanbul"].astype(bool).to_dict(), "profile": curve.profile.to_dict(),
             "curve": curve.store, "chain": curve.chain,
             "calibration_season": _calibration_season(tables["product"])}
    if shift is not None:
        shift = shift.copy()
        shift.index = shift.index.astype(str)
        missing = [m for m in candidates if m not in shift.index]
        if missing:
            raise ValueError(f"candidate store without a shift: {missing[:5]}")
    h = cells(tables, candidates, decision_day)
    if h.empty:
        raise ValueError("no suitable story scene: the candidate stores have no initial allocation "
                         "before the decision")
    ladder = LADDER if first else tuple(replace(k, first=False) for k in LADDER)
    main = _find(h, world, shift, frozenset(), ladder)
    try:
        alt = _find(h, world, shift, frozenset({main.large["store"], main.small["store"]}), ladder)
    except ValueError:
        alt = None
    return replace(main, alternative=alt)
