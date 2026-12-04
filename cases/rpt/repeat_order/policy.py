"""The arms: the v4 engine's `rpt` hook (`g -> {option: units}`).

Each arm (`ARMS`) runs its own rule for the Collection options of the game seasons
(AW24, SS25) and Lumoda's current rule (`base`, v4 `LumodaRPT`;
`repeat_order.engine.lumoda("rpt")`) for every other option — past and future seasons
are the same in every arm. The allocation rule is separate (`allocation.RULES`, the
replenishment hook).

    no_rpt     no RPT for the game options at all
    current    Banu's rule: v4 `LumodaRPT` itself (every option)
    frr        Banu's trigger (STR ≥ 55%, in time) on Monday h; quantity FRR (raw sales
               ÷ raw curve)
    recommend  candidate model (probability ≥ threshold) + newsvendor, h = 2…6, at the
               first alarm
    (oracle    in its own module: `repeat_order.oracle.Oracle`; knows the run's demand)

At most one RPT per option: an arm decides only for the game options with no RPT
(`rpt_count == 0`) (so does Lumoda).

THE RECOMMEND ARM, AT THE DECISION DATE. Every decision Monday `t` the arm estimates
from its own world's history: `snapshot.daily_from_view` (view → the shared daily
table; the engine runs with the history record, `needs_history`) →
`censoring.decision_rows` (decision-time Simple, decision pool = the game season's
Collection options, launch to `t`; Ruling R5) + `snapshot.state_from_view` →
`candidate.features` → the model's probability and the newsvendor quantity. The table
path calls the same functions with the published tables; the two paths give the same
estimate on the same input (`tests/test_snapshot.py`).

WHAT IS LEARNT OFFLINE IS DATA (`Learnt`): the option table, curves, uncertainty
(μ, σ), candidate models, p_md, decision-time multipliers, threshold. The arm takes them
as arguments; `parameters()` gives a digest of each (pickle sha256) and `engine.run`
adds it (with the type of the `base` it wraps) to the key itself
(`engine.policy_identity`): when what is learnt changes, the run cache changes too.
The same arm object can be used in two runs: it resets its state at the start of a
run.

LEAK. The arms other than the oracle use only the view, the world's public fields and
data learnt from past seasons; this module does not import `oracle`, `engine`, the
generator or the referee (`tests/test_leak.py`, transitive; a list of hidden fields).
"""

import dataclasses
import hashlib
import json
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import candidate, censoring, quantity, snapshot

GAME_SEASONS = ("AW24", "SS25")
WEEKS = censoring.DECISION_WEEKS


def _canonical(x, h) -> None:
    """Writes `x`'s content into `h` canonically: dict (keys sorted), list / tuple,
    numpy array (type, shape, bytes), numpy / Python numbers (value), DataFrame /
    Series / Index (columns, types, row digests), dataclass (type name + fields). Any
    other object (e.g. a trained model) by its pickle."""
    if isinstance(x, np.generic):
        x = x.item()
    if x is None or isinstance(x, (bool, int, float, str, bytes)):
        h.update(f"s{type(x).__name__}:{x!r};".encode("utf-8"))
    elif isinstance(x, dict):
        h.update(f"d{len(x)}:".encode())
        items = sorted(((_canonical_text(k), k) for k in x), key=lambda t: t[0])
        for km, k in items:
            h.update(km.encode("utf-8"))
            _canonical(x[k], h)
    elif isinstance(x, (list, tuple)):
        h.update(f"{'l' if isinstance(x, list) else 't'}{len(x)}:".encode())
        for v in x:
            _canonical(v, h)
    elif isinstance(x, np.ndarray):
        if x.dtype == object:
            _canonical(x.tolist(), h)
        else:
            h.update(f"a{x.dtype.str}{x.shape}:".encode())
            h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, pd.DataFrame):
        h.update(f"f{list(map(str, x.columns))}{[str(t) for t in x.dtypes]}:".encode("utf-8"))
        h.update(pd.util.hash_pandas_object(x, index=True).to_numpy().tobytes())
    elif isinstance(x, pd.Series):
        h.update(f"r{x.name!r}{x.dtype}:".encode("utf-8"))
        h.update(pd.util.hash_pandas_object(x, index=True).to_numpy().tobytes())
    elif isinstance(x, pd.Index):
        h.update(f"i{x.dtype}:".encode())
        h.update(pd.util.hash_pandas_object(x).to_numpy().tobytes())
    elif isinstance(x, pd.Timestamp):
        h.update(f"z{x.isoformat()};".encode())
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        h.update(f"c{type(x).__module__}.{type(x).__qualname__}:".encode())
        _canonical({f.name: getattr(x, f.name) for f in dataclasses.fields(x)}, h)
    else:
        h.update(b"p")
        h.update(pickle.dumps(x, protocol=5))


def _canonical_text(k) -> str:
    h = hashlib.sha256()
    _canonical(k, h)
    return h.hexdigest()


def content_hash(obj) -> str:
    """The content digest of an object learnt offline (`_canonical` sha256, first 20
    characters): for the run cache key (`parameters`). It does not depend on pickle's
    object sharing (memo): a curve reloaded from disk gives the same digest. An object
    it does not know (a trained model) is digested by its pickle; for its stability
    see `Learnt.freeze`."""
    h = hashlib.sha256()
    _canonical(obj, h)
    return h.hexdigest()[:20]


LEARNT_PARTS = ("options", "curves", "uncertainty", "models", "p_md", "multipliers")


@dataclass(frozen=True)
class Learnt:
    """What the arms learnt offline (only from the seasons closed before the game
    season; see `curve`, `quantity`, `candidate`).

    options      per option: option_id, season_code, line, wave, launch_date,
                 markdown_start, repeat_order_weeks, initial_buy, moq_per_option,
                 selling_weeks, list_price, cost_price, origin (`candidate.features`' `opt`)
    curves       season → {(method, target): Curve}
    uncertainty  season → `quantity.Uncertainty`
    models       season → an object with `probability(rows, model)` (`candidate.Models`)
    p_md         option_id → the expected markdown-period price
    multipliers  decision date (Monday, Timestamp) → the `Multipliers` known then
                 (listed with `decision_dates`)
    threshold    the candidate model's probability threshold
    identity     if given, the fixed identity of `parameters()` (`freeze`)"""

    options: pd.DataFrame
    curves: dict
    uncertainty: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    p_md: object = None
    multipliers: dict = field(default_factory=dict)
    threshold: float = candidate.THRESHOLD
    identity: str | None = None

    def multiplier(self, t) -> object:
        t = pd.Timestamp(t).normalize()
        if t not in self.multipliers:
            raise KeyError(f"no decision date {t.date()} in Learnt.multipliers (build it with decision_dates)")
        return self.multipliers[t]

    def _digests(self) -> dict:
        return {"options": content_hash(self.options), "curves": content_hash(self.curves),
                "uncertainty": content_hash(self.uncertainty), "models": content_hash(self.models),
                "p_md": content_hash(self.p_md),
                "multipliers": content_hash(sorted(self.multipliers.items(), key=lambda kv: kv[0]))}

    def parameters(self) -> dict:
        """A digest per part (+ threshold). With an `identity` (`freeze`) every part
        carries that identity: a DataFrame and a model pickle may not stay byte for byte
        the same over a round trip, and the run key of a reloaded learning must not
        change."""
        if self.identity is not None:
            return {k: f"identity:{self.identity[:20]}" for k in LEARNT_PARTS} | {"threshold": float(self.threshold)}
        return self._digests() | {"threshold": float(self.threshold)}

    def freeze(self) -> "Learnt":
        """A copy that takes the content digests once and writes them into `identity`
        (for a learning written to disk; `game.preparation`). Itself if already
        frozen."""
        if self.identity is not None:
            return self
        text = json.dumps(self.parameters(), sort_keys=True)
        return dataclasses.replace(self, identity=hashlib.sha256(text.encode("utf-8")).hexdigest())


def decision_dates(options: pd.DataFrame, season: str, weeks=WEEKS,
                   line: str = "Collection") -> list[pd.Timestamp]:
    """The decision Mondays of the season's `line` waves (launch + 7h, h ∈ weeks), sorted."""
    o = options[(options["season_code"] == season) & (options["line"] == line)]
    return sorted({pd.Timestamp(lan).normalize() + pd.Timedelta(days=7 * int(h))
                   for lan in pd.to_datetime(o["launch_date"]).unique() for h in weeks})


class ArmRPT:
    """`decide` for the game options, `base` (Lumoda) for the others."""

    name = "arm"
    needs_history = False

    def __init__(self, base, game_seasons=GAME_SEASONS):
        self.base = base
        self.game_seasons = tuple(game_seasons)
        self.log: list[dict] = []
        self._world = None
        self._last_day = None

    def _reset(self) -> None:
        """Start of a run: the arm's in-run state (subclasses extend it)."""
        self.log = []

    def _run_start(self, g) -> None:
        """A new run (the world changed or the day went back): set up the world, reset
        the state. The same arm object can be used in two runs; the log is the last
        run's."""
        if self._world is not g.world or self._last_day is None or g.day <= self._last_day:
            if self._world is not g.world:
                self._prepare(g.world)
            self._reset()
        self._last_day = int(g.day)

    def _prepare(self, w) -> None:
        self._world = w
        opt = w.options
        self.in_game = ((opt["line"] == "Collection").to_numpy()
                        & opt["season_code"].isin(self.game_seasons).to_numpy())
        self.launch = opt["launch_day"].to_numpy()
        self.markdown = opt["markdown_day"].to_numpy()
        self.option_id = opt["option_id"].astype(str).to_numpy()
        self.season = opt["season_code"].astype(str).to_numpy()
        self.wave = opt["wave"].to_numpy()
        sup = w.suppliers.set_index("supplier_id")
        self.L = sup.loc[opt["supplier_id"], "repeat_order_weeks"].to_numpy().astype(int)
        self.moq = sup.loc[opt["supplier_id"], "moq_per_option"].to_numpy().astype(int)

    def decide(self, g, candidates: np.ndarray) -> dict:
        return {}

    def __call__(self, g) -> dict:
        self._run_start(g)
        outside = {int(o): q for o, q in self.base(g).items() if not self.in_game[o]}
        h_day = g.day - self.launch
        cand = np.flatnonzero(self.in_game & (h_day >= 0) & (h_day % 7 == 0) & (np.asarray(g.rpt_count) == 0))
        inside = self.decide(g, cand) if cand.size else {}
        return {**outside, **inside}

    def _record(self, g, o: int, units: int, **info) -> None:
        self.log.append({"day": int(g.day), "option": int(o), "option_id": self.option_id[o],
                         "h": int((g.day - self.launch[o]) // 7), "units": int(units), **info})

    def parameters(self) -> dict:
        """The definition that enters the run cache key (`engine.run` adds it itself:
        `engine.policy_identity`)."""
        return {"arm": self.name, "game_seasons": list(self.game_seasons)}

    def log_table(self) -> pd.DataFrame:
        """The RPTs the arm gave to the game options (the engine stores it with the run)."""
        if not self.log:
            return pd.DataFrame(columns=["day", "option", "option_id", "h", "units"])
        return pd.DataFrame(self.log)


class NoRPT(ArmRPT):
    name = "no_rpt"


class Current(ArmRPT):
    """Banu's rule: v4 `LumodaRPT` itself, for every option (the decisions for the game
    options are logged). With `no_rpt` + Lumoda's allocation the default engine = the
    published world."""

    name = "current"

    def __call__(self, g) -> dict:
        self._run_start(g)
        result = self.base(g)
        for o, q in sorted(result.items()):
            if self.in_game[o]:
                self._record(g, o, int(q))
        return result


class FRR(ArmRPT):
    """Banu's trigger on Monday `week` (chain STR ≥ 55%, launch + 3 weeks + RPT lead
    time < markdown start, goods sent to the stores); quantity FRR:
    Q2 = ((1 − ω) x / k_raw − Q1)⁺, x the chain's gross sales up to yesterday evening,
    k_raw the raw curve's (markdown target) accumulation to week h."""

    name = "frr"

    def __init__(self, base, learnt: Learnt, week: int = 3, game_seasons=GAME_SEASONS):
        super().__init__(base, game_seasons)
        self.learnt = learnt
        self.week = int(week)

    def parameters(self) -> dict:
        return {**super().parameters(), "week": self.week,
                "curves": content_hash({s: e[("raw", "markdown")] for s, e in self.learnt.curves.items()})}

    def decide(self, g, candidates):
        w = g.world
        shipped = np.asarray(g.shipped_option)
        sold = np.asarray(g.sold_option)
        result = {}
        for o in candidates:
            h = (g.day - self.launch[o]) // 7
            if h != self.week:
                continue
            in_time = self.launch[o] + 7 * quantity.RPT_FIRST_WEEK + 7 * self.L[o] < self.markdown[o]
            str_ = sold[o] / shipped[o] if shipped[o] > 0 else 0.0
            if shipped[o] <= 0 or str_ < quantity.RPT_STR_THRESHOLD or not in_time:
                continue
            e = self.learnt.curves[self.season[o]][("raw", "markdown")]
            x = float(sold[o])
            k = e.k((int(self.wave[o]),), h)
            q = quantity.frr(x, k, float(np.asarray(w.initial_buy)[o]), int(self.moq[o]))
            if q > 0:
                result[int(o)] = q
                self._record(g, o, q, x=x, str=float(str_))
        return result


class Recommend(ArmRPT):
    """Candidate model + newsvendor; every decision Monday the decision-time estimate
    from its own world's history (module note)."""

    name = "recommend"
    needs_history = True

    def __init__(self, base, learnt: Learnt, model: str = "lgbm", weeks=WEEKS,
                 game_seasons=GAME_SEASONS):
        super().__init__(base, game_seasons)
        self.learnt = learnt
        self.model = model
        self.weeks = tuple(int(h) for h in weeks)
        self.builder = None

    def parameters(self) -> dict:
        return {**super().parameters(), "model": self.model, "weeks": list(self.weeks),
                "learnt": self.learnt.parameters()}

    def decide(self, g, candidates):
        w = g.world
        h = (g.day - self.launch[candidates]) // 7
        candidates = candidates[np.isin(h, self.weeks)]
        if not candidates.size:
            return {}
        if self.builder is None or self.builder.world is not w:
            self.builder = snapshot.DailyBuilder(w)
        t = pd.Timestamp(g.date).normalize()
        lrn = self.learnt
        opt = lrn.options
        position = {oid: i for i, oid in enumerate(self.option_id)}
        result = {}
        for season in sorted(set(self.season[candidates])):
            ids = set(self.option_id[candidates[self.season[candidates] == season]])
            pool = censoring.decision_pool(opt, season, t)
            daily = self.builder(g, pool)
            rows = censoring.decision_rows(daily, opt, season, t, self.weeks, lrn.multiplier(t))
            rows = rows[rows["option_id"].astype(str).isin(ids)].reset_index(drop=True)
            if rows.empty:
                continue
            state = snapshot.state_from_view(g, rows["option_id"], self.builder.idx)
            record = rows.merge(state, on="option_id", how="left")
            feats = candidate.features(record, opt, lrn.curves[season], lrn.uncertainty[season], lrn.p_md)
            p = lrn.models[season].probability(feats, self.model)
            for r, pr in zip(feats.itertuples(index=False), p):
                if pr >= lrn.threshold and r.q_nv > 0:
                    o = position[str(r.option_id)]
                    result[o] = int(r.q_nv)
                    self._record(g, o, int(r.q_nv), p=float(pr), x=float(r.x), D=float(r.D),
                                 str=float(r.str), ip=float(r.ip))
        return result


ARMS = {"no_rpt": NoRPT, "current": Current, "frr": FRR, "recommend": Recommend}
