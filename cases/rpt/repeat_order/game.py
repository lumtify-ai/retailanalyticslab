"""The game: runs the arms on the same customer stream, in the v4 engine (spec §3.6,
§4.4).

    H   = preparation(path=0)             # realised history + learning
    e   = allocation_choice(H)            # four allocation rules in SS24
    K   = all_arms(H, best=e)             # {(arm, rule): RunRecord}, 14 pairs
    tab = summary_table(K, "SS25")        # arm × metric (against the no_rpt base)

    ..\\..\\.venv\\Scripts\\python -m repeat_order.game    # path 0's whole grid; output/game.json

PATH. A path is a demand seed (`demand_seed(path)`: path 0 the published world,
`None`; path p > 0 `DEMAND_BASE + p`). The world (stores, products, expected demand,
surprises) and the operations draws are the same on every path; only the customer
stream changes. Inside a path every arm shares the same seed: arm differences come
from decisions only.

PREPARATION (`preparation`). First the path's "realised history": an engine run with
Lumoda's current policies (Banu's RPT rule, today's allocation)
(`engine.run(name="lumoda")`). On path 0 the published form of this run is the
published v4 itself (`tests/test_engine.py::test_current_arm_equals_the_published_tables`);
the learning uses the published DuckDB and `prepare`'s daily table. On path p > 0 the
run's published form (`engine.published_form`: the same dirty records) is written to a
DuckDB in the path's folder, the daily table is built from it (`prepare.main`), and the
learning uses the same code. The learning (`learn`) uses only the tables in published
form, with the information the arm sees (Ruling R4):

    curves        on the first launch morning of game season G, from the seasons closed
                  before G (`curve.game_curves`)
    records       the past seasons' decision rows (`candidate.decision_records`; every
                  row with what is known at its own decision date)
    uncertainty   μ, σ (`quantity.calibration`)
    p_md          the past seasons' published `price` (`quantity.markdown_expectation`)
    models        logistic + LightGBM, with label (ii) (`candidate.label_adjusted`), only
                  the rows of the seasons closed before G
    multipliers   for every decision Monday of the game, those known at that date
                  (`prepare.multiplier_finder`)

What is learnt is the arm's data (`policy.Learnt`); its digests enter the run key
through the arm's `parameters()` (`engine.policy_identity`, R-T4f). The learning is
cached in the path's folder (`learning.pkl`; key: the fingerprints of the data file and
the daily table + the run code digest).

SIMPLIFICATION (from v3). SS25's learning uses AW24's REALISED (Banu's) history, not the
arm's own AW24; so do the decision-time multipliers of the recommend arm's SS25
decisions. The arm's decision-time estimate comes from its own world's history
(`policy.Recommend`, R5).

ALLOCATION RULE CHOICE (`allocation_choice`). Before the game, in SS24: Banu's RPTs, the
four rules only on SS24's Collection options; the RPT rule with the highest SS24
Collection profit (among b, c, d; a is today's rule, the comparison base). SS24's exit
curve as known on AW24's first launch morning (R4). The chosen rule enters the arm's
allocation policy as `rule` (in the key).

ORACLE (Ruling R7). The oracle arm sees the hidden demand of the `no_rpt` run with the
same seed ("the upper bound that knows the future demand had no RPT been given").

RUNS. Every run with `engine.run(..., lazy=True)` (cache `output/runs/`, sequential);
the returned `RunRecord` reads tables from disk on demand. `(current, a)` is the
preparation run itself (the same policies; that the wrappers do not break the engine
is tested in `tests/test_equivalence.py`). Every finished run is written to the
`progress` file (name, seconds, from the cache or not); a grid restarted after an
interruption continues from the cache.
"""

import hashlib
import json
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import allocation, candidate, curve, engine, metrics, oracle, policy, prepare, quantity, source

GAME = policy.GAME_SEASONS                      # ("AW24", "SS25")
CHOICE_SEASON = "SS24"
DEMAND_BASE = 20261009
OUTPUT = Path(__file__).resolve().parents[1] / "output"
PATHS_DIR = OUTPUT / "paths"
PROGRESS = OUTPUT / "progress.jsonl"
RULE_CANDIDATES = ("b", "c", "d")
DATABASE = "lumoda-v4.duckdb"


def demand_seed(path: int, base: int = DEMAND_BASE) -> int | None:
    """The path's demand seed: path 0 the published world (None), path p > 0 `base + p`."""
    return None if int(path) == 0 else int(base) + int(path)


def _progress(name: str, sec: float, from_cache: bool, file: Path | None = PROGRESS, **extra) -> None:
    row = {"name": name, "seconds": round(float(sec), 1), "from_cache": bool(from_cache),
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if file is not None:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        with open(file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run(name: str, progress: Path | None = PROGRESS, **kw):
    t0 = time.perf_counter()
    k = engine.run(name=name, lazy=True, **kw)
    _progress(name, time.perf_counter() - t0, k.from_cache, progress,
              engine_seconds=k.meta.get("engine_seconds"), peak_gb=k.meta.get("peak_memory_gb"))
    return k


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


@dataclass
class Preparation:
    """A path's realised history and what is learnt from it (module note)."""

    path: int
    demand_seed: int | None
    run: engine.RunRecord              # Lumoda run (realised history; = (current, a))
    learnt: policy.Learnt
    curves_exit: dict                  # season → exit curve (GAME + CHOICE_SEASON)
    records: pd.DataFrame              # the past seasons' decision rows
    training: dict                     # game season → labelled training rows
    db: Path
    data_dir: Path
    cache: Path
    scale: str = "full"
    times: dict = field(default_factory=dict)


def _sha(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _fingerprint(path: Path) -> list:
    d = Path(path).stat()
    return [Path(path).name, d.st_size, d.st_mtime_ns]


def build_database(run, db: Path, scale: str = "full") -> Path:
    """Writes the run's published form (`engine.published_form`) to `db` (the same way as
    the published v4 DuckDB: `CREATE TABLE … AS SELECT` per table). The `<db>.run` beside
    it holds the run's key; built from the same run, it is not written again."""
    import duckdb

    db = Path(db)
    trace = db.with_suffix(".run")
    key = run.meta["key"]
    if db.exists() and trace.exists() and trace.read_text(encoding="utf-8") == key:
        return db
    db.parent.mkdir(parents=True, exist_ok=True)
    tables = engine.published_form({a: run.table(a) for a in run.meta["tables"]}, scale)
    temp = db.with_name(db.name + ".writing")
    temp.unlink(missing_ok=True)
    con = duckdb.connect(str(temp))
    try:
        for name, df in tables.items():
            con.register("temp_frame", df)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM temp_frame")
            con.unregister("temp_frame")
    finally:
        con.close()
    del tables
    trace.unlink(missing_ok=True)
    temp.replace(db)
    trace.write_text(key, encoding="utf-8")
    return db


def build_daily(db: Path, data_dir: Path) -> Path:
    """`prepare`'s daily table (`data_dir/daily.parquet`), from `db`; not rebuilt if it
    exists and was built from the same file."""
    prepare.main(["--output", str(data_dir), "--db", str(db)])
    return Path(data_dir) / prepare.DAILY


def learn(db: Path, data_dir: Path, run=None) -> dict:
    """The learning of the game seasons (module note), only from `db`'s published tables
    and the daily table in `data_dir`. With `run` (the realised history's run) the
    training rows also get label (i) for the report only (`label_true`; the model does
    not see it)."""
    times = {}
    t0 = time.perf_counter()
    con = source.connect(db)
    try:
        path = prepare.daily_path(data_dir, con)
        find = prepare.multiplier_finder(con, path, data_dir)
        t = source.load(db)
        opt = source.options(t)
        past = source.past_seasons(GAME[-1])
        daily = prepare.pool_daily(path, con, curve.past_pool(opt, past), curve.game_start(opt, GAME[-1]))
        times["daily"] = time.perf_counter() - t0

        a = time.perf_counter()
        curves = {G: curve.game_curves(daily, opt, G, find(curve.game_start(opt, G))) for G in GAME}
        t_choice = curve.game_start(opt, GAME[0])
        cx_choice = curve.learn_curve(curve.past_demand(daily, opt, GAME[0], find(t_choice)), opt,
                                      [CHOICE_SEASON], "adjusted", target="exit")
        times["curve"] = time.perf_counter() - a

        a = time.perf_counter()
        records = candidate.decision_records(daily, opt, past, find, candidate.table_state(t))
        times["records"] = time.perf_counter() - a

        a = time.perf_counter()
        curve_cache = dict(curves)
        uncertainty, models, training, p_md = {}, {}, {}, []
        col = opt["line"] == "Collection"
        for G in GAME:
            uncertainty[G] = quantity.calibration(daily, opt, G, find, curves=curve_cache, summaries=records)
            expectation = quantity.markdown_expectation(con, G)
            scope = opt[col & opt["season_code"].isin(source.past_seasons(G) + (G,))]
            p_g = quantity.markdown_prices(scope, expectation, curves[G][("adjusted", "exit")])
            p_md.append(p_g[scope.loc[scope["season_code"] == G, "option_id"].astype(str)])
            rows = candidate.features(candidate.training_rows(records, G), opt, curves[G], uncertainty[G], p_g)
            rows = candidate.label_adjusted(rows, daily, opt, G, find)
            models[G] = candidate.Models(rows, G)
            training[G] = rows
        times["model"] = time.perf_counter() - a

        multipliers = {k: find(k) for G in GAME for k in policy.decision_dates(opt, G)}
    finally:
        con.close()
    del daily, t

    if run is not None:          # report only: label (i), the model does not see it
        for G in GAME:
            rows = training[G]
            skus = _skus(run, rows["option_id"].unique())
            training[G] = candidate.label(rows, _true_demand(run, skus), opt, "true")

    # The identity from the content digests, once (a pickle round trip may change the digest; R-T4f)
    learnt = policy.Learnt(options=opt, curves=curves, uncertainty=uncertainty, models=models,
                           p_md=pd.concat(p_md).rename("p_md"), multipliers=multipliers).freeze()
    cx = {G: curves[G][("adjusted", "exit")] for G in GAME} | {CHOICE_SEASON: cx_choice}
    times["total"] = time.perf_counter() - t0
    return {"learnt": learnt, "curves_exit": cx, "records": records, "training": training, "times": times}


def _skus(run, options) -> list[str]:
    u = run.table("product", ["product_id", "option_id"])
    return sorted(u.loc[u["option_id"].astype(str).isin(set(map(str, options))), "product_id"].astype(str))


def _true_demand(run, skus) -> pd.DataFrame:
    """The run's hidden cell-day demand (`date, product_id, option_id, demand`), only `skus`."""
    g = run.table("truth", ["date", "product_id", "demand"], products=skus)
    u = run.table("product", ["product_id", "option_id"], products=skus)
    mapping = pd.Series(u["option_id"].astype(str).to_numpy(), index=u["product_id"].astype(str).to_numpy())
    return g.assign(product_id=g["product_id"].astype(str), option_id=g["product_id"].astype(str).map(mapping))


def _learning_key(db: Path, data_dir: Path, run) -> str:
    return _sha({"db": _fingerprint(db), "daily": _fingerprint(Path(data_dir) / prepare.DAILY),
                 "code": engine.code_digest(), "prepare": hashlib.sha256(
                     Path(prepare.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                 "run": run.meta["key"], "game": list(GAME), "choice": CHOICE_SEASON})


def preparation(path: int = 0, cache: Path = engine.RUN_DIR, paths_dir: Path = PATHS_DIR,
                progress: Path | None = PROGRESS, scale: str = "full", base: int = DEMAND_BASE) -> Preparation:
    """The path's realised history (Lumoda run) and its learning (module note). Path 0
    learns from the published DuckDB and `prepare`'s daily table; path p > 0 builds its
    own DuckDB and daily table in `paths_dir/path<p>/`. `scale="small"` (a trial) builds
    its own DuckDB on every path."""
    ds = demand_seed(path, base)
    times = {}
    a = time.perf_counter()
    lumoda_run = _run("lumoda", progress, rpt=None, parameters={}, demand_seed=ds, cache=cache, scale=scale)
    times["run"] = time.perf_counter() - a
    folder = Path(paths_dir) / f"path{path}"
    folder.mkdir(parents=True, exist_ok=True)
    if path == 0 and scale == "full":
        db, data_dir = Path(source.DATABASE), prepare.DEFAULT_OUTPUT
    else:
        a = time.perf_counter()
        db, data_dir = build_database(lumoda_run, folder / DATABASE, scale), folder
        times["database"] = time.perf_counter() - a
    a = time.perf_counter()
    build_daily(db, data_dir)
    times["daily_table"] = time.perf_counter() - a

    file = folder / "learning.pkl"
    key = _learning_key(db, data_dir, lumoda_run)
    lrn = None
    if file.exists():
        with open(file, "rb") as f:
            stored = pickle.load(f)
        if stored.get("key") == key:
            lrn = stored["learning"]
    if lrn is None:
        lrn = learn(db, data_dir, lumoda_run)
        temp = file.with_suffix(".pkl.writing")
        with open(temp, "wb") as f:
            pickle.dump({"key": key, "learning": lrn}, f, protocol=5)
        temp.replace(file)
        _progress(f"p{path}_learning", lrn["times"]["total"], False, progress,
                  steps={k: round(v, 1) for k, v in lrn["times"].items()})
    times["learning"] = lrn["times"]
    return Preparation(path=int(path), demand_seed=ds, run=lumoda_run, learnt=lrn["learnt"],
                       curves_exit=lrn["curves_exit"], records=lrn["records"], training=lrn["training"],
                       db=Path(db), data_dir=Path(data_dir), cache=Path(cache), scale=scale, times=times)


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


ARM_NAMES = ("no_rpt", "current", "frr2", "frr3", "recommend", "recommend_logistic", "oracle")


def arm_policy(H: Preparation, arm: str, oracle_run=None):
    """The arm's RPT policy (base: Lumoda's current RPT rule). The oracle takes the hidden
    demand of the same path's `no_rpt` run (R7)."""
    base = engine.lumoda("rpt")
    lrn = H.learnt
    if arm == "no_rpt":
        return policy.NoRPT(base)
    if arm == "current":
        return policy.Current(base)
    if arm in ("frr2", "frr3"):
        return policy.FRR(base, lrn, week=int(arm[-1]))
    if arm == "recommend":
        return policy.Recommend(base, lrn)
    if arm == "recommend_logistic":
        return policy.Recommend(base, lrn, model="logistic")
    if arm == "oracle":
        if oracle_run is None:
            raise ValueError("the oracle arm needs the same path's no_rpt run (oracle_run=)")
        opt = lrn.options
        game_opt = opt.loc[(opt["line"] == "Collection") & opt["season_code"].isin(GAME), "option_id"]
        demand = _true_demand(oracle_run, _skus(oracle_run, game_opt))
        return oracle.Oracle(demand[["date", "product_id", "demand"]], base, lrn,
                             demand_identity=f"no_rpt:{oracle_run.meta['key'][:20]}")
    raise ValueError(f"the arm must be one of {ARM_NAMES}: {arm!r}")


def allocation_policy(H: Preparation, rule: str, seasons=GAME):
    return allocation.RULES[rule](engine.lumoda("replenishment"), {s: H.curves_exit[s] for s in seasons},
                                  game_seasons=tuple(seasons))


def run_arm(H: Preparation, arm: str, rule: str = "a", oracle_run=None, cache="preparation",
            progress: Path | None = PROGRESS):
    """Runs the arm with the given allocation rule (`RunRecord`). For the oracle without
    `oracle_run`, the same path's (no_rpt, a) run (from the cache) is used."""
    if arm == "oracle" and oracle_run is None:
        oracle_run = run_arm(H, "no_rpt", "a", progress=progress)
    rp = arm_policy(H, arm, oracle_run)
    rep = allocation_policy(H, rule)
    c = H.cache if cache == "preparation" else cache
    return _run(f"p{H.path}_{arm}_{rule}", progress, rpt=rp, replenishment=rep,
                parameters={"arm": arm, "rule": rule}, demand_seed=H.demand_seed, cache=c, scale=H.scale)


def arm_list(best: str) -> list[tuple[str, str]]:
    """Path 0's 14 (arm, allocation rule) pairs (v3's list; "current" with rule a)."""
    return [
        ("no_rpt", "a"), ("current", "a"),
        ("current", "b"), ("current", "c"), ("current", "d"),
        ("frr2", "a"), ("frr3", "a"), ("frr2", best), ("frr3", best),
        ("recommend", "a"), ("recommend", best), ("recommend_logistic", best),
        ("oracle", "a"), ("oracle", best),
    ]


def path_list(best: str) -> list[tuple[str, str]]:
    """The arms of the alternative paths: five arms, with the chosen rule (+ the bases)."""
    return [("no_rpt", "a"), ("current", "a"), ("current", best), ("frr3", best),
            ("recommend", best), ("oracle", best)]


def all_arms(H: Preparation, best: str | None = None, pairs=None,
             progress: Path | None = PROGRESS) -> dict:
    """(arm, rule) → `RunRecord`. Without `pairs`, `arm_list(best)`; without `best`,
    `allocation_choice(H)`. The base (no_rpt, a) first; (current, a) is the preparation
    run."""
    if pairs is None:
        pairs = arm_list(best if best is not None else allocation_choice(H, progress=progress))
    pairs = list(dict.fromkeys(pairs))
    result = {("no_rpt", "a"): run_arm(H, "no_rpt", "a", progress=progress)}
    for arm, rule in pairs:
        if (arm, rule) in result:
            continue
        if (arm, rule) == ("current", "a"):
            result[(arm, rule)] = H.run
            continue
        result[(arm, rule)] = run_arm(H, arm, rule, oracle_run=result[("no_rpt", "a")], progress=progress)
    return {("no_rpt", "a"): result[("no_rpt", "a")]} | {c: result[c] for c in pairs}


# ---------------------------------------------------------------------------
# Allocation rule choice (SS24)
# ---------------------------------------------------------------------------


CHOICE_FIELDS = ("profit", "revenue", "unmet_demand", "permanent_loss", "sales_fp", "sales_md", "rpt",
                 "rpt_in", "rpt_wasted", "to_stores", "in_stock_share_fp")


def allocation_table(H: Preparation, progress: Path | None = PROGRESS) -> pd.DataFrame:
    """Banu's RPTs + the four rules on SS24 only: the SS24 Collection summary per rule."""
    rows = []
    for rule in allocation.RULE_NAMES:
        rep = allocation_policy(H, rule, (CHOICE_SEASON,))
        k = _run(f"p{H.path}_choice_{rule}", progress, replenishment=rep,
                 parameters={"choice": CHOICE_SEASON, "rule": rule}, demand_seed=H.demand_seed,
                 cache=H.cache, scale=H.scale)
        sz = metrics.season_summary(metrics.summary(k, CHOICE_SEASON))
        rows.append({"rule": rule, **{c: sz[c] for c in CHOICE_FIELDS}})
    return pd.DataFrame(rows)


def best_rule(table: pd.DataFrame) -> str:
    """The RPT allocation rule with the highest profit in the SS24 choice (among b, c, d)."""
    s = table[table["rule"].isin(RULE_CANDIDATES)]
    return str(s.loc[s["profit"].idxmax(), "rule"])


def allocation_choice(H: Preparation, progress: Path | None = PROGRESS) -> str:
    return best_rule(allocation_table(H, progress))


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def summary_table(runs: dict, season: str, oracle_key=None) -> pd.DataFrame:
    """Arm × metric (`metrics.season_summary`), against the (no_rpt, a) base; without an
    oracle key the oracle pair with a rule (else (oracle, a))."""
    base = metrics.summary(runs[("no_rpt", "a")], season)
    if oracle_key is None:
        oracles = [c for c in runs if c[0] == "oracle"]
        oracle_key = next((c for c in oracles if c[1] != "a"), oracles[0] if oracles else None)
    oracle_sz = metrics.summary(runs[oracle_key], season, base) if oracle_key else None
    rows = []
    for (arm, rule), k in runs.items():
        o = oracle_sz if (arm, rule) == oracle_key else metrics.summary(k, season, base)
        rows.append({"arm": arm, "rule": rule, **metrics.season_summary(o, oracle_sz)})
    return pd.DataFrame(rows)


def validation_rows(H: Preparation, run_none, paths_dir: Path = PATHS_DIR) -> pd.DataFrame:
    """The candidate model's validation rows: the game seasons' decision rows in the world of
    the `no_rpt` arm (no RPT, with what the arm sees at its decision date: the daily
    table from that world's published form, the multipliers the preparation learnt),
    features with the learnt curve / uncertainty / p_md, label (i) from that run's hidden
    demand; the model probabilities (`p_lgbm`, `p_logistic`) and Banu's rule (`banu`).
    Folder `path<p>/no_rpt/` (DuckDB + daily table + `validation.parquet`)."""
    folder = Path(paths_dir) / f"path{H.path}" / "no_rpt"
    out = folder / "validation.parquet"
    trace = folder / "validation.key"
    key = _sha(run_none.meta["key"], H.learnt.parameters(), engine.code_digest())
    if out.exists() and trace.exists() and trace.read_text(encoding="utf-8") == key:
        return pd.read_parquet(out)
    db = build_database(run_none, folder / DATABASE, H.scale)
    build_daily(db, folder)
    lrn = H.learnt
    opt = lrn.options
    con = source.connect(db)
    try:
        path = prepare.daily_path(folder, con)
        t = source.load(db, seasons=GAME)
        pool = pd.concat([censoring_pool(opt, G) for G in GAME], ignore_index=True)
        last = max(policy.decision_dates(opt, G)[-1] for G in GAME)
        daily = prepare.pool_daily(path, con, pool, last + pd.Timedelta(days=1))
    finally:
        con.close()
    records = candidate.decision_records(daily, opt, GAME, lrn.multiplier, candidate.table_state(t))
    del daily, t
    parts = []
    for G in GAME:
        k = records[(records["season_code"] == G) & (records["rpt_count"] == 0)]
        rows = candidate.features(k, opt, lrn.curves[G], lrn.uncertainty[G], lrn.p_md)
        rows = candidate.label(rows, _true_demand(run_none, _skus(run_none, rows["option_id"].unique())),
                               opt, "true")
        rows["p_lgbm"] = lrn.models[G].probability(rows, "lgbm")
        rows["p_logistic"] = lrn.models[G].probability(rows, "logistic")
        rows["banu"] = candidate.banu_rule(rows)
        parts.append(rows)
    s = pd.concat(parts, ignore_index=True)
    s.to_parquet(out, index=False)
    trace.write_text(key, encoding="utf-8")
    return s


def censoring_pool(opt: pd.DataFrame, season: str) -> pd.DataFrame:
    """The season's Collection options, from launch (the daily pool of the decision rows)."""
    o = opt[(opt["season_code"] == season) & (opt["line"] == "Collection")]
    return pd.DataFrame({"option_id": o["option_id"].astype(str).to_numpy(),
                         "start": pd.to_datetime(o["launch_date"]).to_numpy()})


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------


METRIC_FIELDS = ("profit", "d_profit", "revenue", "cost", "sales_fp", "sales_md", "recovered", "recovered_fp",
                 "recovered_permanent", "recovered_substituted", "unmet_demand", "permanent_loss", "rpt",
                 "rpt_in", "rpt_options", "rpt_wasted", "false_alarm", "rpt_extra_fp", "rpt_extra_md",
                 "rpt_str", "to_stores", "in_stock_share_fp", "missed", "missed_try", "option_count")


def table_dict(tab: pd.DataFrame) -> dict:
    """`summary_table` → {"arm|rule": {metric: value}} (for JSON)."""
    return {f"{r['arm']}|{r['rule']}": {c: (None if pd.isna(r[c]) else float(r[c]))
                                        for c in METRIC_FIELDS if c in r}
            for r in tab.to_dict("records")}


def main(argv=None) -> dict:
    """Path 0's grid: preparation → allocation choice (SS24) → 14 arms → summaries
    (`output/game.json`) → candidate validation rows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    H = preparation(0)
    choice = allocation_table(H)
    best = best_rule(choice)
    print(choice.to_string(), flush=True)
    print(f"best rule: {best}", flush=True)
    K = all_arms(H, best=best)
    result = {"path": 0, "best": best, "choice": choice.to_dict("records"),
              "preparation_times": H.times, "season": {}}
    for G in GAME:
        tab = summary_table(K, G)
        print(f"\n{G}\n{tab[['arm', 'rule', 'profit', 'd_profit', 'recovered', 'rpt', 'rpt_options', 'rpt_wasted', 'false_alarm']].to_string()}",
              flush=True)
        result["season"][G] = table_dict(tab)
    a = time.perf_counter()
    s = validation_rows(H, K[("no_rpt", "a")])
    _progress("p0_validation", time.perf_counter() - a, False, rows=int(len(s)))
    result["validation_rows"] = int(len(s))
    result["duration"] = time.perf_counter() - t0
    (OUTPUT / "game.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str),
                                      encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
