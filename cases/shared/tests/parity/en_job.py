"""Parity job, English side: runs this library on the English data.

The mirror image of `tr_job.py`, step for step; `tests/test_parity.py` runs both and
compares. Run in a subprocess with the repo venv so each job's memory is returned.

    python en_job.py JOB OUT [--input DIR] [--multipliers DIR] [--estimators DIR] [--referee DIR]

The English data comes from LUMODA_V4_DB (default: data/output/en/lumoda-v4.duckdb).
"""

import argparse
import gc
import json
import pickle
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan  # noqa: E402

from retail_analytics import (demand, evaluate, features, lost_sales,  # noqa: E402
                              multipliers, prepare, source)

STORES = plan.STORES_EN


def _json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _subset(con, src: Path, dst: Path) -> None:
    """The daily table's rows of the plan's stores; categories (the whole universe) kept."""
    pf = pq.ParquetFile(src)
    writer = None
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g).to_pandas()
        df = df[df["store_id"].isin(STORES).to_numpy()]
        t = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(dst, t.schema)
        writer.write_table(t)
    writer.close()


def _dump_multipliers(c: multipliers.Multipliers, out: Path, name: str) -> None:
    _json(out / f"{name}.json", {
        "weekday": [[k, g, v] for (k, g), v in c.weekday.items()],
        "special_day": c.special_day,
        "promotion_elasticity": c.promotion_elasticity,
        "markdown_elasticity": c.markdown_elasticity,
    })
    c.life_cycle.to_parquet(out / f"{name}_life_cycle.parquet", index=False)
    c.size_share.to_parquet(out / f"{name}_size_share.parquet", index=False)


def job_daily(con, out: Path, args) -> None:
    sales, assortment = source.clean_sales(con), source.assortment_cells(con)
    counts = {
        "clean_sales": con.execute(f"select count(*) from {sales}").fetchone()[0],
        "sales": con.execute("select count(*) from sales").fetchone()[0],
        "assortment": con.execute(f"select count(*) from {assortment}").fetchone()[0],
        "assortment_onl": con.execute(
            f"select count(*) from {assortment} where store_id = 'ONL'").fetchone()[0],
    }
    counts["daily_rows"] = prepare.write_daily(con, out / "daily.parquet", plan.WINDOW)
    _json(out / "counts.json", counts)
    _json(out / "transit.json", features.transit_days(con))
    hit = evaluate.hit_labels(con)
    pd.DataFrame({"option_id": hit.index, "label": hit.to_numpy()}).to_parquet(
        out / "hit.parquet", index=False)


def job_subset(con, out: Path, args) -> None:
    _subset(con, Path(args.input) / "daily.parquet", out / "subset.parquet")
    df = pd.read_parquet(out / "subset.parquet",
                         filters=[("date", ">=", pd.Timestamp(plan.FEATURE_SPAN[0])),
                                  ("date", "<", pd.Timestamp(plan.FEATURE_SPAN[1]))])
    features.add(con, df).to_parquet(out / "features.parquet", index=False)
    month = pd.read_parquet(out / "subset.parquet",
                            filters=[("date", ">=", pd.Timestamp(plan.NEIGHBOUR_SPAN[0])),
                                     ("date", "<", pd.Timestamp(plan.NEIGHBOUR_SPAN[1]))])
    demand.neighbour_rates(month, 14).to_parquet(out / "neighbours.parquet", index=False)


def job_multipliers(con, out: Path, args) -> None:
    subset = Path(args.input) / "subset.parquet"
    n = prepare.write_multipliers(con, subset, out / "multipliers.pkl", plan.LEARN_END)
    with open(out / "multipliers.pkl", "rb") as f:
        c = pickle.load(f)
    _dump_multipliers(c, out, "multipliers")
    seasons = prepare.closed_seasons(con, subset, plan.DECISION_DATE)
    seasons.to_parquet(out / "closed_seasons.parquet", index=False)
    ck = prepare.multipliers_closed(con, subset, plan.DECISION_DATE)
    with open(out / "multipliers_closed.pkl", "wb") as f:
        pickle.dump(ck, f)
    _dump_multipliers(ck, out, "multipliers_closed")
    feats = pd.read_parquet(Path(args.input) / "features.parquet")
    pd.DataFrame({"day_profile": multipliers.day_profile(feats, c).to_numpy()}).to_parquet(
        out / "day_profile.parquet", index=False)
    _json(out / "learn_rows.json", {"rows": n})


def job_estimators(con, out: Path, args) -> None:
    subset = Path(args.input) / "subset.parquet"
    mult = Path(args.multipliers) / "multipliers.pkl"
    summaries = {}
    for name in ("naive", "simple", "ml"):
        summaries[name] = prepare.write_lost_sales(con, name, subset, mult,
                                                   out / f"lost_{name}.parquet")
        gc.collect()
    _json(out / "lost_summaries.json", summaries)

    lost = pd.read_parquet(out / "lost_simple.parquet")
    for name, level in plan.SUMMARY_LEVELS_EN.items():
        lost_sales.summary(lost, level, con).to_parquet(out / f"summary_{name}.parquet",
                                                        index=False)
    del lost
    gc.collect()

    # direct estimators: the ML sample path and Simple at a decision date
    needed = prepare.ESTIMATOR_FEATURES["ml"]
    pool = prepare._read(subset, prepare._OBSERVATION_COLUMNS, ("in_stock",))
    pool = features.add(con, pool, needed)
    k = demand.ML(sample=plan.ML_SAMPLE)
    k.fit(pool)
    del pool
    gc.collect()
    target = prepare._read(subset, prepare.DAILY_COLUMNS, ("out_of_stock", "sold_out"),
                           span=plan.ML_TARGET_SPAN)
    pred = k.predict(features.add(con, target, needed))
    pd.DataFrame({"estimated_demand": pred.to_numpy()}).to_parquet(out / "ml_sample.parquet",
                                                                   index=False)
    _json(out / "ml_sample.json", {"training_rows": k._training_rows, "columns": k._columns})
    del k, target, pred
    gc.collect()

    with open(Path(args.multipliers) / "multipliers_closed.pkl", "rb") as f:
        ck = pickle.load(f)
    needed = prepare.ESTIMATOR_FEATURES["simple"]
    pool = features.add(con, prepare._read(subset, prepare._OBSERVATION_COLUMNS, ("in_stock",)),
                        needed)
    k = demand.Simple(multipliers=ck, decision_date=plan.DECISION_DATE)
    k.fit(pool)
    del pool
    target = prepare._read(subset, prepare.DAILY_COLUMNS, ("out_of_stock", "sold_out"),
                           span=plan.DECISION_TARGET_SPAN)
    pred = k.predict(features.add(con, target, needed))
    pd.DataFrame({"estimated_demand": pred.to_numpy()}).to_parquet(
        out / "simple_decision.parquet", index=False)


def job_referee(con, out: Path, args) -> None:
    from retail_analytics import referee
    referee.build(out)


def job_evaluate(con, out: Path, args) -> None:
    from retail_analytics import referee
    ref = referee.read(Path(args.referee))["unmet_demand"]
    subset = Path(args.input) / "subset.parquet"
    eligible = pd.read_parquet(subset, columns=["date", "store_id", "product_id"])
    result = {}
    for name in ("simple", "ml"):
        lost = pd.read_parquet(Path(args.estimators) / f"lost_{name}.parquet")
        m = evaluate.match(lost, ref)
        m[["unmet_demand", "substituted", "permanent_loss"]].to_parquet(
            out / f"matched_{name}.parquet", index=False)
        r = {"total": evaluate.metrics(m, []),
             "store_option_week": evaluate.metrics(m, ["store_id", "option_id", "week"], con=con),
             "line_week": evaluate.metrics(m, ["line", "week"], con=con),
             "plain": evaluate.metrics(m, ["store_id", "option_id", "week"],
                                       estimate="lost_sales_plain", con=con),
             "decomposition": evaluate.decomposition(m),
             "outside": evaluate.outside_assortment(ref, eligible, lost)}
        evaluate.breakdowns(m, con).to_parquet(out / f"breakdowns_{name}.parquet", index=False)
        result[name] = r
        del lost, m
        gc.collect()
    _json(out / "evaluate.json", result)


JOBS = {"daily": job_daily, "subset": job_subset, "multipliers": job_multipliers,
        "estimators": job_estimators, "referee": job_referee, "evaluate": job_evaluate}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=list(JOBS))
    p.add_argument("out", type=Path)
    p.add_argument("--input")
    p.add_argument("--multipliers")
    p.add_argument("--estimators")
    p.add_argument("--referee")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    con = source.connect() if a.job != "referee" else None
    try:
        JOBS[a.job](con, a.out, a)
    finally:
        if con is not None:
            con.close()
    _json(a.out / "done.json", {"job": a.job, "date": str(date.today())})


if __name__ == "__main__":
    main()
