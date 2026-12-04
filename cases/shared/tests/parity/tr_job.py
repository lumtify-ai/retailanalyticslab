"""Parity job, Turkish side: runs the Turkish shared library on the Turkish data.

Run with the Turkish venv's python (`vakalar/ortak/.venv`), never imported by the
English package. `en_job.py` is its mirror image; `tests/test_parity.py` runs both
and compares. Outputs keep the Turkish library's column names and values; the test
translates them through the glossary.

    python tr_job.py JOB OUT [--input DIR] [--referee DIR]

The Turkish data comes from PERAKENDE_V4_DB (the Turkish library's own variable).
Jobs and the shared plan (stores, windows, sample sizes) are in `plan.py`.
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

from perakende_analitik import (agac, carpanlar, degerlendir, hazirlik, kayip,  # noqa: E402
                                kaynak, ozellikler, talep)

STORES = plan.STORES_TR


def _json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _subset(con, src: Path, dst: Path) -> None:
    """The daily table's rows of the plan's stores; categories (the whole universe) kept."""
    pf = pq.ParquetFile(src)
    writer = None
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g).to_pandas()
        df = df[df["magaza_id"].isin(STORES).to_numpy()]
        t = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(dst, t.schema)
        writer.write_table(t)
    writer.close()


def _dump_multipliers(c: carpanlar.Carpanlar, out: Path, name: str) -> None:
    _json(out / f"{name}.json", {
        "hafta_gunu": [[k, g, v] for (k, g), v in c.hafta_gunu.items()],
        "ozel_gun": c.ozel_gun,
        "esneklik_kampanya": c.esneklik_kampanya,
        "esneklik_markdown": c.esneklik_markdown,
    })
    c.yasam.to_parquet(out / f"{name}_yasam.parquet", index=False)
    c.beden_payi.to_parquet(out / f"{name}_beden_payi.parquet", index=False)


def job_daily(con, out: Path, args) -> None:
    satis, cesit = kaynak.temiz_satis(con), kaynak.cesit_hucreleri(con)
    counts = {
        "clean_sales": con.execute(f"select count(*) from {satis}").fetchone()[0],
        "sales": con.execute("select count(*) from satis").fetchone()[0],
        "assortment": con.execute(f"select count(*) from {cesit}").fetchone()[0],
        "assortment_onl": con.execute(
            f"select count(*) from {cesit} where magaza_id = 'ONL'").fetchone()[0],
    }
    counts["daily_rows"] = hazirlik.gunluk_yaz(con, out / "daily.parquet", plan.WINDOW)
    _json(out / "counts.json", counts)
    _json(out / "transit.json", ozellikler.yol_suresi(con))
    hit = degerlendir.hit_etiketleri(con)
    pd.DataFrame({"option_id": hit.index, "label": hit.to_numpy()}).to_parquet(
        out / "hit.parquet", index=False)


def job_subset(con, out: Path, args) -> None:
    _subset(con, Path(args.input) / "daily.parquet", out / "subset.parquet")
    df = pd.read_parquet(out / "subset.parquet",
                         filters=[("tarih", ">=", pd.Timestamp(plan.FEATURE_SPAN[0])),
                                  ("tarih", "<", pd.Timestamp(plan.FEATURE_SPAN[1]))])
    ozellikler.ekle(con, df).to_parquet(out / "features.parquet", index=False)
    month = pd.read_parquet(out / "subset.parquet",
                            filters=[("tarih", ">=", pd.Timestamp(plan.NEIGHBOUR_SPAN[0])),
                                     ("tarih", "<", pd.Timestamp(plan.NEIGHBOUR_SPAN[1]))])
    talep.komsu_hizlar(month, 14).to_parquet(out / "neighbours.parquet", index=False)


def job_multipliers(con, out: Path, args) -> None:
    subset = Path(args.input) / "subset.parquet"
    n = hazirlik.carpanlar_yaz(con, subset, out / "multipliers.pkl", plan.LEARN_END)
    with open(out / "multipliers.pkl", "rb") as f:
        c = pickle.load(f)
    _dump_multipliers(c, out, "multipliers")
    seasons = hazirlik.kapanmis_sezonlar(con, subset, plan.DECISION_DATE)
    seasons.to_parquet(out / "closed_seasons.parquet", index=False)
    ck = hazirlik.carpanlar_kapanmis(con, subset, plan.DECISION_DATE)
    with open(out / "multipliers_closed.pkl", "wb") as f:
        pickle.dump(ck, f)
    _dump_multipliers(ck, out, "multipliers_closed")
    features = pd.read_parquet(Path(args.input) / "features.parquet")
    pd.DataFrame({"karakter": carpanlar.karakter(features, c).to_numpy()}).to_parquet(
        out / "day_profile.parquet", index=False)
    _json(out / "learn_rows.json", {"rows": n})


def job_estimators(con, out: Path, args) -> None:
    subset = Path(args.input) / "subset.parquet"
    mult = Path(args.multipliers) / "multipliers.pkl"
    summaries = {}
    for name_tr, name_en in (("naif", "naive"), ("basit", "simple"), ("ml", "ml")):
        summaries[name_en] = hazirlik.kayip_yaz(con, name_tr, subset, mult,
                                                out / f"lost_{name_en}.parquet")
        gc.collect()
    _json(out / "lost_summaries.json", summaries)

    lost = pd.read_parquet(out / "lost_simple.parquet")
    for name, level in plan.SUMMARY_LEVELS_TR.items():
        kayip.ozet(lost, level, con).to_parquet(out / f"summary_{name}.parquet", index=False)
    del lost
    gc.collect()

    # direct estimators: the ML sample path and Simple at a decision date
    gerek = hazirlik.KESTIRICI_OZELLIKLERI["ml"]
    pool = hazirlik._oku(subset, hazirlik._GOZLEM_SUTUNLARI, ("stoklu",))
    pool = ozellikler.ekle(con, pool, gerek)
    k = talep.ML(ornek=plan.ML_SAMPLE)
    k.egit(pool)
    del pool
    gc.collect()
    target = hazirlik._oku(subset, hazirlik.GUNLUK_SUTUNLARI, ("bos", "tukenen"),
                           aralik=plan.ML_TARGET_SPAN)
    pred = k.tahmin(ozellikler.ekle(con, target, gerek))
    pd.DataFrame({"tahmini_talep": pred.to_numpy()}).to_parquet(out / "ml_sample.parquet",
                                                                index=False)
    _json(out / "ml_sample.json", {"training_rows": k._egitim_satir,
                                   "columns": k._sutunlar})
    del k, target, pred
    gc.collect()

    with open(Path(args.multipliers) / "multipliers_closed.pkl", "rb") as f:
        ck = pickle.load(f)
    gerek = hazirlik.KESTIRICI_OZELLIKLERI["basit"]
    pool = ozellikler.ekle(con, hazirlik._oku(subset, hazirlik._GOZLEM_SUTUNLARI, ("stoklu",)),
                           gerek)
    k = talep.Basit(carpanlar=ck, karar_ani=plan.DECISION_DATE)
    k.egit(pool)
    del pool
    target = hazirlik._oku(subset, hazirlik.GUNLUK_SUTUNLARI, ("bos", "tukenen"),
                           aralik=plan.DECISION_TARGET_SPAN)
    pred = k.tahmin(ozellikler.ekle(con, target, gerek))
    pd.DataFrame({"tahmini_talep": pred.to_numpy()}).to_parquet(
        out / "simple_decision.parquet", index=False)


def job_referee(con, out: Path, args) -> None:
    from perakende_analitik import hakem
    hakem.kur(out)


def job_evaluate(con, out: Path, args) -> None:
    from perakende_analitik import hakem
    ref = hakem.oku(Path(args.referee))["karsilanmayan"]
    subset = Path(args.input) / "subset.parquet"
    eligible = pd.read_parquet(subset, columns=["tarih", "magaza_id", "urun_id"])
    result = {}
    for name in ("simple", "ml"):
        lost = pd.read_parquet(Path(args.estimators) / f"lost_{name}.parquet")
        m = degerlendir.eslestir(lost, ref)
        m[["karsilanmayan", "ikameye_giden", "kalici_kayip"]].to_parquet(
            out / f"matched_{name}.parquet", index=False)
        r = {"total": degerlendir.olcutler(m, []),
             "store_option_week": degerlendir.olcutler(m, ["magaza_id", "option_id", "hafta"],
                                                       con=con),
             "line_week": degerlendir.olcutler(m, ["line", "hafta"], con=con),
             "plain": degerlendir.olcutler(m, ["magaza_id", "option_id", "hafta"],
                                           tahmin="kayip_saf", con=con),
             "decomposition": degerlendir.ayrisim(m),
             "outside": degerlendir.cesit_disi(ref, eligible, lost)}
        degerlendir.kirilimlar(m, con).to_parquet(out / f"breakdowns_{name}.parquet",
                                                  index=False)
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
    con = kaynak.baglan() if a.job != "referee" else None
    try:
        JOBS[a.job](con, a.out, a)
    finally:
        if con is not None:
            con.close()
    _json(a.out / "done.json", {"job": a.job, "date": str(date.today())})


if __name__ == "__main__":
    main()
