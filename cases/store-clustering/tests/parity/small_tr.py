r"""The Turkish side of the SMALL-world parity (run with a Turkish venv, never with this repo's).

The Turkish case (`vakalar/kumeleme`, from PYTHONPATH) runs every block of its run (`oyun.kos`) on the SMALL
world's Turkish tables (`small_world.py`), with the referee reading the SMALL world (`dunya_kur(Olcek.KUCUK)`)
and the recommendation's k range and smallest-cluster bound and the demo's k fitted to the SMALL world's 10
clustered stores (`SETTINGS`, `DEMO_K`; the FULL run's are too large for it). It writes every block (and the
raw feature tables) to a JSON file; `small_en.py` does the same with the English case on the relabelled
tables, and `tests/test_parity.py::test_small_world_equals_the_turkish` compares the two through the
glossary, exactly. A block that raises is recorded by its exception's class (the same on both sides).

    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\small_tr.py ^
        output\parity\small\tr\retail output\parity\small_tr.json

The tables are read from the Turkish Parquet folder into an in-memory DuckDB (the Turkish venv's DuckDB 1.5
cannot open the file DuckDB 2.0 wrote; the same rows either way). Any Turkish venv with
`perakende_analitik`, `perakende_veri` and scikit-learn; the Turkish kumeleme package comes from PYTHONPATH,
so nothing is installed into the Turkish venv. ~1 min, < 1 GB.
"""

import json
import sys
from pathlib import Path

SETTINGS = {"k_aralik": range(2, 6), "en_kucuk": 2}
DEMO_K = (2, 3, 4, 5)        # the stability's 80% subsample of ~10 stores needs k < 8


def frame(X) -> dict:
    return {"index": [str(i) for i in X.index], "columns": [str(c) for c in X.columns],
            "values": X.to_numpy().tolist(), "filled": X.attrs.get("doldurulan"),
            "dropped": X.attrs.get("dusen_satis")}


def main(db: str, out: str) -> None:
    from perakende_veri.v4.dunya import dunya_kur
    from perakende_veri.v4.magaza import Olcek

    from kumeleme import hakem, hikaye_kos, kaynak, ogren, oyun, sabitler

    world = dunya_kur(Olcek.KUCUK)
    hakem._dunya = lambda: world                      # the referee reads the SMALL world
    oyun.DEMO_K = DEMO_K                              # the demo's k fitted to the SMALL world
    decision = sabitler.KARAR_GUNU
    if Path(db).is_dir():
        import duckdb
        con = duckdb.connect(":memory:")
        for p in sorted(Path(db).glob("*.parquet")):
            con.execute(f"create table {p.stem} as select * from read_parquet('{p.as_posix()}')")
    else:
        con = kaynak.baglan(db)
    blocks = {}

    def block(name, f):
        try:
            blocks[name] = oyun._j(f())
        except Exception as e:                       # noqa: BLE001 — recorded, compared with the English side
            blocks[name] = {"error": type(e).__name__}
        print(name, flush=True)

    try:
        g = oyun.girdiler(con, decision)
        hidden_all = hakem.gizli_segment()
        ids = list(g["kapsam"].loc[g["kapsam"]["kumelenir"], "magaza_id"])
        hidden = hidden_all.loc[ids]
        o = ogren.oneri(None, g["kapsam"], None, decision,
                        ozellik={a: g["X"][a] for a in ogren.ONERI_AILELERI}, **SETTINGS)
        blocks["feature_tables"] = {a: oyun._j(frame(X)) for a, X in g["X"].items()}
        blocks["recommendation_table"] = oyun._j(oyun._satirlar(o.tablo))
        block("veri", lambda: oyun.veri_blogu(g, decision))
        block("kural", lambda: oyun.kural_blogu(g))
        block("ozellik", lambda: oyun.ozellik_blogu(g["X"]))
        block("ml", lambda: oyun.ml_blogu(g, o, hidden))
        block("hakem", lambda: oyun.hakem_blogu(g, o, hidden))
        block("kararlilik", lambda: oyun.kararlilik_blogu(g, con, o, hidden))
    finally:
        con.close()
    block("yeni_magaza", lambda: oyun.yeni_magaza_blogu(g, o, hidden_all))
    block("ablasyon", lambda: oyun.ablasyon_blogu(g, o, hidden))

    def story():
        sg = {"kapsam": g["kapsam"], "ozellik": g["X"]["S1"], "k1": g["k1"], "k2": g["k2"], "k3": g["k3"],
              "k4": g["k4"], "ciro": g["ciro"], "oneri": o}
        h, without, hidden_s = hikaye_kos.calistir(sg)
        return hikaye_kos.kayit(sg, h, without, hidden_s)

    block("hikaye", story)
    block("demo", lambda: oyun.demo_blogu(g, hidden))
    blocks["gizli_kapsam"] = oyun._j(oyun._etiketler(hidden_all.loc[list(g["kapsam"]["magaza_id"])]))
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blocks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
