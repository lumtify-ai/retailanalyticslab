r"""The Turkish side of the SMALL-world parity (run with a Turkish venv, never with this repo's).

The Turkish case runs a piece of its grid on the generator's SMALL world (the same piece as its
`tests/test_oyun.py::kucuk` fixture, plus the lookalike arms and a hold-back arm on the best
arm): the equivalence block, then each run spec with `kos_bir` (learning from the published
form of the path's `lumoda` run), and writes every run's metrics and a digest of its
initial-allocation log. `small_en.py` does the same with the English case;
`tests/test_parity.py::test_small_world_runs_equal_the_turkish_ones` compares the two files
through the glossary. A SMALL run takes seconds and ~1–2 GB; the whole script ~5–10 min.

    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\small_tr.py ^
        output\parity\small_tr.json

(any Turkish venv with `perakende_analitik`, `perakende_veri`, LightGBM and scikit-learn; the
Turkish allocation and kumeleme packages come from PYTHONPATH, so nothing is installed into the
Turkish venv; its run cache goes to a temporary folder.)
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

RUNS = ("pay_esit", "pay_benzer_tavanli", "pay_benzer_tavansiz", "pay_tahmin_tavanli",
        "pay_tahmin_tavansiz", "pay_kahin", "tut_lumoda_t15_hiz", "tut_eniyi_t30", "sabit_esit",
        "sabit_tahmin", "belirsizlik")
KAL = {"en_az": 80, "tahmin_parametreleri": {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 400,
                                             "min_child_samples": 100},
       "tavan": True, "gamma": 2.0, "belirsizlik_olcusu": "benzer_tahmin_ayrisma", "belirsizlik_spearman": 0.107,
       "tbar": 0.3}
SECIM = {"kol": "tahmin", "tavan": False, "ad": "pay_tahmin_tavansiz"}
LOG = ("gun", "arg0", "indis", "deger")


def log_digest(df) -> dict:
    """The initial-allocation log's rows and the SHA-256 of its four core int64 columns."""
    h = hashlib.sha256()
    for c in LOG:
        h.update(np.ascontiguousarray(df[c].to_numpy(dtype=np.int64)).tobytes())
    return {"satir": int(len(df)), "deger_toplam": int(df["deger"].sum()), "ozet": h.hexdigest()}


def main(out: str) -> None:
    from allocation import oyun  # noqa: PLC0415 — the Turkish case, from PYTHONPATH

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ortam = oyun.Ortam(olcek="kucuk", onbellek=d / "kosular", cikti=d / "cikti", ilerleme=False)
        oyun.kos_hepsi("esdegerlik", ortam, KAL)
        G = oyun.Girdi(0, ortam, KAL)
        tum = oyun.tum_kosumlar()
        kosular = {"lumoda": {"olcutler": json.loads((ortam.oyun_yolu).read_text(encoding="utf-8"))
                              ["kosular"]["lumoda"]["olcutler"],
                              "kayit": log_digest(G.lumoda.kayitlar["ilk_dagitim"])}}
        for ad in RUNS:
            k, e = oyun.kos_bir(tum[ad], G, KAL, SECIM)
            kosular[ad] = {"olcutler": e["olcutler"], "kayit": log_digest(k.kayitlar["ilk_dagitim"])}
            print(ad, flush=True)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kosular": kosular}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {path}")


if __name__ == "__main__":
    main(sys.argv[1])
