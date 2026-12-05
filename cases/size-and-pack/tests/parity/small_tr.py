r"""The Turkish side of the SMALL-world parity (run with a Turkish venv, never with this repo's).

The Turkish case runs its whole grid (`oyun.kos_hepsi("hepsi")`, 25 records over five paths)
on the generator's SMALL world, then rebuilds every path's inputs (`oyun.YolGirdisi`) from the
run cache and writes everything that is exactly comparable: the whole `oyun.json`, and per path
the curve (every field of `egri.Egri`), the design of every arm under both DC definitions, the
twin arms, the ns of 7, 12 and 14 units, the weights, the DC tables and shares, and Lumoda's
initial allocation table; on path 0 also the K curve and the oracle check. `small_en.py` does the
same with the English case; `compare.py` translates this file through the glossary and compares
the two exactly (`tests/test_parity.py`).

    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\beden-paket;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\small_tr.py ^
        output\parity\small_tr.json

(the Turkish venv has `perakende_analitik` and `perakende_veri`; the three case packages come from
PYTHONPATH, so nothing is installed into it. The run cache and the Turkish outputs go to
`output/parity/tr_tmp/` in this case's folder, never into the Turkish repository.)

The wrapper keys of this file (`game`, `paths`, `curve`, …) are the English file's; the content
the Turkish code produces keeps its Turkish keys and values, which `compare.py` translates.
"""

import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]
TMP = CASE / "output" / "parity" / "tr_tmp"


def plain(x):
    """A JSON value (numpy to Python; NaN to None)."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [plain(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else float(x)
    return x


def table(df: pd.DataFrame) -> dict:
    return {"index": [str(i) for i in df.index], "columns": [str(c) for c in df.columns],
            "values": plain(df.to_numpy(dtype=object).tolist())}


def series(s: pd.Series) -> list:
    return [[str(i), plain(v)] for i, v in s.items()]


def pairs(d: dict) -> list:
    return [[str(o), str(m), int(n)] for (o, m), n in d.items()]


def design(t) -> dict:
    return {"patterns": plain(t.desenler), "assignment": series(t.atama), "total_mismatch": t.toplam_uyumsuzluk,
            "is_optimal": bool(t.en_iyi_mi), "method": t.yontem, "dc_feasible": plain(t.depo_uygun),
            "dc_excess": None if t.depo_asimi is None else plain(t.depo_asimi)}


def curve(e) -> dict:
    return {"store": table(e.magaza), "profile": series(e.profil), "chain": plain(e.zincir),
            "source": plain(e.kaynak), "kappa": e.kappa, "n": series(e.n), "weight": series(e.agirlik),
            "corrected": table(e.duzeltilmis), "profile_curve": table(e.profil_egrisi),
            "new_assignment": plain(e.yeni_atama), "new_choice": plain(e.yeni_secim),
            "kappa_table": None if e.kappa_tablosu is None else table(e.kappa_tablosu),
            "censoring": plain(e.sansur)}


def main(out: str) -> None:
    from beden_paket import kosucu, oyun  # noqa: PLC0415 — the Turkish case, from PYTHONPATH

    shutil.rmtree(TMP, ignore_errors=True)
    t0 = time.perf_counter()
    ortam = oyun.Ortam(olcek="kucuk", onbellek=TMP / "runs", cikti=TMP / "output", ilerleme=False)
    oyun.kos_hepsi("hepsi", ortam)
    grid = time.perf_counter() - t0
    paths = {}
    for p in (0, *oyun.YOLLAR):
        G = oyun.YolGirdisi(p, ortam)
        arms = [k for k in G.kollar if oyun.KOLLAR[k].K is not None]
        r = {"curve": curve(G.egri), "raw_curve": table(G.egri_tablosu("ham")),
             "designs": {k: {"order": design(G.tasarim(k)), "dc": design(G.tasarim(k, "depo"))} for k in arms},
             "same_arm": {k: oyun.ayni_kol(G, k) for k in arms},
             "definitions": oyun.depo_tanimlari_ayni(G),
             "ns": {str(a): pairs(G.ns(a)) for a in (7, 12, 14)},
             "weight": {str(a): series(G.agirlik(a)) for a in (7, 12, 14)},
             "dc": table(G.depo), "order_dc": table(G.siparis_deposu),
             "dc_share": {f"{a}_{d}": plain(G.depo_payi(a, d)) for a in (7, 12, 14) for d in ("siparis", "depo")},
             "shipped_units": pairs(G.giden_adet), "five_size_options": list(G.bes_optionlar),
             "initial_allocation_table": table(kosucu.ilk_dagitim_tablosu(G.lumoda)),
             "curve_diagnosis": G.egri_tanisi()}
        if p == 0:
            r["k_curve"] = G.k_egrisi()
            r["oracle"] = G.kahin("p2")
        paths[str(p)] = plain(r)
        print(f"path {p}", flush=True)
    game = json.loads(ortam.oyun_yolu.read_text(encoding="utf-8"))
    from allocation import motor  # noqa: PLC0415
    content = {"game": game, "paths": paths,
               "seconds": {"grid": round(grid, 1), "total": round(time.perf_counter() - t0, 1)},
               "peak_memory_gb": motor._tepe_bellek_gb()}
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {path} ({content['seconds']}, peak {content['peak_memory_gb']} GB)")


if __name__ == "__main__":
    main(sys.argv[1])
