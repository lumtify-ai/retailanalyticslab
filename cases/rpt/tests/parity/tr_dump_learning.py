"""Dumps the Turkish learning pickle (`yollar/yol<p>/ogrenme.pkl`) into plain files.

Run in the Turkish case venv (it unpickles Turkish objects): `python tr_dump_learning.py PKL OUT`.
The dump holds Turkish names; `learning.compare` translates them.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
d = pickle.load(open(src, "rb"))["ogrenme"]
ogr = d["ogrenilen"]
ogr.optionlar.to_parquet(out / "options.parquet")
def curve(e):
    return {"grup": list(e.grup), "yontem": e.yontem, "hedef": e.hedef, "sezonlar": list(e.sezonlar),
            "paylar": [[list(k), [float(x) for x in v]] for k, v in e.paylar.items()],
            "yedek": curve(e.yedek) if e.yedek is not None else None}
json.dump({G: {f"{y}|{h}": curve(e) for (y, h), e in eg.items()} for G, eg in ogr.egriler.items()},
          open(out / "curves.json", "w"), indent=0)
json.dump({G: curve(e) for G, e in d["egriler_cx"].items()}, open(out / "curves_exit.json", "w"), indent=0)
json.dump({G: {"mu": {str(k): v for k, v in b.mu.items()}, "sigma": {str(k): v for k, v in b.sigma.items()},
               "n": {str(k): v for k, v in b.n.items()}, "sezonlar": list(b.sezonlar)}
           for G, b in ogr.belirsizlik.items()}, open(out / "uncertainty.json", "w"), indent=0)
ogr.p_ind.rename("p_ind").to_frame().to_parquet(out / "p_ind.parquet")
d["kayit"].to_parquet(out / "records.parquet")
for G, e in d["egitim"].items():
    e.to_parquet(out / f"training_{G}.parquet")
    m = ogr.modeller[G]
    pd.DataFrame({"lgbm": m.olasilik(e, "lgbm"), "lojistik": m.olasilik(e, "lojistik")}).to_parquet(
        out / f"proba_{G}.parquet")
    m.katsayilar().rename("coef").to_frame().to_parquet(out / f"coef_{G}.parquet")
    json.dump({"n": m.n, "pozitif": m.pozitif, "sezonlar": list(m.sezonlar)}, open(out / f"model_{G}.json", "w"))
mult = {}
for t, c in ogr.carpanlar.items():
    k = str(pd.Timestamp(t).date())
    mult[k] = {"hafta_gunu": [[list(a), v] for a, v in c.hafta_gunu.items()],
               "ozel_gun": c.ozel_gun, "esneklik_kampanya": c.esneklik_kampanya,
               "esneklik_markdown": c.esneklik_markdown}
    c.yasam.to_parquet(out / f"mult_life_{k}.parquet")
    c.beden_payi.to_parquet(out / f"mult_size_{k}.parquet")
json.dump(mult, open(out / "multipliers.json", "w"), indent=0, default=float)
json.dump({"kimlik": ogr.kimlik, "esik": ogr.esik, "sure": d["sure"]}, open(out / "meta.json", "w"), default=float)
print("ok", out)
