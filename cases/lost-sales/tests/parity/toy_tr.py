"""The Turkish case on its toy world: `hazirla`, a fake referee, `rapor.py` twice.

Run in the Turkish case venv, from the Turkish case directory:
`python toy_tr.py OUT`. The world, the fake referee and the story choice are those of
the Turkish `tests/test_hazirla.py` and `tests/test_rapor.py`; `toy_en.py` builds the
same on the English side. Writes `OUT/rapor_default.txt` (the default story choice) and
`OUT/rapor_arama.txt` (`--hikaye arama`). Small: seconds, well under 1 GB.
"""

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

case = Path.cwd()
sys.path.insert(0, str(case))
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("ortak_conftest",
                                              case.parent / "ortak" / "tests" / "conftest.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
tables = fixture.oyuncak_tablolar()
fixture.ekle(tables, "satis", [("2024-12-29", "ONL", "MDL0001-SYH-S", 1, 250.0, 0.0, None),
                               ("2024-12-30", "ONL", "MDL0001-SYH-M", 2, 500.0, 0.0, None),
                               ("2024-12-31", "ONL", "MDL0001-SYH-L", 1, 250.0, 0.0, None)])
db = out / "perakende.duckdb"
db.unlink(missing_ok=True)
con = duckdb.connect(str(db))
for name, df in tables.items():
    con.register("_g", df)
    con.execute(f"create table {name} as select * from _g")
    con.unregister("_g")
con.close()

import rapor  # noqa: E402
from yok_satma import hazirla  # noqa: E402

c = out / "cikti"
hazirla.main(["--cikti", str(c), "--db", str(db)])
h = out / "hakem"
h.mkdir(exist_ok=True)
k = pd.read_parquet(c / "kayip_basit.parquet")
k = k[k["tarih"].dt.year == 2025].head(2)
g = pd.read_parquet(c / "gunluk.parquet", filters=[("durum", "in", ["stoklu"])])
st = g[g["tarih"].dt.year == 2025].head(1)
rows = [(r.tarih, str(r.magaza_id), str(r.urun_id), 3, 0, 3, 1, 2) for r in k.itertuples()]
rows += [(r.tarih, str(r.magaza_id), str(r.urun_id), 2, 1, 1, 0, 1) for r in st.itertuples()]
rows.append((pd.Timestamp("2025-01-08"), "M002", "MDL0001-SYH-L", 1, 0, 1, 1, 0))
pd.DataFrame(rows, columns=["tarih", "magaza_id", "urun_id", "talep", "kendi_satis", "karsilanmayan",
                            "ikameye_giden", "kalici_kayip"]).to_parquet(h / "karsilanmayan.parquet",
                                                                        index=False)
pd.DataFrame({"tarih": pd.Series(dtype="datetime64[ns]"), "magaza_id": pd.Series(dtype=str),
              "urun_id": pd.Series(dtype=str), "adet": pd.Series(dtype="int32")}
             ).to_parquet(h / "ikame_alinan.parquet", index=False)
(h / "meta.json").write_text(json.dumps({"tohum": 0}), encoding="utf-8")
rapor.HIKAYE_SECIMI = ("MDL0001-SYH", "M001", "2025-01-09")
for name, extra in (("default", []), ("arama", ["--hikaye", "arama"])):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = rapor.main(["--cikti", str(c), "--db", str(db), "--hakem", str(h)] + extra)
    if code != 0:
        sys.exit(f"rapor {name}: exit code {code}")
    (out / f"rapor_{name}.txt").write_text(buf.getvalue(), encoding="utf-8")
(out / "done.json").write_text("{}", encoding="utf-8")
