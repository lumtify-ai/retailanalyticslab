"""This case on the toy world: `prep`, a fake referee, `report.py` twice.

Run from the case directory with the repo venv: `python tests/parity/toy_en.py OUT`.
The English twin of `toy_tr.py` (the same world through the glossary, the same fake
referee and story choice). Writes `OUT/report_default.txt` and `OUT/report_search.txt`
(`--story search`).
"""

import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

case = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(case))
sys.path.insert(0, str(case / "tests"))
warnings.filterwarnings("ignore")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

import report  # noqa: E402
from conftest import write_toy_db  # noqa: E402
from stockout import prep  # noqa: E402

db = out / "lumoda-v4.duckdb"
db.unlink(missing_ok=True)
write_toy_db(db)
c = out / "output"
prep.main(["--output", str(c), "--db", str(db)])
h = out / "referee"
h.mkdir(exist_ok=True)
k = pd.read_parquet(c / "lost_sales_simple.parquet")
k = k[k["date"].dt.year == 2025].head(2)
g = pd.read_parquet(c / "daily.parquet", filters=[("day_state", "in", ["in_stock"])])
st = g[g["date"].dt.year == 2025].head(1)
rows = [(r.date, str(r.store_id), str(r.product_id), 3, 0, 3, 1, 2) for r in k.itertuples()]
rows += [(r.date, str(r.store_id), str(r.product_id), 2, 1, 1, 0, 1) for r in st.itertuples()]
rows.append((pd.Timestamp("2025-01-08"), "S002", "MDL0001-BLK-L", 1, 0, 1, 1, 0))
pd.DataFrame(rows, columns=["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand",
                            "substituted", "permanent_loss"]).to_parquet(h / "unmet_demand.parquet",
                                                                         index=False)
pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "store_id": pd.Series(dtype=str),
              "product_id": pd.Series(dtype=str), "units": pd.Series(dtype="int32")}
             ).to_parquet(h / "substitute_sales.parquet", index=False)
(h / "meta.json").write_text(json.dumps({"seed": 0}), encoding="utf-8")
report.STORY_CHOICE = ("MDL0001-BLK", "S001", "2025-01-09")
for name, extra in (("default", []), ("search", ["--story", "search"])):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = report.main(["--output", str(c), "--db", str(db), "--referee", str(h)] + extra)
    if code != 0:
        sys.exit(f"report {name}: exit code {code}")
    (out / f"report_{name}.txt").write_text(buf.getvalue(), encoding="utf-8")
(out / "done.json").write_text("{}", encoding="utf-8")
