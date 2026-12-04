"""Dumps the Turkish multipliers pickle (`cikti/carpanlar.pkl`) into plain files.

Run in the Turkish case venv (it unpickles a Turkish object):
`python tr_dump_multipliers.py PKL OUT`. The dump keeps the Turkish names;
`test_parity.test_multipliers_equal` translates them.
"""

import json
import pickle
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
with open(src, "rb") as f:
    c = pickle.load(f)
(out / "multipliers.json").write_text(json.dumps({
    "hafta_gunu": [[k, g, v] for (k, g), v in c.hafta_gunu.items()],
    "ozel_gun": c.ozel_gun,
    "esneklik_kampanya": c.esneklik_kampanya,
    "esneklik_markdown": c.esneklik_markdown,
}), encoding="utf-8")
c.yasam.to_parquet(out / "yasam.parquet", index=False)
c.beden_payi.to_parquet(out / "beden_payi.parquet", index=False)
(out / "done.json").write_text("{}", encoding="utf-8")
print("ok", out)
