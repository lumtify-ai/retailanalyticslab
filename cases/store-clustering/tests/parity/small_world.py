r"""Builds the generator's SMALL world tables in both editions for the SMALL-world parity (repo venv).

    cd cases\store-clustering
    ..\..\.venv\Scripts\python -m tests.parity.small_world

The pinned generator (`perakende_veri`, installed from data/) publishes the SMALL world (`Olcek.KUCUK`: 20
physical stores and online, 15% of the options) exactly as it publishes the FULL one; the Turkish tables go to
`output/parity/small/tr/retail/*.parquet` and `output/parity/small/tr/lumoda-v4.duckdb`, and
`retail_lab_data.relabel` (the same relabelling as the published English dataset) writes the English
`output/parity/small/en/lumoda-v4.duckdb`. `small_tr.py` (the Turkish case, a Turkish venv) and `small_en.py`
(this case) then run the clustering on them. ~1–2 min, ~1–2 GB.
"""

import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
SMALL = ROOT / "output" / "parity" / "small"


def main() -> None:
    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.uret import tablolari_uret
    from retail_lab_data.build_tr import write_tables
    from retail_lab_data.relabel import relabel

    t0 = time.perf_counter()
    tr = SMALL / "tr"
    write_tables(tablolari_uret(Olcek.KUCUK), tr / "retail")
    db = tr / "lumoda-v4.duckdb"
    db.unlink(missing_ok=True)
    with duckdb.connect(str(db)) as con:
        for p in sorted((tr / "retail").glob("*.parquet")):
            con.execute(f"create table {p.stem} as select * from read_parquet('{p.as_posix()}')")
    relabel("retail", tr / "retail", SMALL / "en")
    print(f"{time.perf_counter() - t0:.0f} s: {db}, {SMALL / 'en' / 'lumoda-v4.duckdb'}")


if __name__ == "__main__":
    main()
