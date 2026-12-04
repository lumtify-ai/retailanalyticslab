r"""The English side of the SMALL-world parity (`small_tr.py` is the Turkish side).

The same pipeline on the same SMALL world with this case's code and this repository's data
path:

    world     the pinned generator (`dunya_kur(KUCUK)` → `simule_et(kayit_talep=True)` →
              `yayimla`), the Turkish tables written as `retail_lab_data.build_tr` writes them
              (OUT/world/tr_parquet; the test checks they equal the Turkish side's), relabelled
              into English by `retail_lab_data.relabel` (OUT/world/en/lumoda-v4.duckdb), the way
              the published English dataset is made; the referee tables of the same run
              (`referee.unmet_demand_table`, `substitute_sales_table`), checked with
              `referee.verify` against that DuckDB
    prep      `prep.main`
    demo      `scenarios.build` and `profit.build`, written to OUT, never to the site
    report    `report.main --story <scene>`; the scene is chosen by the Turkish side's rule
              (the block both reference plans move with the highest greedy `w`; ties by option,
              receiver, donor in canonical order)
    plans     every plan of `cells.py` from the plan cache by its English key, and every MIP
              model as CBC receives it (`writeMPS(rename=1)`)

    ..\..\.venv\Scripts\python tests\parity\small_en.py OUT
"""

import contextlib
import ctypes
import io
import json
import os
import shutil
import sys
import time
from ctypes import wintypes
from dataclasses import replace
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
WORLD = OUT / "world"
DB = WORLD / "en" / "lumoda-v4.duckdb"
os.environ["LUMODA_V4_DB"] = str(DB)           # before any import reads the default path
HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CASE))

import numpy as np  # noqa: E402

import cells  # noqa: E402


def peak_mb() -> float:
    """This process's peak working set (Windows), MB."""
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20, 1)


def world() -> None:
    """The SMALL world in English (relabelled DuckDB) and its referee tables."""
    from perakende_veri.v4 import sabitler
    from perakende_veri.v4.dunya import dunya_kur
    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.uret import yayimla
    from retail_analytics import referee, source
    from retail_lab_data import relabel
    from retail_lab_data.build_tr import write_tables

    w = dunya_kur(Olcek.KUCUK, tohum=sabitler.TOHUM)
    raw = simule_et(w, operasyon_tohumu=sabitler.TOHUM, kayit_talep=True)
    unmet = referee.unmet_demand_table(w, raw)
    substitute = referee.substitute_sales_table(w, raw)
    del raw["talep"]
    tables = yayimla(w, raw)
    del raw
    with contextlib.redirect_stdout(io.StringIO()):
        write_tables(tables, WORLD / "tr_parquet")
        relabel.relabel("retail", WORLD / "tr_parquet", WORLD / "en")
    published = {referee._G.table(t): referee._english(t, tables[t]) for t in ("satis", "stok", "sevkiyat")}
    del tables
    con = source.connect(DB)
    try:
        checks = referee.verify(published, con)
    finally:
        con.close()
    if not all(checks.values()):
        raise RuntimeError(f"referee verification failed: {checks}")
    r = WORLD / "referee"
    r.mkdir(parents=True, exist_ok=True)
    unmet.to_parquet(r / referee.UNMET_FILE, index=False, compression="zstd")
    substitute.to_parquet(r / referee.SUBSTITUTE_FILE, index=False, compression="zstd")
    meta = {"seed": int(w.tohum), "checks": checks,
            "row_counts": {referee.UNMET_FILE.removesuffix(".parquet"): len(unmet),
                           referee.SUBSTITUTE_FILE.removesuffix(".parquet"): len(substitute)},
            "totals": {s: int(unmet[s].to_numpy().sum(dtype=np.int64)) for s in referee.REFEREE_COLUMNS}}
    (r / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def scene(greedy, mip) -> str:
    """OPTION:RECEIVER:DONOR of the block both plans move with the highest greedy w."""
    from block_transfer import ordering

    g = greedy.astype({"donor": str, "receiver": str, "option_id": str})
    m = mip.astype({"donor": str, "receiver": str, "option_id": str})
    both = g.merge(m[["donor", "receiver", "option_id"]], on=["donor", "receiver", "option_id"])
    if not len(both):
        raise RuntimeError("greedy and the MIP share no block; no scene")
    best = min(zip(both.w, both.option_id, both.receiver, both.donor),
               key=lambda r: (-float(r[0]),
                              *ordering.row_key(["option_id", "receiver", "donor"], r[1:])))
    return f"{best[1]}:{best[2]}:{best[3]}"


def main() -> None:
    timing = {}
    t = time.perf_counter()
    world()
    timing["world"] = round(time.perf_counter() - t, 1)

    import profit
    import report
    import scenarios
    from block_transfer import evaluation, prep
    from block_transfer.core import candidates, data, weighting
    from block_transfer.core.parameters import Parameters
    from block_transfer.solvers import mip

    output = OUT / "output"
    cache = output / "plans"
    t = time.perf_counter()
    prep.main(["--output", str(output), "--db", str(DB)])
    timing["prep"] = round(time.perf_counter() - t, 1)

    con = data.connect(DB)
    decision = data.decision_date(con)
    loss = prep.read_loss(output, con, decision, scenarios.MEASURE_WEEKS)
    t = time.perf_counter()
    content = scenarios.build(con, decision, loss, cache=cache)
    content["dead_steps"] = scenarios.dead_steps(content["results"], content["parameters"])
    scenarios.write(content, OUT / "block-transfer.json")
    timing["scenarios"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    measured = scenarios.reference_measurement(con, decision, loss)
    scenarios.write(profit.build(con, decision, measured), OUT / "transfer-profit.json")
    timing["profit"] = round(time.perf_counter() - t, 1)

    p = Parameters()
    greedy, _ = evaluation.pipeline(con, decision, p, "greedy", cache=cache)
    mip_plan, _ = evaluation.pipeline(con, decision, p, "mip", cache=cache)
    chosen = scene(greedy.moves, mip_plan.moves)
    con.close()

    t = time.perf_counter()
    report.OUTPUT, report.CACHE = output, cache
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = report.main(["--referee", str(WORLD / "referee"), "--db", str(DB), "--story", chosen])
    if code != 0:
        sys.exit(f"report: exit code {code}")
    (OUT / "report.txt").write_text(buf.getvalue(), encoding="utf-8")
    timing["report"] = round(time.perf_counter() - t, 1)

    # every cached plan by its English key, and every MIP model as CBC receives it
    con = data.connect(DB)
    data.views(con, decision)
    (OUT / "plans").mkdir(exist_ok=True)
    (OUT / "mps").mkdir(exist_ok=True)
    index = {}
    for floor, cap, method, value in cells.cells():
        label = cells.label(floor, cap, method, value)
        q = replace(Parameters(), donor_cover_floor=float(floor), receiver_cover_cap=float(cap))
        key = evaluation.cache_key(con, decision, q, method, value)
        meta, moves = cache / f"{key}.json", cache / f"{key}.parquet"
        entry = {"key": key, "found": meta.exists() and moves.exists()}
        if entry["found"]:
            entry.update(json.loads(meta.read_text(encoding="utf-8")))
            shutil.copyfile(moves, OUT / "plans" / f"{cells.file_name(label)}.parquet")
        index[label] = entry
        if method == "mip":
            data.views(con, decision)
            df = weighting.weigh(candidates.generate(con, decision, q), q, value=value)
            capacity = candidates.capacity_gap(con, decision, peak_weeks=q.peak_weeks)
            model, _, _ = mip.build(df, capacity, q)
            model.writeMPS(str(OUT / "mps" / f"{cells.file_name(label)}.mps"), rename=1)
    con.close()
    index["_decision_date"] = decision.isoformat()
    index["_scene"] = chosen
    (OUT / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "done.json").write_text(json.dumps({"seconds": timing, "peak_mb": peak_mb()}),
                                   encoding="utf-8")
    print(json.dumps({"seconds": timing, "peak_mb": peak_mb()}))


if __name__ == "__main__":
    main()
