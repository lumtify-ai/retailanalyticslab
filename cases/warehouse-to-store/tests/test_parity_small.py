"""The SMALL-world parity (rule B): the ported code equals the Turkish code, exactly.

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): this case gets no English full run;
the articles' numbers come from the Turkish full run's report. What proves the port is this
test: both editions run the same slice of the case on the generator's SMALL world
(`parity/small_tr.py` in the Turkish venv from the Turkish case directory, `parity/small_en.py`
here; the slice is listed in `small_en.py`: preparation, LightGBM, calibration, 30 grid runs,
paths 0–1, the equality check, story input and scene, `report_b.prepare` and every report
section) and everything they write is compared through the glossary, with no tolerance:

    JSON        calibration, game (every metric and line breakdown of every run, the scarcity
                decision), paths (both paths' runs, summary, decomposition), equality, story,
                story input source, both forecasters' summaries: key by key, number by number
                (`parity.translate.compare_json`; run keys, code digests and seconds skipped)
    models      both paths' LightGBM model text line by line (feature names and categories
                through the glossary)
    frames      the story input (requests, shipments, rule metrics) and path 0's daily table,
                row by row
    runs        for each of the 35 runs every log (Lumoda's initial-allocation and outlet
                recorders; the replenishment log: Lumoda's requests or the arm's decisions,
                targets and shadow ledger) and the shipment table: rows, kinds, the English of
                every string value and a SHA-256 of the whole content
    report      every section of `report.py` / `rapor.py` on the slice: the same sections stop
                (DEMO: its forecast runs are not in the slice), every line of the others carries
                the same numbers in the same order, the conservation checks hold or fail alike

    pytest -m parity tests/test_parity_small.py          # ~20 min cold (both sides side by side), peak ~1.4 GB each

Environment: `LUMODA_TR_WTS_CASE` (the Turkish case), `LUMODA_TR_WTS_PYTHON` (its venv's
python), `LUMODA_PARITY_DIR` (default `output/parity`), `LUMODA_PARITY_REUSE=1` (compare the
last outputs without running). Skips without the Turkish case or its venv.
"""

import os
import re
from pathlib import Path

import pytest

from parity import translate as T
from test_parity import (
    _STORY_INPUT,
    CASE,
    HERE,
    OUTPUT,
    TR_CASE,
    _compare_daily,
    _compare_models,
    _json,
    _need,
    numbers_en,
    numbers_tr,
)

pytestmark = pytest.mark.parity

SMALL_DIR = Path(os.environ.get("LUMODA_PARITY_DIR") or OUTPUT / "parity")
TR_PYTHON = Path(os.environ.get("LUMODA_TR_WTS_PYTHON") or TR_CASE / ".venv" / "Scripts" / "python.exe")
REUSE = os.environ.get("LUMODA_PARITY_REUSE") == "1"

_LOGS = {"log:ilk_dagitim": "log:initial_allocation", "log:outlet_akisi": "log:outlet_transfer",
         "log:replenishment": "log:replenishment", "table:shipment": "table:shipment"}
_RUN_WORDS = T.LIBRARY["wts_value"]                    # kural_ref → rule_ref, kural_ufuk_ → rule_horizon_, …
_RUN_PREFIXES = sorted((k for k in _RUN_WORDS if k.endswith("_")), key=len, reverse=True)


def run_name(tr: str) -> str:
    """A Turkish run name in English: a whole name of the glossary (kind `wts_value`), else
    its longest prefix and the rest, else a path prefix `y<p>_` → `p<p>_`, else word by
    word (`a040`, `cover` stay)."""
    if tr in _RUN_WORDS:
        return _RUN_WORDS[tr]
    for p in _RUN_PREFIXES:
        if tr.startswith(p) and len(tr) > len(p):
            return _RUN_WORDS[p] + run_name(tr[len(p):])
    m = re.fullmatch(r"y(\d+)_(.+)", tr)
    if m:
        return f"p{m[1]}_" + run_name(m[2])
    return "_".join(_RUN_WORDS.get(w, w) for w in tr.split("_"))


def test_run_names():
    assert [run_name(n) for n in ("kural_ref", "kural_ufuk_28", "kural_koli_B", "kural_koli_yok",
                                  "kural_oncelik_ihtiyac", "kural_a040_oncelik_cover", "demo_kural_a070_gevsek",
                                  "y1_lumoda_kisitsiz", "y1_tahmin_taban_ref", "kural_tavan_inf")] == [
        "rule_ref", "rule_horizon_28", "rule_pack_B", "rule_pack_none", "rule_priority_need",
        "rule_a040_priority_cover", "demo_rule_a070_loose", "p1_lumoda_unconstrained", "p1_forecast_floor_ref",
        "rule_cap_inf"]


def _value_en(column_en: str, v: str) -> str:
    """A Turkish string value of a run log or table, by the English column it sits in (the
    arm log's week rows leave their store and SKU empty)."""
    if v == "":
        return v
    if column_en in ("product_id", "option_id", "pack_id"):
        return T.G.id(column_en, v)
    if column_en in ("store_id", "source", "destination"):
        return T.G.id("location", v)
    if column_en == "type":
        return T.G.value("sevkiyat", "tip", v)
    if column_en == "item":                 # a week-table column, or `istek` (a cell's request)
        for kind in ("wts_column", "wts_value"):
            if v in T.LIBRARY[kind]:
                return T.LIBRARY[kind][v]
        raise KeyError(f"no English for the log item {v!r}")
    raise KeyError(f"no value rule for the column {column_en!r}")


def _digest_problems(en: dict, tr: dict, where: str) -> list[str]:
    """`frame_digest` of the same frame in both editions: the same rows, kinds and codes
    (digest), the columns' English names, every Turkish string value's English."""
    problems = []
    if (en["rows"], en["kinds"]) != (tr["rows"], tr["kinds"]):
        return [f"{where}: rows/kinds {en['rows']} {en['kinds']} != {tr['rows']} {tr['kinds']}"]
    for ce, ct in zip(en["columns"], tr["columns"]):
        if ce not in T.names(ct):
            problems.append(f"{where}: column {ce!r} is not the English of {ct!r}")
    if len(en["columns"]) != len(tr["columns"]):
        problems.append(f"{where}: columns {en['columns']} != {tr['columns']}")
    for ce, ct in zip(en["columns"], tr["columns"]):
        if ct in tr["uniques"]:
            translated = [_value_en(ce, v) for v in tr["uniques"][ct]]
            if translated != en["uniques"].get(ce):
                problems.append(f"{where}.{ce}: values differ ({len(translated)} Turkish values)")
    if en["digest"] != tr["digest"]:
        problems.append(f"{where}: content digest differs")
    return problems


@pytest.fixture(scope="module")
def small():
    """Runs `parity/small_tr.py` (Turkish venv, from the Turkish case) and
    `parity/small_en.py` side by side (~20 min each cold; the run caches stay in
    `output/parity/small_*/`, so a second call reuses every run whose key holds).
    `LUMODA_PARITY_REUSE=1` compares the last outputs without running."""
    import subprocess
    import sys

    _need(TR_PYTHON, TR_CASE / "rapor.py", TR_CASE / "replenishment" / "oyun.py")
    en_dir, tr_dir = SMALL_DIR / "small_en", SMALL_DIR / "small_tr"
    jobs = []
    for python, script, work, cwd in ((TR_PYTHON, "small_tr.py", tr_dir, TR_CASE),
                                      (Path(sys.executable), "small_en.py", en_dir, CASE)):
        if REUSE and (work / "done.json").exists():
            continue
        work.mkdir(parents=True, exist_ok=True)
        (work / "done.json").unlink(missing_ok=True)
        log = open(work.with_suffix(".log"), "w", encoding="utf-8")
        jobs.append((script, work, log, subprocess.Popen(
            [str(python), "-W", "ignore", str(HERE / "parity" / script), str(work)], cwd=str(cwd), stdout=log,
            stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))))
    for script, work, log, p in jobs:
        code = p.wait()
        log.close()
        if code != 0:
            tail = work.with_suffix(".log").read_text(encoding="utf-8", errors="replace")[-4000:]
            pytest.fail(f"{script} failed ({code}):\n{tail}")
    return en_dir, tr_dir


# JSON outputs of the slice (English, Turkish, the least number of numbers)
_SMALL_JSON = [
    ("calibration.json", "kalibrasyon.json", 100),
    ("game.json", "oyun.json", 1900),
    ("paths.json", "yollar.json", 300),
    ("equality.json", "esitlik.json", 30),
    ("story.json", "hikaye.json", 50),
    ("story_input/source.json", "hikaye_girdi/kaynak.json", 0),
    *((f"forecast/path{p}_summary.json", f"tahmin/yol{p}_ozet.json", 8) for p in range(2)),
]
# identities inside the slice's JSON (run keys, the forecaster's identity under another key)
_SMALL_SKIPPED = T.SKIPPED_KEYS | {"lumoda", "tahminci_kimlik"}


@pytest.mark.parametrize(("en_name", "tr_name", "min_numbers"), _SMALL_JSON, ids=[e for e, _, _ in _SMALL_JSON])
def test_small_world_json_equals_the_turkish_json(small, en_name, tr_name, min_numbers):
    en_dir, tr_dir = small
    en, tr = _json(en_dir / "output" / en_name), _json(tr_dir / "cikti" / tr_name)
    problems = T.compare_json(en, tr, en_name, skipped=_SMALL_SKIPPED)
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:20])
    assert T.count_numbers(tr) >= min_numbers, T.count_numbers(tr)


@pytest.mark.parametrize("p", range(2))
def test_small_world_forecaster_model_equals_the_turkish_one(small, p):
    en_dir, tr_dir = small
    _compare_models(en_dir / "output" / "forecast" / f"path{p}.json", tr_dir / "cikti" / "tahmin" / f"yol{p}.json")


@pytest.mark.parametrize(("en_name", "tr_name"), _STORY_INPUT, ids=[e for e, _ in _STORY_INPUT])
def test_small_world_story_input_row_by_row(small, en_name, tr_name):
    import pandas as pd

    en_dir, tr_dir = small
    a = pd.read_parquet(en_dir / "output" / "story_input" / f"{en_name}.parquet")
    b = pd.read_parquet(tr_dir / "cikti" / "hikaye_girdi" / f"{tr_name}.parquet")
    assert len(b) > 0
    T.assert_frame_equal(a, T.frame(b), f"story_input/{en_name}")


def test_small_world_daily_table_row_by_row(small):
    en_dir, tr_dir = small
    _compare_daily(en_dir / "output" / "paths" / "path0" / "daily.parquet",
                   tr_dir / "cikti" / "yollar" / "yol0" / "gunluk.parquet", 1_000_000)


def test_small_world_run_logs_and_shipments_equal(small):
    """Every run of the slice (the grid's and path 1's): each log (Lumoda's initial
    allocation and outlet transfer recorders, the replenishment log: Lumoda's requests or the
    arm's decisions and shadow ledger) and the shipment table the engine applied, digest for
    digest after translating the string values."""
    en_dir, tr_dir = small
    en, tr = _json(en_dir / "small.json")["runs"], _json(tr_dir / "small.json")["kosular"]
    assert list(en) == [run_name(n) for n in tr]
    problems, frames, rows = [], 0, 0
    for name_tr, digests in tr.items():
        e = en[run_name(name_tr)]
        assert list(e) == [_LOGS[k] for k in digests], (name_tr, list(e), list(digests))
        for k, d in digests.items():
            problems += _digest_problems(e[_LOGS[k]], d, f"{run_name(name_tr)}/{_LOGS[k]}")
            frames += 1
            rows += d["rows"]
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:20])
    assert len(tr) >= 35 and frames >= 100 and rows > 1_000_000, (len(tr), frames, rows)


def test_small_world_report_sections_equal(small):
    """`report.py`'s sections on the slice: each section stops in both editions or in
    neither; a section that ran prints the same numbers in the same order on every line
    (ids and labels translated keep their digits); the conservation checks each section
    added hold or fail alike. The DEMO section has no input in the slice (its forecast
    runs are not in it) and must stop in both."""
    en_dir, tr_dir = small
    en, tr = _json(en_dir / "small.json")["report"], _json(tr_dir / "small.json")["rapor"]
    assert len(en) == len(tr) == 16
    problems, printed, count = [], [], 0
    for e, t in zip(en, tr):
        if (e["error"] is None) != (t["hata"] is None):
            problems.append(f"{e['name']}: English error {e['error']!r}, Turkish error {t['hata']!r}")
            continue
        if e["checks"] != t["denetimler"]:
            problems.append(f"{e['name']}: checks {e['checks']} != {t['denetimler']}")
        a, b = e["text"].splitlines(), t["metin"].splitlines()
        if len(a) != len(b):
            problems.append(f"{e['name']}: {len(a)} English lines, {len(b)} Turkish lines")
            continue
        for i, (x, y) in enumerate(zip(a, b), start=1):
            nx, ny = numbers_en(x), numbers_tr(y)
            count += len(ny)
            if nx != ny:
                problems.append(f"{e['name']} line {i}:\n  EN {x.strip()[:160]}\n  TR {y.strip()[:160]}")
        if e["error"] is None:
            printed.append(e["name"])
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:10])
    assert en[[s["name"] for s in en].index("DEMO")]["error"] is not None
    assert len(printed) >= 10 and count > 1500, (printed, count)
