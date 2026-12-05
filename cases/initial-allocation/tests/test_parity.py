"""Parity with the Turkish run: every number of the English run equals the Turkish one.

The Turkish run is the Turkish edition's outputs (`vakalar/allocation/cikti/`: `rapor.txt`
— the source of every number in the six Turkish articles and the demo dial —
`kalibrasyon.json`, `oyun.json`, `secim.json`, `yollar.json`, `hikaye.json`,
`kume_kalibrasyon.json`, `kume_paylari.json`; and the Turkish site's
`src/data/senaryolar/ilk-sevkiyat.json`); the English run is this case's `output/`
(`report.txt`, `calibration.json`, `game.json`, `choice.json`, `paths.json`, `story.json`,
`cluster_calibration.json`, `cluster_shares.json`) and the English site's
`src/data/scenarios/initial-allocation.json`. The tests skip without the outputs, naming
the missing file.

    pytest -m parity          # LUMODA_TR_IA_CASE defaults to the Turkish checkout's vakalar/allocation

Comparisons (exact; no tolerance anywhere):

  report   line by line (`parity.lines.compare`): the same number of lines, and on every
           line the same numbers in the same order (Turkish format 1.234,5 / %12,3 / −%3,2
           → the value with its printed decimals; English 1,234.5 / 12.3% / −3.2%) and the
           same store, option and order ids (Turkish ids through the glossary). Identity
           hashes are letters and digits, so they are not numbers.
  JSON     every JSON output and the demo file against its Turkish twin, walked side by
           side (`parity.translate.compare_json`): every key the English of the Turkish key
           (glossary, kinds `ia_*`) or, for a key that is data (a run name with a path or
           hold-back level, an option id, a date), the same digits; every number equal;
           every string with the same digits. Run keys, code digests, file fingerprints,
           content identities and a run's seconds are identities or timings, not numbers
           of the case, and are skipped (the English keys hash English names and code).

Known gap until the English run records them: `game.EXISTING_KEYS` is empty in English
(the Turkish run's cache keys cannot hold here), so the report skips those five
conservation checks and its "checks held" count is five lower; record the five keys from
`output/game.json` after the share block (README) before comparing the report.
"""

import json
import os
from pathlib import Path

import pytest

from parity import lines
from parity import translate as T

pytestmark = pytest.mark.parity

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
OUTPUT = CASE / "output"
SITE = CASE.parents[1] / "site"
TR_CASE = Path(os.environ.get("LUMODA_TR_IA_CASE", r"C:\Claude\perakendeanalitigi\vakalar\allocation"))
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_IA_OUTPUT", TR_CASE / "cikti"))
TR_SITE = Path(os.environ.get("LUMODA_TR_SITE", TR_CASE.parents[1] / "site"))


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"missing: {missing}")


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_report_equals_the_turkish_report_line_by_line():
    en_path, tr_path = OUTPUT / "report.txt", TR_OUTPUT / "rapor.txt"
    _need(en_path, tr_path)
    en = en_path.read_text(encoding="utf-8")
    tr = tr_path.read_text(encoding="utf-8")
    problems = lines.compare(tr, en)
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:10])
    assert sum(len(lines.numbers(t, True)) for t in tr.splitlines()) > 3000


_JSON = [
    ("calibration.json", "kalibrasyon.json", 100),
    ("game.json", "oyun.json", 2000),
    ("choice.json", "secim.json", 1),
    ("paths.json", "yollar.json", 1000),
    ("story.json", "hikaye.json", 10),
    ("cluster_calibration.json", "kume_kalibrasyon.json", 10),
    ("cluster_shares.json", "kume_paylari.json", 1000),
]


@pytest.mark.parametrize(("en_name", "tr_name", "min_numbers"), _JSON, ids=[e for e, _, _ in _JSON])
def test_json_equals_the_turkish_json(en_name, tr_name, min_numbers):
    en_path, tr_path = OUTPUT / en_name, TR_OUTPUT / tr_name
    _need(en_path, tr_path)
    en, tr = _json(en_path), _json(tr_path)
    problems = T.compare_json(en, tr, en_name)
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:20])
    assert T.count_numbers(tr) >= min_numbers, T.count_numbers(tr)


def test_demo_file_equals_the_turkish_one():
    en_path = SITE / "src" / "data" / "scenarios" / "initial-allocation.json"
    tr_path = TR_SITE / "src" / "data" / "senaryolar" / "ilk-sevkiyat.json"
    _need(en_path, tr_path)
    en, tr = _json(en_path), _json(tr_path)
    problems = T.compare_json(en, tr, "demo")
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:20])
    assert T.count_numbers(tr) > 50, T.count_numbers(tr)


# ---------------------------------------------------------------------------
# SMALL world: a piece of the grid run by both editions
# ---------------------------------------------------------------------------

SMALL_RUNS = {   # Turkish run name → English (glossary kind ia_run; the hold-back names by their pattern)
    "lumoda": "lumoda", "pay_esit": "share_equal", "pay_benzer_tavanli": "share_lookalike_capped",
    "pay_benzer_tavansiz": "share_lookalike_uncapped", "pay_tahmin_tavanli": "share_forecast_capped",
    "pay_tahmin_tavansiz": "share_forecast_uncapped", "pay_kahin": "share_oracle",
    "tut_lumoda_t15_hiz": "hold_lumoda_t15_ros", "tut_eniyi_t30": "hold_best_t30", "sabit_esit": "fixed_equal",
    "sabit_tahmin": "fixed_forecast", "belirsizlik": "uncertainty",
}


def test_small_world_runs_equal_the_turkish_ones():
    """The SMALL-world piece of the grid (`parity/small_tr.py`, `parity/small_en.py`): every run's
    metrics equal the Turkish run's (keys through the glossary), and its initial-allocation log (day,
    option, store, packs) is the same integer table, digest for digest."""
    en_path, tr_path = OUTPUT / "parity" / "small_en.json", OUTPUT / "parity" / "small_tr.json"
    _need(en_path, tr_path)
    en, tr = _json(en_path)["runs"], _json(tr_path)["kosular"]
    assert list(en) == [SMALL_RUNS[k] for k in tr]
    problems = []
    for name_tr, r in tr.items():
        e = en[SMALL_RUNS[name_tr]]
        problems += T.compare_json(e["metrics"], r["olcutler"], SMALL_RUNS[name_tr])
        if (e["log"]["rows"], e["log"]["value_total"], e["log"]["digest"]) != (
                r["kayit"]["satir"], r["kayit"]["deger_toplam"], r["kayit"]["ozet"]):
            problems.append(f"{SMALL_RUNS[name_tr]}: initial-allocation log {e['log']} != {r['kayit']}")
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:20])
    assert sum(T.count_numbers(r["olcutler"]) for r in tr.values()) > 300
