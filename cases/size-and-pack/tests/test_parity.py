"""Rule B parity: the English code equals the Turkish code on the SMALL world (`pytest -m parity`).

`tests/parity/small_tr.py` (in a Turkish venv) and `small_en.py` (this repo's venv) run the whole
grid of the case on the generator's SMALL world and write everything that is exactly comparable
(module notes there); `tests/parity/compare.py` translates the Turkish file through the glossary
and compares exactly. The test skips when either file is missing (paths below, or
`LUMODA_SP_PARITY` for the folder).

`tests/parity/analysis_tr.py` / `analysis_en.py` then build `analysis.json` from those grids’
caches (no simulation) and the same comparer checks it.

The reports are compared line by line (`tests/parity/lines.py`: every number with its printed
decimals and sign, every id through the glossary): the fake report (`tests/fake_report.py` against
the Turkish `tests/sahte_rapor.py`, rendered by `tests/parity/tr_fake_report.py`) and the SMALL
draft report on the outputs above (`tests/parity/small_report_tr.py` / `small_report_en.py`).

The comparer's own test plants differences (a 1-ulp change of a metric, a reordered profile count,
two swapped stores of an assignment, an int turned float) and checks that each is caught; it
needs no output files.
"""

import copy
import json
import math
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "parity"))
import compare  # noqa: E402
import lines  # noqa: E402

FOLDER = Path(os.environ.get("LUMODA_SP_PARITY") or HERE.parent / "output" / "parity")
SMALL_TR, SMALL_EN = FOLDER / "small_tr.json", FOLDER / "small_en.json"
ANALYSIS_TR, ANALYSIS_EN = FOLDER / "analysis_tr.json", FOLDER / "analysis_en.json"
TR_FAKE_REPORT, TR_SMALL_REPORT = FOLDER / "tr_fake_report.txt", FOLDER / "small_report_tr.txt"
MIN_VALUES = 50_000           # the SMALL grid gave 51,135 comparable leaves (2026-12-05)

pytestmark = pytest.mark.parity


def _load(tr=SMALL_TR, en=SMALL_EN, scripts="small_tr.py and small_en.py"):
    missing = [str(p) for p in (tr, en) if not p.is_file()]
    if missing:
        pytest.skip("missing: " + ", ".join(missing) + f" (run tests/parity/{scripts})")
    return (json.loads(tr.read_text(encoding="utf-8")), json.loads(en.read_text(encoding="utf-8")))


def test_small_world_equals_the_turkish_code():
    tr, en = _load()
    problems, counts = compare.compare(tr, en)
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:40])
    assert sum(counts.values()) >= MIN_VALUES, counts
    assert set(counts) == {"game", *(f"paths/{p}" for p in range(5))}


def test_small_world_analysis_equals_the_turkish_code():
    """`analysis.json` on the SMALL world (path 0's run-free diagnostics; the SMALL grid's cache)."""
    tr, en = _load(ANALYSIS_TR, ANALYSIS_EN, "analysis_tr.py and analysis_en.py, after the small_*.py")
    problems, counts = compare.compare(tr, en)
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:40])
    assert counts.get("analysis", 0) >= 800, counts


def _turkish_text(path: Path, script: str) -> str:
    if not path.is_file():
        pytest.skip(f"missing: {path} (run tests/parity/{script} in a Turkish venv)")
    return path.read_text(encoding="utf-8")


def _check_lines(tr_text: str, en_text: str, min_numbers: int) -> None:
    problems = lines.compare(tr_text, en_text)
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:40])
    n_lines, n_numbers, n_ids = lines.counts(en_text, turkish=False)
    assert (n_lines, n_numbers, n_ids) == lines.counts(tr_text, turkish=True)
    assert n_numbers >= min_numbers, (n_lines, n_numbers, n_ids)


def test_fake_report_equals_turkish_line_by_line(tmp_path):
    """The English report of the fake inputs, against the Turkish report of the Turkish ones
    (435 lines, 3,246 numbers and 16 ids on 2026-12-05)."""
    import report  # noqa: PLC0415 — the case root
    from tests import fake_report  # noqa: PLC0415

    tr_text = _turkish_text(TR_FAKE_REPORT, "tr_fake_report.py")
    v = report.prepare(**fake_report.write(tmp_path))
    code, en_text = report.buffered(lambda: report.body(v))
    assert code == 0
    _check_lines(tr_text, en_text, 3_000)


def test_small_world_report_equals_turkish_line_by_line():
    """The SMALL draft report on the SMALL grid, analysis and demo file, against the Turkish one
    (430 lines, 3,227 numbers and 20 ids on 2026-12-05)."""
    import small_report_en  # noqa: PLC0415 — tests/parity

    tr_text = _turkish_text(TR_SMALL_REPORT, "small_report_tr.py, after small_tr.py and analysis_tr.py")
    _load(ANALYSIS_TR, ANALYSIS_EN, "analysis_tr.py and analysis_en.py, after the small_*.py")
    _check_lines(tr_text, small_report_en.render(), 3_000)


def test_the_line_comparer_catches_a_planted_difference():
    tr = "Availability %74,1 (−%0,3); 1.234 units at M022 from DEPO → M049, pack PKD00-PKT01\n"
    en = "Availability 74.1% (−0.3%); 1,234 units at S022 from DC → S049, pack PK01_00\n"
    assert lines.compare(tr, en) == []
    for wrong in (en.replace("74.1", "74.10"), en.replace("−0.3", "0.3"), en.replace("S049", "S048"),
                  en.replace("PK01_00", "PK01_01"), en + "extra\n"):
        assert lines.compare(tr, wrong), wrong


def _toy() -> tuple[dict, dict]:
    """A Turkish and an English piece of the SMALL output (the same content)."""
    tr = {"game": {"kosular": {"y1_p2": {"ad": "y1_p2", "kol": "p2", "K": 2, "egri": "duzeltilmis",
                                         "atama": {"M001": "1-1-2-2-1", "M002": "1-2-2-1-1"},
                                         "olcutler": {"bulunabilirlik": 74.056, "ilk_tukenen_beden_1": 12.5,
                                                      "beden_kayip_payi_ilk4": 58.0, "kirpilan_adet": 0.0}}},
                   "yollar": {"1": {"egri": {"kaynak": {"magaza": 68, "profil": 1},
                                             "profil": {"buyuk": 28, "kucuk": 19, "orta": 22}},
                                    "kaynak": "vaka:y1_dogrulama_0123456789abcdef0123"}}},
          "paths": {str(p): {"ns": [["MDL0279-BEJ", "M049", 5]]} for p in range(5)}}
    en = {"game": {"runs": {"path1_p2": {"name": "path1_p2", "arm": "p2", "K": 2, "curve": "corrected",
                                         "assignment": {"S001": "1-1-2-2-1", "S002": "1-2-2-1-1"},
                                         "metrics": {"availability": 74.056, "first_sold_out_size_1": 12.5,
                                                     "size_loss_share_first4": 58.0, "clipped_units": 0.0}}},
                   "paths": {"1": {"curve": {"source": {"store": 68, "profile": 1},
                                             "profile": {"large": 28, "small": 19, "medium": 22}},
                                   "source": "case:path1_validation_fedcba9876543210fedc"}}},
          "paths": {str(p): {"ns": [[compare.Names().g.id("option_id", "MDL0279-BEJ"), "S049", 5]]}
                    for p in range(5)}}
    return tr, en


def test_the_comparer_translates_a_toy_piece():
    tr, en = _toy()
    problems, counts = compare.compare(tr, en)
    assert not problems, problems
    assert sum(counts.values()) >= 10


@pytest.mark.parametrize("plant", ["ulp", "profile_order", "assignment_swap", "int_to_float", "missing_key"])
def test_the_comparer_catches_a_planted_difference(plant):
    tr, en = _toy()
    en = copy.deepcopy(en)
    run = en["game"]["runs"]["path1_p2"]
    if plant == "ulp":
        run["metrics"]["availability"] = math.nextafter(74.056, 1.0)
    elif plant == "profile_order":
        p = en["game"]["paths"]["1"]["curve"]["profile"]
        en["game"]["paths"]["1"]["curve"]["profile"] = {k: p[k] for k in ("small", "large", "medium")}
    elif plant == "assignment_swap":
        a = run["assignment"]
        run["assignment"] = {"S001": a["S002"], "S002": a["S001"]}
    elif plant == "int_to_float":
        en["paths"]["0"]["ns"][0][2] = 5.0
    elif plant == "missing_key":
        del run["metrics"]["clipped_units"]
    problems, _ = compare.compare(tr, en)
    assert problems, plant
