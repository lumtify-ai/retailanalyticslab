"""Parity with the Turkish run: every number of the English run equals the Turkish one.

The Turkish run is the Turkish edition's outputs (`vakalar/rpt/cikti/`: `rapor.txt` —
the source of every number in the six Turkish articles — `oyun.json`, `yollar.json`,
`kaynak.json` + `gunluk.parquet`, `yollar/yol0/ogrenme.pkl`); the English run is this
case's `output/` (`report.txt`, `game.json`, `paths.json`, `source.json` +
`daily.parquet`, `paths/path0/learning.pkl`). The tests skip without the outputs.

    pytest -m parity                      # LUMODA_TR_RPT_OUTPUT defaults to the Turkish checkout

Comparisons (exact; no tolerance anywhere):

  report      line by line: the same number of lines, and in every line the same
              numbers in the same order (Turkish format 1.234,5 / %12,3 / −%3,2 →
              the value; English 1,234.5 / 12.3% / −3.2%). Digits inside words (SS25,
              MDL0548, h=2, k_3) are numbers too, so the ids and labels must keep them.
  game.json   oyun.json key by key, value by value (keys through glossary/library.tsv:
              `rpt_key`, arm and rule names `rpt_value`)
  paths.json  yollar.json the same way, except the run keys and code digests (the
              English cache keys hash English names and code; they are identities, not
              numbers)
  daily       the daily table (69,380,499 rows) row by row against the Turkish
              `gunluk.parquet`, ids and labels translated; `source.json`'s window equal
  learning    path 0's learning (options, decision rows, training rows, curves,
              uncertainty, p_md, model probabilities and coefficients, the
              decision-time multipliers) against the Turkish `ogrenme.pkl` (dumped by
              `parity/tr_dump_learning.py` in the Turkish case venv)
"""

import json
import os
import re
import subprocess
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from parity import translate as T

pytestmark = pytest.mark.parity

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output"
TR_CASE = Path(os.environ.get("LUMODA_TR_RPT_CASE", r"C:\Claude\perakendeanalitigi\vakalar\rpt"))
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_RPT_OUTPUT", TR_CASE / "cikti"))
TR_PYTHON = Path(os.environ.get("LUMODA_TR_RPT_PYTHON", TR_CASE / ".venv" / "Scripts" / "python.exe"))
WORK = Path(os.environ.get("LUMODA_PARITY_DIR", OUTPUT / "parity"))


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"missing: {missing}")


# ---------------------------------------------------------------------------
# Numbers in a report line
# ---------------------------------------------------------------------------

_TR = re.compile(r"(−%?)?(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)")
_EN = re.compile(r"(−)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")


def numbers_tr(line: str) -> list[Decimal]:
    """The numbers of a Turkish report line, in order (sign included)."""
    out = []
    for sign, body in _TR.findall(line):
        d = Decimal(body.replace(".", "").replace(",", "."))
        out.append(-d if sign else d)
    return out


def numbers_en(line: str) -> list[Decimal]:
    """The numbers of an English report line, in order (sign included)."""
    out = []
    for sign, body in _EN.findall(line):
        d = Decimal(body.replace(",", ""))
        out.append(-d if sign else d)
    return out


def test_number_parsers():
    assert numbers_tr("satış 1.091 (%59,0); −%3,2 ve −12.503 TL; 13,5; 2025-05-12; h=2; MDL0548") == [
        Decimal("1091"), Decimal("59.0"), Decimal("-3.2"), Decimal("-12503"), Decimal("13.5"),
        Decimal("2025"), Decimal("05"), Decimal("12"), Decimal("2"), Decimal("0548")]
    assert numbers_en("sales 1,091 (59.0%); −3.2% and TRY −12,503; 13.5; 2025-05-12; h=2; MDL0548") == [
        Decimal("1091"), Decimal("59.0"), Decimal("-3.2"), Decimal("-12503"), Decimal("13.5"),
        Decimal("2025"), Decimal("05"), Decimal("12"), Decimal("2"), Decimal("0548")]
    assert numbers_tr("h=1..6") == numbers_en("h=1..6") == [Decimal(1), Decimal(6)]


def test_report_numbers_equal_line_by_line():
    en_path, tr_path = OUTPUT / "report.txt", TR_OUTPUT / "rapor.txt"
    _need(en_path, tr_path)
    en = en_path.read_text(encoding="utf-8").splitlines()
    tr = tr_path.read_text(encoding="utf-8").splitlines()
    assert len(en) == len(tr), f"{len(en)} English lines, {len(tr)} Turkish lines"
    bad = []
    count = 0
    for i, (a, b) in enumerate(zip(en, tr), start=1):
        na, nb = numbers_en(a), numbers_tr(b)
        count += len(nb)
        if na != nb:
            bad.append(f"line {i}:\n  EN {a.strip()[:160]}\n  TR {b.strip()[:160]}\n  {na}\n  {nb}")
    assert not bad, f"{len(bad)} lines differ:\n" + "\n".join(bad[:10])
    assert count > 4500, count          # the report holds ~4,600 numbers


# ---------------------------------------------------------------------------
# game.json and paths.json
# ---------------------------------------------------------------------------

def _pair(k: str) -> str:
    """"kol|kural" → "arm|rule" in English."""
    arm, rule = k.split("|")
    return f"{T.value(arm)}|{T.value(rule)}"


def _same(a, b, where: str, problems: list) -> None:
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a) != set(b):
            problems.append(f"{where}: keys {sorted(a) if isinstance(a, dict) else a} != {sorted(b)}")
            return
        for k in b:
            _same(a[k], b[k], f"{where}.{k}", problems)
    elif isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b):
            problems.append(f"{where}: {a} != {b}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]", problems)
    elif isinstance(b, float) and isinstance(a, float) and np.isnan(a) and np.isnan(b):
        return
    elif a != b:
        problems.append(f"{where}: {a!r} != {b!r}")


def _metric_table(d: dict) -> dict:
    """{"kol|kural": {ölçüt: değer}} → English."""
    return {_pair(k): {T.key(m): v for m, v in row.items()} for k, row in d.items()}


def test_game_json_equals_oyun_json():
    en_path, tr_path = OUTPUT / "game.json", TR_OUTPUT / "oyun.json"
    _need(en_path, tr_path)
    en = json.loads(en_path.read_text(encoding="utf-8"))
    tr = json.loads(tr_path.read_text(encoding="utf-8"))
    tr_en = {
        "path": tr["yol"], "best": T.value(tr["en_iyi"]),
        "choice": [{("rule" if k == "kural" else T.key(k)): (T.value(v) if k == "kural" else v)
                    for k, v in row.items()} for row in tr["secim"]],
        "season": {G: _metric_table(t) for G, t in tr["sezon"].items()},
        "validation_rows": tr["sinama_satir"],
    }
    problems: list = []
    for k, v in tr_en.items():
        _same(en[k], v, k, problems)
    assert not problems, "\n".join(problems[:20])
    n = sum(len(r) for t in tr_en["season"].values() for r in t.values()) + sum(len(r) for r in tr_en["choice"])
    assert n > 700, n


def test_paths_json_equals_yollar_json():
    en_path, tr_path = OUTPUT / "paths.json", TR_OUTPUT / "yollar.json"
    _need(en_path, tr_path)
    en = json.loads(en_path.read_text(encoding="utf-8"))
    tr = json.loads(tr_path.read_text(encoding="utf-8"))
    problems: list = []
    _same(en["base"], tr["taban"], "base", problems)
    _same(en["n"], tr["n"], "n", problems)
    _same(en["best"], T.value(tr["en_iyi"]), "best", problems)
    for p, y in tr["yollar"].items():
        e = en["paths"][p]
        _same(e["path"], y["yol"], f"paths.{p}.path", problems)
        _same(e["demand_seed"], y["talep_tohumu"], f"paths.{p}.demand_seed", problems)
        _same(e["learning"], {G: {T.key(k): v for k, v in d.items()} for G, d in y["ogrenme"].items()},
              f"paths.{p}.learning", problems)
        _same(e["season"], {G: _metric_table(t) for G, t in y["sezon"].items()}, f"paths.{p}.season", problems)
        assert set(e["keys"]) == {_pair(k) for k in y["anahtarlar"]}, p
    summary_tr = {}
    for G, d in tr["ozet"].items():
        summary_tr[G] = {}
        for k, v in d.items():
            if k.startswith("oneri_onde|"):
                rival = k.split("|", 1)[1]
                summary_tr[G][f"recommend_ahead|{_pair(rival)}"] = {"paths": v["yol"], "ahead": v["onde"]}
            else:
                summary_tr[G][_pair(k)] = {T.key(m): {T.key(s): x for s, x in st.items()} for m, st in v.items()}
    _same(en["summary"], summary_tr, "summary", problems)
    assert not problems, "\n".join(problems[:20])


# ---------------------------------------------------------------------------
# The daily table (source.json / kaynak.json)
# ---------------------------------------------------------------------------

def test_source_json_window_equals_kaynak_json():
    en_path, tr_path = OUTPUT / "source.json", TR_OUTPUT / "kaynak.json"
    _need(en_path, tr_path)
    en = json.loads(en_path.read_text(encoding="utf-8"))
    tr = json.loads(tr_path.read_text(encoding="utf-8"))
    assert en["window"] == tr["pencere"]


def test_daily_table_equals_gunluk_row_by_row():
    """The English daily table against the Turkish one, translated, row by row: the
    same rows in the same order, the same values (ids translated, categories in the
    same order)."""
    import pyarrow.parquet as pq

    en_path, tr_path = OUTPUT / "daily.parquet", TR_OUTPUT / "gunluk.parquet"
    _need(en_path, tr_path)
    en_f, tr_f = pq.ParquetFile(en_path), pq.ParquetFile(tr_path)
    assert en_f.metadata.num_rows == tr_f.metadata.num_rows == 69_380_499
    assert en_f.metadata.num_row_groups == tr_f.metadata.num_row_groups
    states = {"stoklu": "in_stock", "tukenen": "sold_out", "bos": "out_of_stock"}
    for g in range(en_f.metadata.num_row_groups):
        a = en_f.read_row_group(g).to_pandas()
        b = tr_f.read_row_group(g).to_pandas()
        b = T.frame(b, columns={"durum": "day_state"}, values={"day_state": states.get})
        T.assert_frame_equal(a, b, f"daily row group {g}")


# ---------------------------------------------------------------------------
# Path 0's learning
# ---------------------------------------------------------------------------

def test_learning_equals_ogrenme():
    en_path = OUTPUT / "paths" / "path0" / "learning.pkl"
    tr_path = TR_OUTPUT / "yollar" / "yol0" / "ogrenme.pkl"
    _need(en_path, tr_path, TR_PYTHON)
    dump = WORK / "tr_learning_p0"
    if not (dump / "meta.json").exists():
        subprocess.run([str(TR_PYTHON), str(HERE / "parity" / "tr_dump_learning.py"), str(tr_path), str(dump)],
                       check=True, cwd=TR_CASE)
    from parity import learning

    problems = learning.compare(en_path, dump)
    assert not problems, problems
