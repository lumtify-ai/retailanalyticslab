"""Parity of an English FULL run with the Turkish run (optional under rule B).

Rule B (owner, 2026-12-04): this case gets no English full run; the port is proven by the
SMALL-world parity (`tests/test_parity_small.py`) and the articles' numbers come from the
Turkish full run's report. These tests stay for a full English run, if one is ever made;
without its outputs every one of them skips. (The demo file test already compares: under
rule B the English demo file is the Turkish one translated, `site_demo.py`.)

The Turkish run is the Turkish edition's outputs (`vakalar/replenishment/cikti/`: `rapor.txt`
— the source of every number in the six Turkish articles and the demo dial — `oyun.json`,
`kalibrasyon.json`, `yollar.json`, `esitlik.json`, `hikaye.json`, `hikaye_girdi/`,
`tahmin/yol<p>.json` + `yol<p>_ozet.json`, `gunluk.parquet`; and the Turkish site's
`src/data/senaryolar/depodan-magazaya.json`); the English run is this case's `output/`
(`report.txt`, `game.json`, `calibration.json`, `paths.json`, `equality.json`,
`story.json`, `story_input/`, `forecast/path<p>.json` + `path<p>_summary.json`,
`daily.parquet`) and the English site's `src/data/scenarios/warehouse-to-store.json`. The
tests skip without the outputs, saying which file is missing.

    pytest -m parity                      # LUMODA_TR_WTS_OUTPUT defaults to the Turkish checkout

Comparisons (exact; no tolerance anywhere):

  report      line by line: the same number of lines, and in every line the same
              numbers in the same order (Turkish format 1.234,5 / %12,3 / −%3,2 → the
              value; English 1,234.5 / 12.3% / −3.2%). Digits inside words (AW25, MDL0639,
              a040, h=2) are numbers too, so the ids and labels must keep them.
  JSON        game.json, calibration.json, paths.json, equality.json, story.json, the
              story input's source.json, the forecasters' summaries and the demo file
              against their Turkish twins, walked side by side (`parity.translate.
              compare_json`): every key the English of the Turkish key, every number
              equal, every string with the same digits. Run keys, code digests, file
              fingerprints and a run's seconds are identities or timings, not numbers of
              the case, and are skipped (a rerun never repeats its seconds; the English
              keys hash English names and code).
  forecaster  each path's LightGBM model text equals the Turkish one line by line except
              the feature names (`feature_names=`) and the category labels
              (`pandas_categorical`, compared through the glossary in the same order)
  frames      the story input (requests, shipments, rule metrics) and the daily table
              (69.4 M rows) row by row against the Turkish Parquet, ids and labels
              translated
"""

import json
import os
import re
from decimal import Decimal
from pathlib import Path

import pytest

from parity import translate as T

pytestmark = pytest.mark.parity

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
OUTPUT = CASE / "output"
SITE = CASE.parents[1] / "site"
TR_CASE = Path(os.environ.get("LUMODA_TR_WTS_CASE", r"C:\Claude\perakendeanalitigi\vakalar\replenishment"))
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_WTS_OUTPUT", TR_CASE / "cikti"))
TR_SITE = Path(os.environ.get("LUMODA_TR_SITE", TR_CASE.parents[1] / "site"))
N_PATHS = 5


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"missing: {missing}")


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Numbers in a report line
# ---------------------------------------------------------------------------

_TR = re.compile(r"(−%?)?(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)")
_EN = re.compile(r"(−)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")


_SPEC = re.compile(r"§\d+(?:\.\d+)*")     # a spec section reference (§4.6): a label, not a number


def numbers_tr(line: str) -> list[Decimal]:
    """The numbers of a Turkish report line, in order (sign included)."""
    out = []
    for sign, body in _TR.findall(_SPEC.sub("§", line)):
        d = Decimal(body.replace(".", "").replace(",", "."))
        out.append(-d if sign else d)
    return out


def numbers_en(line: str) -> list[Decimal]:
    """The numbers of an English report line, in order (sign included)."""
    out = []
    for sign, body in _EN.findall(_SPEC.sub("§", line)):
        d = Decimal(body.replace(",", ""))
        out.append(-d if sign else d)
    return out


def test_number_parsers():
    assert numbers_tr("satış 1.091 (%59,0); −%3,2 ve −12.503 TL; 13,5; 2025-05-12; a040; MDL0639") == [
        Decimal("1091"), Decimal("59.0"), Decimal("-3.2"), Decimal("-12503"), Decimal("13.5"),
        Decimal("2025"), Decimal("05"), Decimal("12"), Decimal("040"), Decimal("0639")]
    assert numbers_en("sales 1,091 (59.0%); −3.2% and TRY −12,503; 13.5; 2025-05-12; a040; MDL0639") == [
        Decimal("1091"), Decimal("59.0"), Decimal("-3.2"), Decimal("-12503"), Decimal("13.5"),
        Decimal("2025"), Decimal("05"), Decimal("12"), Decimal("040"), Decimal("0639")]
    assert numbers_tr("hafta 1–9") == numbers_en("week 1–9") == [Decimal(1), Decimal(9)]
    assert numbers_tr("ayrışım (spec §4.6): 12,5") == numbers_en("decomposition (spec §4.6): 12.5") == [Decimal("12.5")]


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
    assert count > 5000, count          # the report holds ~5,450 numbers


# ---------------------------------------------------------------------------
# JSON outputs
# ---------------------------------------------------------------------------

_JSON = [
    ("game.json", "oyun.json", 2000),
    ("calibration.json", "kalibrasyon.json", 100),
    ("paths.json", "yollar.json", 1000),
    ("equality.json", "esitlik.json", 30),
    ("story.json", "hikaye.json", 100),
    ("story_input/source.json", "hikaye_girdi/kaynak.json", 0),
    *((f"forecast/path{p}_summary.json", f"tahmin/yol{p}_ozet.json", 8) for p in range(N_PATHS)),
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
    en_path = SITE / "src" / "data" / "scenarios" / "warehouse-to-store.json"
    tr_path = TR_SITE / "src" / "data" / "senaryolar" / "depodan-magazaya.json"
    _need(en_path, tr_path)
    en, tr = _json(en_path), _json(tr_path)
    problems = T.compare_json(en, tr, "demo")
    assert not problems, f"{len(problems)} differences:\n" + "\n".join(problems[:20])
    assert T.count_numbers(tr) > 100, T.count_numbers(tr)


# ---------------------------------------------------------------------------
# The forecasters
# ---------------------------------------------------------------------------

def _model_lines(text: str) -> tuple[list[str], dict[str, str]]:
    """The model text's lines without the feature names and the pandas categories, and
    those two apart."""
    keep, apart = [], {}
    for line in text.splitlines():
        for prefix in ("feature_names=", "pandas_categorical:"):
            if line.startswith(prefix):
                apart[prefix] = line[len(prefix):]
                break
        else:
            keep.append(line)
    return keep, apart


@pytest.mark.parametrize("p", range(N_PATHS))
def test_forecaster_model_equals_the_turkish_one(p):
    """The trees, thresholds, leaf values and categorical splits are equal; the feature
    names are the glossary's English in the same order; the categories are the Turkish
    ones translated, in the same order (LightGBM codes them by position)."""
    en_path, tr_path = OUTPUT / "forecast" / f"path{p}.json", TR_OUTPUT / "tahmin" / f"yol{p}.json"
    _need(en_path, tr_path)
    _compare_models(en_path, tr_path)


def _importances_in_english(lines: list[str]) -> list[str]:
    """The `feature_importances:` block (`<feature>=<splits>`, one per line, up to a blank
    line) with the Turkish feature names in English; every other line as it is."""
    out, inside = [], False
    for line in lines:
        if line == "feature_importances:":
            inside = True
        elif inside and not line:
            inside = False
        elif inside:
            name, count = line.split("=")
            line = f"{T.column(name)}={count}"
        out.append(line)
    return out


def _compare_models(en_path: Path, tr_path: Path) -> None:
    en, tr = _json(en_path), _json(tr_path)
    assert en["parameters"] == tr["parametreler"]
    en_lines, en_apart = _model_lines(en["model"])
    tr_lines, tr_apart = _model_lines(tr["model"])
    tr_lines = _importances_in_english(tr_lines)
    assert len(en_lines) == len(tr_lines)
    diff = [i for i, (a, b) in enumerate(zip(en_lines, tr_lines)) if a != b]
    assert not diff, f"{len(diff)} model lines differ; first {en_lines[diff[0]][:120]!r} != {tr_lines[diff[0]][:120]!r}"
    en_features = en_apart["feature_names="].split()
    tr_features = tr_apart["feature_names="].split()
    assert en_features == [T.column(f) for f in tr_features]
    if "pandas_categorical:" in tr_apart:
        en_cat = json.loads(en_apart["pandas_categorical:"])
        tr_cat = json.loads(tr_apart["pandas_categorical:"])
        assert en_cat == [[T.label(v) for v in c] for c in tr_cat]


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------

_STORY_INPUT = [("requests", "istekler"), ("shipments", "sevkiyat"), ("rule_metrics", "kural_olcut")]


@pytest.mark.parametrize(("en_name", "tr_name"), _STORY_INPUT, ids=[e for e, _ in _STORY_INPUT])
def test_story_input_equals_hikaye_girdi_row_by_row(en_name, tr_name):
    import pandas as pd

    en_path = OUTPUT / "story_input" / f"{en_name}.parquet"
    tr_path = TR_OUTPUT / "hikaye_girdi" / f"{tr_name}.parquet"
    _need(en_path, tr_path)
    a, b = pd.read_parquet(en_path), pd.read_parquet(tr_path)
    assert len(b) > 0
    T.assert_frame_equal(a, T.frame(b), f"story_input/{en_name}")


def test_daily_table_equals_gunluk_row_by_row():
    """The English daily table against the Turkish one, translated, row by row: the same
    rows in the same order, the same values (ids translated, categories in the same
    order)."""
    en_path, tr_path = OUTPUT / "daily.parquet", TR_OUTPUT / "gunluk.parquet"
    _need(en_path, tr_path)
    _compare_daily(en_path, tr_path, 60_000_000)


def _compare_daily(en_path: Path, tr_path: Path, min_rows: int) -> None:
    import pyarrow.parquet as pq

    en_f, tr_f = pq.ParquetFile(en_path), pq.ParquetFile(tr_path)
    assert en_f.metadata.num_rows == tr_f.metadata.num_rows > min_rows
    assert en_f.metadata.num_row_groups == tr_f.metadata.num_row_groups
    states = {"stoklu": "in_stock", "tukenen": "sold_out", "bos": "out_of_stock"}
    for g in range(en_f.metadata.num_row_groups):
        a = en_f.read_row_group(g).to_pandas()
        b = tr_f.read_row_group(g).to_pandas()
        b = T.frame(b, columns={"durum": "day_state"}, values={"day_state": states.get})
        T.assert_frame_equal(a, b, f"daily row group {g}")

