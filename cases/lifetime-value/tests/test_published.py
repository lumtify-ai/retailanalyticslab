"""The published English tables give the Turkish full run's numbers (`pytest -m data`; needs `data/output/en` and the Turkish run).

The English edition makes no full run of this case: the whole analysis needs the hidden record of a full CRM simulation, which this
repository does not extract at full scale. What needs no hidden record is run here, by this case's code on the published English
tables, and compared with the Turkish full run read through `turkish_run.py`: the two windows, the value of a year's arrivals over
two years, the fallacy's correlations and the cells of the first basket. Counts are the same exactly. Means are held to nine
significant digits, the digits the run is written with; DuckDB adds a customer's lines up on six threads, so the last digit of a sum
is not fixed (see `test_parity.py`).
"""

import json

import pytest

import turkish_run
from lifetime_value import analysis, constants, data

pytestmark = [pytest.mark.data,
              pytest.mark.skipif(not (constants.DATA / "receipt_line.parquet").exists(), reason=f"no published tables at {constants.DATA}"),
              pytest.mark.skipif(not (turkish_run.TR_CASE / "cikti" / "analiz.json").exists(), reason="no Turkish run")]


def same(a, b, where="run"):
    """Two results: the same keys in the same order, the same counts, and the same numbers to the digits the run is written with."""
    if isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    elif isinstance(a, bool) or isinstance(a, int):
        assert a == b, where
    else:
        assert b == pytest.approx(a, rel=5e-9, abs=5e-9), where


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict:
    folder = turkish_run.convert(turkish_run.TR_CASE / "cikti", tmp_path_factory.mktemp("turkish_run"))
    return json.loads((folder / "analysis.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def con():
    return data.connect()


@pytest.fixture(scope="module")
def tables(con):
    return data.table(con, constants.LEARNING), data.table(con, constants.MEASUREMENT)


def test_the_windows(run, tables):
    learning, d = tables
    same(run["windows"], analysis.rounded({"learning": len(learning), "measurement": len(d), "weeks": d.first_day.nunique() / 7,
                                           "learning_mean": learning.remaining.mean()}))


def test_the_value_of_a_years_arrivals(run, con):
    same(run["value"], json.loads(json.dumps(analysis.rounded(analysis.value(con)), default=float)))


def test_the_fallacy(run, tables):
    same(run["fallacy"], json.loads(json.dumps(analysis.rounded(analysis.fallacy(tables[1])), default=float)))


def test_the_cells_of_the_first_basket(run, tables):
    learning, d = tables
    cell = lambda t, s, i: analysis.summary(t[(t.segment == s) & (t.discounted == i)])
    out = {"measurement": {analysis.name(s, i): cell(d, s, i) for s, i in analysis.CELLS},
           "learning": {analysis.name(s, i): cell(learning, s, i) for s, i in analysis.CELLS},
           "pieces": {str(k): analysis.summary(d[d.pieces.clip(upper=5) == k]) for k in range(1, 6)},
           "premium_full_pieces": {str(k): analysis.summary(d[(d.segment == "premium") & ~d.discounted & (d.pieces.clip(upper=3) == k)]) for k in (1, 2, 3)},
           "channel": {("online" if k else "store"): analysis.summary(d[d.online == k]) for k in (0, 1)},
           "scene": {"big_bag": analysis.summary(d[(d.pieces >= 5) & (d.segment != "premium")]),
                     "single": analysis.summary(d[(d.pieces == 1) & (d.segment == "premium") & ~d.discounted])}}
    same({k: run["cells"][k] for k in out}, json.loads(json.dumps(analysis.rounded(out), default=float)))
