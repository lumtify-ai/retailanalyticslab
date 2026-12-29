"""Parity with the Turkish edition (`pytest -m parity`; needs the Turkish repository next to this one).

The English edition makes no full run of this case. These tests show that the ported code is the Turkish code:

- on the SMALL world (20 stores and the online channel, built by the generator with its own seeds; `small_world.py`) both editions run
  the whole case, each on its own tables: the Turkish one on the Turkish tables and the Turkish hidden record, this one on the
  relabelled tables and the hidden record `customer_churn.referee_build` writes. The newcomer tables, the scores of every method and
  the two results are the same, exactly, after the Turkish columns, keys, arms, cells, archetypes, stores and labels are put in
  English (`turkish_run.translate`, the glossary); and so are the two reports, line by line by their numbers;
- the Turkish full run, read through `turkish_run.py`, prints the Turkish report's numbers line by line.

**One thread.** Both editions open DuckDB with six threads, and DuckDB then adds up a customer's lines in an order that changes from
run to run (the Customer Churn parity tests measured it: the last digit of a money column, for about one customer in nine). So
"exact" is shown where the order is fixed: here both editions get a connection with one thread and build their tables on it with
their own code (`veri.kur`, `data.build_tables`).
"""

import contextlib
import io
import json
import re
from collections import Counter

import duckdb
import numpy as np
import pandas as pd
import pytest
from retail_lab_data import glossary

import report
import turkish_run

pytestmark = pytest.mark.parity
NUMBER = re.compile(r"\d(?:[\d.,]*\d)?")
G = glossary.load()
COLUMNS = {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == "ltv_column"}
#: The text columns of the newcomer table and how the glossary puts their values in English.
VALUES = {"cinsiyet": lambda v: G.domains["customer_gender"][v], "magaza": lambda v: G.id("store_id", v),
          "kategori": lambda v: G.domains["category"][v], "line": lambda v: G.domains["line"][v],
          "segment": lambda v: G.domains["price_segment"][v], "arketip": turkish_run.key}


def line_numbers(line: str, turkish: bool) -> Counter:
    return Counter((n.translate(str.maketrans(".,", ",.")) if turkish else n).replace(",", "") for n in NUMBER.findall(line))


def different_lines(tr: str, en: str) -> list[tuple[int, str, str]]:
    a, b = tr.splitlines(), en.splitlines()
    assert len(a) == len(b)
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]


class Captured(io.StringIO):
    """Takes what a script prints; the Turkish `main` reconfigures its stdout first."""

    def reconfigure(self, **_):
        pass


def printed(f, *args) -> str:
    out = Captured()
    with contextlib.redirect_stdout(out):
        f(*args)
    return out.getvalue()


def one_thread(crm, retail, tables, product, build):
    """An edition's connection with a fixed order of addition: its own views and its own table builder, on one thread."""
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'; SET threads=1; SET preserve_insertion_order=false")
    for table in tables:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM '{(crm / f'{table}.parquet').as_posix()}'")
    con.execute(f"CREATE VIEW {product} AS SELECT * FROM '{(retail / f'{product}.parquet').as_posix()}'")
    build(con)
    return con


def turkish_connection(small):
    from ltv import veri
    return one_thread(small["tr"] / "crm", small["tr"] / "retail", ("fis", "fis_satir", "musteri"), "urun", veri.kur)


def english_connection(small):
    from lifetime_value import data
    return one_thread(small["en"] / "crm", small["en"] / "retail", ("receipt", "receipt_line", "customer"), "product", data.build_tables)


def in_english(d: pd.DataFrame) -> pd.DataFrame:
    """A Turkish table with this edition's column names and labels; no number is touched."""
    d = d.copy()
    for column, f in VALUES.items():
        if column in d:
            d[column] = d[column].map(f)
    return d.rename(columns=COLUMNS)


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as m:
        yield m


@pytest.fixture(scope="module")
def connections(small):
    return turkish_connection(small), english_connection(small)


@pytest.fixture(scope="module")
def runs(small, monkeypatch_module):
    """Both editions' whole analysis on the SMALL world, each on a one-thread connection: (Turkish folder, English folder)."""
    from lifetime_value import analysis, constants, data
    from ltv import analiz, hakem, veri
    tr_out, en_out = small["tr_output"], small["en_output"]
    monkeypatch_module.setattr(analiz, "CIKTI", tr_out)
    monkeypatch_module.setattr(hakem, "HAKEM", small["tr_referee"])
    monkeypatch_module.setattr(veri, "baglan", lambda *_: turkish_connection(small))
    with contextlib.redirect_stdout(Captured()):
        analiz.main()
    monkeypatch_module.setattr(constants, "OUTPUT", en_out)
    monkeypatch_module.setattr(constants, "REFEREE", small["en_referee"])
    monkeypatch_module.setattr(data, "connect", lambda *_: english_connection(small))
    with contextlib.redirect_stdout(Captured()):
        analysis.main()
    return tr_out, en_out


def test_the_small_world_is_big_enough(small):
    con = duckdb.connect()
    crm = small["en"] / "crm"
    n, people = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT customer_id) FROM '{(crm / 'receipt.parquet').as_posix()}'").fetchone()
    lines = con.execute(f"SELECT COUNT(*) FROM '{(crm / 'receipt_line.parquet').as_posix()}'").fetchone()[0]
    assert n > 500_000 and people > 50_000 and lines > n


def test_the_two_hidden_records_are_the_same_record(small):
    """The record this case reads is the Turkish one with the names of `library.tsv` (kind `cc_referee`) and English archetypes."""
    names = {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == "cc_referee"}
    from lifetime_value import referee
    from ltv import hakem
    assert tuple(names[c] for c in hakem.GIZLI) == referee.HIDDEN
    for table in ("musteri", "fis"):
        tr = pd.read_parquet(small["tr_referee"] / f"{table}.parquet")
        en = pd.read_parquet(small["en_referee"] / f"{names[table]}.parquet")
        assert [names.get(c, c) for c in tr.columns] == list(en.columns) and len(tr) == len(en) > 1000, table
        for c in tr.columns:
            a, b = tr[c], en[names.get(c, c)]
            if c == "arketip":
                a = a.map(names)
            elif c in ("ev_magaza", "magaza"):
                continue                                # store ids are not read by this case
            assert a.equals(b.rename(a.name)), (table, c)


def test_the_newcomer_table_is_the_turkish_one(small, connections):
    """The table every method reads, on the learning and the measurement window and on a later decision day: the same rows and the
    same numbers, with the columns' English names and the labels' English values."""
    from lifetime_value import constants, data
    from ltv import sabitler, veri
    tr_con, en_con = connections
    assert (sabitler.OGRENME, sabitler.OLCUM, sabitler.IKI_YIL, sabitler.CEYREKLER) == (constants.LEARNING, constants.MEASUREMENT,
                                                                                         constants.TWO_YEARS, constants.QUARTERS)
    assert tuple(COLUMNS[c] for c in veri.SEPET) == data.BASKET and tuple(COLUMNS[c] for c in veri.DAVRANIS) == data.BEHAVIOUR
    for window, n in ((constants.LEARNING, 0), (constants.MEASUREMENT, 0), (constants.MEASUREMENT, 30), (constants.TWO_YEARS, 90)):
        tr, en = veri.tablo(tr_con, window, n), data.table(en_con, window, n)
        assert [COLUMNS[c] for c in tr.columns] == list(en.columns) and len(en) > 3_000
        pd.testing.assert_frame_equal(in_english(tr), en, check_exact=True)


def test_every_method_gives_the_turkish_scores(small, connections):
    """The scores, the tree model's among them (its codes for a text column follow the Turkish labels), and the weekly pick."""
    from lifetime_value import constants, data, methods
    from ltv import veri, yontemler
    tr_con, en_con = connections
    for n in (0, 30):
        tr_learning, tr = veri.tablo(tr_con, constants.LEARNING, n), veri.tablo(tr_con, constants.MEASUREMENT, n)
        en_learning, en = data.table(en_con, constants.LEARNING, n), data.table(en_con, constants.MEASUREMENT, n)
        a, b = yontemler.puanlar(tr_learning, tr, n), methods.scores(en_learning, en, n)
        assert [turkish_run.key(k) for k in a] == list(b)
        for k, score in a.items():
            assert np.array_equal(score, b[turkish_run.key(k)]), (n, k)
            assert np.array_equal(yontemler.sec(score, tr.hafta), methods.pick(b[turkish_run.key(k)], en.week)), (n, k)


def test_the_whole_run_is_the_turkish_one(runs):
    tr_out, en_out = runs
    tr = turkish_run.translate(json.loads((tr_out / "analiz.json").read_text(encoding="utf-8")))
    en = json.loads((en_out / "analysis.json").read_text(encoding="utf-8"))
    assert list(tr) == list(en)
    for part in tr:
        assert tr[part] == en[part], part
    assert en["referee"]["difference"] == 0 and en["windows"]["measurement"] > 3_000 and len(en["demo"]) == 36


def test_the_two_reports_of_the_small_run_have_the_same_numbers(runs, turkish_case, monkeypatch):
    import rapor
    tr_out, en_out = runs
    monkeypatch.setattr(rapor, "CIKTI", tr_out)
    tr = printed(rapor.main)
    en = printed(report.report, report.read(en_out))
    assert different_lines(tr, en) == [] and len(en.splitlines()) > 250
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en)


def test_the_two_demos_of_the_small_run_are_the_same(runs, turkish_case):
    import scenarios
    import senaryolar
    import site_demo
    tr_out, en_out = runs
    tr = senaryolar.uret(json.loads((tr_out / "analiz.json").read_text(encoding="utf-8")))
    en = scenarios.build(report.read(en_out), version=f"Turkish edition {tr['surum']}")
    site_demo.check(tr, en)


def test_the_full_run_gives_the_numbers_of_the_turkish_report(tmp_path):
    source = turkish_run.TR_CASE / "cikti"
    if not all((source / f).exists() for f in ("analiz.json", "rapor.txt")):
        pytest.skip(f"no Turkish run at {source}")
    en = printed(report.report, report.read(turkish_run.convert(source, tmp_path)))
    assert different_lines((source / "rapor.txt").read_text(encoding="utf-8"), en) == []
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en) and len(en.splitlines()) == 265
