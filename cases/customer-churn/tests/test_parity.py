"""Parity with the Turkish edition (`pytest -m parity`; needs the Turkish repository next to this one).

The English edition makes no full run of this case. These tests show that the ported code is the Turkish code:

- on the SMALL world (20 stores and the online channel, built by the generator with its own seeds; `small_world.py`) both editions run
  the whole case, each on its own tables: the Turkish one on the Turkish tables and its own referee extract, this one on the relabelled
  tables and its own referee extract. The two results are the same record, exactly, after the Turkish keys, list names, group names,
  store ids and city names are put in English (`turkish_run.translate`); and so are the two reports, line by line by their numbers;
- the Turkish full run, read through `turkish_run.py`, prints the Turkish report's numbers line by line.

**One thread.** Both editions open DuckDB with six threads, and DuckDB then adds up a customer's receipts in an order that changes
from run to run: the Turkish table differs from itself in the last digit of the money columns between two fresh connections (about
one customer in nine on the SMALL world, at most 3e-11 lira). So "exact" is shown where the order is fixed: here both editions get a
connection with one thread and build their tables on it with their own code (`veri.kur`, `data.build_tables`). With their own six
threads the two editions agree as closely as the Turkish edition agrees with itself, which a test below holds: every counted column
exactly, the money columns to a millionth of a lira. That last digit decides ties in a list's order (about 120 places of 50,000 move
between two Turkish runs on the SMALL world), and through them the band of the control-group draws moves in the third decimal; so
the whole run is compared on one thread only.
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

import report
import turkish_run

pytestmark = pytest.mark.parity
NUMBER = re.compile(r"\d(?:[\d.,]*\d)?")


def line_numbers(line: str, turkish: bool) -> Counter:
    return Counter((n.translate(str.maketrans(".,", ",.")) if turkish else n).replace(",", "") for n in NUMBER.findall(line))


def different_lines(tr: str, en: str) -> list[tuple[int, str, str]]:
    a, b = tr.splitlines(), en.splitlines()
    assert len(a) == len(b)
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]


def printed(f, *args) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        f(*args)
    return out.getvalue()


MONEY = ("sales", "returns", "sales180", "later_net", "net")


def one_thread(folder, tables, build):
    """An edition's connection with a fixed order of addition: its own views and its own table builder, on one thread."""
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'; SET threads=1")
    for table in tables:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM '{(folder / f'{table}.parquet').as_posix()}'")
    build(con)
    return con


def turkish_connection(small):
    from musteri_terk import veri
    return one_thread(small["tr"] / "crm", ("fis", "musteri"), veri.kur)


def english_connection(small):
    from customer_churn import data
    return one_thread(small["en"] / "crm", ("receipt", "customer"), data.build_tables)


class Quiet(io.StringIO):
    """Swallows what an analysis prints; the Turkish `main` reconfigures its stdout first."""

    def reconfigure(self, **_):
        pass


@pytest.fixture(scope="module")
def runs(small, monkeypatch_module):
    """Both editions' whole analysis on the SMALL world, each on a one-thread connection: (Turkish folder, English folder)."""
    from customer_churn import analysis, constants
    from musteri_terk import analiz, hakem
    tr, en = small["tr"], small["en"]
    (tr / "out").mkdir(), (en / "out").mkdir()
    monkeypatch_module.setattr(analiz, "CIKTI", tr / "out")
    monkeypatch_module.setattr(analiz, "CEKIRDEK", tr / "retail")
    monkeypatch_module.setattr(hakem, "HAKEM", tr / "referee")
    monkeypatch_module.setattr(analiz, "baglan", lambda: turkish_connection(small))
    with contextlib.redirect_stdout(Quiet()):
        analiz.main(["puan", "kararlilik", "olcu"])
    for name, value in (("OUTPUT", en / "out"), ("CORE", en / "retail"), ("REFEREE", en / "referee"), ("DATA", en / "crm")):
        monkeypatch_module.setattr(constants, name, value)
    monkeypatch_module.setattr(analysis, "connect", lambda *_: english_connection(small))
    with contextlib.redirect_stdout(Quiet()):
        analysis.main(["score", "stability", "measure"])
    return tr / "out", en / "out"


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as m:
        yield m


def test_the_small_world_is_big_enough(small):
    import duckdb
    con = duckdb.connect()
    n, people = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT customer_id) FROM '{(small['en'] / 'crm' / 'receipt.parquet').as_posix()}'").fetchone()
    stores = {r[0] for r in con.execute(f"SELECT store_id FROM '{(small['en'] / 'retail' / 'store.parquet').as_posix()}'").fetchall()}
    from customer_churn.analysis import CLOSURES
    assert n > 500_000 and people > 50_000 and {m for m, _ in CLOSURES} <= stores


def test_the_two_referee_extracts_are_the_same_record(small):
    """`referee_build` writes what `hakem_uret` writes, with the names of `library.tsv` (kind `cc_referee`) and English store ids."""
    from retail_lab_data import glossary
    g = glossary.load()
    names = {r["name_tr"]: r["name_en"] for r in g.rows("library.tsv") if r["kind"] == "cc_referee"}
    for table in ("musteri", "fis", "bos_ziyaret"):
        tr = pd.read_parquet(small["tr"] / "referee" / f"{table}.parquet")
        en = pd.read_parquet(small["en"] / "referee" / f"{names[table]}.parquet")
        assert [names.get(c, c) for c in tr.columns] == list(en.columns) and len(tr) == len(en) > 1000, table
        for c in tr.columns:
            a, b = tr[c], en[names.get(c, c)]
            if c == "arketip":
                a = a.map(names)
            elif c == "ev_magaza":
                a = a.map(lambda m: g.id("store_id", m))
            assert a.equals(b.rename(a.name)), (table, c)


def test_the_customer_table_is_the_turkish_one(small):
    """The table every method reads, on two decision days: the same rows and the same numbers, with the columns' English names."""
    from customer_churn import data
    from musteri_terk import veri
    from retail_lab_data import glossary
    names = {r["name_tr"]: r["name_en"] for r in glossary.load().rows("library.tsv") if r["kind"] == "cc_column"}
    tr_con, en_con = turkish_connection(small), english_connection(small)
    for T, horizon in (("2024-12-31", 365), ("2024-06-30", 180)):
        tr, en = veri.tablo(tr_con, T, horizon), data.table(en_con, T, horizon)
        assert [names[c] for c in tr.columns] == list(en.columns) and len(en) > 20_000
        pd.testing.assert_frame_equal(tr.rename(columns=names), en, check_exact=True)
        assert veri.medyan_aralik(tr_con, T) == data.median_gap(en_con, T)


def test_on_six_threads_only_the_last_digit_of_the_money_moves(small):
    """The editions' own connections (six threads): every counted column is the same exactly, and the money columns, which DuckDB adds
    up in an order that changes from run to run, to a millionth of a lira. The Turkish table against itself is held to the same."""
    from customer_churn import data
    from musteri_terk import veri
    from retail_lab_data import glossary
    names = {r["name_tr"]: r["name_en"] for r in glossary.load().rows("library.tsv") if r["kind"] == "cc_column"}
    T, horizon = "2024-12-31", 365
    first = veri.tablo(veri.baglan(small["tr"] / "crm"), T, horizon).rename(columns=names)
    again = veri.tablo(veri.baglan(small["tr"] / "crm"), T, horizon).rename(columns=names)
    en = data.table(data.connect(small["en"] / "crm"), T, horizon)
    assert set(MONEY) < set(en.columns)
    for other in (again, en):
        assert list(other.columns) == list(first.columns) and len(other) == len(first)
        for column in first.columns:
            if column in MONEY:
                assert np.abs(first[column] - other[column]).max() < 1e-6, column
            else:
                assert first[column].equals(other[column]), column


def test_the_whole_run_is_the_turkish_one(runs):
    tr_out, en_out = runs
    tr = turkish_run.translate(json.loads((tr_out / "analiz.json").read_text(encoding="utf-8")))
    en = json.loads((en_out / "analysis.json").read_text(encoding="utf-8"))
    assert list(tr) == list(en)
    for part in tr:
        assert tr[part] == en[part], part
    assert en["overall"]["customers"] > 20_000 and en["verification"]["differences"] == 0
    assert all(len(g["group"]) >= 2 for g in en["closure"].values()) and en["scene"]["labelled"] > 1000
    for name in ("olcum.parquet", ):
        a, b = pd.read_parquet(tr_out / name), pd.read_parquet(en_out / "measured.parquet")
        assert a.shape == b.shape and (a.to_numpy() == b.to_numpy()).all()


def test_the_two_reports_of_the_small_run_have_the_same_numbers(runs, turkish_case, monkeypatch):
    import rapor
    tr_out, en_out = runs
    monkeypatch.setattr(rapor, "CIKTI", tr_out)
    a = rapor.oku()
    tr = printed(lambda: [print("Lumoda v4")] + [f(a) for f in (rapor.veri, rapor.kural, rapor.yontem, rapor.kararlilik, rapor.liste, rapor.basabas,
                                                         rapor.kontrol, rapor.neden, rapor.sahne, rapor.demo)])
    en = printed(report.report, report.read(en_out))
    assert different_lines(tr, en) == [] and len(en.splitlines()) > 250
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en)


def test_the_full_run_gives_the_numbers_of_the_turkish_report(tmp_path):
    source = turkish_run.TR_CASE / "cikti"
    if not all((source / f).exists() for f in ("analiz.json", "rapor.txt")):
        pytest.skip(f"no Turkish run at {source}")
    en = printed(report.report, report.read(turkish_run.convert(source, tmp_path)))
    assert different_lines((source / "rapor.txt").read_text(encoding="utf-8"), en) == []
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en) and len(en.splitlines()) == 314
