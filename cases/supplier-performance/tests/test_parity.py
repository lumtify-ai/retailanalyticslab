"""Parity with the Turkish edition (`pytest -m parity`; needs the Turkish repository next to this one; about 35 minutes).

The English edition makes no full run of this case (ninety runs of the chain). These tests show that the ported code is the Turkish
code:

- on the SMALL world (20 stores and the online channel, built by the generator with its own seed; `small_world.py`) both editions run
  the whole case, each on its own tables: what is learnt on the decision day, every rule's assignment, the world an assignment
  builds, every run of the chain (13 arms and the 5 arms of the capacity sensitivity, on two paths) and the whole analysis. The two
  results are the same record, exactly, after the Turkish names are put in English (`turkish_run.translate`); and so are the two
  reports, line by line by their numbers;
- the Turkish full run, read through `turkish_run.py`, prints the Turkish report's numbers line by line.

**One thread.** With its own threads DuckDB adds up the sales in an order that changes from run to run: the Turkish edition's loss
per day late differs from itself in the last digits between two fresh connections. So "exact" is shown where the order is fixed:
both editions read their tables on a connection with one thread.

**Two paths.** A run of the SMALL chain takes about 20 seconds and the case makes 18 of them per path and edition; the editions are
compared on paths 0 and 1 (the first has the generator's own stream of customers, the second a seeded one).

**The story's dresses.** On the SMALL world no dress moves from Ege Tekstil to Ningbo, so the Turkish analysis itself stops there
(the largest of nothing). Both editions are given the measured dresses as that set; the function that picks the story's dresses is
compared by its own test.

**Resuming.** Each run of the chain is a file named by its arm, path and a digest of its assignment and of the code. With
`LUMODA_SUP_PARITY_WORK` set to a folder, both editions keep their runs there, and a run that was interrupted goes on from the runs
already made; without it everything is made afresh in a temporary folder.

The Turkish code is imported from its repository and writes nothing there: its output folders, its cache of runs and its connection
are pointed at the test's temporary folder.
"""

import contextlib
import io
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from retail_lab_data import glossary

import report
import turkish_run

pytestmark = pytest.mark.parity
NUMBER = re.compile(r"\d(?:[\d.,]*\d)?")
PATHS = (0, 1)
G = glossary.load()
COLUMNS = {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == "sup_column"}
#: The text columns of the case's frames: Turkish column → the published (table, column) whose values it holds.
PUBLISHED = {"option_id": ("urun", "option_id"), "tedarikci_id": ("tedarikci", "tedarikci_id"), "alt": ("urun", "alt_kategori"),
             "kumas": ("urun", "kumas"), "segment": ("urun", "fiyat_segmenti"), "mense": ("tedarikci", "mense"), "model": ("urun", "model_kodu"),
             "sezon": ("urun", "sezon_kodu"), "tip": ("siparis", "tip")}


def line_numbers(line: str, turkish: bool) -> Counter:
    return Counter((n.translate(str.maketrans(".,", ",.")) if turkish else n).replace(",", "") for n in NUMBER.findall(line))


def different_lines(tr: str, en: str) -> list[tuple[int, str, str]]:
    a, b = tr.splitlines(), en.splitlines()
    assert len(a) == len(b)
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]


class Captured(io.StringIO):
    """Takes what a report prints; the Turkish `main` reconfigures its stdout first."""

    def reconfigure(self, **_):
        pass


def printed(f, *args) -> str:
    out = Captured()
    with contextlib.redirect_stdout(out):
        f(*args)
    return out.getvalue()


def one_thread(folder, tables):
    """An edition's tables on a connection with a fixed order of addition."""
    con = duckdb.connect(config={"threads": 1})
    for table in tables:
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM '{(folder / f'{table}.parquet').as_posix()}'")
    return con


def english(column: str) -> str:
    """A Turkish frame column's English name: the case's own (`sup_column`), or else the published column's."""
    return COLUMNS.get(column) or (G.column(*PUBLISHED[column]) if column in PUBLISHED else column)


def same_frame(tr: pd.DataFrame, en: pd.DataFrame) -> None:
    """The Turkish frame is the English one: the same columns under their English names, the same rows in the same order, every
    number exactly, every label through the glossary."""
    assert [english(c) for c in tr.columns] == list(en.columns) and len(tr) == len(en)
    for c in tr.columns:
        a, b = tr[c], en[english(c)]
        if c in PUBLISHED:
            assert [G.value(*PUBLISHED[c], v) for v in a] == list(b), c
        else:
            assert a.dtype == b.dtype and np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=a.dtype.kind == "f"), c


def differences(a, b, at: str = "") -> list[str]:
    """Where two JSON values differ (NaN equals NaN; the order of keys counts)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return [f"{at}: keys {list(a)[:6]} / {list(b)[:6]}"]
        return [d for k in a for d in differences(a[k], b[k], f"{at}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{at}: {len(a)} / {len(b)} items"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{at}/{i}")]
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return []
    return [] if type(a) is type(b) and a == b else [f"{at}: {a!r} / {b!r}"]


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as m:
        yield m


@pytest.fixture(scope="module")
def editions(small, monkeypatch_module, tmp_path_factory):
    """Both editions set on the SMALL world and two paths, each with its own tables on a one-thread connection and its own folders."""
    from perakende_veri.v4.magaza import Olcek
    from tedarikci_performans import analiz, kapasite, oyun, sabitler, simulasyon, veri

    from supplier_performance import analysis, constants, data, engine, game
    work = os.environ.get("LUMODA_SUP_PARITY_WORK")
    out, m = Path(work) if work else tmp_path_factory.mktemp("editions"), monkeypatch_module
    caches = (simulasyon.lumoda_dunyasi, oyun.bilgi, oyun.girdi, oyun.atama, engine.lumoda_world, game.info, game.inputs, game.assignment)
    for f in caches:
        f.cache_clear()
    m.setitem(simulasyon.OLCEKLER, "tam", Olcek.KUCUK)
    m.setitem(engine.SCALES, "full", Olcek.KUCUK)
    m.setattr(sabitler, "YOLLAR", PATHS)
    m.setattr(constants, "PATHS", PATHS)
    m.setattr(simulasyon.kos, "__defaults__", (True, "tam", out / "tr" / "runs"))
    m.setattr(oyun, "CIKTI", out / "tr")
    m.setattr(kapasite, "KOSULAR", out / "tr" / "runs_capacity")
    m.setattr(veri, "baglan", lambda *_: one_thread(small["tr"], small["tr_tables"]))
    m.setattr(engine, "RUNS", out / "en" / "runs")
    m.setattr(game, "OUTPUT", out / "en")
    m.setattr(data, "connect", lambda *_: one_thread(small["en"], small["en_tables"]))
    pickers = (analiz.sahne_maskesi, analysis.scene_mask)
    m.setattr(analiz, "sahne_maskesi", lambda o: o.olcum & (o.alt == "Elbise"))
    m.setattr(analysis, "scene_mask", lambda o: o.measured & (o.subcategory == "Dress"))
    (out / "tr").mkdir(parents=True, exist_ok=True)
    yield out / "tr", out / "en", pickers
    for f in caches:
        f.cache_clear()


@pytest.fixture(scope="module")
def analysed(editions):
    """Both editions' whole analysis on the SMALL world (every run of the chain is made on the way)."""
    from tedarikci_performans import analiz

    from supplier_performance import analysis
    with contextlib.redirect_stdout(Captured()):
        analiz.main()
        analysis.main()
    return editions[:2]


def test_what_is_learnt_on_the_decision_day_is_the_same(editions):
    from tedarikci_performans import oyun

    from supplier_performance import game
    tr, en = oyun.bilgi(), game.info()
    assert [G.value("tedarikci", "tedarikci_id", v) for v in tr.ted["tedarikci_id"]] == list(en.suppliers["supplier_id"])
    assert [G.value("tedarikci", "mense", v) for v in tr.ted["mense"]] == list(en.suppliers["origin"])
    assert [G.value("tedarikci", "uzmanlik", v) for v in tr.ted["uzmanlik"]] == list(en.suppliers["specialism"])
    same_frame(tr.karne.reset_index(), en.scorecard.reset_index())
    same_frame(tr.modeller, en.models)
    same_frame(tr.rpt, en.repeat)
    assert len(en.models) > 100 and len(en.repeat) > 20 and en.scorecard["deliveries"].notna().sum() >= 8
    p, q = tr.fiyat, en.price
    assert (p.oran, p.gurultu, p.uzmanlik_indirimi) == (q.ratio, q.noise, q.specialist_discount)
    for a, b in ((p.etki, q.effect), (p.hata, q.error), (p.b, q.b), (p.model_sayisi, q.model_count)):
        assert np.array_equal(a, b)
    assert [f"{c}_{v}" for c, v in q.columns] == [f"{COLUMNS[c.split('_')[0]]}_{G.value(*PUBLISHED[c.split('_')[0]], c.split('_', 1)[1])}" for c in p.sutunlar]
    speed = en.speed.reindex([G.value("tedarikci", "mense", v) for v in tr.hiz.index])
    assert list(tr.hiz.columns) == list(speed.columns) and np.array_equal(tr.hiz.to_numpy(), speed.to_numpy(), equal_nan=True)
    assert tr.gec == en.late


def test_every_rule_assigns_the_same_suppliers(editions):
    from tedarikci_performans import kapasite, oyun, simulasyon

    from supplier_performance import capacity, engine, game
    lumoda = engine.lumoda_world().supplier_index
    assert np.array_equal(simulasyon.lumoda_dunyasi().tedarikci_idx, lumoda)
    assert np.array_equal(simulasyon.karar_optionlari(simulasyon.lumoda_dunyasi()), engine.decision_options(engine.lumoda_world()))
    changed = {}
    for (arm_tr, (rule_tr, far_tr)), (arm_en, (rule_en, far_en)) in zip(oyun.KOLLAR.items(), game.ARMS.items(), strict=True):
        assert (turkish_run.key(arm_tr), far_tr, rule_tr is None) == (arm_en, far_en, rule_en is None)
        if rule_tr is not None:
            assert turkish_run.key(rule_tr) == rule_en
            a = game.assignment(rule_en)
            assert np.array_equal(oyun.atama(rule_tr), a), rule_en
            changed[rule_en] = int((a != lumoda).sum())
    assert np.array_equal(kapasite.pay_ayiran_atama(), capacity.reserving_assignment())
    assert [turkish_run.key(k) for k in kapasite.KOLLAR] == list(capacity.ARMS)
    assert min(changed[r] for r in ("raw", "wide", "total", "domestic", "oracle_price", "oracle_total")) > 20, changed


def test_an_assignment_builds_the_same_world(editions):
    from tedarikci_performans import oyun, simulasyon

    from supplier_performance import engine, game
    for rule_tr, rule_en, path in ((None, None, 0), ("toplam", "total", 1), ("ham", "raw", 1)):
        tr, en = simulasyon.dunya(oyun.atama(rule_tr), path), engine.world(game.assignment(rule_en), path)
        assert np.array_equal(tr.sapma_rpt, en.rpt_deviation) and np.array_equal(tr.sapma_surekli, en.continuous_deviation)
        assert np.array_equal(tr.tedarikci_idx, en.supplier_index)
        for column_tr, column_en in (("alis_fiyati", "cost_price"), ("liste_fiyati", "list_price"), ("lansman_gun", "launch_day")):
            assert np.array_equal(tr.optionlar[column_tr].to_numpy(), en.options[column_en].to_numpy())
        assert len(tr.ilk_siparisler) == len(en.initial_orders) > 100
        for x, y in zip(tr.ilk_siparisler, en.initial_orders):
            assert (x["option"], x["gerceklesen_gun"], x["planlanan_gun"], x["numune"]) == (y["option"], y["actual_day"], y["planned_day"], y["sample_size"])
            assert np.array_equal(x["adetler"], y["units"]) and np.array_equal(x["hatali"], y["defective"])


def test_the_referee_knows_the_same_truth(editions):
    from tedarikci_performans import hakem, oyun, simulasyon

    from supplier_performance import engine, game, referee
    tr, en = hakem.gercek(simulasyon.lumoda_dunyasi(), oyun.girdi()[0]), referee.truth(engine.lumoda_world(), game.inputs()[0])
    assert all(np.array_equal(tr[a], en[b]) for a, b in (("carpan", "multiplier"), ("hatali", "defect"), ("asim", "overrun")))
    for x, y in zip(oyun.girdi()[1:], game.inputs()[1:]):
        assert np.array_equal(x, y)


def test_every_run_of_the_chain_is_the_same(analysed):
    from tedarikci_performans import kapasite, oyun

    from supplier_performance import capacity, game
    for path in PATHS:
        for arm_tr, arm_en in zip(oyun.KOLLAR, game.ARMS, strict=True):
            same_frame(oyun.kos(arm_tr, path), game.run(arm_en, path))
        for arm_tr, arm_en in zip(kapasite.KOLLAR, capacity.ARMS, strict=True):
            same_frame(kapasite.kos(arm_tr, path), capacity.run(arm_en, path))
    total, lumoda = game.run("total", 1), game.run("lumoda", 1)
    assert len(total) > 300 and (total["supplier"] != lumoda["supplier"]).sum() > 20 and total["revenue"].sum() != lumoda["revenue"].sum()


def test_full_machines_cut_the_repeat_order_alike(analysed):
    """On the SMALL world no supplier's machines fill up, so the capacity runs above equal the main runs and the rule that cuts the
    repeat order is never used. Here every supplier is left room for `LEFT` units a season in both editions: the rule cuts, drops what
    falls under the minimum order and counts the room down, and the two runs are still the same."""
    from tedarikci_performans import kapasite, oyun, simulasyon

    from supplier_performance import capacity, engine, game
    LEFT, path = 1500, 0
    w = simulasyon.dunya(oyun.atama("toplam"), path)
    rule = kapasite.KapasiteliRPT(w, True)
    rule.kalan = np.minimum(rule.kalan, LEFT)
    with contextlib.redirect_stdout(Captured()):
        tr = simulasyon.ozet(w, kapasite.simule_et(w, kapasite.Politikalar(rpt=rule), talep_tohumu=simulasyon.talep_tohumu(path)))
        w = engine.world(game.assignment("total"), path)
        rule = capacity.CapacityRepeat(w, True)
        rule.remaining = np.minimum(rule.remaining, LEFT)
        en = engine.summary(w, engine.simulate(w, rule, path))
    same_frame(tr, en)
    free = capacity.run("total", path)
    assert free["bought_repeat"].sum() == game.run("total", path)["bought_repeat"].sum()
    assert 0 < en["bought_repeat"].sum() < 0.8 * free["bought_repeat"].sum() and en["revenue"].sum() < free["revenue"].sum()


def test_the_whole_analysis_is_the_turkish_one(analysed):
    tr_out, en_out = analysed
    tr = turkish_run.translate(json.loads((tr_out / "analiz.json").read_text(encoding="utf-8")))
    en = json.loads((en_out / "analysis.json").read_text(encoding="utf-8"))
    assert differences(tr, en) == []
    assert en["decision_options"] > 100 and en["paths"] == len(PATHS) and en["one_model"]["scene"]["options"] > 0
    assert en["result"]["arm"]["total"]["measured"]["net"]["median"] != 0 and len(en["scorecard"]["rows"]) == 18


def test_the_two_reports_of_the_small_run_have_the_same_numbers(analysed, monkeypatch):
    import rapor
    tr_out, en_out = analysed
    monkeypatch.setattr(rapor, "CIKTI", tr_out)
    tr = printed(rapor.main)
    en = printed(report.report, report.read(en_out))
    assert different_lines(tr, en) == [] and len(en.splitlines()) > 300
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en)


def test_the_storys_dresses_are_picked_the_same_way(analysed, editions):
    """The set both editions were given in place of the story's dresses is not the function under test. The two functions
    themselves, on the same runs, pick the same options: none on the SMALL world (the full run's are in the report)."""
    from tedarikci_performans import analiz, simulasyon

    from supplier_performance import analysis, engine
    pick_tr, pick_en = editions[2]
    tr, en = pick_tr(analiz.Olcu(simulasyon.lumoda_dunyasi())), pick_en(analysis.Measure(engine.lumoda_world()))
    assert np.array_equal(tr, en) and not en.any()
    assert (G.value("urun", "alt_kategori", "Elbise"), G.value("tedarikci", "ad", "Ege Tekstil")) == ("Dress", "Ege Tekstil")


def test_the_full_run_gives_the_numbers_of_the_turkish_report(tmp_path):
    source = turkish_run.TR_CASE / "cikti"
    if not all((source / f).exists() for f in ("analiz.json", "rapor.txt")):
        pytest.skip(f"no Turkish run at {source}")
    en = printed(report.report, report.read(turkish_run.convert(source, tmp_path)))
    assert different_lines((source / "rapor.txt").read_text(encoding="utf-8"), en) == []
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en) and len(en.splitlines()) == 622
